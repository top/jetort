//! Puts an engine and an adapter together and keeps models resident.
//!
//! This is the only layer that knows both what a request means and how it is computed.

mod compile;
mod footprint;
mod registry;

pub use compile::compile_from_stdin;
pub use registry::{Lease, ModelRegistry, ModelState, ModelStatus};

use crate::adapters::{self, Adapter, TaskInput, TaskOutput};
use crate::backend::{self, Artifact};
use crate::engine::{metrics::ModelMetrics, Engine, Graph, Readout};
use crate::error::AppError;
use crate::model::Description;
use crate::task::ModelTask;
use crate::tensor::{GraphInfo, Item, Outputs};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Semaphore;

pub struct ServedModel {
    pub description: Description,
    engine: Engine,
    /// `None` for models that are only served as raw tensors.
    task: Option<TaskIo>,
    raw: Arc<Readout>,
}

struct TaskIo {
    adapter: Arc<dyn Adapter>,
    readout: Arc<Readout>,
}

pub struct Reply {
    pub output: TaskOutput,
    /// Tokens or audio frames executed.
    pub tokens: usize,
    /// Texts that were cut to the model's context.
    pub truncated: usize,
}

impl ServedModel {
    /// Blocking: opens sessions. Call it from a blocking thread of the Tokio runtime.
    fn load(
        description: Description,
        artifact: Artifact,
        gate: Arc<Semaphore>,
    ) -> Result<Self, AppError> {
        let config = &description.config;
        let opened = backend::open(config, &artifact)?;
        let engine = Engine::new(config, artifact, opened, description.context_len, gate);
        let task = adapters::build(&description, engine.info())?.map(|adapter| {
            let adapter: Arc<dyn Adapter> = Arc::from(adapter);
            let reducer = adapter.clone();
            let readout = Readout {
                outputs: adapter.outputs(),
                reduce: Box::new(move |item, outputs| reducer.reduce(item, outputs)),
            };
            TaskIo {
                adapter,
                readout: Arc::new(readout),
            }
        });
        Ok(Self {
            engine,
            task,
            raw: Arc::new(Readout::everything()),
            description,
        })
    }

    pub fn graph(&self) -> &Graph {
        self.engine.graph()
    }

    pub fn info(&self) -> &GraphInfo {
        self.engine.info()
    }

    pub async fn run(&self, input: TaskInput) -> Result<Reply, AppError> {
        let started = Instant::now();
        let (wanted, task) = (input.task(), self.description.task);
        let io = self
            .task
            .as_ref()
            .filter(|_| wanted == task)
            .ok_or_else(|| {
                AppError::InvalidInput(format!(
                    "model '{}' is a {task} model and cannot serve a {wanted} request",
                    self.description.public_name()
                ))
            })?;
        let metrics = &self.engine.graph().metrics;
        ModelMetrics::add(&metrics.requests, 1);

        // Tokenizing and decoding are CPU work and must not stall the network threads.
        let input = Arc::new(input);
        let (adapter, request) = (io.adapter.clone(), input.clone());
        let encoded = blocking(move || adapter.encode(&request))
            .await
            .inspect_err(|error| {
                if matches!(error, AppError::TooLong(_)) {
                    ModelMetrics::add(&metrics.rejected_too_long, 1);
                }
            })?;
        let (count, tokens, truncated) = (encoded.items.len(), encoded.tokens, encoded.truncated);
        ModelMetrics::add(&metrics.items, count as u64);
        ModelMetrics::add(&metrics.tokens, tokens as u64);
        ModelMetrics::add(&metrics.truncated_items, truncated as u64);

        let ran = self.engine.run(encoded.items, io.readout.clone()).await?;
        let (adapter, request, outputs) = (io.adapter.clone(), input.clone(), ran.outputs);
        let output = blocking(move || adapter.decode(&request, outputs)).await?;

        let eval_ms = started.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            "{}",
            timings(Timings {
                task,
                model: self.description.public_name(),
                backend: ran.backend,
                items: count,
                tokens,
                audio_seconds: audio_seconds(&input, &output),
                eval_ms,
                queue_ms: ran.queue_ms,
            })
        );
        Ok(Reply {
            output,
            tokens,
            truncated,
        })
    }

    /// Runs tensors as given, for clients that do their own pre- and post-processing.
    pub async fn run_tensors(&self, item: Item) -> Result<Outputs, AppError> {
        ModelMetrics::add(&self.engine.graph().metrics.requests, 1);
        ModelMetrics::add(&self.engine.graph().metrics.items, 1);
        let ran = self.engine.run(vec![item], self.raw.clone()).await?;
        ran.outputs
            .into_iter()
            .next()
            .ok_or_else(|| AppError::Internal("no result".to_string()))
    }
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, AppError> + Send + 'static,
) -> Result<T, AppError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| AppError::Internal(format!("worker failed: {error}")))?
}

struct Timings<'a> {
    task: ModelTask,
    model: &'a str,
    backend: &'a str,
    items: usize,
    tokens: usize,
    audio_seconds: Option<f64>,
    eval_ms: f64,
    queue_ms: f64,
}

fn audio_seconds(input: &TaskInput, output: &TaskOutput) -> Option<f64> {
    match (input, output) {
        (TaskInput::Transcribe { samples, .. }, _) => Some(samples.len() as f64 / 16_000.0),
        (
            _,
            TaskOutput::Audio {
                samples,
                sample_rate,
            },
        ) => Some(samples.len() as f64 / f64::from((*sample_rate).max(1))),
        _ => None,
    }
}

/// One line per request, in the message itself so that any log format shows it.
fn timings(t: Timings) -> String {
    let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    let speed = match t.audio_seconds {
        Some(seconds) => format!(
            "audio_s={seconds:.2} realtime_factor={:.3}",
            ratio(t.eval_ms / 1000.0, seconds)
        ),
        None => {
            format!(
                "tokens_per_second={:.2}",
                ratio(t.tokens as f64, t.eval_ms / 1000.0)
            )
        }
    };
    format!(
        "print_timings: task={} model={} backend={} items={} input={} {speed} eval_ms={:.2} queue_ms={:.2}",
        t.task, t.model, t.backend, t.items, t.tokens, t.eval_ms, t.queue_ms
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_line_never_divides_by_zero() {
        let base = Timings {
            task: ModelTask::Rerank,
            model: "m",
            backend: "CPU",
            items: 1,
            tokens: 10,
            audio_seconds: None,
            eval_ms: 0.0,
            queue_ms: 1.2,
        };
        let line = timings(Timings {
            eval_ms: 500.0,
            ..base
        });
        assert!(line.starts_with("print_timings: task=rerank model=m backend=CPU items=1 input=10"));
        assert!(line.contains("tokens_per_second=20.00"));
        let base = Timings {
            audio_seconds: Some(0.0),
            ..Timings {
                eval_ms: 0.0,
                ..base
            }
        };
        assert!(timings(base).contains("realtime_factor=0.000"));
    }
}
