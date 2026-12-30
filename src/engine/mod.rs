//! Runs tensors through one graph: queueing, batching, shape routing, memory recovery.
//!
//! The engine does not know what a model is for. If a change here needs to ask, the change
//! belongs in an adapter.

mod batcher;
mod graph;
pub mod metrics;
mod plan;

pub use graph::Graph;

use crate::backend::{Artifact, Opened};
use crate::config::ModelConfig;
use crate::error::AppError;
use crate::tensor::{GraphInfo, Item, Outputs};
use batcher::{Batcher, BatcherConfig};
use metrics::ModelMetrics;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

/// What to keep of each forward pass.
pub struct Readout {
    /// Outputs to compute; empty means all of them.
    pub outputs: Vec<String>,
    /// Called for every item right after its forward pass, so that a large output can be
    /// shrunk before the next batch runs.
    pub reduce: Box<Reduce>,
}

type Reduce = dyn Fn(&Item, Outputs) -> Result<Outputs, AppError> + Send + Sync;

impl Readout {
    /// Every output, untouched.
    pub fn everything() -> Self {
        Self {
            outputs: Vec::new(),
            reduce: Box::new(|_, outputs| Ok(outputs)),
        }
    }
}

struct Job {
    items: Vec<Item>,
    readout: Arc<Readout>,
    queued: Instant,
}

pub struct Ran {
    /// One entry per item, in request order.
    pub outputs: Vec<Outputs>,
    pub backend: &'static str,
    pub queue_ms: f64,
}

pub struct Engine {
    graph: Arc<Graph>,
    batcher: Batcher<Job, Ran>,
    max_batch: usize,
}

impl Engine {
    /// `gate` is shared by every engine of the process and bounds concurrent forward passes.
    /// `max_len` is the longest sequence the model accepts. Must run inside a Tokio runtime.
    pub fn new(
        config: &ModelConfig,
        artifact: Artifact,
        opened: Opened,
        max_len: usize,
        gate: Arc<Semaphore>,
    ) -> Self {
        let graph = Arc::new(Graph::new(config, artifact, opened, max_len, gate));
        let max_batch = graph.max_batch();
        let batcher = Batcher::spawn(
            config.name.clone(),
            BatcherConfig {
                max_weight: max_batch,
                window: Duration::from_millis(config.batch_window_ms),
                concurrency: config.effective_concurrency(),
                queue_capacity: 1024,
            },
            {
                // Weak, so that dropping the engine frees device memory at once instead of
                // whenever the queue worker notices.
                let graph = Arc::downgrade(&graph);
                move |jobs| dispatch(graph.clone(), jobs)
            },
        );
        Self {
            graph,
            batcher,
            max_batch,
        }
    }

    pub async fn run(&self, items: Vec<Item>, readout: Arc<Readout>) -> Result<Ran, AppError> {
        let items: Vec<Item> = items
            .into_iter()
            .map(|item| self.graph.check(item))
            .collect::<Result<_, _>>()?;
        if items.is_empty() {
            let backend = self.graph.backend().canonical_name();
            return Ok(Ran {
                outputs: Vec::new(),
                backend,
                queue_ms: 0.0,
            });
        }
        // Items that must run alone fill a dispatch, so they never share one with another request.
        let weight = if items.iter().all(Item::is_batchable) {
            items.len()
        } else {
            self.max_batch
        };
        self.batcher
            .submit(
                Job {
                    items,
                    readout,
                    queued: Instant::now(),
                },
                weight,
            )
            .await
    }

    pub fn info(&self) -> &GraphInfo {
        self.graph.info()
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }
}

async fn dispatch(graph: Weak<Graph>, jobs: Vec<Job>) -> Vec<Result<Ran, AppError>> {
    let count = jobs.len();
    let run = move || -> Result<Vec<Ran>, AppError> {
        let graph = graph
            .upgrade()
            .ok_or_else(|| AppError::Internal("model was unloaded".to_string()))?;
        ModelMetrics::add(&graph.metrics.dispatches, 1);
        if count > 1 {
            ModelMetrics::add(&graph.metrics.coalesced_requests, count as u64);
        }
        let queue_ms: Vec<f64> = jobs
            .iter()
            .map(|job| job.queued.elapsed().as_secs_f64() * 1000.0)
            .collect();
        // A dispatch holds either one job, or batchable jobs of the same adapter.
        let readout = jobs[0].readout.clone();
        debug_assert!(jobs.iter().all(|job| Arc::ptr_eq(&job.readout, &readout)));
        let sizes: Vec<usize> = jobs.iter().map(|job| job.items.len()).collect();
        let items: Vec<Item> = jobs.into_iter().flat_map(|job| job.items).collect();

        let (outputs, backend) = graph.run(&items, &readout)?;
        let mut outputs = outputs.into_iter();
        Ok(sizes
            .into_iter()
            .zip(queue_ms)
            .map(|(size, queue_ms)| Ran {
                outputs: outputs.by_ref().take(size).collect(),
                backend: backend.canonical_name(),
                queue_ms,
            })
            .collect())
    };
    match tokio::task::spawn_blocking(run).await {
        Ok(Ok(ran)) => ran.into_iter().map(Ok).collect(),
        Ok(Err(error)) => (0..count).map(|_| Err(error.clone())).collect(),
        Err(error) => (0..count)
            .map(|_| Err(AppError::Internal(format!("inference task: {error}"))))
            .collect(),
    }
}
