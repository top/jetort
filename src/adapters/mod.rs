//! How each kind of model is fed and read.
//!
//! An adapter turns a request into tensors and tensors into an answer. It never runs anything:
//! no sessions, no threads, no batching. To support a model that the existing adapters cannot
//! express, add one implementation here; see `docs/ARCHITECTURE.md`.

mod asr;
pub mod decision;
mod embed;
mod rerank;
mod sequence;
mod tts;

use crate::error::AppError;
use crate::model::Description;
use crate::task::ModelTask;
use crate::tensor::{GraphInfo, Item, Outputs};
use decision::{Answer, Question};
use std::collections::BTreeMap;

/// What a client asked for, free of any wire format.
pub enum TaskInput {
    Embed {
        texts: Vec<String>,
        truncate: Option<bool>,
    },
    Rerank {
        query: String,
        documents: Vec<String>,
        truncate: Option<bool>,
    },
    /// Mono samples at 16 kHz.
    Transcribe {
        samples: Vec<f32>,
        language: Option<String>,
    },
    Speak {
        text: String,
        voice: Option<String>,
        speed: f32,
    },
    Decide {
        state: serde_json::Value,
        questions: BTreeMap<String, Question>,
    },
}

impl TaskInput {
    pub fn task(&self) -> ModelTask {
        match self {
            Self::Embed { .. } => ModelTask::Embedding,
            Self::Rerank { .. } => ModelTask::Rerank,
            Self::Transcribe { .. } => ModelTask::Asr,
            Self::Speak { .. } => ModelTask::Tts,
            Self::Decide { .. } => ModelTask::Decision,
        }
    }
}

#[derive(Debug)]
pub enum TaskOutput {
    /// One unit-length vector per text.
    Vectors(Vec<Vec<f32>>),
    /// One score in `0..=1` per document, in request order.
    Scores(Vec<f32>),
    Transcript {
        text: String,
        tokens: Vec<u32>,
    },
    Audio {
        samples: Vec<f32>,
        sample_rate: u32,
    },
    Answers(BTreeMap<String, Answer>),
}

/// A request in tensor form.
#[derive(Default)]
pub struct Encoded {
    pub items: Vec<Item>,
    /// Tokens (or audio frames) that will be executed.
    pub tokens: usize,
    /// Texts that were cut to the model's context.
    pub truncated: usize,
}

pub trait Adapter: Send + Sync {
    /// Graph outputs that `reduce` and `decode` read.
    fn outputs(&self) -> Vec<String>;

    fn encode(&self, input: &TaskInput) -> Result<Encoded, AppError>;

    /// Shrinks the outputs of one item right after its forward pass. Override it when an output
    /// is much larger than what `decode` needs from it.
    fn reduce(&self, _item: &Item, outputs: Outputs) -> Result<Outputs, AppError> {
        Ok(outputs)
    }

    /// `outputs` holds one entry per encoded item, in order.
    fn decode(&self, input: &TaskInput, outputs: Vec<Outputs>) -> Result<TaskOutput, AppError>;
}

/// The adapter for a model, or `None` if it is only served as raw tensors.
pub fn build(model: &Description, graph: &GraphInfo) -> Result<Option<Box<dyn Adapter>>, AppError> {
    Ok(Some(match model.task {
        ModelTask::Embedding => Box::new(embed::Embed::new(model, graph)?),
        ModelTask::Rerank => Box::new(rerank::Rerank::new(model, graph)?),
        ModelTask::Asr => Box::new(asr::Ctc::new(model, graph)?),
        ModelTask::Tts => Box::new(tts::Speech::new(model, graph)?),
        ModelTask::Decision => decision::build(model, graph)?,
        ModelTask::Classification | ModelTask::Custom | ModelTask::Auto => return Ok(None),
    }))
}

/// For the arm that `serve` rules out by comparing tasks first.
fn wrong_input() -> AppError {
    AppError::Internal("request reached an adapter of another task".to_string())
}

fn take(outputs: &mut Outputs, name: &str) -> Result<crate::tensor::Tensor, AppError> {
    outputs
        .remove(name)
        .ok_or_else(|| AppError::Inference(format!("the model returned no output '{name}'")))
}
