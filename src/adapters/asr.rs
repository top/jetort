//! Speech to text for single-pass recognizers (SenseVoice, Paraformer, wav2vec 2.0, ...).

use super::{take, wrong_input, Adapter, Encoded, TaskInput, TaskOutput};
use crate::error::AppError;
use crate::model::Description;
use crate::parts::{audio, ctc::ctc_greedy_decode, text::Vocabulary};
use crate::tensor::{Data, GraphInfo, Item, Outputs, Tensor};

const MEL_BINS: usize = 80;
/// SenseVoice id for "write numbers as spoken".
const TEXTNORM_WITHOUT_ITN: i64 = 15;

pub struct Ctc {
    vocabulary: Vocabulary,
    blank: usize,
    /// First graph input, and whether it takes mel features instead of a waveform.
    audio_input: String,
    takes_mel: bool,
    /// Extra one-element inputs, by name.
    extras: Vec<String>,
    output: String,
}

impl Ctc {
    pub fn new(model: &Description, graph: &GraphInfo) -> Result<Self, AppError> {
        let vocabulary = Vocabulary::load(model.name(), model.tokenizer.as_deref())?;
        let first = graph
            .inputs
            .first()
            .ok_or_else(|| AppError::Config(format!("Model '{}' has no inputs", model.name())))?;
        let blank = ["<blk>", "<blank>", "<pad>", "[PAD]"]
            .iter()
            .find_map(|token| vocabulary.id(token))
            .unwrap_or(0) as usize;
        Ok(Self {
            takes_mel: first.name == "features"
                || (first.shape.len() == 3 && first.shape[2] == MEL_BINS as i64),
            audio_input: first.name.clone(),
            extras: graph.inputs[1..]
                .iter()
                .map(|input| input.name.clone())
                .collect(),
            output: graph.pick_output(&["logprobs", "logits", "ctc_logits"])?,
            vocabulary,
            blank,
        })
    }
}

/// Position of the language in SenseVoice's embedding table. 0 lets the model decide.
fn language_id(language: Option<&str>) -> i64 {
    match language {
        Some("en") => 1,
        Some("yue") => 2,
        Some("ja") => 3,
        Some("ko") => 4,
        _ => 0,
    }
}

impl Adapter for Ctc {
    fn outputs(&self) -> Vec<String> {
        vec![self.output.clone()]
    }

    fn encode(&self, input: &TaskInput) -> Result<Encoded, AppError> {
        let TaskInput::Transcribe { samples, language } = input else {
            return Err(wrong_input());
        };
        let (tensor, frames) = if self.takes_mel {
            let (features, frames) = audio::compute_fbank_80(samples);
            (
                Tensor::new(vec![1, frames, MEL_BINS], Data::F32(features))?,
                frames,
            )
        } else {
            let waveform = Tensor::new(vec![1, samples.len()], Data::F32(samples.clone()))?;
            (waveform, samples.len().div_ceil(160))
        };
        // Too short for a single frame: nothing was said.
        if frames == 0 {
            return Ok(Encoded::default());
        }
        let mut item = Item::new().with(&self.audio_input, tensor);
        for name in &self.extras {
            let value = match name.as_str() {
                "features_lens" => frames as i64,
                "language" => language_id(language.as_deref()),
                "textnorm" => TEXTNORM_WITHOUT_ITN,
                // The engine reports any other input as missing, by name.
                _ => continue,
            };
            item = item.with(name, Tensor::new(vec![1], Data::I64(vec![value]))?);
        }
        Ok(Encoded {
            items: vec![item],
            tokens: frames,
            truncated: 0,
        })
    }

    fn decode(&self, _: &TaskInput, outputs: Vec<Outputs>) -> Result<TaskOutput, AppError> {
        let Some(mut outputs) = outputs.into_iter().next() else {
            return Ok(TaskOutput::Transcript {
                text: String::new(),
                tokens: Vec::new(),
            });
        };
        let output = take(&mut outputs, &self.output)?;
        let tokens = match (&output.data, output.shape.as_slice()) {
            // Some exports contain the arg-max and return ids directly.
            (Data::I64(ids), _) => ids.iter().map(|&id| id as u32).collect(),
            (Data::I32(ids), _) => ids.iter().map(|&id| id as u32).collect(),
            (_, &[1, frames, vocabulary]) => {
                ctc_greedy_decode(&output.floats()?, frames, vocabulary, self.blank)
            }
            (_, shape) => {
                return Err(AppError::Inference(format!(
                    "unexpected recognizer output shape {shape:?}"
                )))
            }
        };
        Ok(TaskOutput::Transcript {
            text: self.vocabulary.decode(&tokens)?,
            tokens,
        })
    }
}
