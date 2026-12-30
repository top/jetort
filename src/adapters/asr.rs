//! Speech to text for single-pass recognizers (SenseVoice, Paraformer, wav2vec 2.0, ...).

use super::{take, wrong_input, Adapter, Encoded, TaskInput, TaskOutput};
use crate::error::AppError;
use crate::model::{describe::read_json, Description};
use crate::parts::{audio, ctc::ctc_greedy_decode, text::Vocabulary};
use crate::tensor::{Data, GraphInfo, Item, Outputs, Tensor};

/// What SenseVoice was trained with; used where the model's `config.json` says nothing.
const LANGUAGES: [(&str, i64); 5] = [("zh", 3), ("en", 4), ("yue", 7), ("ja", 11), ("ko", 12)];
/// "Write numbers as spoken".
const TEXTNORM_WITHOUT_ITN: i64 = 15;
const WAVEFORM_SCALE: f64 = 32768.0;

pub struct Ctc {
    vocabulary: Vocabulary,
    blank: usize,
    /// First graph input, and whether it takes mel features instead of a waveform.
    audio_input: String,
    takes_mel: bool,
    /// Extra one-element inputs, by name.
    extras: Vec<String>,
    output: String,
    /// The model expects waveforms with zero mean and unit variance.
    normalize: bool,
    /// The model's `config.json`, or null.
    settings: serde_json::Value,
}

impl Ctc {
    pub fn new(model: &Description, graph: &GraphInfo) -> Result<Self, AppError> {
        let vocabulary = Vocabulary::load(model.name(), model.tokenizer.as_deref())?;
        let first = graph
            .inputs
            .first()
            .ok_or_else(|| AppError::Config(format!("Model '{}' has no inputs", model.name())))?;
        let settings = read_json(&model.dir.join("config.json")).unwrap_or_default();
        let normalize = read_json(&model.dir.join("preprocessor_config.json"))
            .is_some_and(|c| c["do_normalize"] == true);
        let blank = match settings["blank_token_id"].as_u64() {
            Some(id) => id as usize,
            None => ["<blk>", "<blank>", "<pad>", "[PAD]"]
                .iter()
                .find_map(|token| vocabulary.id(token))
                .unwrap_or(0) as usize,
        };
        Ok(Self {
            takes_mel: first.name == "features"
                || (first.shape.len() == 3 && first.shape[2] == audio::MEL_BINS as i64),
            audio_input: first.name.clone(),
            extras: graph.inputs[1..]
                .iter()
                .map(|input| input.name.clone())
                .collect(),
            output: graph.pick_output(&["logprobs", "logits", "ctc_logits"])?,
            vocabulary,
            blank,
            normalize,
            settings,
        })
    }

    /// Id the model uses for a language. 0 lets the model decide.
    fn language_id(&self, language: Option<&str>) -> i64 {
        let Some(language) = language else { return 0 };
        self.settings["languages"][language]
            .as_i64()
            .or_else(|| {
                LANGUAGES
                    .iter()
                    .find(|(name, _)| *name == language)
                    .map(|l| l.1)
            })
            .unwrap_or(0)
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
            let scale = self.settings["waveform_scale"]
                .as_f64()
                .unwrap_or(WAVEFORM_SCALE);
            let (features, frames) = audio::kaldi_fbank(samples, scale as f32);
            (
                Tensor::new(vec![1, frames, audio::MEL_BINS], Data::F32(features))?,
                frames,
            )
        } else {
            let mut waveform = samples.clone();
            if self.normalize {
                audio::standardize(&mut waveform);
            }
            let waveform = Tensor::new(vec![1, samples.len()], Data::F32(waveform))?;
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
                "language" => self.language_id(language.as_deref()),
                "textnorm" => self.settings["textnorm"]["woitn"]
                    .as_i64()
                    .unwrap_or(TEXTNORM_WITHOUT_ITN),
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
