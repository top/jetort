//! Text to speech for single-pass synthesizers (Kokoro, KittenTTS, Piper/VITS, ...).

use super::{take, wrong_input, Adapter, Encoded, TaskInput, TaskOutput};
use crate::error::AppError;
use crate::model::Description;
use crate::parts::speech::{split_text_chunks, TtsAssets};
use crate::parts::text;
use crate::tensor::{Data, GraphInfo, Item, Outputs, Tensor, TensorSpec};
use tokenizers::Tokenizer;

const PAUSE_MS: usize = 80;

pub struct Speech {
    name: String,
    tokenizer: Tokenizer,
    assets: TtsAssets,
    inputs: Vec<TensorSpec>,
    output: String,
}

impl Speech {
    pub fn new(model: &Description, graph: &GraphInfo) -> Result<Self, AppError> {
        let tokenizer = text::load_tokenizer(model.name(), model.tokenizer.as_deref())?;
        // Phoneme vocabularies are single characters; the lexicon keeps to them.
        let symbols = tokenizer
            .get_vocab(true)
            .into_keys()
            .filter_map(|token| {
                let mut chars = token.chars();
                chars.next().filter(|_| chars.next().is_none())
            })
            .collect();
        Ok(Self {
            name: model.name().to_string(),
            assets: TtsAssets::load_from_dir(&model.dir, &model.config, Some(symbols)),
            tokenizer,
            inputs: graph.inputs.clone(),
            output: graph.pick_output(&["waveform", "audio", "wav", "output"])?,
        })
    }

    fn item(&self, ids: Vec<i64>, voice: Option<&str>, speed: f32) -> Result<Item, AppError> {
        let len = ids.len();
        let mut item = Item::new();
        for spec in &self.inputs {
            // A leading batch axis only where the graph has one.
            let row = |data: Data| {
                let n = data.len();
                let shape = if spec.shape.len() <= 1 {
                    vec![n]
                } else {
                    vec![1, n]
                };
                Tensor::new(shape, data)
            };
            let tensor = match spec.name.to_ascii_lowercase().as_str() {
                "input_ids" | "tokens" | "input" => row(Data::I64(ids.clone()))?,
                "input_lengths" | "lengths" => Tensor::new(vec![1], Data::I64(vec![len as i64]))?,
                "style" | "style_vector" | "speaker_embedding" => {
                    let voice = voice.ok_or_else(|| {
                        AppError::InvalidInput(format!(
                            "TTS model '{}' requires a '{}' input, but no voice embeddings were found in voices/*.bin.",
                            self.name, spec.name
                        ))
                    })?;
                    let dim = spec.shape.last().copied().filter(|&d| d > 0).unwrap_or(256);
                    let style = self.assets.load_voice_embedding(
                        voice,
                        len.saturating_sub(2),
                        dim as usize,
                    )?;
                    row(Data::F32(style))?
                }
                "sid" | "speaker_id" => {
                    let id = voice.and_then(|v| v.parse().ok()).unwrap_or(0);
                    Tensor::new(vec![1], Data::I64(vec![id]))?
                }
                "speed" => {
                    let shape = if spec.shape.is_empty() {
                        vec![]
                    } else {
                        vec![1]
                    };
                    Tensor::new(shape, Data::F32(vec![speed]))?
                }
                "scales" => Tensor::new(vec![3], Data::F32(vec![0.667, 1.0 / speed, 0.8]))?,
                // The engine reports any other input as missing, by name.
                _ => continue,
            };
            item = item.with(&spec.name, tensor);
        }
        Ok(item)
    }
}

impl Adapter for Speech {
    fn outputs(&self) -> Vec<String> {
        vec![self.output.clone()]
    }

    fn encode(&self, input: &TaskInput) -> Result<Encoded, AppError> {
        let TaskInput::Speak { text, voice, speed } = input else {
            return Err(wrong_input());
        };
        let voice = self.assets.resolve_voice(voice.as_deref())?;
        let speed = speed.clamp(0.25, 4.0);
        let max_tokens = self.assets.max_tokens.max(32);
        // Phonemes outnumber characters, so chunks stay well below the token limit.
        let chunks = split_text_chunks(text, (max_tokens / 2).clamp(48, 220));
        if chunks.is_empty() {
            return Err(AppError::InvalidInput(
                "Input text for speech synthesis must not be empty.".to_string(),
            ));
        }
        let mut encoded = Encoded::default();
        for chunk in &chunks {
            let prepared = self.assets.prepare_text(chunk);
            if prepared.is_empty() {
                continue;
            }
            let encoding = self
                .tokenizer
                .encode(prepared.as_str(), true)
                .map_err(|error| AppError::Tokenizer(format!("TTS tokenization: {error}")))?;
            let mut ids: Vec<i64> = encoding.get_ids().iter().map(|&id| i64::from(id)).collect();
            let Some(&last) = ids.last() else { continue };
            // Keep the closing token when cutting.
            if ids.len() > max_tokens + 2 {
                ids.truncate(max_tokens + 1);
                ids.push(last);
            }
            encoded.tokens += ids.len();
            encoded.items.push(self.item(ids, voice.as_deref(), speed)?);
        }
        Ok(encoded)
    }

    fn decode(&self, _: &TaskInput, outputs: Vec<Outputs>) -> Result<TaskOutput, AppError> {
        let pause = self.assets.sample_rate as usize * PAUSE_MS / 1000;
        let mut samples: Vec<f32> = Vec::new();
        for mut chunk in outputs {
            let audio = take(&mut chunk, &self.output)?;
            let audio = audio.floats()?;
            if !samples.is_empty() && !audio.is_empty() {
                samples.resize(samples.len() + pause, 0.0);
            }
            samples.extend_from_slice(&audio);
        }
        if samples.is_empty() {
            return Err(AppError::Inference(format!(
                "TTS model '{}' synthesized 0 audio samples for input.",
                self.name
            )));
        }
        Ok(TaskOutput::Audio {
            samples,
            sample_rate: self.assets.sample_rate,
        })
    }
}
