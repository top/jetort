//! Liquid d1: a decoder that returns vocabulary logits at the answer position. The answer is
//! read from the logits of a few single-token labels, so one pass is enough.

use super::question::{answer_from_options, calibrated_probabilities, option_ids, Question};
use crate::adapters::{take, wrong_input, Adapter, Encoded, TaskInput, TaskOutput};
use crate::error::AppError;
use crate::model::describe::read_json;
use crate::model::Description;
use crate::parts::text;
use crate::tensor::{Data, GraphInfo, Item, Outputs, Tensor};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use tokenizers::Tokenizer;

const BOS: &str = "<|startoftext|>";

pub struct D1 {
    tokenizer: Tokenizer,
    calibration: Option<Calibration>,
    /// Text the answer starts with, for templates that open with an empty thought.
    lead: String,
    has_mask: bool,
    output: String,
}

impl D1 {
    pub fn new(model: &Description, graph: &GraphInfo) -> Result<Self, AppError> {
        Ok(Self {
            tokenizer: text::load_tokenizer(model.name(), model.tokenizer.as_deref())?,
            calibration: load_calibration(&model.dir),
            lead: detect_lead(&model.dir),
            has_mask: graph.input("attention_mask").is_some(),
            output: graph.pick_output(&["logits"])?,
        })
    }

    fn ids(&self, text: &str) -> Result<Vec<u32>, AppError> {
        self.tokenizer
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| AppError::Tokenizer(format!("d1 tokenization failed: {error}")))
    }

    /// For each option, the tokens that stand for it, in the order of [`option_ids`].
    fn readout(&self, id: &str, question: &Question) -> Result<Vec<Vec<usize>>, AppError> {
        let spellings: Vec<Vec<String>> = match question {
            Question::Noul { .. } => [["no", "No", "NO"], ["yes", "Yes", "YES"]]
                .map(|s| s.map(String::from).into())
                .into(),
            Question::Score { criteria, .. } => (0..criteria.len())
                .map(|level| vec![level.to_string()])
                .collect(),
            Question::Choice { .. } => aliases(question)
                .into_iter()
                .map(|a| vec![a.clone(), format!(" {a}")])
                .collect(),
        };
        spellings
            .iter()
            .map(|spellings| {
                let mut tokens = Vec::new();
                for spelling in spellings {
                    if let [token] = self.ids(spelling)?[..] {
                        tokens.push(token as usize);
                    }
                }
                if tokens.is_empty() {
                    return Err(AppError::Unprocessable(format!(
                        "d1 tokenizer has no single-token readout for question '{id}'"
                    )));
                }
                Ok(tokens)
            })
            .collect()
    }
}

impl Adapter for D1 {
    fn outputs(&self) -> Vec<String> {
        vec![self.output.clone()]
    }

    fn encode(&self, input: &TaskInput) -> Result<Encoded, AppError> {
        let TaskInput::Decide { state, questions } = input else {
            return Err(wrong_input());
        };
        let bos = if self.tokenizer.token_to_id(BOS).is_some() {
            BOS
        } else {
            ""
        };
        let mut encoded = Encoded::default();
        for (id, question) in questions {
            // Asked now, so that an impossible question fails before anything runs.
            self.readout(id, question)?;
            let ids = self.ids(&prompt(
                state,
                question,
                &aliases(question),
                bos,
                &self.lead,
            ))?;
            if ids.is_empty() {
                return Err(AppError::Unprocessable(format!(
                    "questions.{id} produced an empty d1 prompt"
                )));
            }
            let len = ids.len();
            encoded.tokens += len;
            // Not padded: the graph answers at the last position.
            let ids = ids.into_iter().map(i64::from).collect();
            let mut item = Item::new().with("input_ids", Tensor::row(ids));
            if self.has_mask {
                item = item.with("attention_mask", Tensor::row(vec![1; len]));
            }
            encoded.items.push(item);
        }
        Ok(encoded)
    }

    /// Keeps the logits of the last position only.
    fn reduce(&self, _: &Item, mut outputs: Outputs) -> Result<Outputs, AppError> {
        let logits = take(&mut outputs, &self.output)?;
        let (1, Some(&vocabulary @ 1..)) = (logits.shape[0], logits.shape.last()) else {
            return Err(AppError::Inference(format!(
                "Unexpected d1 logits shape: {:?}",
                logits.shape
            )));
        };
        let values = logits.floats()?;
        let last = values[values.len().saturating_sub(vocabulary)..].to_vec();
        Ok(Outputs::from([(
            self.output.clone(),
            Tensor::new(vec![last.len()], Data::F32(last))?,
        )]))
    }

    fn decode(&self, input: &TaskInput, outputs: Vec<Outputs>) -> Result<TaskOutput, AppError> {
        let TaskInput::Decide { questions, .. } = input else {
            return Err(wrong_input());
        };
        let answers = questions
            .iter()
            .zip(outputs)
            .map(|((id, question), mut outputs)| {
                let logits = take(&mut outputs, &self.output)?;
                let logits = logits.floats()?;
                let scores: Vec<f32> = self
                    .readout(id, question)?
                    .iter()
                    .map(|tokens| {
                        let known = tokens
                            .iter()
                            .filter_map(|&token| logits.get(token).copied());
                        known.fold(f32::NEG_INFINITY, f32::max)
                    })
                    .collect();
                if scores.iter().any(|score| !score.is_finite()) {
                    return Err(AppError::Inference(format!(
                        "Invalid d1 readout logits for '{id}'"
                    )));
                }
                let temperature = self
                    .calibration
                    .as_ref()
                    .map_or(1.0, |c| c.temperature_for(question));
                let probabilities = calibrated_probabilities(&scores, temperature);
                let ids = option_ids(question);
                Ok((
                    id.clone(),
                    answer_from_options(id, question, &ids, &probabilities)?,
                ))
            })
            .collect::<Result<_, _>>()?;
        Ok(TaskOutput::Answers(answers))
    }
}

fn plain_text(value: &Value) -> String {
    match value {
        Value::String(value) => value.clone(),
        Value::Null => String::new(),
        value => serde_json::to_string(value).unwrap_or_default(),
    }
}

/// Variant of `d1_prompt` that inserts an optional assistant prefill `lead`
/// (such as `<think></think>` for LFM3/thinking templates) right after `<|im_start|>assistant\n`.
fn prompt(state: &Value, question: &Question, aliases: &[String], bos: &str, lead: &str) -> String {
    let state_prefix = match state {
        Value::Null => String::new(),
        Value::String(value) => format!("{value}\n\n\nQUESTION:\n"),
        value => format!(
            "{}\n\n\nQUESTION:\n",
            serde_json::to_string_pretty(value).unwrap_or_default()
        ),
    };
    let mut body = match question {
        Question::Choice {
            instructions,
            criteria,
        } => {
            let mut lines = Vec::with_capacity(criteria.len());
            for ((label, description), code) in criteria.iter().zip(aliases) {
                let text = if description.is_null() {
                    label.replace('_', " ")
                } else {
                    plain_text(description)
                };
                lines.push(format!("{code} {text}"));
            }
            format!(
                "{}\n\nOptions:\n{}\n\nReply with the option code only.",
                plain_text(instructions),
                lines.join("\n")
            )
        }
        Question::Noul {
            instructions,
            criteria,
        } => {
            let mut text = plain_text(instructions);
            if let Some(criteria) = criteria {
                if !criteria.true_value.is_null() {
                    text.push_str(&format!("\nYes: {}", plain_text(&criteria.true_value)));
                }
                if !criteria.false_value.is_null() {
                    text.push_str(&format!("\nNo: {}", plain_text(&criteria.false_value)));
                }
            }
            format!("{text}\n\nReply with yes or no only.")
        }
        Question::Score {
            instructions,
            criteria,
        } => {
            let legend = criteria
                .iter()
                .enumerate()
                .map(|(index, value)| format!("{index} {}", plain_text(value)))
                .collect::<Vec<_>>()
                .join("\n");
            format!(
                "{}\n\n{}\n\nReply with a single digit 0-{} only.",
                plain_text(instructions),
                legend,
                criteria.len().saturating_sub(1)
            )
        }
    };
    body = format!("{body}<|im_end|>\n<|im_start|>assistant\n{lead}");
    format!("{bos}<|im_start|>user\n{state_prefix}{body}")
}

fn aliases(question: &Question) -> Vec<String> {
    match question {
        Question::Choice { criteria, .. } => criteria
            .keys()
            .enumerate()
            .map(|(index, label)| {
                if criteria
                    .keys()
                    .all(|key| key.len() == 1 && key.as_bytes()[0].is_ascii_alphabetic())
                {
                    label.clone()
                } else {
                    char::from(b'A' + index as u8).to_string()
                }
            })
            .collect(),
        _ => Vec::new(),
    }
}
/// Temperature scaling loaded from a Liquid d1 `calibration.json` bundle.
#[derive(Debug, Clone)]
pub struct Calibration {
    pub default: f32,
    pub temperatures: HashMap<String, f32>,
}

impl Calibration {
    pub fn temperature_for(&self, question: &Question) -> f32 {
        let bucket = match question {
            Question::Noul { .. } => "noul".to_string(),
            Question::Score { criteria, .. } => format!("score:{}", criteria.len()),
            Question::Choice { criteria, .. } => {
                let k = criteria.len();
                if k <= 3 {
                    "choice:small".to_string()
                } else if k <= 8 {
                    "choice:mid".to_string()
                } else if k <= 26 {
                    "choice:large".to_string()
                } else {
                    "choice:inventory".to_string()
                }
            }
        };
        self.temperatures
            .get(&bucket)
            .copied()
            .unwrap_or(self.default)
    }
}

fn load_calibration(model_dir: &Path) -> Option<Calibration> {
    let candidates = [
        model_dir.join("calibration.json"),
        model_dir.join("source").join("calibration.json"),
    ];
    let raw = candidates
        .iter()
        .find_map(|path| std::fs::read_to_string(path).ok())?;
    let cfg: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let default = cfg
        .get("default")
        .and_then(|value| value.as_f64())
        .filter(|value| value.is_finite() && *value > 0.0)? as f32;
    let temperatures = cfg
        .get("temperatures")
        .and_then(|value| value.as_object())
        .map(|map| {
            map.iter()
                .filter_map(|(key, value)| {
                    let parsed = value.as_f64()?;
                    (parsed.is_finite() && parsed > 0.0).then_some((key.clone(), parsed as f32))
                })
                .collect()
        })
        .unwrap_or_default();
    Some(Calibration {
        default,
        temperatures,
    })
}

/// `config.json` beside the graph, or in the original checkpoint kept under `source/`.
fn read_model_config_json(model_dir: &Path) -> Option<Value> {
    read_json(&model_dir.join("config.json"))
        .or_else(|| read_json(&model_dir.join("source/config.json")))
}

fn detect_lead(model_dir: &Path) -> String {
    if let Some(cfg) = read_model_config_json(model_dir) {
        if let Some(model_type) = cfg.get("model_type").and_then(|v| v.as_str()) {
            if matches!(model_type, "lfm3" | "lfm3_vl" | "lfm3_omni") {
                return "<think></think>".to_string();
            }
        }
    }
    let jinja_candidates = [
        model_dir.join("chat_template.jinja"),
        model_dir.join("source").join("chat_template.jinja"),
    ];
    if let Some(template) = jinja_candidates
        .iter()
        .find_map(|p| std::fs::read_to_string(p).ok())
    {
        if template.contains("<think></think>") {
            return "<think></think>".to_string();
        }
    }
    String::new()
}

pub fn looks_like_d1(model_dir: &Path) -> bool {
    if let Some(cfg) = read_model_config_json(model_dir) {
        if cfg
            .get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .any(|s| s == "D1Model")
            })
        {
            return true;
        }
        if cfg
            .get("model_type")
            .and_then(|v| v.as_str())
            .is_some_and(|mt| matches!(mt, "lfm3" | "lfm3_vl" | "lfm3_omni"))
            && load_calibration(model_dir).is_some()
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn prompt_matches_the_training_template() {
        let noul: Question =
            serde_json::from_value(json!({"type": "noul", "instructions": "Is this urgent?"}))
                .unwrap();
        assert_eq!(
            prompt(&json!("System is down."), &noul, &[], BOS, "<think></think>"),
            "<|startoftext|><|im_start|>user\nSystem is down.\n\n\nQUESTION:\nIs this urgent?\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(
            prompt(&Value::Null, &noul, &[], "", ""),
            "<|im_start|>user\nIs this urgent?\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n"
        );
        let choice =
            json!({"type": "choice", "criteria": {"billing": "payments", "support": "help"}});
        assert_eq!(
            aliases(&serde_json::from_value(choice).unwrap()),
            ["A", "B"]
        );
    }
}
