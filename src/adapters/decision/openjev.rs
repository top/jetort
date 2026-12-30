//! OpenJev "rl-agent" (Laya): the head scores one `[MASK]` marker per option.
//!
//! Token layout and marker placement mirror `rl_common.build_sequence`; the fitted temperatures
//! are only valid for exactly that layout.

use super::question::{
    answer_from_options, calibrated_probabilities, entry_text, option_ids, Question,
};
use crate::adapters::{take, wrong_input, Adapter, Encoded, TaskInput, TaskOutput};
use crate::error::AppError;
use crate::model::Description;
use crate::parts::text;
use crate::tensor::{Data, Dtype, GraphInfo, Item, Outputs, Tensor};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use tokenizers::Tokenizer;

const MAX_OPTION_TOKENS: usize = 48;

pub struct OpenJev {
    tokenizer: Tokenizer,
    calibration: Calibration,
    output: String,
    cls: u32,
    sep: u32,
    mask: u32,
    pad: u32,
    /// Options per question that the exported graph has room for.
    markers: usize,
}

impl OpenJev {
    pub fn new(
        model: &Description,
        graph: &GraphInfo,
        calibration: Option<Calibration>,
    ) -> Result<Self, AppError> {
        let tokenizer = text::load_tokenizer(model.name(), model.tokenizer.as_deref())?;
        let id = |names: &[&str], default: u32| {
            names
                .iter()
                .find_map(|name| tokenizer.token_to_id(name))
                .unwrap_or(default)
        };
        Ok(Self {
            cls: id(&["[CLS]", "<bos>", "<s>"], 2),
            sep: id(&["[SEP]", "<eos>", "</s>"], 1),
            mask: id(
                &["[MASK]", "<mask_1>", "<mask_0>", "<mask>", "<extra_id_0>"],
                4,
            ),
            pad: id(&["[PAD]", "<pad>"], 0),
            markers: graph
                .input("marker_pos")
                .and_then(|spec| usize::try_from(*spec.shape.get(1)?).ok())
                .filter(|&n| n > 0)
                .unwrap_or(4),
            output: graph.pick_output(&["logits"])?,
            calibration: calibration.unwrap_or_else(Calibration::neutral),
            tokenizer,
        })
    }

    fn ids(&self, text: &str) -> Result<Vec<u32>, AppError> {
        // Text must not be able to forge a marker.
        self.tokenizer
            .encode(text.replace("[MASK]", " "), false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| AppError::Tokenizer(format!("OpenJev tokenization failed: {error}")))
    }

    /// The fixed-shape inputs of one question, and its unpadded length.
    fn item(
        &self,
        id: &str,
        state: &[u32],
        question: &Question,
    ) -> Result<(Item, usize), AppError> {
        let Calibration {
            max_len,
            head_max_len,
            ..
        } = self.calibration;
        let options = render_options(question);
        if options.len() < 2 {
            return Err(AppError::Unprocessable(format!(
                "questions.{id} must have at least 2 options for this model"
            )));
        }
        if options.len() > self.markers {
            return Err(AppError::Unprocessable(format!(
                "questions.{id} has {} options, but this OpenJev model supports at most {} options per question (fixed-shape marker export)",
                options.len(),
                self.markers
            )));
        }

        let head = self.ids(&head_text(question))?;
        let mut options = options
            .iter()
            .map(|option| {
                let tokens = self.ids(&format!(" {option}"))?;
                Ok(std::iter::once(self.mask)
                    .chain(tokens.into_iter().take(MAX_OPTION_TOKENS))
                    .collect())
            })
            .collect::<Result<Vec<Vec<u32>>, AppError>>()?;
        let total = |options: &[Vec<u32>]| options.iter().map(Vec::len).sum::<usize>();
        if head_max_len < total(&options) + 16 {
            let each = (head_max_len.saturating_sub(16) / options.len()).max(4);
            options.iter_mut().for_each(|option| option.truncate(each));
        }
        let head_budget = head_max_len.saturating_sub(total(&options)).max(8);

        let mut ids = vec![self.cls];
        ids.extend(head.iter().take(head_budget));
        ids.push(self.sep);
        let mut markers = Vec::with_capacity(options.len());
        for option in &options {
            markers.push(ids.len());
            ids.extend(option);
        }
        ids.push(self.sep);
        let room = max_len.saturating_sub(ids.len() + 1);
        ids.extend(state.iter().take(room));
        ids.push(self.sep);
        ids.truncate(max_len);
        if markers.iter().any(|&position| position >= max_len) {
            return Err(AppError::Unprocessable(format!(
                "questions.{id}: options did not fit within this model's {max_len}-token sequence budget"
            )));
        }

        let used = ids.len();
        let row = |mut values: Vec<i64>, len: usize, fill: i64| {
            values.resize(len, fill);
            Tensor::row(values)
        };
        let positions = markers.iter().map(|&p| p as i64).collect();
        let item = Item::new()
            .with(
                "input_ids",
                row(
                    ids.into_iter().map(i64::from).collect(),
                    max_len,
                    self.pad.into(),
                ),
            )
            .with("attention_mask", row(vec![1; used], max_len, 0))
            .with("marker_pos", row(positions, self.markers, 0))
            .with(
                "marker_mask",
                row(vec![1; markers.len()], self.markers, 0).cast(Dtype::Bool)?,
            )
            .with(
                "qtype",
                Tensor::new(vec![1], Data::I64(vec![qtype_index(question) as i64]))?,
            );
        Ok((item, used))
    }
}

impl Adapter for OpenJev {
    fn outputs(&self) -> Vec<String> {
        vec![self.output.clone()]
    }

    fn encode(&self, input: &TaskInput) -> Result<Encoded, AppError> {
        let TaskInput::Decide { state, questions } = input else {
            return Err(wrong_input());
        };
        let state = self.ids(&entry_text(state))?;
        let mut encoded = Encoded::default();
        for (id, question) in questions {
            let (item, tokens) = self.item(id, &state, question)?;
            encoded.items.push(item);
            encoded.tokens += tokens;
        }
        Ok(encoded)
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
                if logits.shape != [1, self.markers] {
                    return Err(AppError::Inference(format!(
                        "Unexpected OpenJev System One logits shape: {:?}",
                        logits.shape
                    )));
                }
                let ids = option_ids(question);
                let temperature = self.calibration.temperature_for(question, ids.len());
                let probabilities =
                    calibrated_probabilities(&logits.floats()?[..ids.len()], temperature);
                Ok((
                    id.clone(),
                    answer_from_options(id, question, &ids, &probabilities)?,
                ))
            })
            .collect::<Result<_, _>>()?;
        Ok(TaskOutput::Answers(answers))
    }
}

/// Matches `rl_common.QTYPES = {"choice": 0, "score": 1, "noul": 2}`.
fn qtype_index(question: &Question) -> usize {
    match question {
        Question::Choice { .. } => 0,
        Question::Score { .. } => 1,
        Question::Noul { .. } => 2,
    }
}
const QTYPE_NAMES: [&str; 3] = ["choice", "score", "noul"];

/// Matches `rl_common.render_options`: option display texts in marker order. Noul is always
/// `[false, true]` so `probabilities[1]` is directly the `noul` probability.
fn render_options(question: &Question) -> Vec<String> {
    match question {
        Question::Choice { criteria, .. } => criteria
            .iter()
            .map(|(key, value)| {
                let falsy = matches!(value, Value::Null)
                    || matches!(value, Value::String(s) if s.is_empty())
                    || matches!(value, Value::Bool(false));
                if falsy {
                    key.clone()
                } else {
                    format!("{key}: {}", entry_text(value))
                }
            })
            .collect(),
        Question::Score { criteria, .. } => criteria
            .iter()
            .enumerate()
            .map(|(index, description)| format!("level {index}: {}", entry_text(description)))
            .collect(),
        Question::Noul {
            instructions,
            criteria,
        } => {
            let proposition = entry_text(instructions);
            let (true_description, false_description) = criteria
                .as_ref()
                .map(|criteria| {
                    (
                        if criteria.true_value.is_null() {
                            proposition.clone()
                        } else {
                            entry_text(&criteria.true_value)
                        },
                        if criteria.false_value.is_null() {
                            "no, the statement does not hold".to_string()
                        } else {
                            entry_text(&criteria.false_value)
                        },
                    )
                })
                .unwrap_or_else(|| {
                    (
                        proposition.clone(),
                        "no, the statement does not hold".to_string(),
                    )
                });
            vec![
                format!("false: {false_description}"),
                format!("true: {true_description}"),
            ]
        }
    }
}

/// The `"<type> question: <instructions>"` head text fed into `build_sequence`'s tokenizer call.
fn head_text(question: &Question) -> String {
    let (kind, instructions) = match question {
        Question::Choice { instructions, .. } => ("choice", instructions),
        Question::Score { instructions, .. } => ("score", instructions),
        Question::Noul { instructions, .. } => ("noul", instructions),
    };
    format!("{kind} question: {}", entry_text(instructions))
}

/// Matches `rl_common.temp_bucket`: the per-cardinality calibration key, e.g. `"choice:3-5"`.
fn temp_bucket(qtype: usize, option_count: usize) -> String {
    let size = if option_count <= 2 {
        "2"
    } else if option_count <= 5 {
        "3-5"
    } else if option_count <= 10 {
        "6-10"
    } else {
        "11+"
    };
    format!("{}:{}", QTYPE_NAMES[qtype.min(2)], size)
}
/// Calibration for the bespoke "OpenJev rl-agent" System One contract (e.g. Laya): a
/// ModernBERT-style encoder + decision head that scores per-option `[MASK]` marker positions,
/// distinct from the GLiClass zero-shot-classification contract. See
/// `rl_common.py`'s `RLAgent`/`build_sequence`/`temp_bucket` for the authoritative reference
/// this mirrors.
#[derive(Debug, Clone)]
pub struct Calibration {
    /// Total token budget for one encoded sequence (`cfg["max_len"]`); the ONNX bundle observed
    /// in practice is a fixed-shape export at this exact length (no padding to a shorter length).
    pub max_len: usize,
    /// Token budget shared between the head/instructions text and the rendered option texts
    /// (`cfg["head_max_len"]`); the remaining budget after that goes to the serialized `state`.
    pub head_max_len: usize,
    /// Fallback per-qtype (choice=0, score=1, noul=2) temperature, used when no
    /// `temperature_by_options` bucket matches.
    pub temperature: [f32; 3],
    /// Per-`"<qtype>:<option-count-bucket>"` calibrated temperature (`cfg["temperature_by_options"]`).
    pub temperature_by_options: HashMap<String, f32>,
}

impl Calibration {
    /// For a graph with the marker inputs but no `rl_agent_config.json`.
    fn neutral() -> Self {
        Self {
            max_len: 512,
            head_max_len: 256,
            temperature: [1.0; 3],
            temperature_by_options: HashMap::new(),
        }
    }

    fn temperature_for(&self, question: &Question, options: usize) -> f32 {
        let qtype = qtype_index(question);
        self.temperature_by_options
            .get(&temp_bucket(qtype, options))
            .copied()
            .unwrap_or(self.temperature[qtype])
    }
}

pub fn load_calibration(model_dir: &Path) -> Option<Calibration> {
    let candidates = [
        model_dir.join("rl_agent_config.json"),
        model_dir.join("source").join("rl_agent_config.json"),
    ];
    let raw = candidates
        .iter()
        .find_map(|path| std::fs::read_to_string(path).ok())?;
    let cfg: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let max_len = cfg.get("max_len")?.as_u64()? as usize;
    let head_max_len = cfg.get("head_max_len")?.as_u64()? as usize;
    let temp_values = cfg.get("temperature")?.as_array()?;
    if temp_values.len() < 3 {
        return None;
    }
    let mut temperature = [1.0f32; 3];
    for (slot, value) in temperature.iter_mut().zip(temp_values.iter()) {
        let parsed = value.as_f64()?;
        if !parsed.is_finite() || parsed <= 0.0 {
            return None;
        }
        *slot = parsed as f32;
    }
    let temperature_by_options = cfg
        .get("temperature_by_options")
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
        max_len,
        head_max_len,
        temperature,
        temperature_by_options,
    })
}
