//! Questions and answers shared by every decision contract.

use crate::error::AppError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Question {
    Noul {
        #[serde(default)]
        instructions: Value,
        #[serde(default)]
        criteria: Option<NoulCriteria>,
    },
    Choice {
        #[serde(default)]
        instructions: Value,
        criteria: BTreeMap<String, Value>,
    },
    Score {
        #[serde(default)]
        instructions: Value,
        criteria: Vec<Value>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoulCriteria {
    #[serde(rename = "true", default)]
    pub true_value: Value,
    #[serde(rename = "false", default)]
    pub false_value: Value,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    Noul {
        noul: f32,
    },
    Choice {
        choice: String,
        confidence: f32,
        probabilities: BTreeMap<String, f32>,
    },
    Score {
        score: f32,
        confidence: f32,
        legend: BTreeMap<String, Value>,
        probabilities: BTreeMap<String, f32>,
    },
}

pub fn validate_entry(value: &Value, path: &str) -> Result<(), AppError> {
    if matches!(
        value,
        Value::String(_) | Value::Array(_) | Value::Object(_) | Value::Null
    ) {
        Ok(())
    } else {
        Err(AppError::Unprocessable(format!(
            "{path} must be a string, object, array, or null"
        )))
    }
}

pub fn entry_text(value: &Value) -> String {
    match value {
        Value::String(value) => format!("{value}\n\n"),
        Value::Null => String::new(),
        value => serde_json::to_string(value).unwrap_or_default(),
    }
}

pub fn calibrated_probabilities(logits: &[f32], temperature: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let temperature = if temperature.is_finite() && temperature > 0.0 {
        temperature
    } else {
        1.0
    };
    let max = logits
        .iter()
        .map(|value| value / temperature)
        .fold(f32::NEG_INFINITY, f32::max);
    let exponents: Vec<f32> = logits
        .iter()
        .map(|value| (value / temperature - max).exp())
        .collect();
    let sum = exponents.iter().sum::<f32>();
    exponents.into_iter().map(|value| value / sum).collect()
}

/// Candidate ids in the same order as `render_options`, used to key the `Choice`/`Score`
/// answer's `probabilities` map and to resolve the winning `Choice`.
pub fn option_ids(question: &Question) -> Vec<String> {
    match question {
        Question::Choice { criteria, .. } => criteria.keys().cloned().collect(),
        Question::Score { criteria, .. } => {
            (0..criteria.len()).map(|index| index.to_string()).collect()
        }
        Question::Noul { .. } => vec!["false".to_string(), "true".to_string()],
    }
}

/// Matches `rl_common.confidence_from_probs`: `1 - normalized_entropy`, over the visible
/// (non-padded) option probabilities only.
pub fn confidence_from(probabilities: &[f32]) -> f32 {
    let k = probabilities.len();
    if k < 2 {
        return 1.0;
    }
    let entropy: f32 = -probabilities
        .iter()
        .map(|p| p.max(1e-12) * p.max(1e-12).ln())
        .sum::<f32>();
    1.0 - entropy / (k as f32).ln()
}

/// Maps a question + its calibrated per-marker probabilities (already softmaxed, one entry per
/// rendered option, no abstention) back to the shared `Answer` wire format.
pub fn answer_from_options(
    id: &str,
    question: &Question,
    option_ids: &[String],
    probabilities: &[f32],
) -> Result<Answer, AppError> {
    let confidence = confidence_from(probabilities);
    match question {
        Question::Noul { .. } => {
            let noul = probabilities.get(1).copied().unwrap_or(0.5);
            Ok(Answer::Noul { noul })
        }
        Question::Choice { .. } => {
            let (best_index, _) = probabilities
                .iter()
                .enumerate()
                .max_by(|left, right| {
                    left.1
                        .partial_cmp(right.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .ok_or_else(|| {
                    AppError::Inference(format!(
                        "System One question '{id}' produced no OpenJev choices"
                    ))
                })?;
            let choice = option_ids
                .get(best_index)
                .cloned()
                .unwrap_or_else(|| best_index.to_string());
            let probabilities = option_ids
                .iter()
                .cloned()
                .zip(probabilities.iter().copied())
                .collect();
            Ok(Answer::Choice {
                choice,
                confidence,
                probabilities,
            })
        }
        Question::Score { criteria, .. } => {
            let score: f32 = probabilities
                .iter()
                .enumerate()
                .map(|(index, probability)| index as f32 * probability)
                .sum();
            let legend = criteria
                .iter()
                .enumerate()
                .map(|(index, description)| (index.to_string(), description.clone()))
                .collect();
            let probabilities = option_ids
                .iter()
                .cloned()
                .zip(probabilities.iter().copied())
                .collect();
            Ok(Answer::Score {
                score,
                confidence,
                legend,
                probabilities,
            })
        }
    }
}
