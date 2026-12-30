//! GLiClass: zero-shot classification with a calibrated abstention candidate.

use super::question::{calibrated_probabilities, entry_text, validate_entry, Answer, Question};
use crate::adapters::sequence::SequenceInputs;
use crate::adapters::{take, wrong_input, Adapter, Encoded, TaskInput, TaskOutput};
use crate::error::AppError;
use crate::model::Description;
use crate::parts::text;
use crate::tensor::{GraphInfo, Outputs};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use tokenizers::Tokenizer;

/// Positions the GLiClass encoder was trained for.
const MAX_TOKENS: usize = 512;

pub struct Gliclass {
    tokenizer: Tokenizer,
    inputs: SequenceInputs,
    output: String,
    calibration: Calibration,
}

impl Gliclass {
    pub fn new(
        model: &Description,
        graph: &GraphInfo,
        calibration: Option<Calibration>,
    ) -> Result<Self, AppError> {
        Ok(Self {
            tokenizer: text::load_tokenizer(model.name(), model.tokenizer.as_deref())?,
            inputs: SequenceInputs::new(model, graph),
            output: graph.pick_output(&["logits"])?,
            calibration: calibration.unwrap_or(Calibration {
                default: 1.0,
                per_candidate_count: HashMap::new(),
            }),
        })
    }
}

fn prepare(input: &TaskInput) -> Result<Vec<PreparedQuestion>, AppError> {
    let TaskInput::Decide { state, questions } = input else {
        return Err(wrong_input());
    };
    questions
        .iter()
        .map(|(id, question)| prepare_question(id, state, question))
        .collect()
}

impl Adapter for Gliclass {
    fn outputs(&self) -> Vec<String> {
        vec![self.output.clone()]
    }

    fn encode(&self, input: &TaskInput) -> Result<Encoded, AppError> {
        let prompts: Vec<String> = prepare(input)?.into_iter().map(|q| q.prompt).collect();
        let encodings = text::encode_batch(&self.tokenizer, prompts)?;
        let longest = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(0);
        if longest > MAX_TOKENS {
            return Err(AppError::Unprocessable(format!(
                "System One input is {longest} tokens; this local GLiClass model supports at most {MAX_TOKENS} tokens per question"
            )));
        }
        self.inputs.items(&encodings, Some(false))
    }

    fn decode(&self, input: &TaskInput, outputs: Vec<Outputs>) -> Result<TaskOutput, AppError> {
        let answers = prepare(input)?
            .into_iter()
            .zip(outputs)
            .map(|(question, mut outputs)| {
                let logits = take(&mut outputs, &self.output)?;
                let temperature = self
                    .calibration
                    .per_candidate_count
                    .get(&question.candidate_ids.len())
                    .copied()
                    .unwrap_or(self.calibration.default);
                let answer = answer_with_abstention(&question, &logits.floats()?, temperature)?;
                Ok((question.id, answer))
            })
            .collect::<Result<_, AppError>>()?;
        Ok(TaskOutput::Answers(answers))
    }
}

const ABSTENTION_ID: &str = "__insufficient_evidence__";
const ABSTENTION_DESCRIPTION: &str = "insufficient evidence";
const MAX_OPTIONS: usize = 24;

#[derive(Debug, Clone)]
struct PreparedQuestion {
    pub id: String,
    pub kind: PreparedQuestionKind,
    pub prompt: String,
    pub candidate_ids: Vec<String>,
}

#[derive(Debug, Clone)]
enum PreparedQuestionKind {
    Noul,
    Choice,
    Score { legend: BTreeMap<String, Value> },
}

fn prepare_question(
    id: &str,
    state: &Value,
    question: &Question,
) -> Result<PreparedQuestion, AppError> {
    if id.trim().is_empty() {
        return Err(AppError::Unprocessable(
            "question ids must not be empty".to_string(),
        ));
    }

    let state = entry_text(state);
    match question {
        Question::Choice {
            instructions,
            criteria,
        } => {
            validate_entry(instructions, &format!("questions.{id}.instructions"))?;
            if !(2..=MAX_OPTIONS).contains(&criteria.len()) {
                return Err(AppError::Unprocessable(format!(
                    "questions.{id}.criteria must contain 2 to {MAX_OPTIONS} options for this model"
                )));
            }
            let mut candidate_ids = Vec::with_capacity(criteria.len() + 1);
            let mut candidate_descriptions = Vec::with_capacity(criteria.len() + 1);
            for (option, description) in criteria {
                if option.is_empty() || option == ABSTENTION_ID {
                    return Err(AppError::Unprocessable(format!(
                        "questions.{id}.criteria contains an invalid option id"
                    )));
                }
                validate_entry(description, &format!("questions.{id}.criteria.{option}"))?;
                candidate_ids.push(option.clone());
                candidate_descriptions.push(format!("It is {option}: {}", entry_text(description)));
            }
            candidate_ids.push(ABSTENTION_ID.to_string());
            candidate_descriptions.push(ABSTENTION_DESCRIPTION.to_string());
            Ok(PreparedQuestion {
                id: id.to_string(),
                kind: PreparedQuestionKind::Choice,
                prompt: build_prompt(&entry_text(instructions), &state, &candidate_descriptions),
                candidate_ids,
            })
        }
        Question::Score {
            instructions,
            criteria,
        } => {
            validate_entry(instructions, &format!("questions.{id}.instructions"))?;
            if !(2..=10).contains(&criteria.len()) {
                return Err(AppError::Unprocessable(format!(
                    "questions.{id}.criteria must contain 2 to 10 levels"
                )));
            }
            let mut legend = BTreeMap::new();
            let mut candidate_ids = Vec::with_capacity(criteria.len() + 1);
            let mut candidate_descriptions = Vec::with_capacity(criteria.len() + 1);
            for (index, description) in criteria.iter().enumerate() {
                validate_entry(description, &format!("questions.{id}.criteria.{index}"))?;
                let key = index.to_string();
                legend.insert(key.clone(), description.clone());
                candidate_ids.push(key);
                candidate_descriptions
                    .push(format!("{} (Value: {index})", entry_text(description)));
            }
            candidate_ids.push(ABSTENTION_ID.to_string());
            candidate_descriptions.push(ABSTENTION_DESCRIPTION.to_string());
            Ok(PreparedQuestion {
                id: id.to_string(),
                kind: PreparedQuestionKind::Score { legend },
                prompt: build_prompt(&entry_text(instructions), &state, &candidate_descriptions),
                candidate_ids,
            })
        }
        Question::Noul {
            instructions,
            criteria,
        } => {
            validate_entry(instructions, &format!("questions.{id}.instructions"))?;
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
                            format!("not {proposition}")
                        } else {
                            entry_text(&criteria.false_value)
                        },
                    )
                })
                .unwrap_or_else(|| (proposition.clone(), format!("not {proposition}")));
            let candidate_ids = vec![
                "true".to_string(),
                "false".to_string(),
                ABSTENTION_ID.to_string(),
            ];
            let candidate_descriptions = vec![
                format!("true: {true_description}"),
                format!("false: {false_description}"),
                ABSTENTION_DESCRIPTION.to_string(),
            ];
            let text = format!("Context:\n{state}\n\nEvaluate proposition: {proposition}");
            Ok(PreparedQuestion {
                id: id.to_string(),
                kind: PreparedQuestionKind::Noul,
                prompt: format_prompt(&text, &candidate_descriptions),
                candidate_ids,
            })
        }
    }
}

fn build_prompt(question: &str, state: &str, labels: &[String]) -> String {
    format_prompt(
        &format!("Question: {question}\n\nContext:\n{state}"),
        labels,
    )
}

fn format_prompt(text: &str, labels: &[String]) -> String {
    let prefix = labels
        .iter()
        .map(|label| format!("<<LABEL>>{label}"))
        .collect::<String>();
    format!("{prefix}<<SEP>>{text}")
}

fn visible_probabilities(ids: &[String], probabilities: &[f32]) -> BTreeMap<String, f32> {
    let visible_mass = ids
        .iter()
        .zip(probabilities)
        .filter(|(id, _)| id.as_str() != ABSTENTION_ID)
        .map(|(_, probability)| probability)
        .sum::<f32>();

    ids.iter()
        .zip(probabilities)
        .filter(|(id, _)| id.as_str() != ABSTENTION_ID)
        .map(|(id, probability)| {
            (
                id.clone(),
                if visible_mass > 0.0 {
                    probability / visible_mass
                } else {
                    0.0
                },
            )
        })
        .collect()
}

fn distribution_confidence(probabilities: &BTreeMap<String, f32>) -> f32 {
    let count = probabilities.len();
    if count <= 1 {
        return 1.0;
    }
    let peak = probabilities.values().copied().fold(0.0, f32::max);
    ((count as f32 * peak - 1.0) / (count as f32 - 1.0)).clamp(0.0, 1.0)
}

fn answer_with_abstention(
    question: &PreparedQuestion,
    logits: &[f32],
    temperature: f32,
) -> Result<Answer, AppError> {
    if logits.len() < question.candidate_ids.len() {
        return Err(AppError::Inference(format!(
            "System One output for '{}' has {} logits, expected at least {}",
            question.id,
            logits.len(),
            question.candidate_ids.len()
        )));
    }

    let calibrated = calibrated_probabilities(&logits[..question.candidate_ids.len()], temperature);
    let probabilities = visible_probabilities(&question.candidate_ids, &calibrated);

    match &question.kind {
        PreparedQuestionKind::Noul => {
            let true_probability = probabilities.get("true").copied().unwrap_or(0.5);
            Ok(Answer::Noul {
                noul: true_probability,
            })
        }
        PreparedQuestionKind::Choice => {
            let choice = probabilities
                .iter()
                .max_by(|left, right| {
                    left.1
                        .partial_cmp(right.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(id, _)| id.clone())
                .ok_or_else(|| {
                    AppError::Inference(format!(
                        "System One question '{}' produced no visible choices",
                        question.id
                    ))
                })?;
            let confidence = distribution_confidence(&probabilities);
            Ok(Answer::Choice {
                choice,
                confidence,
                probabilities,
            })
        }
        PreparedQuestionKind::Score { legend } => {
            let score = probabilities
                .iter()
                .filter_map(|(level, probability)| {
                    level.parse::<f32>().ok().map(|level| level * probability)
                })
                .sum();
            let confidence = distribution_confidence(&probabilities);
            Ok(Answer::Score {
                score,
                confidence,
                legend: legend.clone(),
                probabilities,
            })
        }
    }
}
#[derive(Debug, Clone)]
pub struct Calibration {
    pub default: f32,
    pub per_candidate_count: HashMap<usize, f32>,
}

pub fn load_calibration(model_dir: &Path) -> Option<Calibration> {
    let config = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&config).ok()?;
    let is_gliclass = config
        .get("model_type")
        .and_then(|value| value.as_str())
        .is_some_and(|value| value.eq_ignore_ascii_case("gliclass"))
        || config
            .get("architectures")
            .and_then(|value| value.as_array())
            .is_some_and(|values| {
                values
                    .iter()
                    .filter_map(|value| value.as_str())
                    .any(|value| value.eq_ignore_ascii_case("GLiClassModel"))
            });
    if !is_gliclass {
        return None;
    }

    let calibrator = std::fs::read_to_string(model_dir.join("calibrator.json")).ok()?;
    let calibrator: serde_json::Value = serde_json::from_str(&calibrator).ok()?;
    let default = calibrator
        .get("temperature")
        .and_then(|value| value.as_f64())
        .filter(|value| value.is_finite() && *value > 0.0)? as f32;
    let per_candidate_count = calibrator
        .get("per_k")
        .and_then(|value| value.as_object())
        .map(|values| {
            values
                .iter()
                .filter_map(|(count, temperature)| {
                    Some((
                        count.parse::<usize>().ok()?,
                        temperature
                            .as_f64()
                            .filter(|value| value.is_finite() && *value > 0.0)?
                            as f32,
                    ))
                })
                .collect()
        })
        .unwrap_or_default();

    Some(Calibration {
        default,
        per_candidate_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;
    use serde_json::json;

    fn question(value: Value) -> Result<PreparedQuestion, AppError> {
        prepare_question(
            "q",
            &json!("state"),
            &serde_json::from_value(value).unwrap(),
        )
    }

    #[test]
    fn every_question_type_offers_abstention() {
        for value in [
            json!({"type": "choice", "instructions": "Which?", "criteria": {"a": "x", "b": "y"}}),
            json!({"type": "score", "instructions": "How?", "criteria": ["low", "high"]}),
            json!({"type": "noul", "instructions": "Urgent?"}),
        ] {
            let prepared = question(value).unwrap();
            assert!(prepared.prompt.contains("<<SEP>>"));
            assert_eq!(prepared.candidate_ids.last().unwrap(), ABSTENTION_ID);
        }
    }

    #[test]
    fn too_many_options_are_rejected() {
        let options: serde_json::Map<_, _> = (0..25)
            .map(|index| (format!("option-{index}"), json!(null)))
            .collect();
        assert!(question(json!({"type": "choice", "criteria": options})).is_err());
    }

    #[test]
    fn abstention_is_removed_from_the_answer() {
        let ids = ["a", "b", ABSTENTION_ID].map(String::from);
        let visible = visible_probabilities(&ids, &[0.4, 0.1, 0.5]);
        assert!((visible["a"] - 0.8).abs() < 1e-6);
        assert!((visible["b"] - 0.2).abs() < 1e-6);
        assert!((distribution_confidence(&visible) - 0.6).abs() < 1e-6);

        let score = question(json!({"type": "score", "criteria": ["low", "mid", "high"]})).unwrap();
        let logits = Tensor::new(
            vec![4],
            crate::tensor::Data::F32(vec![0.0, 0.0, 10.0, -10.0]),
        );
        let answer = answer_with_abstention(&score, &logits.unwrap().floats().unwrap(), 1.0);
        assert!(matches!(answer.unwrap(), Answer::Score { score, .. } if score > 1.99));
    }

    #[test]
    fn calibration_is_read_from_the_bundle() {
        let dir = std::env::temp_dir().join(format!("jetort-gliclass-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"GLiClass"}"#).unwrap();
        let calibrator = r#"{"temperature":2.5,"per_k":{"3":4.0}}"#;
        std::fs::write(dir.join("calibrator.json"), calibrator).unwrap();
        let calibration = load_calibration(&dir).unwrap();
        assert_eq!(
            (calibration.default, calibration.per_candidate_count[&3]),
            (2.5, 4.0)
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
