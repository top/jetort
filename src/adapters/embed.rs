//! Text to a unit-length vector.

use super::sequence::SequenceInputs;
use super::{take, wrong_input, Adapter, Encoded, TaskInput, TaskOutput};
use crate::config::Pooling;
use crate::error::AppError;
use crate::model::describe::read_json;
use crate::model::Description;
use crate::parts::{normalize, text};
use crate::tensor::{Data, GraphInfo, Item, Outputs, Tensor};
use std::path::Path;
use tokenizers::Tokenizer;
use tracing::info;

pub struct Embed {
    tokenizer: Tokenizer,
    inputs: SequenceInputs,
    output: String,
    pooling: Pooling,
}

impl Embed {
    pub fn new(model: &Description, graph: &GraphInfo) -> Result<Self, AppError> {
        let configured = model
            .config
            .pooling
            .or_else(|| declared_pooling(&model.dir));
        let pooling = configured.unwrap_or_default();
        info!(model = %model.name(), ?pooling, from_model_or_config = configured.is_some(), "embedding pooling");
        Ok(Self {
            tokenizer: text::load_tokenizer(model.name(), model.tokenizer.as_deref())?,
            inputs: SequenceInputs::new(model, graph),
            output: graph.pick_output(&["sentence_embedding", "last_hidden_state"])?,
            pooling,
        })
    }
}

/// What the model's sentence-transformers files say it was trained with.
fn declared_pooling(dir: &Path) -> Option<Pooling> {
    let config = read_json(&dir.join("1_Pooling/config.json"))?;
    let on = |key: &str| config.get(key).and_then(|v| v.as_bool()).unwrap_or(false);
    [
        ("pooling_mode_cls_token", Pooling::Cls),
        ("pooling_mode_lasttoken", Pooling::Last),
        ("pooling_mode_mean_tokens", Pooling::Mean),
    ]
    .into_iter()
    .find_map(|(key, pooling)| on(key).then_some(pooling))
}

impl Adapter for Embed {
    fn outputs(&self) -> Vec<String> {
        vec![self.output.clone()]
    }

    fn encode(&self, input: &TaskInput) -> Result<Encoded, AppError> {
        let TaskInput::Embed { texts, truncate } = input else {
            return Err(wrong_input());
        };
        let texts = texts.iter().map(String::as_str).collect();
        self.inputs
            .items(&text::encode_batch(&self.tokenizer, texts)?, *truncate)
    }

    /// Per-token states are pooled here, so a large batch never holds all of them.
    fn reduce(&self, item: &Item, mut outputs: Outputs) -> Result<Outputs, AppError> {
        let states = take(&mut outputs, &self.output)?;
        let tokens = item.get("input_ids").map_or(1, |ids| ids.shape[1]);
        let mut vector = pool(&states, tokens, self.pooling)?;
        normalize(&mut vector);
        let vector = Tensor::new(vec![1, vector.len()], Data::F32(vector))?;
        Ok(Outputs::from([(self.output.clone(), vector)]))
    }

    fn decode(&self, _: &TaskInput, outputs: Vec<Outputs>) -> Result<TaskOutput, AppError> {
        let vectors = outputs
            .into_iter()
            .map(|mut item| Ok(take(&mut item, &self.output)?.floats()?.into_owned()))
            .collect::<Result<_, AppError>>()?;
        Ok(TaskOutput::Vectors(vectors))
    }
}

/// `[1, dim]` is already pooled; `[1, positions, dim]` is reduced over the first `tokens`.
fn pool(states: &Tensor, tokens: usize, pooling: Pooling) -> Result<Vec<f32>, AppError> {
    let values = states.floats()?;
    let (positions, dim) = match *states.shape.as_slice() {
        [1, dim] => (1, dim),
        [1, positions, dim] => (positions, dim),
        _ => {
            return Err(AppError::Inference(format!(
                "unexpected embedding output shape {:?}",
                states.shape
            )))
        }
    };
    let used = tokens.min(positions);
    if used == 0 || dim == 0 {
        return Err(AppError::Inference(
            "the model returned an empty embedding".to_string(),
        ));
    }
    let row = |position: usize| &values[position * dim..(position + 1) * dim];
    Ok(match pooling {
        Pooling::Cls => row(0).to_vec(),
        Pooling::Last => row(used - 1).to_vec(),
        Pooling::Mean => {
            let mut sum = vec![0.0f32; dim];
            for position in 0..used {
                sum.iter_mut().zip(row(position)).for_each(|(s, v)| *s += v);
            }
            sum.iter_mut().for_each(|s| *s /= used as f32);
            sum
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_model_declares_its_pooling() {
        let dir = std::env::temp_dir().join(format!("jetort-pooling-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
        assert_eq!(declared_pooling(&dir), None);
        let declared = r#"{"pooling_mode_mean_tokens":false,"pooling_mode_lasttoken":true}"#;
        std::fs::write(dir.join("1_Pooling/config.json"), declared).unwrap();
        assert_eq!(declared_pooling(&dir), Some(Pooling::Last));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pooling_ignores_padding() {
        // Two real tokens and one padded position.
        let states = Tensor::new(
            vec![1, 3, 2],
            Data::F32(vec![1.0, 2.0, 3.0, 4.0, 90.0, 90.0]),
        )
        .unwrap();
        assert_eq!(pool(&states, 2, Pooling::Mean).unwrap(), vec![2.0, 3.0]);
        assert_eq!(pool(&states, 2, Pooling::Cls).unwrap(), vec![1.0, 2.0]);
        assert_eq!(pool(&states, 2, Pooling::Last).unwrap(), vec![3.0, 4.0]);
        let pooled = Tensor::new(vec![1, 2], Data::F32(vec![5.0, 6.0])).unwrap();
        assert_eq!(pool(&pooled, 7, Pooling::Mean).unwrap(), vec![5.0, 6.0]);
    }
}
