//! Shared by every adapter that feeds token sequences to a transformer.

use super::Encoded;
use crate::error::AppError;
use crate::model::Description;
use crate::tensor::{GraphInfo, Item, Pad, Tensor};
use tokenizers::Encoding;

pub struct SequenceInputs {
    model: String,
    max_len: usize,
    truncate: bool,
    attention_mask: bool,
    position_ids: bool,
    token_type_ids: bool,
    /// `Pad::Start` for graphs that read their answer from the last position.
    pub pad: Pad,
    /// Tokens at the end that truncation must keep, besides special tokens.
    pub suffix: usize,
}

impl SequenceInputs {
    pub fn new(model: &Description, graph: &GraphInfo) -> Self {
        let has = |name: &str| graph.input(name).is_some();
        let context = model.context_len;
        Self {
            model: model.name().to_string(),
            max_len: model
                .config
                .pad_seq_len
                .map_or(context, |len| len.min(context))
                .max(8),
            truncate: model.config.truncate,
            attention_mask: has("attention_mask"),
            position_ids: has("position_ids"),
            token_type_ids: has("token_type_ids"),
            pad: Pad::End,
            suffix: 0,
        }
    }

    /// One batchable item per encoding. Only inputs that the graph declares are added.
    pub fn items(
        &self,
        encodings: &[Encoding],
        truncate: Option<bool>,
    ) -> Result<Encoded, AppError> {
        let mut encoded = Encoded::default();
        for (index, encoding) in encodings.iter().enumerate() {
            let full = encoding.get_ids().len();
            if full > self.max_len {
                if !truncate.unwrap_or(self.truncate) {
                    return Err(AppError::TooLong(format!(
                        "Input item {index} has {full} tokens, exceeding model '{}' context limit of {} (set truncate=true to truncate)",
                        self.model, self.max_len
                    )));
                }
                encoded.truncated += 1;
            }
            let len = full.min(self.max_len);
            encoded.tokens += len;
            encoded.items.push(self.item(encoding, len));
        }
        Ok(encoded)
    }

    fn item(&self, encoding: &Encoding, len: usize) -> Item {
        // Cut before the end: models rely on the closing special tokens and prompt suffix.
        let special = encoding.get_special_tokens_mask().iter().rev();
        let end = special
            .take_while(|&&s| s == 1)
            .count()
            .max(self.suffix)
            .min(len);
        let row = |values: &[u32]| {
            let (start, end) = (&values[..len - end], &values[values.len() - end..]);
            // An empty text still needs one position for the graph to run.
            let mut row: Vec<i64> = start.iter().chain(end).map(|&v| i64::from(v)).collect();
            row.resize(len.max(1), 0);
            Tensor::row(row)
        };
        let mut item = Item::new().with_padded("input_ids", row(encoding.get_ids()), self.pad);
        if self.attention_mask {
            item = item.with_padded(
                "attention_mask",
                row(encoding.get_attention_mask()),
                self.pad,
            );
        }
        if self.position_ids {
            let positions = (0..len.max(1) as i64).collect();
            item = item.with_padded("position_ids", Tensor::row(positions), self.pad);
        }
        if self.token_type_ids {
            item = item.with_padded("token_type_ids", row(encoding.get_type_ids()), self.pad);
        }
        item
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Data;

    #[test]
    fn truncation_keeps_the_end_the_model_relies_on() {
        // Tokens 1..=6, the last of which is a special token.
        let ids: Vec<u32> = (1..=6).collect();
        let encoding = Encoding::new(
            ids,
            vec![0; 6],
            vec![String::new(); 6],
            vec![None; 6],
            vec![(0, 0); 6],
            vec![0, 0, 0, 0, 0, 1],
            vec![1; 6],
            vec![],
            Default::default(),
        );
        let mut inputs = SequenceInputs {
            model: "m".into(),
            max_len: 4,
            truncate: true,
            attention_mask: true,
            position_ids: true,
            token_type_ids: false,
            pad: Pad::End,
            suffix: 0,
        };
        let ids = |inputs: &SequenceInputs, truncate| {
            let encoded = inputs.items(std::slice::from_ref(&encoding), truncate)?;
            assert_eq!((encoded.tokens, encoded.truncated), (4, 1));
            Ok::<_, AppError>(encoded.items[0].get("input_ids").unwrap().data.clone())
        };
        assert_eq!(ids(&inputs, None).unwrap(), Data::I64(vec![1, 2, 3, 6]));
        assert!(matches!(
            ids(&inputs, Some(false)),
            Err(AppError::TooLong(_))
        ));
        inputs.suffix = 3;
        assert_eq!(ids(&inputs, None).unwrap(), Data::I64(vec![1, 4, 5, 6]));
        inputs.suffix = 9; // a context shorter than the prompt must not panic
        assert_eq!(ids(&inputs, None).unwrap(), Data::I64(vec![3, 4, 5, 6]));
    }
}
