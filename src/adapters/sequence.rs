//! Shared by every adapter that feeds token sequences to a transformer.

use super::Encoded;
use crate::error::AppError;
use crate::model::Description;
use crate::tensor::{GraphInfo, Item, Tensor};
use tokenizers::Encoding;

pub struct SequenceInputs {
    model: String,
    max_len: usize,
    truncate: bool,
    attention_mask: bool,
    position_ids: bool,
    token_type_ids: bool,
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
        let row = |values: &[u32]| {
            // An empty text still needs one position for the graph to run.
            let mut row: Vec<i64> = values.iter().take(len).map(|&v| i64::from(v)).collect();
            row.resize(len.max(1), 0);
            Tensor::row(row)
        };
        let mut item = Item::new().with_padded("input_ids", row(encoding.get_ids()));
        if self.attention_mask {
            item = item.with_padded("attention_mask", row(encoding.get_attention_mask()));
        }
        if self.position_ids {
            let positions = (0..len.max(1) as i64).collect();
            item = item.with_padded("position_ids", Tensor::row(positions));
        }
        if self.token_type_ids {
            item = item.with_padded("token_type_ids", row(encoding.get_type_ids()));
        }
        item
    }
}
