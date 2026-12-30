//! Token ids to and from text, whatever file the vocabulary comes in.

use crate::error::AppError;
use std::collections::HashMap;
use std::path::Path;
use tokenizers::{EncodeInput, Encoding, Tokenizer};

/// Ids for as many texts as given, special tokens included. Neither padded nor truncated.
pub fn encode_batch<'s, E>(tokenizer: &Tokenizer, texts: Vec<E>) -> Result<Vec<Encoding>, AppError>
where
    E: Into<EncodeInput<'s>> + Send,
{
    tokenizer
        .encode_batch(texts, true)
        .map_err(|error| AppError::Tokenizer(format!("tokenization failed: {error}")))
}

/// A full tokenizer. Padding and truncation settings of the file are switched off: the
/// adapter truncates and the engine pads.
pub fn load_tokenizer(model: &str, path: Option<&Path>) -> Result<Tokenizer, AppError> {
    let path = path.ok_or_else(|| {
        AppError::Config(format!(
            "Model '{model}' has no tokenizer.json beside its graph; set 'tokenizer_path'"
        ))
    })?;
    let mut tokenizer = Tokenizer::from_file(path).map_err(|error| {
        AppError::Config(format!(
            "Model '{model}': cannot read '{}': {error}",
            path.display()
        ))
    })?;
    tokenizer.with_padding(None);
    let _ = tokenizer.with_truncation(None);
    Ok(tokenizer)
}

/// Turns ids into text. Recognizers often ship a plain token list instead of a tokenizer.
pub enum Vocabulary {
    Tokenizer(Box<Tokenizer>),
    Table(HashMap<u32, String>),
}

impl Vocabulary {
    pub fn load(model: &str, path: Option<&Path>) -> Result<Self, AppError> {
        let path = path.ok_or_else(|| {
            AppError::Config(format!(
                "Model '{model}' has no vocabulary (tokenizer.json, vocab.json, tokens.txt) beside its graph; set 'tokenizer_path'"
            ))
        })?;
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            if let Ok(tokenizer) = Tokenizer::from_file(path) {
                return Ok(Self::Tokenizer(Box::new(tokenizer)));
            }
            load_vocab_json(path)
        } else {
            load_vocab_txt(path)
        }
        .map(Self::Table)
        .ok_or_else(|| {
            AppError::Config(format!(
                "Model '{model}': cannot read vocabulary '{}'",
                path.display()
            ))
        })
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        match self {
            Self::Tokenizer(tokenizer) => tokenizer.token_to_id(token),
            Self::Table(table) => table.iter().find(|(_, t)| *t == token).map(|(id, _)| *id),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, AppError> {
        match self {
            Self::Tokenizer(tokenizer) => tokenizer
                .decode(ids, true)
                .map_err(|error| AppError::Tokenizer(format!("decoding failed: {error}"))),
            Self::Table(table) => {
                let text: String = ids
                    .iter()
                    .filter_map(|id| table.get(id))
                    // Control tokens such as <|zh|>, <blk>, </s>.
                    .filter(|token| !(token.starts_with('<') && token.ends_with('>')))
                    .map(|token| token.replace('\u{2581}', " "))
                    .collect();
                Ok(text.trim().to_string())
            }
        }
    }
}

/// Parses vocab.txt / tokens.txt / dict.txt into token-id to token-string map
fn load_vocab_txt(path: &Path) -> Option<HashMap<u32, String>> {
    let content = std::fs::read_to_string(path).ok()?;
    let mut map = HashMap::new();
    for (line_idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() >= 2 {
            // Case 1: "<token> <id>"
            if let Ok(id) = parts[parts.len() - 1].parse::<u32>() {
                let token = parts[..parts.len() - 1].join(" ");
                map.insert(id, token);
                continue;
            }
            // Case 2: "<id> <token>"
            if let Ok(id) = parts[0].parse::<u32>() {
                let token = parts[1..].join(" ");
                map.insert(id, token);
                continue;
            }
        }
        // Case 3: Line index is the ID
        map.insert(line_idx as u32, trimmed.to_string());
    }
    Some(map)
}

/// Parses vocab.json into token-id to token-string map
fn load_vocab_json(path: &Path) -> Option<HashMap<u32, String>> {
    let content = std::fs::read_to_string(path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&content).ok()?;
    if let serde_json::Value::Object(map) = val {
        let mut vocab = HashMap::new();
        for (k, v) in map {
            if let Some(id) = v.as_u64() {
                vocab.insert(id as u32, k);
            } else if let Ok(id) = k.parse::<u32>() {
                if let Some(tok) = v.as_str() {
                    vocab.insert(id, tok.to_string());
                }
            }
        }
        if !vocab.is_empty() {
            return Some(vocab);
        }
    }
    None
}
