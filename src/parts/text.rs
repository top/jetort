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
            // Some exports carry a tokenizer.json that the library rejects beside a plain list.
            load_vocab_json(path).or_else(|| load_vocab_json(&path.with_file_name("vocab.json")))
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
                    // "|" is the word boundary of character vocabularies (wav2vec 2.0).
                    .map(|token| match token.as_str() {
                        "|" => " ".to_string(),
                        token => token.replace('\u{2581}', " "),
                    })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plain_vocabulary_replaces_an_unreadable_tokenizer() {
        let dir = std::env::temp_dir().join(format!("jetort-vocab-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let broken = dir.join("tokenizer.json");
        std::fs::write(&broken, r#"{"version":"1.0","model":{}}"#).unwrap();
        assert!(Vocabulary::load("m", Some(&broken)).is_err());
        let plain = r#"{"<pad>":0,"|":1,"H":2,"I":3}"#;
        std::fs::write(dir.join("vocab.json"), plain).unwrap();
        let vocabulary = Vocabulary::load("m", Some(&broken)).unwrap();
        assert_eq!(vocabulary.id("<pad>"), Some(0));
        assert_eq!(vocabulary.decode(&[2, 3, 1, 0, 2, 3, 1]).unwrap(), "HI HI");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
