//! Generic single-pass text-to-speech (TTS) assets, lexicon-based G2P frontend,
//! voice embedding loader, sentence chunking, and WAV/PCM16 audio encoding.
//!
//! Designed to stay model-agnostic: any single-pass ONNX TTS bundle (Kokoro,
//! KittenTTS, Piper/VITS, etc.) can drop `tokenizer.json`, optional `voices/*.bin`,
//! optional `lexicon*.txt`, and `config.json` beside `model.onnx` without
//! hardcoding model-specific tables in the engine.

use crate::config::ModelConfig;
use crate::error::AppError;
use parking_lot::RwLock;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::info;

const DEFAULT_SAMPLE_RATE: u32 = 24_000;
const DEFAULT_MAX_TOKENS: usize = 510;
const MAX_LEXICON_PHRASE_CHARS: usize = 16;

/// OpenAI standard voice names that gracefully map to a model's `default_voice`
/// when a client hardcodes e.g. `voice: "alloy"`.
const OPENAI_COMPAT_VOICES: &[&str] = &[
    "alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse",
];

/// Data-driven longest-match pronunciation lexicon loaded from `lexicon*.txt`
/// files in a TTS model directory.
#[derive(Debug, Clone)]
pub struct TtsLexicon {
    ascii_words: HashMap<String, String>,
    unicode_entries: HashMap<String, String>,
    max_unicode_chars: usize,
}

impl TtsLexicon {
    /// Discover and load all `lexicon*.txt` files in `dir` (sorted by filename).
    pub fn load_from_dir(dir: &Path) -> Option<Self> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with("lexicon") && n.ends_with(".txt"))
                        .unwrap_or(false)
            })
            .collect();
        files.sort();
        if files.is_empty() {
            return None;
        }

        let mut ascii_words = HashMap::new();
        let mut unicode_entries = HashMap::new();
        let mut max_unicode_chars = 1usize;

        for file in &files {
            if let Ok(content) = std::fs::read_to_string(file) {
                Self::parse_into(
                    &content,
                    &mut ascii_words,
                    &mut unicode_entries,
                    &mut max_unicode_chars,
                );
            }
        }

        if ascii_words.is_empty() && unicode_entries.is_empty() {
            return None;
        }

        info!(
            files = files.len(),
            ascii_entries = ascii_words.len(),
            unicode_entries = unicode_entries.len(),
            "Loaded TTS pronunciation lexicon(s)"
        );

        Some(Self {
            ascii_words,
            unicode_entries,
            max_unicode_chars: max_unicode_chars.min(MAX_LEXICON_PHRASE_CHARS),
        })
    }

    pub fn from_str_content(content: &str) -> Self {
        let mut ascii_words = HashMap::new();
        let mut unicode_entries = HashMap::new();
        let mut max_unicode_chars = 1usize;
        Self::parse_into(
            content,
            &mut ascii_words,
            &mut unicode_entries,
            &mut max_unicode_chars,
        );
        Self {
            ascii_words,
            unicode_entries,
            max_unicode_chars: max_unicode_chars.min(MAX_LEXICON_PHRASE_CHARS),
        }
    }

    fn parse_into(
        content: &str,
        ascii_words: &mut HashMap<String, String>,
        unicode_entries: &mut HashMap<String, String>,
        max_unicode_chars: &mut usize,
    ) {
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((key, rest)) = trimmed.split_once(char::is_whitespace) else {
                continue;
            };
            let key = key.trim();
            if key.is_empty() {
                continue;
            }
            // Join whitespace-separated phoneme symbols into a compact phoneme string.
            let phonemes: String = rest.split_whitespace().collect();
            if phonemes.is_empty() {
                continue;
            }
            if key.is_ascii() {
                ascii_words
                    .entry(key.to_ascii_lowercase())
                    .or_insert(phonemes);
            } else {
                let char_len = key.chars().count();
                if char_len <= MAX_LEXICON_PHRASE_CHARS {
                    *max_unicode_chars = (*max_unicode_chars).max(char_len);
                    unicode_entries.entry(key.to_string()).or_insert(phonemes);
                }
            }
        }
    }

    fn lookup_ascii(&self, word: &str) -> Option<&str> {
        let lower = word.to_ascii_lowercase();
        if let Some(p) = self.ascii_words.get(&lower) {
            return Some(p.as_str());
        }
        if let Some(stem) = lower.strip_suffix("'s") {
            if let Some(p) = self.ascii_words.get(stem) {
                return Some(p.as_str());
            }
        }
        None
    }

    /// Convert raw input text into a phoneme string using the loaded lexicon.
    /// `vocab_chars` is an optional set of single characters recognized by the
    /// model tokenizer so punctuation normalization preserves model-native tokens.
    pub fn phonemize(&self, text: &str, vocab_chars: Option<&HashSet<char>>) -> String {
        let chars: Vec<char> = text.chars().collect();
        let has_cjk = chars.iter().any(|&c| is_cjk(c));
        let mut out = String::with_capacity(text.len() * 3);
        let mut i = 0usize;
        let mut last_was_word = false;

        while i < chars.len() {
            let c = chars[i];

            if c.is_whitespace() {
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                last_was_word = false;
                i += 1;
                continue;
            }

            // ASCII alphabetic word (with optional internal apostrophe).
            if c.is_ascii_alphabetic() {
                let start = i;
                while i < chars.len()
                    && (chars[i].is_ascii_alphabetic()
                        || (chars[i] == '\''
                            && i + 1 < chars.len()
                            && chars[i + 1].is_ascii_alphabetic()))
                {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                if last_was_word && !out.ends_with(' ') {
                    out.push(' ');
                }
                if let Some(ph) = self.lookup_ascii(&word) {
                    out.push_str(ph);
                } else {
                    for ch in word.to_ascii_lowercase().chars() {
                        if vocab_chars.map(|v| v.contains(&ch)).unwrap_or(true) {
                            out.push(ch);
                        }
                    }
                }
                last_was_word = true;
                continue;
            }

            // ASCII digits: avoid emitting raw '1'-'5' when those may be tone marks in vocab.
            if c.is_ascii_digit() {
                if last_was_word && !out.ends_with(' ') {
                    out.push(' ');
                }
                let spoken = if has_cjk {
                    digit_to_zh(c)
                } else {
                    digit_to_en(c)
                };
                if has_cjk {
                    if let Some(ph) = self.unicode_entries.get(spoken) {
                        out.push_str(ph);
                    }
                } else if let Some(ph) = self.lookup_ascii(spoken) {
                    out.push_str(ph);
                }
                last_was_word = true;
                i += 1;
                continue;
            }

            // Non-ASCII text: greedy longest-match against unicode_entries.
            if !c.is_ascii() {
                let max_len = (chars.len() - i).min(self.max_unicode_chars);
                let mut matched = None;
                for len in (1..=max_len).rev() {
                    let cand: String = chars[i..i + len].iter().collect();
                    if let Some(ph) = self.unicode_entries.get(&cand) {
                        matched = Some((len, ph.as_str()));
                        break;
                    }
                }
                if let Some((len, ph)) = matched {
                    if last_was_word && !out.ends_with(' ') && !is_cjk_prev(&chars, i) {
                        out.push(' ');
                    }
                    out.push_str(ph);
                    last_was_word = true;
                    i += len;
                    continue;
                }

                // Full-width punctuation normalization if not directly in vocab.
                let mapped = normalize_punctuation(c);
                if vocab_chars.map(|v| v.contains(&c)).unwrap_or(false) {
                    out.push(c);
                } else if let Some(m) = mapped {
                    out.push(m);
                    if matches!(m, ',' | '.' | '!' | '?' | ';' | ':')
                        && i + 1 < chars.len()
                        && !chars[i + 1].is_whitespace()
                    {
                        out.push(' ');
                    }
                }
                last_was_word = false;
                i += 1;
                continue;
            }

            // ASCII punctuation.
            if vocab_chars.map(|v| v.contains(&c)).unwrap_or(true) {
                out.push(c);
            }
            last_was_word = false;
            i += 1;
        }

        out.trim().to_string()
    }
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF)
}

fn is_cjk_prev(chars: &[char], idx: usize) -> bool {
    idx > 0 && is_cjk(chars[idx - 1])
}

fn digit_to_zh(c: char) -> &'static str {
    match c {
        '0' => "零",
        '1' => "一",
        '2' => "二",
        '3' => "三",
        '4' => "四",
        '5' => "五",
        '6' => "六",
        '7' => "七",
        '8' => "八",
        '9' => "九",
        _ => "",
    }
}

fn digit_to_en(c: char) -> &'static str {
    match c {
        '0' => "zero",
        '1' => "one",
        '2' => "two",
        '3' => "three",
        '4' => "four",
        '5' => "five",
        '6' => "six",
        '7' => "seven",
        '8' => "eight",
        '9' => "nine",
        _ => "",
    }
}

fn normalize_punctuation(c: char) -> Option<char> {
    match c {
        '，' | '、' => Some(','),
        '。' => Some('.'),
        '！' => Some('!'),
        '？' => Some('?'),
        '；' => Some(';'),
        '：' => Some(':'),
        '（' => Some('('),
        '）' => Some(')'),
        '「' | '『' => Some('“'),
        '」' | '』' => Some('”'),
        _ => None,
    }
}

/// Companion assets discovered beside a single-pass TTS ONNX model.
pub struct TtsAssets {
    pub sample_rate: u32,
    pub default_voice: Option<String>,
    pub max_tokens: usize,
    pub lexicon: Option<TtsLexicon>,
    voice_paths: HashMap<String, PathBuf>,
    voice_cache: RwLock<HashMap<String, Arc<Vec<f32>>>>,
    vocab_chars: Option<HashSet<char>>,
}

impl TtsAssets {
    /// Discover TTS assets (config, voices/*.bin, lexicon*.txt) in `model_dir`.
    pub fn load_from_dir(
        model_dir: &Path,
        config: &ModelConfig,
        vocab_chars: Option<HashSet<char>>,
    ) -> Self {
        let cfg_json: Option<serde_json::Value> = [
            model_dir.join("config.json"),
            model_dir.join("tts_config.json"),
        ]
        .iter()
        .find_map(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok());

        let sample_rate = config
            .sample_rate
            .or_else(|| {
                cfg_json.as_ref().and_then(|v| {
                    v.get("sample_rate")
                        .or_else(|| v.get("sampling_rate"))
                        .or_else(|| v.get("audio").and_then(|a| a.get("sample_rate")))
                        .and_then(|n| n.as_u64())
                        .map(|n| n as u32)
                })
            })
            .unwrap_or(DEFAULT_SAMPLE_RATE);

        let max_tokens = config
            .effective_n_ctx()
            .or_else(|| {
                cfg_json.as_ref().and_then(|v| {
                    v.get("plbert")
                        .and_then(|p| p.get("max_position_embeddings"))
                        .or_else(|| v.get("max_position_embeddings"))
                        .and_then(|n| n.as_u64())
                        .map(|n| (n as usize).saturating_sub(2).max(64))
                })
            })
            .unwrap_or(DEFAULT_MAX_TOKENS);

        // Discover voices/*.bin
        let mut voice_paths = HashMap::new();
        for voices_dir in [model_dir.join("voices"), model_dir.join("source/voices")] {
            if let Ok(entries) = std::fs::read_dir(&voices_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file()
                        && path
                            .extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.eq_ignore_ascii_case("bin"))
                            .unwrap_or(false)
                    {
                        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                            voice_paths.entry(stem.to_string()).or_insert(path);
                        }
                    }
                }
            }
            if !voice_paths.is_empty() {
                break;
            }
        }

        let mut sorted_voices: Vec<String> = voice_paths.keys().cloned().collect();
        sorted_voices.sort();

        let default_voice = config
            .default_voice
            .clone()
            .or_else(|| {
                cfg_json
                    .as_ref()
                    .and_then(|v| v.get("default_voice").and_then(|s| s.as_str()))
                    .map(str::to_string)
            })
            .filter(|v| voice_paths.is_empty() || voice_paths.contains_key(v))
            .or_else(|| sorted_voices.first().cloned());

        let lexicon = TtsLexicon::load_from_dir(model_dir);

        info!(
            model = %config.name,
            sample_rate,
            max_tokens,
            voices = voice_paths.len(),
            default_voice = default_voice.as_deref().unwrap_or("none"),
            has_lexicon = lexicon.is_some(),
            "Initialized generic TTS assets"
        );

        Self {
            sample_rate,
            default_voice,
            max_tokens,
            lexicon,
            voice_paths,
            voice_cache: RwLock::new(HashMap::new()),
            vocab_chars,
        }
    }

    pub fn available_voices(&self) -> Vec<String> {
        let mut names: Vec<String> = self.voice_paths.keys().cloned().collect();
        names.sort();
        names
    }

    pub fn prepare_text(&self, text: &str) -> String {
        if let Some(lex) = &self.lexicon {
            lex.phonemize(text, self.vocab_chars.as_ref())
        } else {
            text.trim().to_string()
        }
    }

    /// Resolve a requested voice name to a discovered voice file key.
    pub fn resolve_voice(&self, requested: Option<&str>) -> Result<Option<String>, AppError> {
        if self.voice_paths.is_empty() {
            return Ok(None);
        }
        let req = requested.map(str::trim).filter(|s| !s.is_empty());
        let Some(name) = req else {
            return Ok(self.default_voice.clone());
        };
        if self.voice_paths.contains_key(name) {
            return Ok(Some(name.to_string()));
        }
        if let Some(found) = self
            .voice_paths
            .keys()
            .find(|k| k.eq_ignore_ascii_case(name))
        {
            return Ok(Some(found.clone()));
        }
        if OPENAI_COMPAT_VOICES
            .iter()
            .any(|v| v.eq_ignore_ascii_case(name))
        {
            return Ok(self.default_voice.clone());
        }
        let sample: Vec<String> = self.available_voices().into_iter().take(12).collect();
        Err(AppError::InvalidInput(format!(
            "Unknown voice '{}'. Available voices ({} total, e.g.): {}",
            name,
            self.voice_paths.len(),
            sample.join(", ")
        )))
    }

    /// Load a flat little-endian f32 voice embedding of length `style_dim`.
    /// Supports both fixed `[style_dim]` vectors and length-indexed `[N, style_dim]` tables.
    pub fn load_voice_embedding(
        &self,
        voice_name: &str,
        token_len: usize,
        style_dim: usize,
    ) -> Result<Vec<f32>, AppError> {
        if style_dim == 0 {
            return Err(AppError::InvalidInput(
                "TTS style embedding dimension cannot be 0".into(),
            ));
        }

        let floats: Arc<Vec<f32>> = {
            let guard = self.voice_cache.read();
            if let Some(cached) = guard.get(voice_name) {
                Arc::clone(cached)
            } else {
                drop(guard);
                let path = self.voice_paths.get(voice_name).ok_or_else(|| {
                    AppError::InvalidInput(format!("Voice '{}' not found", voice_name))
                })?;
                let bytes = std::fs::read(path).map_err(|e| {
                    AppError::Internal(format!(
                        "Failed to read voice file '{}': {}",
                        path.display(),
                        e
                    ))
                })?;
                if !bytes.len().is_multiple_of(4) {
                    return Err(AppError::Internal(format!(
                        "Voice file '{}' byte size {} is not a multiple of 4",
                        path.display(),
                        bytes.len()
                    )));
                }
                let data: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                let arc = Arc::new(data);
                self.voice_cache
                    .write()
                    .insert(voice_name.to_string(), Arc::clone(&arc));
                arc
            }
        };

        if floats.len() == style_dim {
            return Ok(floats.as_ref().clone());
        }
        if floats.len() >= style_dim && floats.len().is_multiple_of(style_dim) {
            let rows = floats.len() / style_dim;
            let row_idx = token_len.min(rows - 1);
            let start = row_idx * style_dim;
            return Ok(floats[start..start + style_dim].to_vec());
        }

        Err(AppError::Internal(format!(
            "Voice '{}' has {} floats, incompatible with style_dim={}",
            voice_name,
            floats.len(),
            style_dim
        )))
    }
}

/// Split long text into natural sentence/clause chunks so single-pass TTS models
/// stay within their positional embedding window.
pub fn split_text_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let limit = max_chars.max(32);
    if trimmed.chars().count() <= limit {
        return vec![trimmed.to_string()];
    }

    let mut sentences = Vec::new();
    let mut current = String::new();
    for ch in trimmed.chars() {
        current.push(ch);
        if matches!(ch, '。' | '！' | '？' | '；' | '.' | '!' | '?' | ';' | '\n') {
            let s = current.trim();
            if !s.is_empty() {
                sentences.push(s.to_string());
            }
            current.clear();
        }
    }
    let rem = current.trim();
    if !rem.is_empty() {
        sentences.push(rem.to_string());
    }

    let mut chunks = Vec::new();
    let mut buf = String::new();
    for sent in sentences {
        if sent.chars().count() > limit {
            if !buf.trim().is_empty() {
                chunks.push(buf.trim().to_string());
                buf.clear();
            }
            let mut sub = String::new();
            for ch in sent.chars() {
                sub.push(ch);
                let sub_len = sub.chars().count();
                if sub_len >= limit
                    || (sub_len >= limit / 2 && matches!(ch, '，' | '、' | ',' | ' '))
                {
                    let s = sub.trim();
                    if !s.is_empty() {
                        chunks.push(s.to_string());
                    }
                    sub.clear();
                }
            }
            if !sub.trim().is_empty() {
                chunks.push(sub.trim().to_string());
            }
            continue;
        }

        if !buf.is_empty() && buf.chars().count() + 1 + sent.chars().count() > limit {
            chunks.push(buf.trim().to_string());
            buf.clear();
        }
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push_str(&sent);
    }
    if !buf.trim().is_empty() {
        chunks.push(buf.trim().to_string());
    }
    chunks
}

/// Encode mono f32 samples in `[-1.0, 1.0]` as raw 16-bit little-endian PCM.
pub fn encode_pcm16(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// Encode mono f32 samples in `[-1.0, 1.0]` as a standard 16-bit PCM WAV file.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let pcm = encode_pcm16(samples);
    let data_len = pcm.len() as u32;
    let file_len = 36u32.saturating_add(data_len);
    let byte_rate = sample_rate.saturating_mul(2);

    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&file_len.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(&pcm);
    wav
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexicon_handles_zh_longest_match_and_en() {
        let lex = TtsLexicon::from_str_content(
            "你好 ㄋ ㄧ 2 ㄏ ㄠ 3\n你 ㄋ ㄧ 3\n好 ㄏ ㄠ 3\nhello h ə l ˈ oʊ\nworld w ˈ ɜː l d\n",
        );
        let ph = lex.phonemize("你好，hello world!", None);
        assert_eq!(ph, "ㄋㄧ2ㄏㄠ3, həlˈoʊ wˈɜːld!");
    }

    #[test]
    fn wav_encoder_writes_valid_riff_header() {
        let samples = vec![0.0_f32, 0.5, -0.5, 1.5, f32::NAN];
        let wav = encode_wav_pcm16(&samples, 24_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(wav.len(), 44 + samples.len() * 2);
        let sr = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
        assert_eq!(sr, 24_000);
    }

    #[test]
    fn sentence_chunker_splits_long_text() {
        let text = "第一句话结束。第二句话也很长很长。Third sentence here!";
        let chunks = split_text_chunks(text, 20);
        assert!(chunks.len() >= 2);
        assert!(chunks.iter().all(|c| !c.is_empty()));
    }

    #[test]
    fn voice_loader_supports_fixed_and_length_indexed_bins() {
        let dir = std::env::temp_dir().join(format!(
            "jetort_tts_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let voices_dir = dir.join("voices");
        std::fs::create_dir_all(&voices_dir).unwrap();

        let fixed: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let fixed_bytes: Vec<u8> = fixed.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(voices_dir.join("fixed.bin"), fixed_bytes).unwrap();

        let table: Vec<f32> = vec![
            10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0, 30.0, 31.0, 32.0, 33.0,
        ];
        let table_bytes: Vec<u8> = table.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(voices_dir.join("indexed.bin"), table_bytes).unwrap();

        let cfg: ModelConfig = serde_yaml::from_str("name: test_tts\n").unwrap();
        let assets = TtsAssets::load_from_dir(&dir, &cfg, None);
        assert_eq!(assets.load_voice_embedding("fixed", 50, 4).unwrap(), fixed);
        assert_eq!(
            assets.load_voice_embedding("indexed", 1, 4).unwrap(),
            vec![20.0, 21.0, 22.0, 23.0]
        );
        assert_eq!(
            assets.load_voice_embedding("indexed", 99, 4).unwrap(),
            vec![30.0, 31.0, 32.0, 33.0]
        );
        assert!(assets.resolve_voice(Some("alloy")).unwrap().is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
