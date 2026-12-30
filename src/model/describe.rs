//! Works out what a model is, from the configuration, the graph and the files beside it.

use crate::config::ModelConfig;
use crate::error::AppError;
use crate::model::locate;
use crate::model::onnx::{self, Dim, Inspection, TensorInfo};
use crate::task::{DecisionContract, ModelTask};
use std::path::{Path, PathBuf};
use tracing::warn;

/// Everything known about a model before it is loaded.
#[derive(Debug, Clone)]
pub struct Description {
    pub config: ModelConfig,
    /// The ONNX file.
    pub graph: PathBuf,
    /// Directory of the ONNX file, where companion files are looked up.
    pub dir: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub task: ModelTask,
    /// Longest sequence served: `ctx_size` if configured, else what the model declares.
    pub context_len: usize,
    pub inspection: Inspection,
}

impl Description {
    pub fn resolve(config: &ModelConfig) -> Result<Self, AppError> {
        let (graph, tokenizer) = locate::resolve_model_and_tokenizer_path(config)?;
        locate::validate_model_file(&graph, &config.name)?;
        let inspection = onnx::inspect(&graph).unwrap_or_else(|error| {
            warn!(model = %config.name, %error, "could not read the ONNX header; relying on configuration");
            Inspection::default()
        });
        if onnx::has_paired_kv_cache(&inspection) {
            return Err(AppError::InvalidInput(format!(
                "Model '{}' contains paired KV-cache tensors (past_key_values / present); JetOrt only supports non-autoregressive ONNX models.",
                config.name
            )));
        }
        let dir = graph
            .parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let task = resolve_task(
            configured_task(config),
            Some(&graph),
            &inspection.inputs,
            &inspection.outputs,
            Some(&names(config)),
        );
        let context_len = config
            .effective_n_ctx()
            .unwrap_or_else(|| declared_context(&dir, &inspection.inputs));
        Ok(Self {
            config: config.clone(),
            graph,
            dir,
            tokenizer,
            task,
            context_len,
            inspection,
        })
    }

    pub fn name(&self) -> &str {
        &self.config.name
    }

    /// Name shown to clients.
    pub fn public_name(&self) -> &str {
        self.config.public_name()
    }
}

fn configured_task(config: &ModelConfig) -> Option<ModelTask> {
    config.task.or_else(|| {
        let contract = config.decision_contract?;
        (contract != DecisionContract::Auto).then_some(ModelTask::Decision)
    })
}

fn names(config: &ModelConfig) -> String {
    format!("{} {}", config.alias.as_deref().unwrap_or(""), config.name)
}

/// The task as far as the configuration alone tells.
pub fn task_from_config(config: &ModelConfig) -> ModelTask {
    resolve_task(
        configured_task(config),
        None,
        &[],
        &[],
        Some(&names(config)),
    )
}

pub fn read_json(path: &Path) -> Option<serde_json::Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

fn declared_context(dir: &Path, inputs: &[TensorInfo]) -> usize {
    let positive = |value: &serde_json::Value| value.as_u64().filter(|&n| n > 0);
    // Hugging Face writes a huge number when the tokenizer sets no limit.
    let tokenizer = read_json(&dir.join("tokenizer_config.json"))
        .and_then(|v| positive(v.get("model_max_length")?))
        .filter(|&n| n < 100_000_000);
    let model = || {
        let config = read_json(&dir.join("config.json"))?;
        let field = config
            .get("max_position_embeddings")
            .or_else(|| config.get("max_sequence_length"))?;
        positive(field)
    };
    let graph = || {
        inputs
            .iter()
            .filter(|i| i.name.contains("input_ids") || i.name.contains("tokens"))
            .find_map(|i| match i.dims.as_slice() {
                [_, Dim::Fixed(len)] => u64::try_from(*len).ok().filter(|&n| n > 0),
                _ => None,
            })
    };
    tokenizer.or_else(model).or_else(graph).unwrap_or(512) as usize
}

/// Detect task purely from companion files in the model folder.
/// Isolated for easy maintenance, testability, and future updates.
pub fn detect_task_from_path(model_dir: &Path) -> Option<ModelTask> {
    let dir = if model_dir.is_file() {
        model_dir.parent()?
    } else {
        model_dir
    };

    // 1. deployment_manifest.json (explicit packaging declaration)
    if let Ok(manifest_text) = std::fs::read_to_string(dir.join("deployment_manifest.json")) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&manifest_text) {
            if let Some(task_str) = val.get("task").and_then(|t| t.as_str()) {
                let parsed = ModelTask::from_str_tolerant(task_str);
                if parsed != ModelTask::Auto {
                    return Some(parsed);
                }
            }
        }
    }

    // 2. OpenJev / Decision model config files
    if dir.join("rl_agent_config.json").exists()
        || dir.join("source").join("rl_agent_config.json").exists()
    {
        return Some(ModelTask::Decision);
    }
    if let Ok(prov_text) = std::fs::read_to_string(dir.join("provenance.json")) {
        if prov_text.contains("open-jev") || prov_text.contains("typed:choice") {
            return Some(ModelTask::Decision);
        }
    }

    // 2b. Single-pass TTS companion files (voices directory or lexicon)
    if dir.join("voices").is_dir() {
        return Some(ModelTask::Tts);
    }

    // 3. Embedding model companion files
    if dir.join("1_Pooling").is_dir()
        || dir.join("sentence_bert_config.json").exists()
        || dir.join("modules.json").is_file()
            && std::fs::read_to_string(dir.join("modules.json"))
                .map(|t| t.contains("SentenceTransformer"))
                .unwrap_or(false)
    {
        return Some(ModelTask::Embedding);
    }

    // 4. Reranker prompt template
    if dir.join("chat_template.jinja").exists() {
        if let Ok(tmpl) = std::fs::read_to_string(dir.join("chat_template.jinja")) {
            let lower = tmpl.to_ascii_lowercase();
            if lower.contains("document") && lower.contains("query") {
                return Some(ModelTask::Rerank);
            }
        }
    }

    // 5. Hugging Face config.json
    if let Ok(cfg_text) = std::fs::read_to_string(dir.join("config.json")) {
        if let Ok(cfg) = serde_json::from_str::<serde_json::Value>(&cfg_text) {
            if let Some(model_type) = cfg.get("model_type").and_then(|v| v.as_str()) {
                if model_type.eq_ignore_ascii_case("gliclass") {
                    return Some(ModelTask::Decision);
                }
            }
            if let Some(archs) = cfg.get("architectures").and_then(|v| v.as_array()) {
                for a in archs {
                    if let Some(s) = a.as_str() {
                        if s.contains("ForSequenceClassification") {
                            // One label is a relevance score.
                            let labels = cfg
                                .get("id2label")
                                .and_then(|v| v.as_object())
                                .map(|labels| labels.len())
                                .or_else(|| Some(cfg.get("num_labels")?.as_u64()? as usize));
                            if labels == Some(1) || dir.join("chat_template.jinja").exists() {
                                return Some(ModelTask::Rerank);
                            }
                            return Some(ModelTask::Classification);
                        }
                    }
                }
            }
        }
    }

    None
}

/// Detect task from ONNX computational graph tensor signatures (Structural DNA).
pub fn detect_task_from_tensors(
    inputs: &[TensorInfo],
    outputs: &[TensorInfo],
) -> Option<ModelTask> {
    // 1. Decision / Choice models: distinctive marker_pos, marker_mask, qtype, or options dimension
    let has_decision_inputs = inputs.iter().any(|inp| {
        let name = inp.name.to_ascii_lowercase();
        name == "marker_pos"
            || name == "marker_mask"
            || name == "qtype"
            || inp.dims.iter().any(|d| match d {
                Dim::Dynamic(s) => {
                    let s_low = s.to_ascii_lowercase();
                    s_low.contains("option")
                        || s_low.contains("choice")
                        || s_low.contains("candidate")
                }
                _ => false,
            })
    });
    let has_decision_outputs = outputs.iter().any(|out| {
        out.name.to_ascii_lowercase().contains("option")
            || out.dims.iter().any(|d| match d {
                Dim::Dynamic(s) => s.to_ascii_lowercase().contains("option"),
                _ => false,
            })
    });
    if has_decision_inputs || has_decision_outputs {
        return Some(ModelTask::Decision);
    }

    // 1b. Single-pass TTS models: token input + conditioning (style/speed/sid/scales) + audio output
    let has_tts_token_in = inputs.iter().any(|inp| {
        let n = inp.name.to_ascii_lowercase();
        n == "input_ids" || n == "tokens" || n == "input"
    });
    let has_tts_cond_in = inputs.iter().any(|inp| {
        let n = inp.name.to_ascii_lowercase();
        n == "style"
            || n == "style_vector"
            || n == "speed"
            || n == "sid"
            || n == "speaker_id"
            || n == "scales"
    });
    let has_tts_audio_out = outputs.iter().any(|out| {
        let n = out.name.to_ascii_lowercase();
        n == "waveform" || n == "audio" || n == "wav" || n == "output"
    });
    if has_tts_token_in && has_tts_cond_in && has_tts_audio_out {
        return Some(ModelTask::Tts);
    }

    // 2. ASR / Audio models
    let is_audio = inputs.iter().any(|inp| {
        let name = inp.name.to_ascii_lowercase();
        name == "features"
            || name == "speech"
            || name == "waveform"
            || (inp.dims.len() == 3
                && match inp.dims.last() {
                    Some(Dim::Fixed(c)) => *c == 80 || *c == 128 || *c == 64,
                    _ => false,
                })
    });
    if is_audio {
        return Some(ModelTask::Asr);
    }

    // 3. Embedding models: distinctive pooled or token representation outputs
    let is_embedding = outputs.iter().any(|out| {
        out.name == "sentence_embedding"
            || out.name == "last_hidden_state"
            || out.name == "pooler_output"
    });
    if is_embedding {
        return Some(ModelTask::Embedding);
    }

    // 4. Reranker models: relevance_score or scalar score output
    let is_reranker = outputs.iter().any(|out| {
        let name = out.name.to_ascii_lowercase();
        name == "relevance_score" || name == "scores" || name == "score"
    });
    if is_reranker {
        return Some(ModelTask::Rerank);
    }

    None
}

/// Unified task resolver:
/// 1. User explicit config (task: "decision", "rerank", etc.) has absolute priority.
/// 2. Computational graph DNA (structural tensor fingerprinting).
/// 3. Companion files in the model path (manifests, configs, templates).
/// 4. Model name and alias heuristic (e.g. "whisper*", "text-embedding*").
/// 5. Output shape heuristic (standard sequence classification vs custom).
pub fn resolve_task(
    configured_task: Option<ModelTask>,
    model_path: Option<&Path>,
    inputs: &[TensorInfo],
    outputs: &[TensorInfo],
    alias: Option<&str>,
) -> ModelTask {
    // 1. Explicit configuration wins unconditionally
    if let Some(task) = configured_task {
        if task != ModelTask::Auto {
            return task;
        }
    }

    // 2. Graph tensor signature (strongest intrinsic signal)
    if let Some(task) = detect_task_from_tensors(inputs, outputs) {
        return task;
    }

    // 3. Companion files
    if let Some(path) = model_path {
        match detect_task_from_path(path) {
            // A classifier called "...rerank..." is a cross-encoder.
            Some(ModelTask::Classification)
                if alias.is_some_and(|a| a.to_ascii_lowercase().contains("rerank")) =>
            {
                return ModelTask::Rerank
            }
            Some(task) => return task,
            None => {}
        }
    }

    // 4. Model alias
    if let Some(alias) = alias {
        let low = alias.to_ascii_lowercase();
        if low.contains("whisper") || low.contains("sensevoice") || low.contains("paraformer") {
            return ModelTask::Asr;
        }
        if low.contains("embedding") {
            return ModelTask::Embedding;
        }
        if low.contains("rerank") {
            return ModelTask::Rerank;
        }
        if low.contains("decision")
            || low.contains("decider")
            || low.contains("julia")
            || low.contains("laya")
        {
            return ModelTask::Decision;
        }
    }

    // 5. If outputs have logits with [batch, seq] text inputs
    let has_logits = outputs.iter().any(|o| o.name == "logits");
    let has_text_inputs = inputs.iter().any(|i| i.name == "input_ids");
    if has_logits && has_text_inputs {
        // Standard text sequence classification
        return ModelTask::Classification;
    }

    ModelTask::Custom
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tensor(name: &str, dims: &[&str]) -> TensorInfo {
        let dim = |d: &&str| {
            d.parse()
                .map_or_else(|_| Dim::Dynamic(d.to_string()), Dim::Fixed)
        };
        TensorInfo {
            name: name.into(),
            elem_type: 1,
            dims: dims.iter().map(dim).collect(),
        }
    }

    #[test]
    fn the_graph_tells_the_task() {
        let ids = tensor("input_ids", &["batch", "seq"]);
        let task = |inputs: &[TensorInfo], outputs: &[TensorInfo]| {
            resolve_task(None, None, inputs, outputs, None)
        };
        let logits = tensor("logits", &["batch", "options"]);
        let marker = tensor("marker_pos", &["batch", "options"]);
        assert_eq!(task(&[ids.clone(), marker], &[logits]), ModelTask::Decision);
        let (style, wave) = (
            tensor("style", &["1", "256"]),
            tensor("waveform", &["samples"]),
        );
        assert_eq!(task(&[ids.clone(), style], &[wave]), ModelTask::Tts);
        let mel = tensor("x", &["batch", "frames", "80"]);
        assert_eq!(task(&[mel], &[tensor("y", &["1"])]), ModelTask::Asr);
        let states = tensor("last_hidden_state", &["batch", "seq", "384"]);
        assert_eq!(task(&[ids], &[states]), ModelTask::Embedding);
    }

    #[test]
    fn a_classifier_with_one_label_is_a_reranker() {
        let dir = std::env::temp_dir().join(format!("jetort-describe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (ids, logits) = (
            [tensor("input_ids", &["b", "s"])],
            [tensor("logits", &["b", "1"])],
        );
        let task = |labels: &str, name: &str| {
            let config = format!(
                r#"{{"architectures":["XForSequenceClassification"],"id2label":{labels}}}"#
            );
            std::fs::write(dir.join("config.json"), config).unwrap();
            resolve_task(None, Some(&dir), &ids, &logits, Some(name))
        };
        assert_eq!(task(r#"{"0":"LABEL_0"}"#, "m"), ModelTask::Rerank);
        assert_eq!(task(r#"{"0":"a","1":"b"}"#, "m"), ModelTask::Classification);
        assert_eq!(
            task(r#"{"0":"a","1":"b"}"#, "bge-reranker"),
            ModelTask::Rerank
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
