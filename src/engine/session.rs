use crate::config::ModelConfig;
use crate::engine::provider::{
    applied_trt_profiles, configure_builder_for_provider,
    configure_builder_for_provider_with_precision, current_trt_manifest, detect_model_precision,
    get_candidate_providers, has_cached_trt_engine, is_corrupt_trt_engine_error,
    is_missing_trt_shape_profile_error, quarantine_trt_cache, sanitize_einsum_equations,
    trt_cache_dir, trt_profile_signature_from_shapes, trt_runtime_profile_bounds,
    write_trt_manifest,
};
use crate::engine::provider_chain::{self, FallbackReason, ShapeRoute, TrtProfileBounds};
use crate::error::AppError;
use crate::protocol::kserve_v2::TensorMetadata;
use half::f16;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;
use ort::value::{DynValue, Tensor, ValueType};
use parking_lot::Mutex;
use std::collections::HashMap;
use tokenizers::Tokenizer;
use tracing::{info, warn};

#[derive(Debug, Clone)]
pub struct DecisionTemperatures {
    pub default: f32,
    pub per_candidate_count: HashMap<usize, f32>,
}

/// Calibration for the bespoke "OpenJev rl-agent" System One contract (e.g. Laya): a
/// ModernBERT-style encoder + decision head that scores per-option `[MASK]` marker positions,
/// distinct from the GLiClass zero-shot-classification contract. See
/// `rl_common.py`'s `RLAgent`/`build_sequence`/`temp_bucket` for the authoritative reference
/// this mirrors.
#[derive(Debug, Clone)]
pub struct OpenJevCalibration {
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

/// Temperature scaling loaded from a Liquid d1 `calibration.json` bundle.
#[derive(Debug, Clone)]
pub struct D1Calibration {
    pub default: f32,
    pub temperatures: HashMap<String, f32>,
}

impl D1Calibration {
    pub fn temperature_for(
        &self,
        question: &crate::protocol::system_one::SystemOneQuestion,
    ) -> f32 {
        use crate::protocol::system_one::SystemOneQuestion;
        let bucket = match question {
            SystemOneQuestion::Noul { .. } => "noul".to_string(),
            SystemOneQuestion::Score { criteria, .. } => format!("score:{}", criteria.len()),
            SystemOneQuestion::Choice { criteria, .. } => {
                let k = criteria.len();
                if k <= 3 {
                    "choice:small".to_string()
                } else if k <= 8 {
                    "choice:mid".to_string()
                } else if k <= 26 {
                    "choice:large".to_string()
                } else {
                    "choice:inventory".to_string()
                }
            }
        };
        self.temperatures
            .get(&bucket)
            .copied()
            .unwrap_or(self.default)
    }
}

fn load_d1_calibration(model_dir: &std::path::Path) -> Option<D1Calibration> {
    let candidates = [
        model_dir.join("calibration.json"),
        model_dir.join("source").join("calibration.json"),
    ];
    let raw = candidates
        .iter()
        .find_map(|path| std::fs::read_to_string(path).ok())?;
    let cfg: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let default = cfg
        .get("default")
        .and_then(|value| value.as_f64())
        .filter(|value| value.is_finite() && *value > 0.0)? as f32;
    let temperatures = cfg
        .get("temperatures")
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
    Some(D1Calibration {
        default,
        temperatures,
    })
}

fn read_model_config_json(model_dir: &std::path::Path) -> Option<serde_json::Value> {
    let candidates = [
        model_dir.join("config.json"),
        model_dir.join("source").join("config.json"),
    ];
    candidates
        .iter()
        .find_map(|path| std::fs::read_to_string(path).ok())
        .and_then(|raw| serde_json::from_str(&raw).ok())
}

fn detect_d1_lead(model_dir: &std::path::Path) -> String {
    if let Some(cfg) = read_model_config_json(model_dir) {
        if let Some(model_type) = cfg.get("model_type").and_then(|v| v.as_str()) {
            if matches!(model_type, "lfm3" | "lfm3_vl" | "lfm3_omni") {
                return "<think></think>".to_string();
            }
        }
    }
    let jinja_candidates = [
        model_dir.join("chat_template.jinja"),
        model_dir.join("source").join("chat_template.jinja"),
    ];
    if let Some(template) = jinja_candidates
        .iter()
        .find_map(|p| std::fs::read_to_string(p).ok())
    {
        if template.contains("<think></think>") {
            return "<think></think>".to_string();
        }
    }
    String::new()
}

fn looks_like_d1_model(model_dir: &std::path::Path) -> bool {
    if let Some(cfg) = read_model_config_json(model_dir) {
        if cfg
            .get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .any(|s| s == "D1Model")
            })
        {
            return true;
        }
        if cfg
            .get("model_type")
            .and_then(|v| v.as_str())
            .is_some_and(|mt| matches!(mt, "lfm3" | "lfm3_vl" | "lfm3_omni"))
            && load_d1_calibration(model_dir).is_some()
        {
            return true;
        }
    }
    false
}

fn load_openjev_calibration(model_dir: &std::path::Path) -> Option<OpenJevCalibration> {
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
    Some(OpenJevCalibration {
        max_len,
        head_max_len,
        temperature,
        temperature_by_options,
    })
}

fn load_decision_temperatures(model_dir: &std::path::Path) -> Option<DecisionTemperatures> {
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

    Some(DecisionTemperatures {
        default,
        per_candidate_count,
    })
}

/// Searches a directory for the primary ONNX model file.
pub fn find_local_onnx_file(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let priority_names = [
        "model_int8_qdq.onnx",
        "model_quant_int8.onnx",
        "model_int8.onnx",
        "model_fp16.onnx",
        "model_quantized.onnx",
        "model.onnx",
    ];
    for name in &priority_names {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }

    // Direct check for any .onnx file in the root directory
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut onnx_files = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() && path.extension().is_some_and(|ext| ext == "onnx") {
                onnx_files.push(path);
            }
        }
        if !onnx_files.is_empty() {
            onnx_files.sort();
            return onnx_files.into_iter().next();
        }
    }

    // Check subfolders (e.g. dir/onnx/model.onnx)
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                for name in &priority_names {
                    let p = path.join(name);
                    if p.is_file() {
                        return Some(p);
                    }
                }
                if let Ok(sub_entries) = std::fs::read_dir(&path) {
                    for sub_entry in sub_entries.flatten() {
                        let sub_path = sub_entry.path();
                        if sub_path.is_file()
                            && sub_path.extension().is_some_and(|ext| ext == "onnx")
                        {
                            return Some(sub_path);
                        }
                    }
                }
            }
        }
    }

    None
}

/// Searches a directory for standard tokenizer or vocabulary files.
pub fn find_local_tokenizer_file(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let priority_names = [
        "tokenizer.json",
        "vocab.txt",
        "tokenizer.model",
        "vocab.json",
        "tokens.txt",
        "dict.txt",
        "qwen.tiktoken",
        "sentencepiece.bpe.model",
    ];

    for name in &priority_names {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }

    // Check subfolders
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                for name in &priority_names {
                    let p = path.join(name);
                    if p.is_file() {
                        return Some(p);
                    }
                }
                // RLAgent bundles keep the HF tokenizer at `<model>/tokenizer` or
                // `<model>/source/tokenizer` (AutoTokenizer.from_pretrained).
                let nested = path.join("tokenizer");
                if nested.is_dir() {
                    for name in &priority_names {
                        let p = nested.join(name);
                        if p.is_file() {
                            return Some(p);
                        }
                    }
                }
            }
        }
    }

    None
}

/// Resolves a potentially relative path against config_dir and current working directory.
pub fn resolve_relative_path(
    path: &std::path::Path,
    config_dir: Option<&std::path::Path>,
) -> std::path::PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }

    // 1. Try relative to config_dir if provided and exists
    if let Some(base) = config_dir {
        let candidate = base.join(path);
        if candidate.exists() {
            return candidate;
        }
    }

    // 2. Try relative to current working directory if exists
    if path.exists() {
        if let Ok(cwd) = std::env::current_dir() {
            let candidate = cwd.join(path);
            if candidate.exists() {
                return candidate;
            }
        }
        return path.to_path_buf();
    }

    // 3. Fallback: join to config_dir if available, else current_dir or as-is
    if let Some(base) = config_dir {
        base.join(path)
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    }
}

pub fn resolve_local_model_and_tokenizer(
    config: &ModelConfig,
) -> Result<(std::path::PathBuf, Option<std::path::PathBuf>), AppError> {
    let cfg_dir = config.config_dir.as_deref();

    // Determine the base path and model file
    let (model_path, search_dir) = if let Some(ref raw_path_str) = config.path {
        let raw_path = std::path::Path::new(raw_path_str);
        let resolved_base = resolve_relative_path(raw_path, cfg_dir);

        if let Some(ref file_name) = config.hf_file {
            // Both path and file are specified
            if resolved_base.is_dir() {
                let full = resolved_base.join(file_name);
                let dir = resolved_base;
                (full, dir)
            } else if resolved_base.is_file() {
                // If resolved_base already ends with file_name, use it directly
                if resolved_base.file_name().and_then(|n| n.to_str()) == Some(file_name.as_str()) {
                    let dir = resolved_base
                        .parent()
                        .map(|p| p.to_path_buf())
                        .unwrap_or_else(|| std::path::PathBuf::from("."));
                    (resolved_base, dir)
                } else if let Some(parent) = resolved_base.parent() {
                    let candidate = parent.join(file_name);
                    if candidate.exists() {
                        (candidate, parent.to_path_buf())
                    } else {
                        let full = resolved_base.join(file_name);
                        (full, resolved_base)
                    }
                } else {
                    let full = resolved_base.join(file_name);
                    (full, resolved_base)
                }
            } else {
                let full = resolved_base.join(file_name);
                let dir = resolved_base;
                (full, dir)
            }
        } else {
            // Only path is specified (file is omitted)
            if resolved_base.is_file() || raw_path_str.ends_with(".onnx") {
                let dir = resolved_base
                    .parent()
                    .map(|p| p.to_path_buf())
                    .unwrap_or_else(|| std::path::PathBuf::from("."));
                (resolved_base, dir)
            } else if resolved_base.is_dir() {
                if let Some(found) = find_local_onnx_file(&resolved_base) {
                    info!(
                        model = %config.name,
                        discovered_onnx = %found.display(),
                        "Discovered ONNX model in directory"
                    );
                    let dir = resolved_base;
                    (found, dir)
                } else {
                    return Err(AppError::Config(format!(
                        "Model '{}': Directory '{}' does not contain an ONNX model file. Please specify 'file: <filename.onnx>' in configuration.",
                        config.name,
                        resolved_base.display()
                    )));
                }
            } else {
                let dir = resolved_base
                    .parent()
                    .map(|p| p.to_path_buf())
                    .unwrap_or_else(|| std::path::PathBuf::from("."));
                (resolved_base, dir)
            }
        }
    } else if let Some(ref file_name) = config.hf_file {
        // path is None, but file is specified directly
        let raw_file = std::path::Path::new(file_name);
        let resolved_file = resolve_relative_path(raw_file, cfg_dir);
        let dir = resolved_file
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        (resolved_file, dir)
    } else {
        return Err(AppError::Config(format!(
            "Model '{}': Either 'path' or 'hf_repo' must be provided in configuration",
            config.name
        )));
    };

    info!(
        model = %config.name,
        model_path = %model_path.display(),
        "Resolved local ONNX model path"
    );

    // Resolve or auto-discover tokenizer
    let tokenizer_path = if let Some(ref tok_str) = config.tokenizer_path {
        let tok_p = std::path::Path::new(tok_str);
        if tok_p.is_absolute() {
            Some(tok_p.to_path_buf())
        } else {
            let candidate_in_dir = search_dir.join(tok_p);
            if candidate_in_dir.exists() {
                Some(candidate_in_dir)
            } else {
                Some(resolve_relative_path(tok_p, cfg_dir))
            }
        }
    } else {
        find_local_tokenizer_file(&search_dir)
            .or_else(|| model_path.parent().and_then(find_local_tokenizer_file))
    };

    if let Some(ref tok) = tokenizer_path {
        info!(
            model = %config.name,
            tokenizer = %tok.display(),
            "Associated tokenizer/vocabulary from local directory"
        );
    }

    Ok((model_path, tokenizer_path))
}

pub fn resolve_model_and_tokenizer_path(
    config: &ModelConfig,
) -> Result<(std::path::PathBuf, Option<std::path::PathBuf>), AppError> {
    // 1. Try Hugging Face cache first if hf_repo is specified
    if let Some(ref hf_repo) = config.hf_repo {
        if let Some(resolved) =
            crate::engine::hf::resolve_from_hf_cache(hf_repo, config.hf_file.as_deref())
        {
            return Ok((resolved.model_path, resolved.tokenizer_path));
        }
    }

    // 2. Resolve local model path (or fallback if hf_repo was not found in cache)
    if config.path.is_some() || (config.hf_repo.is_none() && config.hf_file.is_some()) {
        return resolve_local_model_and_tokenizer(config);
    }

    // 3. Fallback error reporting
    if let Some(ref hf_repo) = config.hf_repo {
        Err(AppError::Config(format!(
            "Model '{}': Unable to find model in local Hugging Face cache for repo '{}'. Run 'huggingface-cli download {}' first, or provide a local 'path' in configuration.",
            config.name, hf_repo, hf_repo
        )))
    } else {
        Err(AppError::Config(format!(
            "Model '{}': Either 'path' or 'hf_repo' must be provided in configuration",
            config.name
        )))
    }
}

pub fn validate_model_file(path: &std::path::Path, model_name: &str) -> Result<(), AppError> {
    if !path.exists() {
        return Err(AppError::Config(format!(
            "Model file '{}' does not exist",
            path.display()
        )));
    }

    let file_len = path.metadata().map(|m| m.len()).unwrap_or(0);
    if file_len == 0 {
        return Err(AppError::Config(format!(
            "Model file '{}' is empty (0 bytes). Please re-download the model.",
            path.display()
        )));
    }

    if file_len < 1024 {
        if let Ok(content) = std::fs::read_to_string(path) {
            if content.starts_with("version https://git-lfs") {
                return Err(AppError::Config(format!(
                    "Model file '{}' is a Git LFS pointer text file ({} bytes), not actual weights! Please download full weights with 'git lfs pull' or 'huggingface-cli download'.",
                    path.display(),
                    file_len
                )));
            }
        }
    }

    info!(
        model = %model_name,
        file_size_bytes = file_len,
        "Validated model file integrity"
    );
    Ok(())
}

pub fn inspect_or_fallback(
    path: &std::path::Path,
    config: &ModelConfig,
) -> crate::engine::onnx_introspect::OnnxModelInspection {
    match crate::engine::onnx_introspect::inspect_onnx_model(path, config) {
        Ok(insp) => insp,
        Err(e) => {
            warn!(
                model = %config.name,
                error = %e,
                "Failed to perform zero-copy ONNX header inspection; falling back to basic heuristics"
            );
            crate::engine::onnx_introspect::OnnxModelInspection {
                ir_version: None,
                opset_version: None,
                producer_name: None,
                producer_version: None,
                metadata_props: std::collections::HashMap::new(),
                inputs: vec![],
                outputs: vec![],
                op_types: std::collections::HashSet::new(),
                quantization_kind: crate::engine::onnx_introspect::QuantizationKind::None,
                has_uppercase_einsum: false,
                is_audio_model: false,
                recommended_provider: "CPU".to_string(),
                candidate_providers: get_candidate_providers(config),
                trt_compilation_feasible: true,
                trt_skip_reason: None,
                synthesized_profiles: None,
            }
        }
    }
}

struct FallbackSlot {
    provider: String,
    pool: crate::engine::session_pool::SessionPool,
    last_used_ms: std::sync::atomic::AtomicU64,
    active_uses: std::sync::atomic::AtomicUsize,
}

struct FallbackLease {
    slot: std::sync::Arc<FallbackSlot>,
}

impl FallbackLease {
    fn acquire(slot: std::sync::Arc<FallbackSlot>) -> Self {
        slot.active_uses
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        slot.last_used_ms.store(
            crate::engine::metrics::monotonic_ms(),
            std::sync::atomic::Ordering::Release,
        );
        Self { slot }
    }
}

impl Drop for FallbackLease {
    fn drop(&mut self) {
        self.slot.last_used_ms.store(
            crate::engine::metrics::monotonic_ms(),
            std::sync::atomic::Ordering::Release,
        );
        self.slot
            .active_uses
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Clone a tokenizer for sequence scheduling: disable built-in padding and truncation
/// so raw token lengths are measured accurately before applying truncation policy.
fn build_sequence_tokenizer(tok: &Tokenizer, _n_ctx: usize) -> Tokenizer {
    let mut cloned = tok.clone();
    cloned.with_padding(None);
    let _ = cloned.with_truncation(None);
    cloned
}

pub struct OneShotSession {
    pub name: String,
    pub aliases: Vec<String>,
    pub pool: crate::engine::session_pool::SessionPool,
    pub active_provider: String,
    pub precision: Option<String>,
    pub inputs_metadata: Vec<TensorMetadata>,
    pub outputs_metadata: Vec<TensorMetadata>,
    pub tokenizer: Option<Tokenizer>,
    pub vocab_table: Option<HashMap<u32, String>>,
    pub pad_seq_len: Option<usize>,
    pub max_batch_size: usize,
    pub inference_semaphore: std::sync::Arc<tokio::sync::Semaphore>,
    pub n_ctx_train: usize,
    pub n_ctx: usize,
    pub n_batch: usize,
    pub model_path: std::path::PathBuf,
    /// ONNX file the primary pool was committed from (may be a sanitized cache copy).
    effective_onnx_path: std::path::PathBuf,
    /// Config snapshot used to lazily build the next-provider session for
    /// requests whose shapes exceed the active TensorRT profile.
    model_config: ModelConfig,
    /// Bounds of the loaded TensorRT engine profile (None when not on TensorRT).
    pub trt_profile: Option<TrtProfileBounds>,
    /// Lazily created next-backend pool (CUDA then CPU) for over-profile shapes.
    fallback: Mutex<Option<std::sync::Arc<FallbackSlot>>>,
    /// Serializes lazy fallback session creation so concurrent requests don't double-build.
    fallback_init_lock: Mutex<()>,
    /// Tokenizer clone used by the scheduler: no padding, truncation at `n_ctx`.
    seq_tokenizer: Option<Tokenizer>,
    /// Reranker prompt layout, resolved once at load time.
    rerank_chat_template: bool,
    /// Learned activation ceilings per backend (see `batch_plan::AdaptiveCostLimit`).
    primary_cost: crate::engine::batch_plan::AdaptiveCostLimit,
    fallback_cost: crate::engine::batch_plan::AdaptiveCostLimit,
    pub metrics: crate::engine::metrics::ModelMetrics,
    pub decision_temperatures: Option<DecisionTemperatures>,
    pub openjev: Option<OpenJevCalibration>,
    pub d1_calibration: Option<D1Calibration>,
    pub d1_lead: String,
    pub decision_contract: crate::engine::task::DecisionContract,
    pub tts_assets: Option<crate::engine::tts::TtsAssets>,
}

impl OneShotSession {
    pub fn load(config: &ModelConfig) -> Result<Self, AppError> {
        let (resolved_model_path, inferred_tokenizer_path) =
            resolve_model_and_tokenizer_path(config)?;
        validate_model_file(&resolved_model_path, &config.name)?;
        let inspection = inspect_or_fallback(&resolved_model_path, config);
        Self::load_with_inspection(
            config,
            resolved_model_path,
            inferred_tokenizer_path,
            inspection,
        )
    }

    pub fn load_with_inspection(
        config: &ModelConfig,
        resolved_model_path: std::path::PathBuf,
        inferred_tokenizer_path: Option<std::path::PathBuf>,
        inspection: crate::engine::onnx_introspect::OnnxModelInspection,
    ) -> Result<Self, AppError> {
        let file_len = resolved_model_path.metadata().map(|m| m.len()).unwrap_or(0);
        inspection.print_inspection_banner(&config.name);

        let candidate_providers = inspection.candidate_providers.clone();

        let cache_dir = format!(".cache/{}", config.name);
        let sanitized_filename = resolved_model_path
            .file_name()
            .unwrap_or(std::ffi::OsStr::new("model.onnx"));
        let sanitized_path = std::path::PathBuf::from(&cache_dir).join(sanitized_filename);

        let effective_model_path = if sanitized_path.exists() {
            info!(
                model = %config.name,
                sanitized_path = %sanitized_path.display(),
                "Using existing cached sanitized ONNX model"
            );
            sanitized_path
        } else if inspection.has_uppercase_einsum
            || crate::engine::provider::detect_einsum_in_file(&resolved_model_path, 8 * 1024 * 1024)
        {
            if let Ok(mut bytes) = std::fs::read(&resolved_model_path) {
                let einsum_count = sanitize_einsum_equations(&mut bytes);
                if einsum_count > 0 {
                    let _ = std::fs::create_dir_all(&cache_dir);
                    match std::fs::write(&sanitized_path, &bytes) {
                        Ok(_) => {
                            info!(
                                model = %config.name,
                                count = einsum_count,
                                sanitized_path = %sanitized_path.display(),
                                "Normalized uppercase Einsum equations to lowercase and cached sanitized model"
                            );
                            drop(bytes);
                            crate::engine::memory::trim_allocator_heap();
                            sanitized_path
                        }
                        Err(e) => {
                            warn!(
                                model = %config.name,
                                "Failed to write sanitized model to '{}': {}. Using original file.",
                                sanitized_path.display(), e
                            );
                            resolved_model_path.clone()
                        }
                    }
                } else {
                    drop(bytes);
                    crate::engine::memory::trim_allocator_heap();
                    resolved_model_path.clone()
                }
            } else {
                resolved_model_path.clone()
            }
        } else {
            resolved_model_path.clone()
        };

        // Guarantee heap memory is returned to the OS before initializing execution providers
        crate::engine::memory::trim_allocator_heap();

        // Model precision determined from inspection or path heuristic:
        // In TensorRT, only models with explicit INT8-QDQ nodes (QuantizeLinear/DequantizeLinear)
        // should activate native TensorRT INT8 mode (with_int8(true)).
        // Models using CPU dynamic quantization (MatMulInteger) or static QLinear operators do NOT have
        // explicit TensorRT QDQ calibration graphs; attempting with_int8(true) on them forces TensorRT's
        // builder to attempt dynamic range calibration, exhausting memory (12+ GB).
        // Therefore, non-QDQ models (including CPU dynamic INT8 models like SenseVoice) run on TensorRT
        // in high-speed FP16 mixed precision, matching pre-compiled engine caches.
        let detected_precision = match inspection.quantization_kind {
            crate::engine::onnx_introspect::QuantizationKind::ExplicitQdqInt8 => {
                crate::engine::provider::ModelPrecision::Int8
            }
            crate::engine::onnx_introspect::QuantizationKind::CpuDynamicInt8
            | crate::engine::onnx_introspect::QuantizationKind::StaticQLinearInt8 => {
                crate::engine::provider::ModelPrecision::Fp16
            }
            crate::engine::onnx_introspect::QuantizationKind::Fp16 => {
                crate::engine::provider::ModelPrecision::Fp16
            }
            crate::engine::onnx_introspect::QuantizationKind::None => {
                detect_model_precision(&effective_model_path)
            }
        };
        crate::engine::memory::trim_allocator_heap();

        info!(
            model = %config.name,
            model_path = %effective_model_path.display(),
            detected_precision = %detected_precision,
            "🎯 Model precision resolved: '{}'",
            detected_precision
        );

        let mut session_opt = None;
        let mut active_provider = provider_chain::Backend::Cpu.canonical_name().to_string();
        let mut active_precision: Option<String> = None;
        let mut last_err = None;
        let mut trt_cache_retried = false;
        // Set when the TensorRT session came from the EPContext model; pool replicas reuse it.
        let mut trt_ctx_load: Option<std::path::PathBuf> = None;
        let selection = provider_chain::selection_plan(&config.providers);
        for warning in &selection.fallback_warnings {
            warn!(model = %config.name, "{warning}");
        }

        let create_base_builder = |cfg: &ModelConfig| -> Result<SessionBuilder, String> {
            let mut builder = Session::builder()
                .map_err(|e| format!("Failed to initialize session builder: {}", e))?;

            builder = builder
                .with_optimization_level(GraphOptimizationLevel::Level1)
                .map_err(|e| format!("Failed to set optimization level: {}", e))?;

            builder = builder
                .with_intra_threads(cfg.intra_threads)
                .map_err(|e| format!("Failed to set intra threads: {}", e))?;

            builder = builder
                .with_inter_threads(cfg.inter_threads)
                .map_err(|e| format!("Failed to set inter threads: {}", e))?;

            builder = builder
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .map_err(|e| format!("Failed to set intra_op allow_spinning: {}", e))?;

            builder = builder
                .with_config_entry("session.inter_op.allow_spinning", "0")
                .map_err(|e| format!("Failed to set inter_op allow_spinning: {}", e))?;

            // Disable memory pattern optimization on dynamic shapes to prevent memory leaks in BFC arena
            builder = builder
                .with_memory_pattern(cfg.enable_mem_pattern)
                .map_err(|e| format!("Failed to set memory pattern optimization: {}", e))?;

            // Allocate initializers (model weights) directly in device memory to prevent arena pollution
            builder = builder
                .with_device_allocated_initializers()
                .map_err(|e| format!("Failed to set device allocated initializers: {}", e))?;

            Ok(builder)
        };

        info!(
            model = %config.name,
            providers = ?candidate_providers,
            configured = ?config.providers,
            automatic = config.providers.iter().any(|provider| provider.eq_ignore_ascii_case("auto")),
            "execution provider selection started"
        );

        for (idx, provider_name) in candidate_providers.iter().enumerate() {
            let p_lower = provider_name.to_lowercase();
            if p_lower == "tensorrt" || p_lower == "trt" {
                let (feasible, reason) = crate::engine::provider::is_trt_compilation_feasible(
                    config,
                    Some(&effective_model_path),
                    file_len,
                );
                if !feasible {
                    let next_provider = candidate_providers.get(idx + 1);
                    if let Some(next) = next_provider {
                        let line = FallbackReason::DeviceMissing {
                            detail: reason.clone(),
                        }
                        .warning_line(&provider_chain::canonical_provider_name(next));
                        warn!(
                            model = %config.name,
                            reason = %reason,
                            fallback_to = %provider_chain::canonical_provider_name(next),
                            "{line}"
                        );
                    } else {
                        info!(
                            model = %config.name,
                            reason = %reason,
                            "⚡ TensorRT cold compilation pre-flight skipped: {}. No alternate candidate provider configured.",
                            reason
                        );
                    }
                    continue;
                }

                // TensorRT compilation: attempt with the detected model precision.
                // NOTE on Jetson UMA architecture: We do NOT attempt serial cold builds of different precisions
                // in the same process loop, because each failed TensorRT engine compilation retains workspace
                // and optimizer scratch in device memory until process exit, rapidly leading to OOM crash.
                // A failed startup build drops the builder, trims the heap, and
                // lets this load attempt continue down the provider chain.
                let target_precision = detected_precision;

                info!(
                    model = %config.name,
                    target_precision = %target_precision,
                    "Attempting TensorRT engine build with precision: '{}'...",
                    target_precision
                );

                let base_builder = match create_base_builder(config) {
                    Ok(b) => b,
                    Err(e) => {
                        last_err = Some(e);
                        continue;
                    }
                };

                let mut configured_builder = match configure_builder_for_provider_with_precision(
                    base_builder,
                    config,
                    provider_name,
                    target_precision,
                    Some(&effective_model_path),
                ) {
                    Ok(b) => b,
                    Err(e) => {
                        warn!(
                            model = %config.name,
                            precision = %target_precision,
                            error = %e,
                            "TensorRT EP setup failed with precision '{}': {}",
                            target_precision, e
                        );
                        last_err = Some(e.to_string());
                        continue;
                    }
                };

                info!(
                    model = %config.name,
                    provider = %provider_name,
                    precision = %target_precision,
                    model_path = %effective_model_path.display(),
                    "Compiling and initializing ONNX model session via TensorRT ({})...",
                    target_precision
                );

                // Spawn a background thread to log deep memory telemetry during the blocking compilation call
                let telemetry_active =
                    std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
                let telemetry_active_clone = telemetry_active.clone();
                let model_name_clone = config.name.clone();
                let telemetry_thread = std::thread::spawn(move || {
                    let mut seconds = 0;
                    while telemetry_active_clone.load(std::sync::atomic::Ordering::Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(500));
                        seconds += 1;
                        if seconds % 10 == 0 {
                            // Log every 5 seconds (10 * 500ms)
                            let snap = crate::engine::memory::get_memory_snapshot();
                            tracing::info!(
                                model = %model_name_clone,
                                rss_mb = snap.process_rss_mb,
                                system_available_mb = snap.system_available_mb,
                                system_total_mb = snap.system_total_mb,
                                "TensorRT engine compilation in progress"
                            );
                        }
                    }
                });

                let cache_dir_for_manifest = trt_cache_dir(config);
                // Capture the profiles that TensorRT is actually compiling/loading BEFORE commit_from_file
                // writes a new `.engine` file to disk (otherwise `has_cached_trt_engine` becomes true
                // before the manifest exists and falls back to the legacy 512 default).
                let applied_before_commit = applied_trt_profiles(
                    config,
                    &cache_dir_for_manifest,
                    Some(&effective_model_path),
                );
                let current_manifest = current_trt_manifest(
                    &effective_model_path,
                    &cache_dir_for_manifest,
                    &target_precision.to_string(),
                    &trt_profile_signature_from_shapes(
                        &applied_before_commit.min_shapes,
                        &applied_before_commit.opt_shapes,
                        &applied_before_commit.max_shapes,
                    ),
                );
                let ctx_path = crate::engine::provider::trt_ctx_model_path(&cache_dir_for_manifest);
                let commit_result = if current_manifest.as_ref().is_some_and(|m| {
                    crate::engine::provider::trt_cache_is_ready(&cache_dir_for_manifest, m)
                }) {
                    // ORT 1.28 never allocates execution-context memory for an EPContext
                    // engine when context memory sharing is on (enqueue fails with
                    // "setDeviceMemoryV2 should be called"), so the ctx session opts out.
                    let ctx_config = ModelConfig {
                        context_memory_sharing: false,
                        ..config.clone()
                    };
                    match create_base_builder(&ctx_config)
                        .and_then(|b| {
                            configure_builder_for_provider_with_precision(
                                b,
                                &ctx_config,
                                provider_name,
                                target_precision,
                                Some(&effective_model_path),
                            )
                            .map_err(|e| e.to_string())
                        })
                        .and_then(|mut b| b.commit_from_file(&ctx_path).map_err(|e| e.to_string()))
                    {
                        Ok(sess) => {
                            info!(model = %config.name, ctx = %ctx_path.display(), "Loaded TensorRT EPContext model (ONNX weights not parsed)");
                            trt_ctx_load = Some(ctx_path.clone());
                            Ok(sess)
                        }
                        Err(e) => {
                            warn!(model = %config.name, error = %e, "EPContext load failed; loading the full ONNX graph");
                            configured_builder.commit_from_file(&effective_model_path)
                        }
                    }
                } else {
                    configured_builder.commit_from_file(&effective_model_path)
                };

                // Stop telemetry thread
                telemetry_active.store(false, std::sync::atomic::Ordering::Relaxed);
                let _ = telemetry_thread.join();

                match commit_result {
                    Ok(sess) => {
                        info!(
                            model = %config.name,
                            provider = provider_chain::Backend::TensorRt.canonical_name(),
                            precision = %target_precision,
                            priority = idx + 1,
                            "✨ Model successfully initialized and active on provider 'TensorRT'"
                        );
                        session_opt = Some(sess);
                        active_provider = provider_chain::Backend::TensorRt
                            .canonical_name()
                            .to_string();
                        active_precision = Some(target_precision.to_string());
                        if let Some(manifest) = current_manifest {
                            if let Err(err) = write_trt_manifest(&cache_dir_for_manifest, &manifest)
                            {
                                warn!(
                                    model = %config.name,
                                    error = %err,
                                    "Failed to write TensorRT cache manifest"
                                );
                            }
                        }
                        break;
                    }
                    Err(e) => {
                        // Immediately drop builder and reclaim heap to protect Tegra unified memory
                        drop(configured_builder);
                        crate::engine::memory::trim_allocator_heap();

                        let cache_dir = trt_cache_dir(config);
                        let err_text = e.to_string();

                        // One retry per load, and only against an existing cache:
                        // - missing EP shape profile: a session-config bug, not a bad engine.
                        //   Reuse the SAME cache with complete profiles; never quarantine.
                        // - corrupt/incompatible engine: quarantine and rebuild once.
                        let retry = if trt_cache_retried || !has_cached_trt_engine(&cache_dir) {
                            None
                        } else if is_missing_trt_shape_profile_error(&err_text) {
                            Some(false)
                        } else if is_corrupt_trt_engine_error(&err_text) {
                            Some(true)
                        } else {
                            None
                        };
                        if let Some(quarantine) = retry {
                            trt_cache_retried = true;
                            if quarantine {
                                match quarantine_trt_cache(&cache_dir) {
                                    Ok(dest) => warn!(
                                        model = %config.name,
                                        quarantine = %dest.display(),
                                        error = %err_text,
                                        "⚠️ TensorRT engine deserialize failed (corrupt/incompatible cache); quarantined and recompiling once"
                                    ),
                                    Err(qerr) => warn!(
                                        model = %config.name,
                                        error = %qerr,
                                        "Failed to quarantine TensorRT cache after deserialize error"
                                    ),
                                }
                            } else {
                                warn!(
                                    model = %config.name,
                                    error = %err_text,
                                    "⚠️ TensorRT session create failed: EP options omitted a dynamic input profile; retrying SAME cache with complete profiles (engine not quarantined)"
                                );
                            }
                            let mut retry_builder =
                                match create_base_builder(config).and_then(|b| {
                                    configure_builder_for_provider_with_precision(
                                        b,
                                        config,
                                        provider_name,
                                        target_precision,
                                        Some(&effective_model_path),
                                    )
                                    .map_err(|err| err.to_string())
                                }) {
                                    Ok(builder) => builder,
                                    Err(err) => {
                                        last_err = Some(err);
                                        continue;
                                    }
                                };
                            let retry_applied = applied_trt_profiles(
                                config,
                                &cache_dir,
                                Some(&effective_model_path),
                            );
                            match retry_builder.commit_from_file(&effective_model_path) {
                                Ok(sess) => {
                                    info!(
                                        model = %config.name,
                                        precision = %target_precision,
                                        quarantined = quarantine,
                                        "✨ Model successfully initialized and active on provider 'TensorRT' (after one cache retry)"
                                    );
                                    session_opt = Some(sess);
                                    active_provider = provider_chain::Backend::TensorRt
                                        .canonical_name()
                                        .to_string();
                                    active_precision = Some(target_precision.to_string());
                                    if let Some(manifest) = current_trt_manifest(
                                        &effective_model_path,
                                        &cache_dir,
                                        &target_precision.to_string(),
                                        &trt_profile_signature_from_shapes(
                                            &retry_applied.min_shapes,
                                            &retry_applied.opt_shapes,
                                            &retry_applied.max_shapes,
                                        ),
                                    ) {
                                        let _ = write_trt_manifest(&cache_dir, &manifest);
                                    }
                                    break;
                                }
                                Err(retry_err) => {
                                    crate::engine::memory::trim_allocator_heap();
                                    last_err =
                                        Some(format!("TensorRT cache retry failed: {retry_err}"));
                                    if let Some(next) = candidate_providers.get(idx + 1) {
                                        let line = provider_chain::classify_provider_failure(
                                            &retry_err.to_string(),
                                        )
                                        .warning_line(&provider_chain::canonical_provider_name(
                                            next,
                                        ));
                                        warn!(model = %config.name, "{line}");
                                    }
                                    continue;
                                }
                            }
                        }

                        let next_provider = candidate_providers.get(idx + 1);
                        if let Some(next) = next_provider {
                            let line = provider_chain::classify_provider_failure(&err_text)
                                .warning_line(&provider_chain::canonical_provider_name(next));
                            warn!(
                                model = %config.name,
                                failed_precision = %target_precision,
                                fallback_to = %provider_chain::canonical_provider_name(next),
                                error = %e,
                                "{line}"
                            );
                        } else {
                            warn!(
                                model = %config.name,
                                failed_precision = %target_precision,
                                error = %e,
                                "⚠️ TensorRT ({}) build failed for model '{}'. Error: {}",
                                target_precision, config.name, e
                            );
                        }
                        last_err = Some(format!("TensorRT ({}) failed: {}", target_precision, e));
                        continue;
                    }
                }
            }

            // Non-TensorRT candidate providers (CUDA, CoreML, DirectML, CPU)
            let base_builder = match create_base_builder(config) {
                Ok(b) => b,
                Err(e) => {
                    last_err = Some(e);
                    continue;
                }
            };

            let mut configured_builder =
                match configure_builder_for_provider(base_builder, config, provider_name) {
                    Ok(b) => b,
                    Err(e) => {
                        warn!(
                            model = %config.name,
                            provider = %provider_name,
                            error = %e,
                            "Provider '{}' setup failed: {}. Falling back to next candidate...",
                            provider_name, e
                        );
                        last_err = Some(e.to_string());
                        continue;
                    }
                };

            info!(
                model = %config.name,
                provider = %provider_name,
                model_path = %effective_model_path.display(),
                "Compiling and initializing ONNX model session on '{}'...",
                provider_name
            );

            let commit_result = configured_builder.commit_from_file(&effective_model_path);

            match commit_result {
                Ok(sess) => {
                    info!(
                        model = %config.name,
                        provider = %provider_name,
                        priority = idx + 1,
                        "✨ Model successfully initialized and active on provider '{}'",
                        provider_chain::canonical_provider_name(provider_name)
                    );
                    session_opt = Some(sess);
                    active_provider = provider_chain::canonical_provider_name(provider_name);
                    break;
                }
                Err(e) => {
                    let next_provider = candidate_providers.get(idx + 1);
                    if let Some(next) = next_provider {
                        let line = provider_chain::classify_provider_failure(&e.to_string())
                            .warning_line(&provider_chain::canonical_provider_name(next));
                        warn!(
                            model = %config.name,
                            failed_provider = %provider_chain::canonical_provider_name(provider_name),
                            fallback_to = %provider_chain::canonical_provider_name(next),
                            error = %e,
                            "{line}"
                        );
                    } else {
                        warn!(
                            model = %config.name,
                            failed_provider = %provider_name,
                            error = %e,
                            "❌ All candidate execution providers failed to initialize for model '{}'. Final error: {}",
                            config.name, e
                        );
                    }
                    last_err = Some(format!("{} failed: {}", provider_name, e));
                }
            }
        }

        let session = session_opt.ok_or_else(|| {
            AppError::Inference(format!(
                "Failed to load model '{}' with any candidate provider {:?}. Last error: {:?}",
                config.name, candidate_providers, last_err
            ))
        })?;

        // Inspect metadata using session.inputs() and session.outputs()
        let mut inputs_metadata = Vec::new();
        for input in session.inputs() {
            let name = input.name().to_string();
            let (datatype, shape) = match input.dtype() {
                ValueType::Tensor { ty, shape, .. } => (
                    format!("{:?}", ty),
                    shape.iter().copied().collect::<Vec<i64>>(),
                ),
                _ => ("UNKNOWN".to_string(), vec![]),
            };
            inputs_metadata.push(TensorMetadata {
                name,
                datatype,
                shape,
            });
        }

        let mut outputs_metadata = Vec::new();
        for output in session.outputs() {
            let name = output.name().to_string();
            let (datatype, shape) = match output.dtype() {
                ValueType::Tensor { ty, shape, .. } => (
                    format!("{:?}", ty),
                    shape.iter().copied().collect::<Vec<i64>>(),
                ),
                _ => ("UNKNOWN".to_string(), vec![]),
            };
            outputs_metadata.push(TensorMetadata {
                name,
                datatype,
                shape,
            });
        }

        info!(
            model = %config.name,
            active_provider = %active_provider,
            inputs = ?inputs_metadata,
            outputs = ?outputs_metadata,
            "Model session loaded successfully"
        );

        // Optional tokenizer (either automatically resolved/inferred from model directory/HF cache or raw config)
        let effective_tokenizer_path = inferred_tokenizer_path
            .or_else(|| config.tokenizer_path.as_ref().map(std::path::PathBuf::from));

        let mut tokenizer = None;
        let mut vocab_table = None;

        if let Some(ref tok_path) = effective_tokenizer_path {
            if tok_path.exists() {
                let filename = tok_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_lowercase();

                if filename.ends_with(".json") {
                    match Tokenizer::from_file(tok_path) {
                        Ok(tok) => {
                            info!(
                                model = %config.name,
                                tokenizer_path = %tok_path.display(),
                                "Tokenizer loaded successfully from json"
                            );
                            tokenizer = Some(tok);
                        }
                        Err(e) => {
                            // If HuggingFace Tokenizer parser fails, try parsing as vocab.json map
                            if let Some(table) = load_vocab_json(tok_path) {
                                info!(
                                    model = %config.name,
                                    vocab_size = table.len(),
                                    vocab_path = %tok_path.display(),
                                    "Vocabulary table loaded successfully from vocab.json"
                                );
                                vocab_table = Some(table);
                            } else {
                                warn!(
                                    model = %config.name,
                                    "Failed to parse tokenizer or vocab from '{}': {}. Text/ASR endpoints may be limited.",
                                    tok_path.display(),
                                    e
                                );
                            }
                        }
                    }
                } else if filename.ends_with(".txt") {
                    if let Some(table) = load_vocab_txt(tok_path) {
                        info!(
                            model = %config.name,
                            vocab_size = table.len(),
                            vocab_path = %tok_path.display(),
                            "Vocabulary table loaded successfully from txt"
                        );
                        vocab_table = Some(table);
                    }
                }
            } else {
                warn!(
                    model = %config.name,
                    "Tokenizer/vocabulary file '{}' does not exist",
                    tok_path.display()
                );
            }
        }

        if tokenizer.is_none() && vocab_table.is_none() {
            warn!(
                model = %config.name,
                "Model session loaded without tokenizer or vocabulary table. Text generation, embeddings, reranking, and ASR decoding will require a tokenizer or vocab file."
            );
        }

        let mut sessions = vec![session];
        let pool_target = config.session_pool_size;
        if pool_target > 1 {
            info!(
                model = %config.name,
                target_size = pool_target,
                provider = %active_provider,
                "Initializing additional sessions for session pool..."
            );
            for pool_idx in 1..pool_target {
                let replica_config = ModelConfig {
                    context_memory_sharing: config.context_memory_sharing && trt_ctx_load.is_none(),
                    ..config.clone()
                };
                let builder_res = if provider_chain::is_tensorrt_name(&active_provider) {
                    create_base_builder(&replica_config).and_then(|b| {
                        configure_builder_for_provider_with_precision(
                            b,
                            &replica_config,
                            &active_provider,
                            detected_precision,
                            Some(&effective_model_path),
                        )
                        .map_err(|e| e.to_string())
                    })
                } else {
                    create_base_builder(config).and_then(|b| {
                        configure_builder_for_provider(b, config, &active_provider)
                            .map_err(|e| e.to_string())
                    })
                };

                match builder_res {
                    Ok(mut b) => match b.commit_from_file(
                        trt_ctx_load
                            .as_deref()
                            .filter(|_| provider_chain::is_tensorrt_name(&active_provider))
                            .unwrap_or(&effective_model_path),
                    ) {
                        Ok(extra_sess) => {
                            sessions.push(extra_sess);
                        }
                        Err(e) => {
                            warn!(
                                model = %config.name,
                                index = pool_idx,
                                error = %e,
                                "Failed to create extra session for pool. Capping pool at {} sessions.",
                                sessions.len()
                            );
                            break;
                        }
                    },
                    Err(e) => {
                        warn!(
                            model = %config.name,
                            index = pool_idx,
                            error = %e,
                            "Failed to configure builder for pool session {}. Capping pool at {} sessions.",
                            pool_idx, sessions.len()
                        );
                        break;
                    }
                }
            }
        }
        let pool = crate::engine::session_pool::SessionPool::from_sessions(&config.name, sessions);

        // Auto-detect n_ctx_train for OneShot models
        let mut n_ctx_train = 0;
        let model_dir = resolved_model_path
            .parent()
            .unwrap_or(std::path::Path::new("."));
        let tok_cfg = model_dir.join("tokenizer_config.json");
        if tok_cfg.exists() {
            if let Ok(c) = std::fs::read_to_string(&tok_cfg) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&c) {
                    if let Some(m) = v.get("model_max_length").and_then(|x| x.as_u64()) {
                        if m > 0 && m < 100_000_000 {
                            n_ctx_train = m as usize;
                        }
                    }
                }
            }
        }
        if n_ctx_train == 0 {
            let hf_cfg = model_dir.join("config.json");
            if hf_cfg.exists() {
                if let Ok(c) = std::fs::read_to_string(&hf_cfg) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&c) {
                        if let Some(m) = v
                            .get("max_position_embeddings")
                            .or_else(|| v.get("max_sequence_length"))
                            .and_then(|x| x.as_u64())
                        {
                            n_ctx_train = m as usize;
                        }
                    }
                }
            }
        }
        if n_ctx_train == 0 {
            for input in &inputs_metadata {
                if (input.name.contains("input_ids") || input.name.contains("tokens"))
                    && input.shape.len() == 2
                {
                    if input.shape[1] > 0 {
                        n_ctx_train = input.shape[1] as usize;
                        break;
                    }
                }
            }
        }
        if n_ctx_train == 0 {
            n_ctx_train = 512;
        }

        let n_ctx = config.effective_n_ctx().unwrap_or(n_ctx_train);
        let n_batch = config.n_batch;
        let decision_temperatures = load_decision_temperatures(model_dir);
        if decision_temperatures.is_some() {
            info!(
                model = %config.name,
                "Detected calibrated GLiClass System One model contract"
            );
        }
        let configured_contract = config
            .decision_contract
            .unwrap_or(crate::engine::task::DecisionContract::Auto);
        let d1_calibration = load_d1_calibration(model_dir);
        let is_d1 = configured_contract == crate::engine::task::DecisionContract::D1
            || (configured_contract == crate::engine::task::DecisionContract::Auto
                && decision_temperatures.is_none()
                && looks_like_d1_model(model_dir));
        let d1_lead = if is_d1 {
            detect_d1_lead(model_dir)
        } else {
            String::new()
        };
        let resolved_decision_contract = if is_d1 {
            info!(
                model = %config.name,
                d1_lead = %d1_lead,
                has_calibration = d1_calibration.is_some(),
                "Detected Liquid d1 System One model contract"
            );
            crate::engine::task::DecisionContract::D1
        } else {
            configured_contract
        };
        let mut openjev = if is_d1 {
            None
        } else {
            load_openjev_calibration(model_dir)
        };
        if !is_d1 && openjev.is_none() && decision_temperatures.is_none() {
            let has_marker_inputs = inputs_metadata.iter().any(|m| m.name == "marker_pos");
            if has_marker_inputs || config.task == Some(crate::engine::task::ModelTask::Decision) {
                openjev = Some(OpenJevCalibration {
                    max_len: 512,
                    head_max_len: 256,
                    temperature: [1.0, 1.0, 1.0],
                    temperature_by_options: HashMap::new(),
                });
                info!(
                    model = %config.name,
                    "Detected OpenJev decision model graph structure; initialized default calibration"
                );
            }
        } else if openjev.is_some() {
            info!(
                model = %config.name,
                "Detected calibrated OpenJev rl-agent System One model contract"
            );
        }

        info!(
            model = %config.name,
            n_ctx_train = n_ctx_train,
            n_ctx = n_ctx,
            n_batch = n_batch,
            "llama_init_from_model: n_ctx_train = {}, n_ctx = {}, n_batch = {}",
            n_ctx_train, n_ctx, n_batch
        );

        let semaphore_permits = config.effective_concurrency();
        let seq_tokenizer = tokenizer
            .as_ref()
            .map(|tok| build_sequence_tokenizer(tok, n_ctx));
        let rerank_chat_template = config.name.to_lowercase().contains("qwen")
            || config.path.as_ref().is_some_and(|p| {
                let dir = std::path::Path::new(p);
                let dir = if dir.is_file() {
                    dir.parent().unwrap_or(dir)
                } else {
                    dir
                };
                dir.join("chat_template.jinja").exists()
            });
        let inference_semaphore =
            std::sync::Arc::new(tokio::sync::Semaphore::new(semaphore_permits));

        let trt_profile = if provider_chain::is_tensorrt_name(&active_provider) {
            Some(trt_runtime_profile_bounds(&trt_cache_dir(config), config))
        } else {
            None
        };
        if let Some(profile) = trt_profile {
            info!(
                model = %config.name,
                max_batch = profile.max_batch,
                max_seq = profile.max_seq,
                range = %profile.range_label(),
                "TensorRT runtime profile bounds active"
            );
        }

        let tts_assets = {
            let model_dir = resolved_model_path
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."));
            let is_tts_task = config.task == Some(crate::engine::task::ModelTask::Tts)
                || crate::engine::task::detect_task_from_path(model_dir)
                    == Some(crate::engine::task::ModelTask::Tts)
                || crate::engine::task::detect_task_from_tensors(
                    &inspection.inputs,
                    &inspection.outputs,
                ) == Some(crate::engine::task::ModelTask::Tts);
            if is_tts_task {
                let vocab_chars = tokenizer.as_ref().map(|tok| {
                    tok.get_vocab(true)
                        .keys()
                        .filter_map(|k| {
                            let mut it = k.chars();
                            match (it.next(), it.next()) {
                                (Some(c), None) => Some(c),
                                _ => None,
                            }
                        })
                        .collect::<std::collections::HashSet<char>>()
                });
                Some(crate::engine::tts::TtsAssets::load_from_dir(
                    model_dir,
                    config,
                    vocab_chars,
                ))
            } else {
                None
            }
        };

        Ok(Self {
            name: config.name.clone(),
            aliases: config.alias.iter().cloned().collect(),
            pool,
            active_provider,
            precision: active_precision,
            inputs_metadata,
            outputs_metadata,
            tokenizer,
            vocab_table,
            pad_seq_len: config.pad_seq_len,
            max_batch_size: config.max_batch_size,
            inference_semaphore,
            n_ctx_train,
            n_ctx,
            n_batch,
            model_path: resolved_model_path,
            effective_onnx_path: effective_model_path,
            model_config: config.clone(),
            trt_profile,
            fallback: Mutex::new(None),
            fallback_init_lock: Mutex::new(()),
            seq_tokenizer,
            rerank_chat_template,
            primary_cost: Default::default(),
            fallback_cost: Default::default(),
            metrics: Default::default(),
            decision_temperatures,
            openjev,
            d1_calibration,
            d1_lead,
            decision_contract: resolved_decision_contract,
            tts_assets,
        })
    }

    pub async fn acquire_permit(&self) -> Result<tokio::sync::OwnedSemaphorePermit, AppError> {
        self.inference_semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| AppError::Internal(format!("Inference semaphore closed: {}", e)))
    }

    /// Lazily build the next backend after TensorRT (CUDA then CPU) for over-profile shapes.
    fn acquire_fallback_lease(&self) -> Result<FallbackLease, AppError> {
        {
            let guard = self.fallback.lock();
            if let Some(slot) = guard.as_ref() {
                return Ok(FallbackLease::acquire(std::sync::Arc::clone(slot)));
            }
        }
        // Hold init lock across the slow builder/commit so concurrent over-profile requests wait
        // and share one fallback session instead of racing to allocate duplicate GPU sessions.
        let _init_guard = self.fallback_init_lock.lock();
        {
            let guard = self.fallback.lock();
            if let Some(slot) = guard.as_ref() {
                return Ok(FallbackLease::acquire(std::sync::Arc::clone(slot)));
            }
        }
        let plan = provider_chain::selection_plan(&self.model_config.providers);
        let candidates: Vec<_> = plan
            .walk
            .into_iter()
            .filter(|b| *b != provider_chain::Backend::TensorRt)
            .collect();
        let mut last_err = String::from("no fallback provider available");
        for backend in candidates {
            let name = backend.canonical_name().to_string();
            let builder_res =
                Session::builder()
                    .map_err(|e| e.to_string())
                    .and_then(|mut builder| {
                        builder = builder
                            .with_optimization_level(GraphOptimizationLevel::Level1)
                            .map_err(|e| e.to_string())?;
                        builder = builder
                            .with_intra_threads(self.model_config.intra_threads)
                            .map_err(|e| e.to_string())?;
                        builder = builder
                            .with_inter_threads(self.model_config.inter_threads)
                            .map_err(|e| e.to_string())?;
                        builder = builder
                            .with_memory_pattern(self.model_config.enable_mem_pattern)
                            .map_err(|e| e.to_string())?;
                        configure_builder_for_provider(builder, &self.model_config, &name)
                            .map_err(|e| e.to_string())
                    });
            match builder_res {
                Ok(mut b) => match b.commit_from_file(&self.effective_onnx_path) {
                    Ok(sess) => {
                        let pool = crate::engine::session_pool::SessionPool::from_sessions(
                            format!("{}-fallback-{}", self.name, name),
                            vec![sess],
                        );
                        let slot = std::sync::Arc::new(FallbackSlot {
                            provider: name.clone(),
                            pool,
                            last_used_ms: std::sync::atomic::AtomicU64::new(
                                crate::engine::metrics::monotonic_ms(),
                            ),
                            active_uses: std::sync::atomic::AtomicUsize::new(0),
                        });
                        let lease = FallbackLease::acquire(std::sync::Arc::clone(&slot));
                        *self.fallback.lock() = Some(slot);
                        crate::engine::metrics::ModelMetrics::add(
                            &self.metrics.fallback_created,
                            1,
                        );
                        info!(
                            model = %self.name,
                            fallback = %name,
                            "Created request-time fallback session pool for over-profile shapes"
                        );
                        return Ok(lease);
                    }
                    Err(e) => {
                        last_err = format!("{name}: {e}");
                        crate::engine::memory::trim_allocator_heap();
                    }
                },
                Err(e) => {
                    last_err = format!("{name}: {e}");
                }
            }
        }
        Err(AppError::Inference(format!(
            "Failed to create TensorRT shape-fallback session for '{}': {last_err}",
            self.name
        )))
    }

    fn reset_fallback_pool(&self) {
        let dropped = self.fallback.lock().take();
        if dropped.is_some() {
            crate::engine::metrics::ModelMetrics::add(&self.metrics.fallback_released, 1);
            drop(dropped);
            crate::engine::memory::trim_allocator_heap();
        }
    }

    /// Release the idle fallback session if it has no active users and either `force` is true
    /// or its idle duration reached `fallback_idle_secs` (or `override_idle_ms`).
    pub fn evict_idle_fallback(&self, override_idle_ms: Option<u64>, force: bool) -> bool {
        let idle_limit_ms = override_idle_ms
            .unwrap_or_else(|| self.model_config.fallback_idle_secs.saturating_mul(1000));
        if !force && idle_limit_ms == 0 {
            return false;
        }
        let mut guard = self.fallback.lock();
        let should_evict = match guard.as_ref() {
            Some(slot) => {
                let active = slot.active_uses.load(std::sync::atomic::Ordering::Acquire);
                if active > 0 {
                    false
                } else if force {
                    true
                } else {
                    let last = slot.last_used_ms.load(std::sync::atomic::Ordering::Acquire);
                    crate::engine::metrics::monotonic_ms().saturating_sub(last) >= idle_limit_ms
                }
            }
            None => false,
        };
        if !should_evict {
            return false;
        }
        let dropped = guard.take();
        drop(guard);
        if let Some(slot) = dropped {
            let fb_provider = slot.provider.clone();
            drop(slot);
            crate::engine::metrics::ModelMetrics::add(&self.metrics.fallback_released, 1);
            crate::engine::memory::trim_allocator_heap();
            info!(
                model = %self.name,
                fallback = %fb_provider,
                forced = force,
                "Released idle fallback session pool"
            );
            return true;
        }
        false
    }

    pub fn fallback_active_provider(&self) -> Option<String> {
        self.fallback.lock().as_ref().map(|s| s.provider.clone())
    }

    pub fn metrics_snapshot(&self) -> crate::engine::metrics::MetricsSnapshot {
        self.metrics.snapshot()
    }

    fn is_arena_oom_error(err: &AppError) -> bool {
        let msg = err.to_string();
        msg.contains("BFCArena::AllocateRawInternal")
            || msg.contains("Available memory of")
            || msg.contains("CUDA_ERROR_OUT_OF_MEMORY")
            || msg.contains("out of memory")
    }

    fn resolve_chunk_route(
        &self,
        chunk_len: usize,
        max_seq_in_chunk: usize,
    ) -> Result<
        (
            String,
            crate::engine::session_pool::SessionPool,
            Option<TrtProfileBounds>,
            Option<FallbackLease>,
        ),
        AppError,
    > {
        if provider_chain::is_tensorrt_name(&self.active_provider) {
            if let Some(profile) = self.trt_profile {
                match provider_chain::plan_shape_route(
                    chunk_len.max(1),
                    max_seq_in_chunk.max(1),
                    &profile,
                ) {
                    ShapeRoute::TensorRt { .. } => Ok((
                        self.active_provider.clone(),
                        self.pool.clone(),
                        Some(profile),
                        None,
                    )),
                    ShapeRoute::Fallback {
                        reason,
                        actual_batch,
                        actual_seq,
                    } => {
                        let lease = self.acquire_fallback_lease()?;
                        let fb_name = lease.slot.provider.clone();
                        let fb_pool = lease.slot.pool.clone();
                        let line = provider_chain::shape_fallback_warning(
                            &fb_name,
                            &format!(
                                "actual=[{actual_batch},{actual_seq}] profile={} ({reason})",
                                profile.range_label()
                            ),
                        );
                        warn!(
                            model = %self.name,
                            target_backend = %fb_name,
                            actual_batch,
                            actual_seq,
                            profile = %profile.range_label(),
                            "{line}"
                        );
                        Ok((fb_name, fb_pool, None, Some(lease)))
                    }
                }
            } else {
                Ok((self.active_provider.clone(), self.pool.clone(), None, None))
            }
        } else {
            Ok((
                self.active_provider.clone(),
                self.pool.clone(),
                self.trt_profile,
                None,
            ))
        }
    }

    fn run_chunk_adaptive<T, F>(
        &self,
        chunk: &[&tokenizers::Encoding],
        out: &mut Vec<T>,
        run_single_chunk: &F,
        used_backend: &mut String,
        allow_singleton_retry: bool,
    ) -> Result<(), AppError>
    where
        F: Fn(
            &[&tokenizers::Encoding],
            &str,
            &crate::engine::session_pool::SessionPool,
            Option<&TrtProfileBounds>,
            &mut Vec<T>,
        ) -> Result<(), AppError>,
    {
        if chunk.is_empty() {
            return Ok(());
        }
        let dynamic_cap = self.effective_max_seq_len();
        let max_seq_in_chunk = chunk
            .iter()
            .map(|e| e.get_ids().len().min(dynamic_cap))
            .max()
            .unwrap_or(1)
            .max(1);
        let (provider, pool, profile, fallback_lease) =
            self.resolve_chunk_route(chunk.len(), max_seq_in_chunk)?;
        let is_fallback = fallback_lease.is_some();
        *used_backend = provider.clone();

        if is_fallback {
            crate::engine::metrics::ModelMetrics::add(&self.metrics.fallback_chunks, 1);
        } else {
            crate::engine::metrics::ModelMetrics::add(&self.metrics.primary_chunks, 1);
        }

        let aligned = max_seq_in_chunk.div_ceil(8) * 8;
        let padded = provider_chain::resolve_seq_pad(
            self.pad_seq_len,
            &provider,
            aligned,
            self.n_ctx,
            dynamic_cap,
            profile.as_ref(),
        );
        let cost = crate::engine::batch_plan::attention_cost(chunk.len(), padded);
        let cost_limit = if is_fallback {
            &self.fallback_cost
        } else {
            &self.primary_cost
        };

        let result = run_single_chunk(chunk, &provider, &pool, profile.as_ref(), out);
        drop(fallback_lease);

        match result {
            Ok(()) => {
                cost_limit.on_success(cost);
                Ok(())
            }
            Err(err) if Self::is_arena_oom_error(&err) => {
                crate::engine::metrics::ModelMetrics::add(&self.metrics.oom_events, 1);
                let new_limit = cost_limit.on_oom(cost);
                if is_fallback {
                    warn!(
                        model = %self.name,
                        batch = chunk.len(),
                        max_seq = max_seq_in_chunk,
                        new_cost_limit = new_limit,
                        "Arena OOM on fallback session; resetting fallback pool"
                    );
                    self.reset_fallback_pool();
                }
                if chunk.len() > 1 {
                    crate::engine::metrics::ModelMetrics::add(&self.metrics.oom_splits, 1);
                    let mid = chunk.len() / 2;
                    warn!(
                        model = %self.name,
                        batch = chunk.len(),
                        split = mid,
                        "Splitting batch after arena OOM and retrying"
                    );
                    self.run_chunk_adaptive(
                        &chunk[..mid],
                        out,
                        run_single_chunk,
                        used_backend,
                        true,
                    )?;
                    self.run_chunk_adaptive(
                        &chunk[mid..],
                        out,
                        run_single_chunk,
                        used_backend,
                        true,
                    )?;
                    Ok(())
                } else if is_fallback && allow_singleton_retry {
                    crate::engine::metrics::ModelMetrics::add(&self.metrics.oom_retries, 1);
                    warn!(
                        model = %self.name,
                        max_seq = max_seq_in_chunk,
                        "Retrying singleton chunk on a freshly rebuilt fallback session"
                    );
                    self.run_chunk_adaptive(chunk, out, run_single_chunk, used_backend, false)
                } else {
                    Err(err)
                }
            }
            Err(err) => Err(err),
        }
    }

    fn execute_encoding_chunks<T, F>(
        &self,
        all_encodings: &[tokenizers::Encoding],
        run_single_chunk: F,
    ) -> Result<(Vec<T>, String), AppError>
    where
        F: Fn(
            &[&tokenizers::Encoding],
            &str,
            &crate::engine::session_pool::SessionPool,
            Option<&TrtProfileBounds>,
            &mut Vec<T>,
        ) -> Result<(), AppError>,
    {
        if all_encodings.is_empty() {
            return Ok((Vec::new(), self.active_provider.clone()));
        }

        let max_batch_limit = self.max_batch_size.max(1);
        let is_trt = provider_chain::is_tensorrt_name(&self.active_provider);
        let primary_max_seq = if is_trt {
            self.trt_profile.map(|p| p.max_seq)
        } else {
            None
        };
        let primary_max_batch = self
            .trt_profile
            .map(|p| p.max_batch.max(1).min(max_batch_limit))
            .unwrap_or(max_batch_limit);
        let dynamic_cap = self.n_ctx.max(8);

        let lengths: Vec<usize> = all_encodings
            .iter()
            .map(|e| e.get_ids().len().min(dynamic_cap).max(1))
            .collect();

        let padded_len = |len: usize, on_primary: bool| -> usize {
            let aligned = len.div_ceil(8) * 8;
            let provider = if on_primary {
                self.active_provider.as_str()
            } else {
                "CUDA"
            };
            let profile = if on_primary {
                self.trt_profile.as_ref()
            } else {
                None
            };
            provider_chain::resolve_seq_pad(
                self.pad_seq_len,
                provider,
                aligned,
                self.n_ctx,
                dynamic_cap,
                profile,
            )
        };

        let limits = crate::engine::batch_plan::PlanLimits {
            primary_max_seq,
            primary_max_batch,
            fallback_max_batch: max_batch_limit,
            primary_cost_limit: self.primary_cost.get(),
            fallback_cost_limit: self.fallback_cost.get(),
            padded_len: &padded_len,
        };

        let planned = crate::engine::batch_plan::plan_chunks(&lengths, &limits);
        let mut slots: Vec<Option<T>> = (0..all_encodings.len()).map(|_| None).collect();
        let mut used_backend = self.active_provider.clone();
        let mut saw_fallback = false;

        for plan in planned {
            let chunk: Vec<&tokenizers::Encoding> = plan
                .indices
                .iter()
                .map(|&idx| &all_encodings[idx])
                .collect();
            let mut chunk_out = Vec::with_capacity(chunk.len());
            self.run_chunk_adaptive(
                &chunk,
                &mut chunk_out,
                &run_single_chunk,
                &mut used_backend,
                true,
            )?;
            if !plan.on_primary {
                saw_fallback = true;
            }
            if chunk_out.len() != plan.indices.len() {
                return Err(AppError::Inference(format!(
                    "Model '{}' returned {} outputs for a chunk of {} items",
                    self.name,
                    chunk_out.len(),
                    plan.indices.len()
                )));
            }
            for (orig_idx, item) in plan.indices.into_iter().zip(chunk_out) {
                slots[orig_idx] = Some(item);
            }
        }

        let ordered: Vec<T> = slots
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                v.ok_or_else(|| {
                    AppError::Inference(format!(
                        "Model '{}' missing output for item {}",
                        self.name, i
                    ))
                })
            })
            .collect::<Result<Vec<T>, _>>()?;

        let reported_backend = if saw_fallback && is_trt {
            used_backend
        } else {
            used_backend
        };
        Ok((ordered, reported_backend))
    }

    pub fn infer_raw(
        &self,
        inputs: HashMap<String, DynValue>,
    ) -> Result<HashMap<String, DynValue>, AppError> {
        self.infer_raw_with_targets(inputs, None)
    }

    pub fn infer_raw_with_targets(
        &self,
        inputs: HashMap<String, DynValue>,
        target_outputs: Option<&[&str]>,
    ) -> Result<HashMap<String, DynValue>, AppError> {
        self.infer_raw_on_pool(&self.pool, inputs, target_outputs)
    }

    fn infer_raw_on_pool(
        &self,
        pool: &crate::engine::session_pool::SessionPool,
        inputs: HashMap<String, DynValue>,
        target_outputs: Option<&[&str]>,
    ) -> Result<HashMap<String, DynValue>, AppError> {
        let mut lock = pool.acquire();

        let matching_targets: Vec<&str> = target_outputs
            .unwrap_or(&[])
            .iter()
            .copied()
            .filter(|&t| self.outputs_metadata.iter().any(|m| m.name == t))
            .collect();

        let mut run_options = ort::session::RunOptions::new()
            .map_err(|e| AppError::Inference(format!("Failed to create RunOptions: {}", e)))?;
        // Release temporary BFCArena allocations back to CUDA/OS after each forward pass.
        let _ = run_options.set("memory.enable_memory_arena_shrinkage", "cpu:0;gpu:0");

        let (run_options_selected, run_options_plain) = if !matching_targets.is_empty() {
            let mut selector = ort::session::OutputSelector::no_default();
            for t in matching_targets {
                selector = selector.with(t);
            }
            (Some(run_options.with_outputs(selector)), None)
        } else {
            (None, Some(run_options))
        };

        let mut outputs = match (run_options_selected.as_ref(), run_options_plain.as_ref()) {
            (Some(opts), _) => lock.run_with_options(inputs, opts),
            (_, Some(opts)) => lock.run_with_options(inputs, opts),
            (None, None) => unreachable!(),
        }
        .map_err(|e| {
            let err = AppError::Inference(format!(
                "Forward execution failed on model '{}': {}",
                self.name, e
            ));
            if Self::is_arena_oom_error(&err) {
                self.reset_fallback_pool();
            }
            err
        })?;

        let mut result = HashMap::new();
        for output_meta in &self.outputs_metadata {
            if let Some(val) = outputs.remove(&output_meta.name) {
                result.insert(output_meta.name.clone(), val);
            }
        }

        if result.is_empty() {
            for (name, val) in outputs {
                result.insert(name.to_string(), val);
            }
        }

        Ok(result)
    }

    /// Executes inference with zero-copy IoBinding, reducing host-device copies where supported.
    /// Transparently falls back to standard execution if IoBinding creation or binding encounters unsupported dynamic shapes.
    pub fn infer_with_io_binding(
        &self,
        inputs: HashMap<String, DynValue>,
        target_outputs: Option<&[&str]>,
    ) -> Result<HashMap<String, DynValue>, AppError> {
        let mut session = self.pool.acquire();
        let mut binding = match session.create_binding() {
            Ok(b) => b,
            Err(e) => {
                warn!(
                    model = %self.name,
                    error = %e,
                    "Failed to create IoBinding; falling back to standard session.run"
                );
                drop(session);
                return self.infer_raw_with_targets(inputs, target_outputs);
            }
        };

        for (name, val) in &inputs {
            if let Err(e) = binding.bind_input(name, val) {
                warn!(
                    model = %self.name,
                    input = %name,
                    error = %e,
                    "IoBinding bind_input failed; falling back to standard session.run"
                );
                drop(session);
                return self.infer_raw_with_targets(inputs, target_outputs);
            }
        }

        let targets: Vec<String> = if let Some(req_targets) = target_outputs {
            req_targets
                .iter()
                .filter(|&t| self.outputs_metadata.iter().any(|m| &m.name == t))
                .map(|t| t.to_string())
                .collect()
        } else {
            self.outputs_metadata
                .iter()
                .map(|m| m.name.clone())
                .collect()
        };

        let mem_info = match ort::memory::MemoryInfo::new(
            ort::memory::AllocationDevice::CPU,
            0,
            ort::memory::AllocatorType::Device,
            ort::memory::MemoryType::Default,
        ) {
            Ok(m) => m,
            Err(e) => {
                warn!(
                    model = %self.name,
                    error = %e,
                    "Failed to allocate MemoryInfo for IoBinding; falling back to standard session.run"
                );
                drop(session);
                return self.infer_raw_with_targets(inputs, target_outputs);
            }
        };

        for target in &targets {
            if let Err(e) = binding.bind_output_to_device(target, &mem_info) {
                warn!(
                    model = %self.name,
                    target = %target,
                    error = %e,
                    "IoBinding bind_output_to_device failed; falling back to standard session.run"
                );
                drop(session);
                return self.infer_raw_with_targets(inputs, target_outputs);
            }
        }

        let (results, run_err) = {
            match session.run_binding(&binding) {
                Ok(mut bound_outputs) => {
                    let mut results = HashMap::new();
                    for target in targets {
                        if let Some(val) = bound_outputs.remove(&target) {
                            results.insert(target, val);
                        }
                    }
                    (Some(results), None)
                }
                Err(e) => (None, Some(e)),
            }
        };

        drop(binding);
        drop(session);

        if let Some(results) = results {
            return Ok(results);
        }

        let run_error = run_err.unwrap();
        warn!(
            model = %self.name,
            error = %run_error,
            "IoBinding run_binding failed; falling back to standard session.run"
        );
        self.infer_raw_with_targets(inputs, target_outputs)
    }

    fn prepare_transformer_inputs(
        &self,
        batch_size: usize,
        effective_seq_len: usize,
        input_ids: Vec<i64>,
        attention_mask: Vec<i64>,
    ) -> Result<HashMap<String, ort::value::DynValue>, AppError> {
        let mut input_map = HashMap::new();

        // 1. input_ids with type matching
        let ids_datatype = self
            .inputs_metadata
            .iter()
            .find(|m| m.name == "input_ids")
            .map(|m| m.datatype.to_uppercase())
            .unwrap_or_else(|| "INT64".to_string());

        if ids_datatype.contains("INT32") || ids_datatype.contains("I32") {
            let ids_i32: Vec<i32> = input_ids.iter().map(|&x| x as i32).collect();
            let val =
                Tensor::from_array(([batch_size, effective_seq_len], ids_i32.into_boxed_slice()))
                    .map_err(|e| AppError::Inference(e.to_string()))?;
            input_map.insert("input_ids".to_string(), val.into_dyn());
        } else {
            let val = Tensor::from_array((
                [batch_size, effective_seq_len],
                input_ids.into_boxed_slice(),
            ))
            .map_err(|e| AppError::Inference(e.to_string()))?;
            input_map.insert("input_ids".to_string(), val.into_dyn());
        }

        // 2. attention_mask with type matching (Int64, Int32, Bool, Float32)
        let mask_datatype = self
            .inputs_metadata
            .iter()
            .find(|m| m.name == "attention_mask")
            .map(|m| m.datatype.to_uppercase())
            .unwrap_or_else(|| "INT64".to_string());

        if mask_datatype.contains("INT32") || mask_datatype.contains("I32") {
            let mask_i32: Vec<i32> = attention_mask.iter().map(|&x| x as i32).collect();
            let val =
                Tensor::from_array(([batch_size, effective_seq_len], mask_i32.into_boxed_slice()))
                    .map_err(|e| AppError::Inference(e.to_string()))?;
            input_map.insert("attention_mask".to_string(), val.into_dyn());
        } else if mask_datatype.contains("BOOL") {
            let mask_bool: Vec<bool> = attention_mask.iter().map(|&x| x != 0).collect();
            let val = Tensor::from_array((
                [batch_size, effective_seq_len],
                mask_bool.into_boxed_slice(),
            ))
            .map_err(|e| AppError::Inference(e.to_string()))?;
            input_map.insert("attention_mask".to_string(), val.into_dyn());
        } else if mask_datatype.contains("FLOAT") || mask_datatype.contains("FP32") {
            let mask_f32: Vec<f32> = attention_mask.iter().map(|&x| x as f32).collect();
            let val =
                Tensor::from_array(([batch_size, effective_seq_len], mask_f32.into_boxed_slice()))
                    .map_err(|e| AppError::Inference(e.to_string()))?;
            input_map.insert("attention_mask".to_string(), val.into_dyn());
        } else {
            let val = Tensor::from_array((
                [batch_size, effective_seq_len],
                attention_mask.into_boxed_slice(),
            ))
            .map_err(|e| AppError::Inference(e.to_string()))?;
            input_map.insert("attention_mask".to_string(), val.into_dyn());
        }

        // 3. Automatically supply additional standard inputs if required by the ONNX model graph
        for meta in &self.inputs_metadata {
            if meta.name == "position_ids" && !input_map.contains_key("position_ids") {
                let dt = meta.datatype.to_uppercase();
                if dt.contains("INT32") || dt.contains("I32") {
                    let mut pos_ids = Vec::with_capacity(batch_size * effective_seq_len);
                    for _ in 0..batch_size {
                        for i in 0..effective_seq_len {
                            pos_ids.push(i as i32);
                        }
                    }
                    let val = Tensor::from_array((
                        [batch_size, effective_seq_len],
                        pos_ids.into_boxed_slice(),
                    ))
                    .map_err(|e| AppError::Inference(e.to_string()))?;
                    input_map.insert("position_ids".to_string(), val.into_dyn());
                } else {
                    let mut pos_ids = Vec::with_capacity(batch_size * effective_seq_len);
                    for _ in 0..batch_size {
                        for i in 0..effective_seq_len {
                            pos_ids.push(i as i64);
                        }
                    }
                    let val = Tensor::from_array((
                        [batch_size, effective_seq_len],
                        pos_ids.into_boxed_slice(),
                    ))
                    .map_err(|e| AppError::Inference(e.to_string()))?;
                    input_map.insert("position_ids".to_string(), val.into_dyn());
                }
            } else if meta.name == "token_type_ids" && !input_map.contains_key("token_type_ids") {
                let dt = meta.datatype.to_uppercase();
                if dt.contains("INT32") || dt.contains("I32") {
                    let type_ids = vec![0i32; batch_size * effective_seq_len];
                    let val = Tensor::from_array((
                        [batch_size, effective_seq_len],
                        type_ids.into_boxed_slice(),
                    ))
                    .map_err(|e| AppError::Inference(e.to_string()))?;
                    input_map.insert("token_type_ids".to_string(), val.into_dyn());
                } else {
                    let type_ids = vec![0i64; batch_size * effective_seq_len];
                    let val = Tensor::from_array((
                        [batch_size, effective_seq_len],
                        type_ids.into_boxed_slice(),
                    ))
                    .map_err(|e| AppError::Inference(e.to_string()))?;
                    input_map.insert("token_type_ids".to_string(), val.into_dyn());
                }
            } else if meta.name == "marker_pos" && !input_map.contains_key("marker_pos") {
                let pos_count = if meta.shape.len() > 1 && meta.shape[1] > 0 {
                    meta.shape[1] as usize
                } else {
                    2
                };
                let marker_pos = vec![0i64; batch_size * pos_count];
                let val =
                    Tensor::from_array(([batch_size, pos_count], marker_pos.into_boxed_slice()))
                        .map_err(|e| AppError::Inference(e.to_string()))?;
                input_map.insert("marker_pos".to_string(), val.into_dyn());
            } else if meta.name == "marker_mask" && !input_map.contains_key("marker_mask") {
                let mask_count = if meta.shape.len() > 1 && meta.shape[1] > 0 {
                    meta.shape[1] as usize
                } else {
                    2
                };
                let marker_mask = vec![true; batch_size * mask_count];
                let val =
                    Tensor::from_array(([batch_size, mask_count], marker_mask.into_boxed_slice()))
                        .map_err(|e| AppError::Inference(e.to_string()))?;
                input_map.insert("marker_mask".to_string(), val.into_dyn());
            } else if meta.name == "qtype" && !input_map.contains_key("qtype") {
                let qtypes = vec![0i64; batch_size];
                let val = Tensor::from_array(([batch_size], qtypes.into_boxed_slice()))
                    .map_err(|e| AppError::Inference(e.to_string()))?;
                input_map.insert("qtype".to_string(), val.into_dyn());
            }
        }

        Ok(input_map)
    }

    /// Effective per-item sequence cap (honoring explicit `pad_seq_len` or `n_ctx`).
    pub fn effective_max_seq_len(&self) -> usize {
        self.pad_seq_len
            .map(|p| p.min(self.n_ctx.max(8)))
            .unwrap_or(self.n_ctx)
            .max(8)
    }

    /// Enforce truncation policy on raw tokenized encodings.
    /// Returns `(executed_tokens, truncated_item_count)` or `Err(AppError::InvalidInput)`
    /// when `truncate` is false and any item exceeds `effective_max_seq_len()`.
    pub fn apply_truncation_policy(
        &self,
        encodings: &[tokenizers::Encoding],
        truncate: Option<bool>,
    ) -> Result<(usize, usize), AppError> {
        let should_truncate = truncate.unwrap_or(self.model_config.truncate);
        let max_len = self.effective_max_seq_len();
        let mut executed_tokens = 0usize;
        let mut truncated_items = 0usize;

        for (idx, enc) in encodings.iter().enumerate() {
            let raw_len = enc.get_ids().len();
            if raw_len > max_len {
                if !should_truncate {
                    crate::engine::metrics::ModelMetrics::add(&self.metrics.rejected_too_long, 1);
                    return Err(AppError::InvalidInput(format!(
                        "Input item {} has {} tokens, exceeding model '{}' context limit of {} (set truncate=true to truncate)",
                        idx, raw_len, self.name, max_len
                    )));
                }
                truncated_items += 1;
                executed_tokens += max_len;
            } else {
                executed_tokens += raw_len;
            }
        }

        if truncated_items > 0 {
            crate::engine::metrics::ModelMetrics::add(
                &self.metrics.truncated_items,
                truncated_items as u64,
            );
        }
        Ok((executed_tokens, truncated_items))
    }

    pub fn tokenize_embed_texts(
        &self,
        texts: Vec<String>,
        truncate: Option<bool>,
    ) -> Result<(Vec<tokenizers::Encoding>, usize, usize), AppError> {
        let tokenizer = self
            .seq_tokenizer
            .as_ref()
            .or(self.tokenizer.as_ref())
            .ok_or_else(|| {
                AppError::Tokenizer(format!(
                    "Model '{}' does not have a configured tokenizer for embedding",
                    self.name
                ))
            })?;
        if texts.is_empty() {
            return Ok((vec![], 0, 0));
        }
        let encodings = tokenizer
            .encode_batch(texts, true)
            .map_err(|e| AppError::Tokenizer(format!("Tokenization error: {}", e)))?;
        let (executed_tokens, truncated_items) =
            self.apply_truncation_policy(&encodings, truncate)?;
        Ok((encodings, executed_tokens, truncated_items))
    }

    pub fn embed_encodings(
        &self,
        all_encodings: &[tokenizers::Encoding],
    ) -> Result<(Vec<Vec<f32>>, String), AppError> {
        if all_encodings.is_empty() {
            return Ok((vec![], self.active_provider.clone()));
        }
        crate::engine::metrics::ModelMetrics::add(&self.metrics.items, all_encodings.len() as u64);
        let dynamic_cap = self.effective_max_seq_len();
        let executed_tokens: usize = all_encodings
            .iter()
            .map(|e| e.get_ids().len().min(dynamic_cap))
            .sum();
        crate::engine::metrics::ModelMetrics::add(&self.metrics.tokens, executed_tokens as u64);

        self.execute_encoding_chunks(
            all_encodings,
            |chunk, provider, pool, profile, embeddings_out| {
                let batch_size = chunk.len();
                if batch_size == 0 {
                    return Ok(());
                }

                let max_len_in_chunk = chunk
                    .iter()
                    .map(|e| e.get_ids().len().min(dynamic_cap))
                    .max()
                    .unwrap_or(1);
                let aligned_len = max_len_in_chunk.div_ceil(8) * 8;
                let effective_seq_len = provider_chain::resolve_seq_pad(
                    self.pad_seq_len,
                    provider,
                    aligned_len,
                    self.n_ctx,
                    dynamic_cap,
                    profile,
                );

                let mut input_ids = Vec::with_capacity(batch_size * effective_seq_len);
                let mut attention_mask = Vec::with_capacity(batch_size * effective_seq_len);

                for enc in chunk {
                    let ids = enc.get_ids();
                    let mask = enc.get_attention_mask();
                    for &id in ids.iter().take(effective_seq_len) {
                        input_ids.push(id as i64);
                    }
                    for _ in ids.len()..effective_seq_len {
                        input_ids.push(0);
                    }
                    for &m in mask.iter().take(effective_seq_len) {
                        attention_mask.push(m as i64);
                    }
                    for _ in mask.len()..effective_seq_len {
                        attention_mask.push(0);
                    }
                }

                let input_map = self.prepare_transformer_inputs(
                    batch_size,
                    effective_seq_len,
                    input_ids,
                    attention_mask,
                )?;

                let raw_outputs = self.infer_raw_on_pool(
                    pool,
                    input_map,
                    Some(&["sentence_embedding", "last_hidden_state"]),
                )?;

                let output_val = raw_outputs
                    .get("sentence_embedding")
                    .or_else(|| raw_outputs.get("last_hidden_state"))
                    .or_else(|| raw_outputs.values().next())
                    .ok_or_else(|| {
                        AppError::Inference("Model produced no output tensors".to_string())
                    })?;

                let (shape, data): (Vec<i64>, Vec<f32>) =
                    if let Ok((s, d)) = output_val.try_extract_tensor::<f32>() {
                        (s.to_vec(), d.to_vec())
                    } else if let Ok((s, d)) = output_val.try_extract_tensor::<f16>() {
                        (s.to_vec(), d.iter().map(|&x| x.to_f32()).collect())
                    } else {
                        return Err(AppError::Inference(
                            "Failed to extract float or float16 tensor for embedding".to_string(),
                        ));
                    };

                if shape.len() == 3 {
                    let out_batch = shape[0] as usize;
                    let out_seq_len = shape[1] as usize;
                    let hidden_dim = shape[2] as usize;

                    if out_seq_len == 1 {
                        for b in 0..batch_size.min(out_batch) {
                            let offset = b * hidden_dim;
                            if offset + hidden_dim <= data.len() {
                                let mut row = data[offset..offset + hidden_dim].to_vec();
                                let norm: f32 = row.iter().map(|&x| x * x).sum::<f32>().sqrt();
                                if norm > 0.0 {
                                    for x in &mut row {
                                        *x /= norm;
                                    }
                                }
                                embeddings_out.push(row);
                            }
                        }
                    } else {
                        for b in 0..batch_size.min(out_batch) {
                            let mut pooled = vec![0.0f32; hidden_dim];
                            let mut valid_tokens = 0.0f32;
                            let token_count = effective_seq_len.min(out_seq_len);

                            for s in 0..token_count {
                                let mask =
                                    chunk[b].get_attention_mask().get(s).copied().unwrap_or(0)
                                        as f32;
                                if mask > 0.0 {
                                    valid_tokens += 1.0;
                                    let offset = (b * out_seq_len + s) * hidden_dim;
                                    if offset + hidden_dim <= data.len() {
                                        for h in 0..hidden_dim {
                                            pooled[h] += data[offset + h];
                                        }
                                    }
                                }
                            }

                            if valid_tokens > 0.0 {
                                for h in 0..hidden_dim {
                                    pooled[h] /= valid_tokens;
                                }
                            }

                            let norm: f32 = pooled.iter().map(|&x| x * x).sum::<f32>().sqrt();
                            if norm > 0.0 {
                                for h in 0..hidden_dim {
                                    pooled[h] /= norm;
                                }
                            }

                            embeddings_out.push(pooled);
                        }
                    }
                } else if shape.len() == 2 {
                    let out_batch = shape[0] as usize;
                    let hidden_dim = shape[1] as usize;
                    for b in 0..batch_size.min(out_batch) {
                        let offset = b * hidden_dim;
                        if offset + hidden_dim <= data.len() {
                            let mut row = data[offset..offset + hidden_dim].to_vec();
                            let norm: f32 = row.iter().map(|&x| x * x).sum::<f32>().sqrt();
                            if norm > 0.0 {
                                for x in &mut row {
                                    *x /= norm;
                                }
                            }
                            embeddings_out.push(row);
                        }
                    }
                } else {
                    return Err(AppError::Inference(format!(
                        "Unexpected embedding output shape: {:?}",
                        shape
                    )));
                }

                Ok(())
            },
        )
    }

    /// Returns `(embeddings, prompt_tokens, backend_that_ran)`.
    pub fn embed_texts(
        &self,
        texts: Vec<String>,
    ) -> Result<(Vec<Vec<f32>>, usize, String), AppError> {
        let (embeddings, tokens, backend, _) = self.embed_texts_with_options(texts, None)?;
        Ok((embeddings, tokens, backend))
    }

    /// Returns `(embeddings, prompt_tokens, backend_that_ran, truncated_items)`.
    pub fn embed_texts_with_options(
        &self,
        texts: Vec<String>,
        truncate: Option<bool>,
    ) -> Result<(Vec<Vec<f32>>, usize, String, usize), AppError> {
        crate::engine::metrics::ModelMetrics::add(&self.metrics.requests, 1);
        let (all_encodings, total_prompt_tokens, truncated_items) =
            self.tokenize_embed_texts(texts, truncate)?;
        let (all_embeddings, run_provider) = self.embed_encodings(&all_encodings)?;
        Ok((
            all_embeddings,
            total_prompt_tokens,
            run_provider,
            truncated_items,
        ))
    }

    pub fn tokenize_rerank_documents(
        &self,
        query: &str,
        documents: &[String],
        truncate: Option<bool>,
    ) -> Result<(Vec<tokenizers::Encoding>, usize, usize), AppError> {
        let tokenizer = self
            .seq_tokenizer
            .as_ref()
            .or(self.tokenizer.as_ref())
            .ok_or_else(|| {
                AppError::Tokenizer(format!(
                    "Model '{}' does not have a configured tokenizer for reranking",
                    self.name
                ))
            })?;
        if documents.is_empty() {
            return Ok((vec![], 0, 0));
        }

        let all_encodings = if self.rerank_chat_template {
            let prompts: Vec<String> = documents
                .iter()
                .map(|doc| {
                    format!(
                        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {}\n<Document>: {}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                        query, doc
                    )
                })
                .collect();
            tokenizer
                .encode_batch(prompts, true)
                .map_err(|e| AppError::Tokenizer(format!("Tokenization error in rerank: {}", e)))?
        } else {
            let pairs: Vec<(String, String)> = documents
                .iter()
                .map(|doc| (query.to_string(), doc.clone()))
                .collect();
            tokenizer
                .encode_batch(pairs, true)
                .map_err(|e| AppError::Tokenizer(format!("Tokenization error in rerank: {}", e)))?
        };
        let (executed_tokens, truncated_items) =
            self.apply_truncation_policy(&all_encodings, truncate)?;
        Ok((all_encodings, executed_tokens, truncated_items))
    }

    pub fn rerank_encodings(
        &self,
        all_encodings: &[tokenizers::Encoding],
    ) -> Result<(Vec<f32>, String), AppError> {
        if all_encodings.is_empty() {
            return Ok((vec![], self.active_provider.clone()));
        }
        crate::engine::metrics::ModelMetrics::add(&self.metrics.items, all_encodings.len() as u64);
        let dynamic_cap = self.effective_max_seq_len();
        let executed_tokens: usize = all_encodings
            .iter()
            .map(|e| e.get_ids().len().min(dynamic_cap))
            .sum();
        crate::engine::metrics::ModelMetrics::add(&self.metrics.tokens, executed_tokens as u64);

        self.execute_encoding_chunks(
            all_encodings,
            |chunk, provider, pool, profile, scores_out| {
                let batch_size = chunk.len();
                if batch_size == 0 {
                    return Ok(());
                }

                let max_len_in_chunk = chunk
                    .iter()
                    .map(|e| e.get_ids().len().min(dynamic_cap))
                    .max()
                    .unwrap_or(1);
                let aligned_len = max_len_in_chunk.div_ceil(8) * 8;
                let effective_seq_len = provider_chain::resolve_seq_pad(
                    self.pad_seq_len,
                    provider,
                    aligned_len,
                    self.n_ctx,
                    dynamic_cap,
                    profile,
                );

                let mut input_ids = Vec::with_capacity(batch_size * effective_seq_len);
                let mut attention_mask = Vec::with_capacity(batch_size * effective_seq_len);

                for enc in chunk {
                    let ids = enc.get_ids();
                    let mask = enc.get_attention_mask();
                    for &id in ids.iter().take(effective_seq_len) {
                        input_ids.push(id as i64);
                    }
                    for _ in ids.len()..effective_seq_len {
                        input_ids.push(0);
                    }
                    for &m in mask.iter().take(effective_seq_len) {
                        attention_mask.push(m as i64);
                    }
                    for _ in mask.len()..effective_seq_len {
                        attention_mask.push(0);
                    }
                }

                let input_map = self.prepare_transformer_inputs(
                    batch_size,
                    effective_seq_len,
                    input_ids,
                    attention_mask,
                )?;

                let raw_outputs = self.infer_raw_on_pool(pool, input_map, Some(&["logits"]))?;
                let output_val = raw_outputs
                    .get("logits")
                    .or_else(|| raw_outputs.values().next())
                    .ok_or_else(|| {
                        AppError::Inference("Model produced no output tensors".to_string())
                    })?;

                let data: Vec<f32> = if let Ok((_shape, d)) = output_val.try_extract_tensor::<f32>()
                {
                    d.to_vec()
                } else if let Ok((_shape, d)) = output_val.try_extract_tensor::<f16>() {
                    d.iter().map(|&x| x.to_f32()).collect()
                } else {
                    return Err(AppError::Inference(
                        "Failed to extract float or float16 scores for reranker".to_string(),
                    ));
                };

                let is_already_probability = self.outputs_metadata.iter().any(|m| {
                    m.name == "relevance_score" || m.name == "probabilities" || m.name == "scores"
                });

                for &val in data.iter().take(batch_size) {
                    let score = if is_already_probability {
                        val.clamp(0.0, 1.0)
                    } else {
                        1.0 / (1.0 + (-val).exp())
                    };
                    scores_out.push(score);
                }

                Ok(())
            },
        )
    }

    /// Returns `(scores, prompt_tokens, backend_that_ran)`.
    pub fn rerank_documents(
        &self,
        query: &str,
        documents: &[String],
    ) -> Result<(Vec<f32>, usize, String), AppError> {
        let (scores, tokens, backend, _) =
            self.rerank_documents_with_options(query, documents, None)?;
        Ok((scores, tokens, backend))
    }

    /// Returns `(scores, prompt_tokens, backend_that_ran, truncated_items)`.
    pub fn rerank_documents_with_options(
        &self,
        query: &str,
        documents: &[String],
        truncate: Option<bool>,
    ) -> Result<(Vec<f32>, usize, String, usize), AppError> {
        crate::engine::metrics::ModelMetrics::add(&self.metrics.requests, 1);
        let (all_encodings, total_prompt_tokens, truncated_items) =
            self.tokenize_rerank_documents(query, documents, truncate)?;
        let (all_scores, run_provider) = self.rerank_encodings(&all_encodings)?;
        Ok((
            all_scores,
            total_prompt_tokens,
            run_provider,
            truncated_items,
        ))
    }

    pub fn supports_system_one(&self) -> bool {
        (self.decision_temperatures.is_some()
            || self.openjev.is_some()
            || self.decision_contract == crate::engine::task::DecisionContract::CandidateLogits
            || self.decision_contract == crate::engine::task::DecisionContract::D1)
            && self.tokenizer.is_some()
            && self
                .outputs_metadata
                .iter()
                .any(|output| output.name == "logits")
    }

    /// The configured one-shot decision protocol. `Auto` preserves the
    /// legacy companion-file/graph-signature detection behavior.
    pub fn decision_contract(&self) -> crate::engine::task::DecisionContract {
        self.decision_contract
    }

    pub fn uses_d1_contract(&self) -> bool {
        self.decision_contract == crate::engine::task::DecisionContract::D1
    }

    pub fn uses_openjev_contract(&self) -> bool {
        self.openjev.is_some()
    }

    pub fn system_one(
        &self,
        questions: Vec<crate::protocol::system_one::PreparedQuestion>,
    ) -> Result<
        (
            std::collections::BTreeMap<String, crate::protocol::system_one::SystemOneAnswer>,
            usize,
        ),
        AppError,
    > {
        if !self.supports_system_one() {
            return Err(AppError::Unprocessable(format!(
                "Model '{}' does not expose the calibrated GLiClass System One contract (use \
                 system_one_openjev for the OpenJev rl-agent contract)",
                self.name
            )));
        }
        let tokenizer = self.tokenizer.as_ref().expect("checked above");
        let default_temperatures = DecisionTemperatures {
            default: 1.0,
            per_candidate_count: HashMap::new(),
        };
        let temperatures = self
            .decision_temperatures
            .as_ref()
            .unwrap_or(&default_temperatures);
        let mut answers = std::collections::BTreeMap::new();
        let mut total_tokens = 0;

        for chunk in questions.chunks(self.max_batch_size.max(1)) {
            let prompts: Vec<String> = chunk
                .iter()
                .map(|question| question.prompt.clone())
                .collect();
            let encodings = tokenizer.encode_batch(prompts, true).map_err(|error| {
                AppError::Tokenizer(format!("System One tokenization failed: {error}"))
            })?;
            if let Some(length) = encodings
                .iter()
                .map(|encoding| encoding.get_ids().len())
                .find(|length| *length > 512)
            {
                return Err(AppError::Unprocessable(format!(
                    "System One input is {length} tokens; this local GLiClass model supports at most 512 tokens per question"
                )));
            }
            total_tokens += encodings
                .iter()
                .map(|encoding| encoding.get_ids().len())
                .sum::<usize>();

            let batch_size = encodings.len();
            let max_length = encodings
                .iter()
                .map(|encoding| encoding.get_ids().len())
                .max()
                .unwrap_or(1)
                .min(512)
                .max(1);
            let mut input_ids = Vec::with_capacity(batch_size * max_length);
            let mut attention_mask = Vec::with_capacity(batch_size * max_length);
            for encoding in &encodings {
                input_ids.extend(
                    encoding
                        .get_ids()
                        .iter()
                        .take(max_length)
                        .map(|id| *id as i64),
                );
                input_ids.resize(
                    input_ids.len() + max_length.saturating_sub(encoding.get_ids().len()),
                    0,
                );
                attention_mask.extend(
                    encoding
                        .get_attention_mask()
                        .iter()
                        .take(max_length)
                        .map(|mask| *mask as i64),
                );
                attention_mask.resize(
                    attention_mask.len()
                        + max_length.saturating_sub(encoding.get_attention_mask().len()),
                    0,
                );
            }

            let inputs =
                self.prepare_transformer_inputs(batch_size, max_length, input_ids, attention_mask)?;
            let outputs = self.infer_raw_with_targets(inputs, Some(&["logits"]))?;
            let output = outputs
                .get("logits")
                .or_else(|| outputs.values().next())
                .ok_or_else(|| {
                    AppError::Inference("System One model produced no logits".to_string())
                })?;
            let (shape, logits): (Vec<i64>, Vec<f32>) =
                if let Ok((shape, values)) = output.try_extract_tensor::<f32>() {
                    (shape.to_vec(), values.to_vec())
                } else if let Ok((shape, values)) = output.try_extract_tensor::<f16>() {
                    (
                        shape.to_vec(),
                        values.iter().map(|value| value.to_f32()).collect(),
                    )
                } else {
                    return Err(AppError::Inference(
                        "System One logits must be FP32 or FP16".to_string(),
                    ));
                };
            if shape.len() != 2 || shape[0] as usize != batch_size {
                return Err(AppError::Inference(format!(
                    "Unexpected System One logits shape: {shape:?}"
                )));
            }
            let stride = shape[1] as usize;
            for (index, question) in chunk.iter().enumerate() {
                let start = index * stride;
                let end = start + stride;
                let temperature = temperatures
                    .per_candidate_count
                    .get(&question.candidate_ids.len())
                    .copied()
                    .unwrap_or(temperatures.default);
                let answer = crate::protocol::system_one::answer_question(
                    question,
                    &logits[start..end],
                    temperature,
                )?;
                answers.insert(question.id.clone(), answer);
            }
        }

        Ok((answers, total_tokens))
    }

    /// Executes Liquid d1's text-only one-shot contract. The ONNX graph
    /// returns vocabulary logits at the answer slot; this method performs the
    /// model-independent token readout and maps it to the public response.
    pub fn system_one_d1(
        &self,
        state: &serde_json::Value,
        questions: &std::collections::BTreeMap<
            String,
            crate::protocol::system_one::SystemOneQuestion,
        >,
    ) -> Result<
        (
            std::collections::BTreeMap<String, crate::protocol::system_one::SystemOneAnswer>,
            usize,
        ),
        AppError,
    > {
        use crate::protocol::system_one as s1;
        let tokenizer = self.tokenizer.as_ref().ok_or_else(|| {
            AppError::Tokenizer(format!("Model '{}' has no tokenizer for d1", self.name))
        })?;
        let bos = tokenizer
            .token_to_id("<|startoftext|>")
            .map(|_| "<|startoftext|>")
            .unwrap_or("");
        let output_name = self
            .outputs_metadata
            .iter()
            .find(|output| output.name == "logits")
            .map(|output| output.name.as_str())
            .unwrap_or_else(|| self.outputs_metadata[0].name.as_str());
        let mut answers = std::collections::BTreeMap::new();
        let mut total_tokens = 0usize;

        for (id, question) in questions {
            let aliases = s1::d1_aliases(question);
            let prompt = s1::d1_prompt_with_lead(state, question, &aliases, bos, &self.d1_lead);
            let encoding = tokenizer
                .encode(prompt, false)
                .map_err(|error| AppError::Tokenizer(format!("d1 tokenization failed: {error}")))?;
            let ids: Vec<i64> = encoding.get_ids().iter().map(|id| *id as i64).collect();
            if ids.is_empty() {
                return Err(AppError::Unprocessable(format!(
                    "questions.{id} produced an empty d1 prompt"
                )));
            }
            let seq_len = ids.len();
            total_tokens += seq_len;

            let build_1d_int_tensor = |name: &str, data: Vec<i64>| -> Result<DynValue, AppError> {
                let is_i32 = self
                    .inputs_metadata
                    .iter()
                    .find(|input| input.name == name)
                    .map(|input| input.datatype.to_ascii_uppercase().contains("INT32"))
                    .unwrap_or(false);
                if is_i32 {
                    Tensor::from_array((
                        [1usize, seq_len],
                        data.into_iter()
                            .map(|v| v as i32)
                            .collect::<Vec<_>>()
                            .into_boxed_slice(),
                    ))
                    .map_err(|e| AppError::Inference(e.to_string()))
                    .map(|t| t.into_dyn())
                } else {
                    Tensor::from_array(([1usize, seq_len], data.into_boxed_slice()))
                        .map_err(|e| AppError::Inference(e.to_string()))
                        .map(|t| t.into_dyn())
                }
            };

            let mut inputs = HashMap::new();
            inputs.insert(
                "input_ids".to_string(),
                build_1d_int_tensor("input_ids", ids)?,
            );
            if self
                .inputs_metadata
                .iter()
                .any(|input| input.name == "attention_mask")
            {
                inputs.insert(
                    "attention_mask".to_string(),
                    build_1d_int_tensor("attention_mask", vec![1i64; seq_len])?,
                );
            }

            let (_, run_pool, _, fallback_lease) = self.resolve_chunk_route(1, seq_len.max(1))?;
            let is_fallback = fallback_lease.is_some();

            let outputs = match self.infer_raw_on_pool(&run_pool, inputs, Some(&[output_name])) {
                Ok(out) => {
                    drop(fallback_lease);
                    out
                }
                Err(err) => {
                    drop(fallback_lease);
                    if is_fallback && Self::is_arena_oom_error(&err) {
                        self.reset_fallback_pool();
                    }
                    return Err(err);
                }
            };
            let output = outputs
                .get(output_name)
                .or_else(|| outputs.values().next())
                .ok_or_else(|| AppError::Inference("d1 produced no logits".to_string()))?;
            let token_ids = |texts: &[String]| -> Result<Vec<u32>, AppError> {
                let mut seen = std::collections::HashSet::new();
                texts.iter().try_fold(Vec::new(), |mut out, text| {
                    let encoded = tokenizer.encode(text.as_str(), false).map_err(|error| {
                        AppError::Tokenizer(format!("d1 readout tokenization failed: {error}"))
                    })?;
                    if encoded.get_ids().len() == 1 {
                        let tid = encoded.get_ids()[0];
                        if seen.insert(tid) {
                            out.push(tid);
                        }
                    }
                    Ok(out)
                })
            };
            // `answer_question_openjev` reads `probabilities[1]` as `P(true)` for Noul,
            // so place negative forms at index 0 and positive forms at index 1.
            let groups: Vec<Vec<u32>> = match question {
                s1::SystemOneQuestion::Noul { .. } => vec![
                    token_ids(&["no".into(), "No".into(), "NO".into()])?,
                    token_ids(&["yes".into(), "Yes".into(), "YES".into()])?,
                ],
                s1::SystemOneQuestion::Score { criteria, .. } => (0..criteria.len())
                    .map(|index| token_ids(&[index.to_string()]))
                    .collect::<Result<_, _>>()?,
                s1::SystemOneQuestion::Choice { .. } => aliases
                    .iter()
                    .map(|alias| token_ids(&[alias.clone(), format!(" {alias}")]))
                    .collect::<Result<_, _>>()?,
            };
            if groups.iter().any(|group| group.is_empty()) {
                return Err(AppError::Unprocessable(format!(
                    "d1 tokenizer has no single-token readout for question '{id}'"
                )));
            }
            let slice_bounds =
                |shape: &[i64], buf_len: usize| -> Result<(usize, usize), AppError> {
                    match shape {
                        [1, v] if *v > 0 && (*v as usize) <= buf_len => Ok((0, *v as usize)),
                        [1, s, v] if *s > 0 && *v > 0 => {
                            let v_usize = *v as usize;
                            let start = (*s as usize - 1) * v_usize;
                            let end = start + v_usize;
                            if end > buf_len {
                                return Err(AppError::Inference(format!(
                                    "Truncated d1 logits buffer for '{id}'"
                                )));
                            }
                            Ok((start, end))
                        }
                        _ => Err(AppError::Inference(format!(
                            "Unexpected d1 logits shape: {shape:?}"
                        ))),
                    }
                };
            let scores: Vec<f32> = if let Ok((shape, values)) = output.try_extract_tensor::<f32>() {
                let (start, end) = slice_bounds(&shape, values.len())?;
                let logits = &values[start..end];
                groups
                    .iter()
                    .map(|group| {
                        group
                            .iter()
                            .filter_map(|token| logits.get(*token as usize).copied())
                            .fold(f32::NEG_INFINITY, f32::max)
                    })
                    .collect()
            } else if let Ok((shape, values)) = output.try_extract_tensor::<f16>() {
                let (start, end) = slice_bounds(&shape, values.len())?;
                let logits = &values[start..end];
                groups
                    .iter()
                    .map(|group| {
                        group
                            .iter()
                            .filter_map(|token| logits.get(*token as usize).map(|v| v.to_f32()))
                            .fold(f32::NEG_INFINITY, f32::max)
                    })
                    .collect()
            } else {
                return Err(AppError::Inference(
                    "d1 logits must be FP32 or FP16".to_string(),
                ));
            };
            if scores.is_empty() || scores.iter().any(|score| !score.is_finite()) {
                return Err(AppError::Inference(format!(
                    "Invalid d1 readout logits for '{id}'"
                )));
            }
            let temperature = self
                .d1_calibration
                .as_ref()
                .map(|cal| cal.temperature_for(question))
                .unwrap_or(1.0);
            let probabilities = s1::calibrated_probabilities(&scores, temperature);
            let option_ids = match question {
                s1::SystemOneQuestion::Noul { .. } => vec!["false".into(), "true".into()],
                s1::SystemOneQuestion::Score { criteria, .. } => {
                    (0..criteria.len()).map(|index| index.to_string()).collect()
                }
                s1::SystemOneQuestion::Choice { criteria, .. } => {
                    criteria.keys().cloned().collect()
                }
            };
            let answer = s1::answer_question_openjev(id, question, &option_ids, &probabilities)?;
            answers.insert(id.clone(), answer);
        }
        Ok((answers, total_tokens))
    }

    /// Scores questions against the bespoke OpenJev "rl-agent" contract (e.g. Laya): a
    /// ModernBERT-style encoder whose decision head reads per-option `[MASK]` marker positions.
    /// Mirrors `rl_agent_api.RLAgent.system_one` / `rl_common.build_sequence` exactly, since the
    /// fitted calibration temperatures assume that precise tokenization/marker-placement
    /// algorithm. Unlike the GLiClass contract there is no abstention candidate, and (per the
    /// fixed-shape ONNX export observed for this contract) each question is run as its own
    /// batch-of-1 inference call.
    pub fn system_one_openjev(
        &self,
        state: &serde_json::Value,
        questions: &std::collections::BTreeMap<
            String,
            crate::protocol::system_one::SystemOneQuestion,
        >,
    ) -> Result<
        (
            std::collections::BTreeMap<String, crate::protocol::system_one::SystemOneAnswer>,
            usize,
        ),
        AppError,
    > {
        use crate::protocol::system_one as s1;

        let calibration = self.openjev.as_ref().ok_or_else(|| {
            AppError::Unprocessable(format!(
                "Model '{}' does not expose the calibrated OpenJev rl-agent System One contract",
                self.name
            ))
        })?;
        let tokenizer = self.tokenizer.as_ref().ok_or_else(|| {
            AppError::Tokenizer(format!(
                "Model '{}' has no tokenizer configured for OpenJev System One scoring",
                self.name
            ))
        })?;

        let cls_id = tokenizer
            .token_to_id("[CLS]")
            .or_else(|| tokenizer.token_to_id("<bos>"))
            .or_else(|| tokenizer.token_to_id("<s>"))
            .unwrap_or(2);
        let sep_id = tokenizer
            .token_to_id("[SEP]")
            .or_else(|| tokenizer.token_to_id("<eos>"))
            .or_else(|| tokenizer.token_to_id("</s>"))
            .unwrap_or(1);
        let mask_id = tokenizer
            .token_to_id("[MASK]")
            .or_else(|| tokenizer.token_to_id("<mask_1>"))
            .or_else(|| tokenizer.token_to_id("<mask_0>"))
            .or_else(|| tokenizer.token_to_id("<mask>"))
            .or_else(|| tokenizer.token_to_id("<extra_id_0>"))
            .unwrap_or(4);
        let pad_id = tokenizer
            .token_to_id("[PAD]")
            .or_else(|| tokenizer.token_to_id("<pad>"))
            .unwrap_or(0);
        let mask_token_str = "[MASK]";

        let marker_capacity = self
            .inputs_metadata
            .iter()
            .find(|m| m.name == "marker_pos")
            .and_then(|m| m.shape.get(1).copied())
            .filter(|&n| n > 0)
            .map(|n| n as usize)
            .unwrap_or(4);
        let max_len = calibration.max_len;
        let head_max_len = calibration.head_max_len;

        let encode = |text: &str| -> Result<Vec<u32>, AppError> {
            tokenizer
                .encode(text, false)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| {
                    AppError::Tokenizer(format!("OpenJev tokenization failed: {error}"))
                })
        };
        let sanitize = |text: &str| text.replace(mask_token_str, " ");
        let state_text = sanitize(&s1::entry_text(state));

        let mut answers = std::collections::BTreeMap::new();
        let mut total_tokens = 0usize;

        for (id, question) in questions {
            let qtype = s1::openjev_qtype_index(question);
            let options = s1::openjev_render_options(question);
            let option_ids = s1::openjev_option_ids(question);
            if options.len() < 2 {
                return Err(AppError::Unprocessable(format!(
                    "questions.{id} must have at least 2 options for this model"
                )));
            }
            if options.len() > marker_capacity {
                return Err(AppError::Unprocessable(format!(
                    "questions.{id} has {} options, but this OpenJev model supports at most {} \
                     options per question (fixed-shape marker export)",
                    options.len(),
                    marker_capacity
                )));
            }

            let head_ids = encode(&sanitize(&s1::openjev_head_text(question)))?;
            let mut opt_ids: Vec<Vec<u32>> = Vec::with_capacity(options.len());
            for option in &options {
                let mut ids = vec![mask_id];
                let tokens = encode(&sanitize(&format!(" {option}")))?;
                ids.extend(tokens.into_iter().take(48));
                opt_ids.push(ids);
            }

            let opt_len_sum: usize = opt_ids.iter().map(|o| o.len()).sum();
            let opt_budget = (head_max_len as i64) - (opt_len_sum as i64);
            if opt_budget < 16 {
                let per = ((head_max_len.saturating_sub(16)) / opt_ids.len().max(1)).max(4);
                for opt in &mut opt_ids {
                    opt.truncate(per);
                }
            }
            let opt_len_sum: usize = opt_ids.iter().map(|o| o.len()).sum();
            let opt_budget = head_max_len.saturating_sub(opt_len_sum).max(0);
            let head_take = opt_budget.max(8).min(head_ids.len());

            let mut ids: Vec<u32> = Vec::with_capacity(max_len);
            ids.push(cls_id);
            ids.extend_from_slice(&head_ids[..head_take]);
            ids.push(sep_id);
            let mut markers: Vec<usize> = Vec::with_capacity(opt_ids.len());
            for opt in &opt_ids {
                markers.push(ids.len());
                ids.extend_from_slice(opt);
            }
            ids.push(sep_id);
            let room = max_len.saturating_sub(ids.len() + 1);
            let state_ids = encode(&state_text)?;
            let state_take = state_ids.len().min(room);
            ids.extend_from_slice(&state_ids[..state_take]);
            ids.push(sep_id);
            ids.truncate(max_len);
            markers.retain(|&pos| pos < max_len);
            if markers.len() != opt_ids.len() {
                return Err(AppError::Unprocessable(format!(
                    "questions.{id}: options did not fit within this model's {max_len}-token \
                     sequence budget"
                )));
            }

            let seq_len = ids.len();
            total_tokens += seq_len;

            // Fixed-shape ONNX export: pad input_ids/attention_mask out to exactly `max_len`
            // tokens and marker_pos/marker_mask out to exactly `marker_capacity` slots.
            let mut input_ids = vec![pad_id as i64; max_len];
            let mut attention_mask = vec![0i64; max_len];
            for (index, token_id) in ids.iter().enumerate() {
                input_ids[index] = *token_id as i64;
                attention_mask[index] = 1;
            }
            let mut marker_pos = vec![0i64; marker_capacity];
            let mut marker_mask = vec![false; marker_capacity];
            for (index, pos) in markers.iter().enumerate() {
                marker_pos[index] = *pos as i64;
                marker_mask[index] = true;
            }
            let qtype_tensor = vec![qtype as i64];

            let mut input_map = HashMap::new();
            input_map.insert(
                "input_ids".to_string(),
                Tensor::from_array(([1usize, max_len], input_ids.into_boxed_slice()))
                    .map_err(|e| AppError::Inference(e.to_string()))?
                    .into_dyn(),
            );
            input_map.insert(
                "attention_mask".to_string(),
                Tensor::from_array(([1usize, max_len], attention_mask.into_boxed_slice()))
                    .map_err(|e| AppError::Inference(e.to_string()))?
                    .into_dyn(),
            );
            input_map.insert(
                "marker_pos".to_string(),
                Tensor::from_array(([1usize, marker_capacity], marker_pos.into_boxed_slice()))
                    .map_err(|e| AppError::Inference(e.to_string()))?
                    .into_dyn(),
            );
            input_map.insert(
                "marker_mask".to_string(),
                Tensor::from_array(([1usize, marker_capacity], marker_mask.into_boxed_slice()))
                    .map_err(|e| AppError::Inference(e.to_string()))?
                    .into_dyn(),
            );
            input_map.insert(
                "qtype".to_string(),
                Tensor::from_array(([1usize], qtype_tensor.into_boxed_slice()))
                    .map_err(|e| AppError::Inference(e.to_string()))?
                    .into_dyn(),
            );

            let outputs = self.infer_raw_with_targets(input_map, Some(&["logits"]))?;
            let output = outputs
                .get("logits")
                .or_else(|| outputs.values().next())
                .ok_or_else(|| {
                    AppError::Inference("OpenJev System One model produced no logits".to_string())
                })?;
            let (shape, logits): (Vec<i64>, Vec<f32>) =
                if let Ok((shape, values)) = output.try_extract_tensor::<f32>() {
                    (shape.to_vec(), values.to_vec())
                } else if let Ok((shape, values)) = output.try_extract_tensor::<f16>() {
                    (shape.to_vec(), values.iter().map(|v| v.to_f32()).collect())
                } else {
                    return Err(AppError::Inference(
                        "OpenJev System One logits must be FP32 or FP16".to_string(),
                    ));
                };
            if shape.len() != 2 || shape[1] as usize != marker_capacity {
                return Err(AppError::Inference(format!(
                    "Unexpected OpenJev System One logits shape: {shape:?}"
                )));
            }
            let k = options.len();
            let bucket = s1::openjev_temp_bucket(qtype, k);
            let temperature = calibration
                .temperature_by_options
                .get(&bucket)
                .copied()
                .unwrap_or(calibration.temperature[qtype.min(2)]);
            let probabilities = s1::calibrated_probabilities(&logits[..k], temperature);
            let answer = s1::answer_question_openjev(id, question, &option_ids, &probabilities)?;
            answers.insert(id.clone(), answer);
        }

        Ok((answers, total_tokens))
    }

    pub fn available_voices(&self) -> Vec<String> {
        self.tts_assets
            .as_ref()
            .map(|a| a.available_voices())
            .unwrap_or_default()
    }

    /// Generic single-pass text-to-speech synthesis driven by ONNX I/O introspection
    /// and companion `TtsAssets` (`tokenizer.json`, optional `voices/*.bin`, optional `lexicon*.txt`).
    pub fn synthesize_speech(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
    ) -> Result<(Vec<f32>, u32, usize), AppError> {
        let tokenizer = self.tokenizer.as_ref().ok_or_else(|| {
            AppError::Tokenizer(format!(
                "TTS model '{}' does not have an active tokenizer.json.",
                self.name
            ))
        })?;
        let tts_assets = self.tts_assets.as_ref().ok_or_else(|| {
            AppError::InvalidInput(format!(
                "Model '{}' is not configured or detected as a TTS model.",
                self.name
            ))
        })?;

        let resolved_voice = tts_assets.resolve_voice(voice)?;
        let speed = speed.clamp(0.25, 4.0);
        let max_tokens = tts_assets.max_tokens.max(32);
        // Keep raw text chunks conservative so phoneme expansion stays within max_tokens.
        let max_chars = (max_tokens / 2).clamp(48, 220);
        let chunks = crate::engine::tts::split_text_chunks(text, max_chars);
        if chunks.is_empty() {
            return Err(AppError::InvalidInput(
                "Input text for speech synthesis must not be empty.".into(),
            ));
        }

        let mut all_samples: Vec<f32> = Vec::new();
        let mut total_tokens: usize = 0;
        let pause_samples = (tts_assets.sample_rate as usize * 80) / 1000;

        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            let prepared = tts_assets.prepare_text(chunk);
            if prepared.is_empty() {
                continue;
            }
            let encoding = tokenizer
                .encode(prepared.as_str(), true)
                .map_err(|e| AppError::Tokenizer(format!("TTS tokenization error: {}", e)))?;
            let mut ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
            if ids.is_empty() {
                continue;
            }
            if ids.len() > max_tokens + 2 {
                let last = *ids.last().unwrap_or(&0);
                ids.truncate(max_tokens + 1);
                ids.push(last);
            }
            let seq_len = ids.len();
            total_tokens += seq_len;

            let mut input_map: HashMap<String, DynValue> = HashMap::new();
            for meta in &self.inputs_metadata {
                let lower = meta.name.to_ascii_lowercase();
                if lower == "input_ids" || lower == "tokens" || lower == "input" {
                    let is_i32 = meta.datatype.contains("INT32");
                    let val = if meta.shape.len() <= 1 {
                        if is_i32 {
                            let v: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
                            Tensor::from_array(([seq_len], v.into_boxed_slice()))
                                .map_err(|e| AppError::Inference(e.to_string()))?
                                .into_dyn()
                        } else {
                            Tensor::from_array(([seq_len], ids.clone().into_boxed_slice()))
                                .map_err(|e| AppError::Inference(e.to_string()))?
                                .into_dyn()
                        }
                    } else if is_i32 {
                        let v: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
                        Tensor::from_array(([1, seq_len], v.into_boxed_slice()))
                            .map_err(|e| AppError::Inference(e.to_string()))?
                            .into_dyn()
                    } else {
                        Tensor::from_array(([1, seq_len], ids.clone().into_boxed_slice()))
                            .map_err(|e| AppError::Inference(e.to_string()))?
                            .into_dyn()
                    };
                    input_map.insert(meta.name.clone(), val);
                } else if lower == "input_lengths" || lower == "lengths" {
                    let val = Tensor::from_array(([1], vec![seq_len as i64].into_boxed_slice()))
                        .map_err(|e| AppError::Inference(e.to_string()))?
                        .into_dyn();
                    input_map.insert(meta.name.clone(), val);
                } else if lower == "style"
                    || lower == "style_vector"
                    || lower == "speaker_embedding"
                {
                    let style_dim =
                        meta.shape.last().copied().filter(|&d| d > 0).unwrap_or(256) as usize;
                    let voice_name = resolved_voice.as_deref().ok_or_else(|| {
                        AppError::InvalidInput(format!(
                            "TTS model '{}' requires a '{}' input, but no voice embeddings were found in voices/*.bin.",
                            self.name, meta.name
                        ))
                    })?;
                    let style_vec = tts_assets.load_voice_embedding(
                        voice_name,
                        seq_len.saturating_sub(2),
                        style_dim,
                    )?;
                    let val = if meta.shape.len() <= 1 {
                        Tensor::from_array(([style_dim], style_vec.into_boxed_slice()))
                            .map_err(|e| AppError::Inference(e.to_string()))?
                            .into_dyn()
                    } else {
                        Tensor::from_array(([1, style_dim], style_vec.into_boxed_slice()))
                            .map_err(|e| AppError::Inference(e.to_string()))?
                            .into_dyn()
                    };
                    input_map.insert(meta.name.clone(), val);
                } else if lower == "sid" || lower == "speaker_id" {
                    let sid: i64 = resolved_voice
                        .as_deref()
                        .and_then(|v| v.parse::<i64>().ok())
                        .unwrap_or(0);
                    let val = Tensor::from_array(([1], vec![sid].into_boxed_slice()))
                        .map_err(|e| AppError::Inference(e.to_string()))?
                        .into_dyn();
                    input_map.insert(meta.name.clone(), val);
                } else if lower == "speed" {
                    let val = if meta.shape.is_empty() {
                        Tensor::from_array(([0usize; 0], vec![speed].into_boxed_slice()))
                            .map_err(|e| AppError::Inference(e.to_string()))?
                            .into_dyn()
                    } else {
                        Tensor::from_array(([1], vec![speed].into_boxed_slice()))
                            .map_err(|e| AppError::Inference(e.to_string()))?
                            .into_dyn()
                    };
                    input_map.insert(meta.name.clone(), val);
                } else if lower == "scales" {
                    let scales = vec![0.667_f32, 1.0_f32 / speed, 0.8_f32];
                    let val = Tensor::from_array(([3], scales.into_boxed_slice()))
                        .map_err(|e| AppError::Inference(e.to_string()))?
                        .into_dyn();
                    input_map.insert(meta.name.clone(), val);
                }
            }

            let outputs = self.infer_raw(input_map)?;
            let audio_val = outputs
                .get("waveform")
                .or_else(|| outputs.get("audio"))
                .or_else(|| outputs.get("wav"))
                .or_else(|| outputs.get("output"))
                .or_else(|| outputs.values().next())
                .ok_or_else(|| {
                    AppError::Inference(format!(
                        "TTS model '{}' produced no output tensors.",
                        self.name
                    ))
                })?;

            let samples: Vec<f32> = if let Ok((_shape, d)) = audio_val.try_extract_tensor::<f32>() {
                d.to_vec()
            } else if let Ok((_shape, d)) = audio_val.try_extract_tensor::<f16>() {
                d.iter().map(|&x| x.to_f32()).collect()
            } else {
                return Err(AppError::Inference(format!(
                    "TTS model '{}' audio output is neither float32 nor float16.",
                    self.name
                )));
            };

            if chunk_idx > 0 && !all_samples.is_empty() && !samples.is_empty() {
                all_samples.resize(all_samples.len() + pause_samples, 0.0);
            }
            all_samples.extend_from_slice(&samples);
        }

        if all_samples.is_empty() {
            return Err(AppError::Inference(format!(
                "TTS model '{}' synthesized 0 audio samples for input.",
                self.name
            )));
        }

        Ok((all_samples, tts_assets.sample_rate, total_tokens))
    }

    pub fn transcribe_audio(
        &self,
        pcm_samples: &[f32],
        language: Option<&str>,
    ) -> Result<(String, Vec<u32>, usize), AppError> {
        if self.tokenizer.is_none() && self.vocab_table.is_none() {
            return Err(AppError::Tokenizer(format!(
                "Model '{}' does not have an active tokenizer or vocabulary table. Please configure 'tokenizer_path' in config.yaml, or ensure 'vocab.txt' / 'tokenizer.json' is present in the Hugging Face cache for repo '{}'.",
                self.name,
                self.name
            )));
        }

        if pcm_samples.is_empty() {
            return Ok((String::new(), Vec::new(), 0));
        }

        let mut input_map = HashMap::new();

        // Check if model expects 80-channel Fbank features (like SenseVoice / Whisper / Paraformer)
        let first_input = self.inputs_metadata.first();
        let is_fbank_model = first_input
            .map(|m| {
                m.name == "features" || (m.shape.len() == 3 && m.shape.last().copied() == Some(80))
            })
            .unwrap_or(false);

        let total_frames = if is_fbank_model {
            let (fbank_data, num_frames) = crate::engine::audio::compute_fbank_80(pcm_samples);
            if num_frames == 0 {
                return Ok((String::new(), Vec::new(), 0));
            }

            let features_val =
                Tensor::from_array(([1usize, num_frames, 80usize], fbank_data.into_boxed_slice()))
                    .map_err(|e| AppError::Inference(e.to_string()))?;
            input_map.insert("features".to_string(), features_val.into_dyn());

            // Supply companion inputs if expected (e.g. SenseVoice features_lens, language, textnorm)
            for meta in &self.inputs_metadata {
                if meta.name == "features_lens" {
                    let lens_val =
                        Tensor::from_array(([1usize], Box::new([num_frames as i64]) as Box<[i64]>))
                            .map_err(|e| AppError::Inference(e.to_string()))?;
                    input_map.insert("features_lens".to_string(), lens_val.into_dyn());
                } else if meta.name == "language" {
                    let lang_code: i64 = match language {
                        Some("en") => 1,
                        Some("yue") => 2,
                        Some("ja") => 3,
                        Some("ko") => 4,
                        _ => 0,
                    };
                    let lang_val =
                        Tensor::from_array(([1usize], Box::new([lang_code]) as Box<[i64]>))
                            .map_err(|e| AppError::Inference(e.to_string()))?;
                    input_map.insert("language".to_string(), lang_val.into_dyn());
                } else if meta.name == "textnorm" {
                    let tn_val = Tensor::from_array(([1usize], Box::new([15i64]) as Box<[i64]>))
                        .map_err(|e| AppError::Inference(e.to_string()))?;
                    input_map.insert("textnorm".to_string(), tn_val.into_dyn());
                }
            }
            num_frames
        } else {
            let sample_count = pcm_samples.len();
            let waveform = Tensor::from_array((
                [1usize, sample_count],
                pcm_samples.to_vec().into_boxed_slice(),
            ))
            .map_err(|e| AppError::Inference(e.to_string()))?;
            let input_name = first_input.map(|m| m.name.as_str()).unwrap_or("speech");
            input_map.insert(input_name.to_string(), waveform.into_dyn());
            (sample_count / 160).max(1)
        };

        let raw_outputs =
            self.infer_raw_with_targets(input_map, Some(&["logprobs", "logits", "ctc_logits"]))?;

        let output_val = raw_outputs
            .get("logprobs")
            .or_else(|| raw_outputs.values().next())
            .ok_or_else(|| {
                AppError::Inference("ASR model produced no output tensors".to_string())
            })?;

        let token_ids: Vec<u32> = if let Ok((shape, data)) = output_val.try_extract_tensor::<f32>()
        {
            if shape.len() == 3 {
                let num_frames = shape[1] as usize;
                let vocab_size = shape[2] as usize;
                crate::engine::audio::ctc_greedy_decode(data, num_frames, vocab_size, 0)
            } else {
                Vec::new()
            }
        } else if let Ok((shape, data)) = output_val.try_extract_tensor::<f16>() {
            if shape.len() == 3 {
                let num_frames = shape[1] as usize;
                let vocab_size = shape[2] as usize;
                let data_f32: Vec<f32> = data.iter().map(|&x| x.to_f32()).collect();
                crate::engine::audio::ctc_greedy_decode(&data_f32, num_frames, vocab_size, 0)
            } else {
                Vec::new()
            }
        } else if let Ok((_shape, ids)) = output_val.try_extract_tensor::<i64>() {
            ids.iter().map(|&x| x as u32).collect()
        } else if let Ok((_shape, ids)) = output_val.try_extract_tensor::<i32>() {
            ids.iter().map(|&x| x as u32).collect()
        } else {
            return Err(AppError::Inference(
                "Unable to extract discrete token IDs from ASR model output".to_string(),
            ));
        };

        let decoded_text = if let Some(ref tokenizer) = self.tokenizer {
            tokenizer
                .decode(&token_ids, true)
                .map_err(|e| AppError::Tokenizer(format!("ASR token decoding failure: {}", e)))?
        } else if let Some(ref vocab) = self.vocab_table {
            let mut text = String::new();
            for &id in &token_ids {
                if let Some(tok) = vocab.get(&id) {
                    // Skip special control tokens (e.g. <|zh|>, <|en|>, <|NEUTRAL|>, <blk>, <s>, </s>)
                    if (tok.starts_with("<|") && tok.ends_with("|>"))
                        || (tok.starts_with('<') && tok.ends_with('>'))
                    {
                        continue;
                    }
                    let clean = tok.replace('\u{2581}', " ");
                    text.push_str(&clean);
                }
            }
            text.trim().to_string()
        } else {
            String::new()
        };

        Ok((decoded_text, token_ids, total_frames))
    }
}

/// Parses vocab.txt / tokens.txt / dict.txt into token-id to token-string map
fn load_vocab_txt(path: &std::path::Path) -> Option<HashMap<u32, String>> {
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
fn load_vocab_json(path: &std::path::Path) -> Option<HashMap<u32, String>> {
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

struct EncodingBatchJob {
    encodings: Vec<tokenizers::Encoding>,
}

/// Single-pass non-autoregressive ONNX session.
pub struct ModelEngine {
    session: std::sync::Arc<OneShotSession>,
    embed_batcher: std::sync::OnceLock<
        crate::engine::batcher::Batcher<EncodingBatchJob, (Vec<Vec<f32>>, String)>,
    >,
    rerank_batcher:
        std::sync::OnceLock<crate::engine::batcher::Batcher<EncodingBatchJob, (Vec<f32>, String)>>,
}

/// Backward-compatible alias for ModelSession
pub type ModelSession = ModelEngine;

impl ModelEngine {
    pub fn load(config: &ModelConfig) -> Result<Self, AppError> {
        let (resolved_model_path, inferred_tokenizer_path) =
            resolve_model_and_tokenizer_path(config)?;
        validate_model_file(&resolved_model_path, &config.name)?;
        let inspection = inspect_or_fallback(&resolved_model_path, config);

        if crate::engine::onnx_introspect::has_paired_kv_cache(&inspection) {
            return Err(AppError::InvalidInput(format!(
                "Model '{}' contains paired KV-cache tensors (past_key_values / present); JetOrt only supports non-autoregressive ONNX models.",
                config.name
            )));
        }

        let oneshot = OneShotSession::load_with_inspection(
            config,
            resolved_model_path,
            inferred_tokenizer_path,
            inspection,
        )?;
        Ok(ModelEngine {
            session: std::sync::Arc::new(oneshot),
            embed_batcher: std::sync::OnceLock::new(),
            rerank_batcher: std::sync::OnceLock::new(),
        })
    }

    pub fn name(&self) -> &str {
        &self.session.name
    }

    pub fn public_name(&self) -> &str {
        self.session
            .aliases
            .iter()
            .find(|alias| !alias.trim().is_empty())
            .map(|alias| alias.as_str())
            .unwrap_or(&self.session.name)
    }

    pub fn aliases(&self) -> &[String] {
        &self.session.aliases
    }

    pub fn active_provider(&self) -> &str {
        &self.session.active_provider
    }

    pub fn precision(&self) -> Option<&str> {
        self.session.precision.as_deref()
    }

    pub fn inputs_metadata(&self) -> &[TensorMetadata] {
        &self.session.inputs_metadata
    }

    pub fn outputs_metadata(&self) -> &[TensorMetadata] {
        &self.session.outputs_metadata
    }

    pub fn as_oneshot(&self) -> Result<&std::sync::Arc<OneShotSession>, AppError> {
        Ok(&self.session)
    }

    pub fn accepts_audio(&self) -> bool {
        self.session.inputs_metadata.iter().any(|input| {
            input.name == "features"
                || input.name == "speech"
                || (input.shape.len() == 3 && input.shape.last().copied() == Some(80))
        })
    }

    pub fn pad_seq_len(&self) -> Option<usize> {
        self.session.pad_seq_len
    }

    pub fn n_ctx(&self) -> Option<usize> {
        Some(self.session.n_ctx)
    }

    pub fn model_path(&self) -> &std::path::Path {
        &self.session.model_path
    }

    pub fn created_at(&self) -> u64 {
        self.model_path()
            .metadata()
            .ok()
            .and_then(|metadata| metadata.created().or_else(|_| metadata.modified()).ok())
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|duration| duration.as_secs())
            .unwrap_or(0)
    }

    pub fn model_size(&self) -> u64 {
        self.model_path()
            .metadata()
            .map(|metadata| metadata.len())
            .unwrap_or(0)
    }

    pub fn engine_name(&self) -> &'static str {
        "onnxruntime"
    }

    pub fn resolved_task(&self) -> crate::engine::task::ModelTask {
        let inputs: Vec<crate::engine::onnx_introspect::OnnxInputTensorInfo> = self
            .session
            .inputs_metadata
            .iter()
            .map(|m| crate::engine::onnx_introspect::OnnxInputTensorInfo {
                name: m.name.clone(),
                elem_type: 0,
                dims: m
                    .shape
                    .iter()
                    .map(|&d| {
                        if d < 0 {
                            crate::engine::onnx_introspect::OnnxDim::Dynamic("dyn".into())
                        } else {
                            crate::engine::onnx_introspect::OnnxDim::Fixed(d)
                        }
                    })
                    .collect(),
            })
            .collect();

        let outputs: Vec<crate::engine::onnx_introspect::OnnxOutputTensorInfo> = self
            .session
            .outputs_metadata
            .iter()
            .map(|m| crate::engine::onnx_introspect::OnnxOutputTensorInfo {
                name: m.name.clone(),
                elem_type: 0,
                dims: m
                    .shape
                    .iter()
                    .map(|&d| {
                        if d < 0 {
                            crate::engine::onnx_introspect::OnnxDim::Dynamic("dyn".into())
                        } else {
                            crate::engine::onnx_introspect::OnnxDim::Fixed(d)
                        }
                    })
                    .collect(),
            })
            .collect();

        crate::engine::task::resolve_task(
            self.session.model_config.task,
            Some(&self.session.model_path),
            &inputs,
            &outputs,
            self.session.model_config.alias.as_deref(),
        )
    }

    pub fn supports_system_one(&self) -> bool {
        self.resolved_task() == crate::engine::task::ModelTask::Decision
            || self.session.supports_system_one()
    }

    pub fn supported_endpoints(&self) -> Vec<String> {
        let task = self.resolved_task();
        let endpoints = crate::engine::task::endpoints_for_task(task);
        if !endpoints.is_empty() {
            endpoints
        } else {
            vec![]
        }
    }

    pub async fn acquire_permit(&self) -> Result<tokio::sync::OwnedSemaphorePermit, AppError> {
        self.session.acquire_permit().await
    }

    pub fn infer_raw(
        &self,
        inputs: HashMap<String, DynValue>,
    ) -> Result<HashMap<String, DynValue>, AppError> {
        self.session.infer_raw(inputs)
    }

    pub fn infer_raw_with_targets(
        &self,
        inputs: HashMap<String, DynValue>,
        target_outputs: Option<&[&str]>,
    ) -> Result<HashMap<String, DynValue>, AppError> {
        self.session.infer_raw_with_targets(inputs, target_outputs)
    }

    pub fn evict_idle_fallback(&self, override_idle_ms: Option<u64>, force: bool) -> bool {
        self.session.evict_idle_fallback(override_idle_ms, force)
    }

    pub fn fallback_active_provider(&self) -> Option<String> {
        self.session.fallback_active_provider()
    }

    pub fn metrics_snapshot(&self) -> crate::engine::metrics::MetricsSnapshot {
        self.session.metrics_snapshot()
    }

    fn batcher_config(&self) -> crate::engine::batcher::BatcherConfig {
        let max_batch = self
            .session
            .trt_profile
            .map(|p| p.max_batch.max(1).min(self.session.max_batch_size.max(1)))
            .unwrap_or_else(|| self.session.max_batch_size.max(1));
        crate::engine::batcher::BatcherConfig {
            max_weight: max_batch.max(1),
            window: std::time::Duration::from_millis(self.session.model_config.batch_window_ms),
            concurrency: self.session.model_config.effective_concurrency(),
            queue_capacity: 1024,
        }
    }

    fn get_embed_batcher(
        &self,
    ) -> &crate::engine::batcher::Batcher<EncodingBatchJob, (Vec<Vec<f32>>, String)> {
        self.embed_batcher.get_or_init(|| {
            let session = std::sync::Arc::clone(&self.session);
            let cfg = self.batcher_config();
            let name = format!("{}-embed", session.name);
            crate::engine::batcher::Batcher::spawn(name, cfg, move |jobs: Vec<EncodingBatchJob>| {
                let session = std::sync::Arc::clone(&session);
                async move {
                    let job_count = jobs.len();
                    crate::engine::metrics::ModelMetrics::add(&session.metrics.dispatches, 1);
                    if job_count > 1 {
                        crate::engine::metrics::ModelMetrics::add(
                            &session.metrics.coalesced_requests,
                            job_count as u64,
                        );
                    }
                    let counts: Vec<usize> = jobs.iter().map(|j| j.encodings.len()).collect();
                    let flat: Vec<tokenizers::Encoding> =
                        jobs.into_iter().flat_map(|j| j.encodings).collect();
                    let res = tokio::task::spawn_blocking(move || session.embed_encodings(&flat))
                        .await
                        .map_err(|e| AppError::Internal(format!("Embedding task join error: {e}")))
                        .and_then(|r| r);
                    match res {
                        Ok((all_embeddings, backend)) => {
                            let mut iter = all_embeddings.into_iter();
                            counts
                                .into_iter()
                                .map(|n| Ok((iter.by_ref().take(n).collect(), backend.clone())))
                                .collect()
                        }
                        Err(err) => (0..job_count).map(|_| Err(err.duplicate())).collect(),
                    }
                }
            })
        })
    }

    fn get_rerank_batcher(
        &self,
    ) -> &crate::engine::batcher::Batcher<EncodingBatchJob, (Vec<f32>, String)> {
        self.rerank_batcher.get_or_init(|| {
            let session = std::sync::Arc::clone(&self.session);
            let cfg = self.batcher_config();
            let name = format!("{}-rerank", session.name);
            crate::engine::batcher::Batcher::spawn(name, cfg, move |jobs: Vec<EncodingBatchJob>| {
                let session = std::sync::Arc::clone(&session);
                async move {
                    let job_count = jobs.len();
                    crate::engine::metrics::ModelMetrics::add(&session.metrics.dispatches, 1);
                    if job_count > 1 {
                        crate::engine::metrics::ModelMetrics::add(
                            &session.metrics.coalesced_requests,
                            job_count as u64,
                        );
                    }
                    let counts: Vec<usize> = jobs.iter().map(|j| j.encodings.len()).collect();
                    let flat: Vec<tokenizers::Encoding> =
                        jobs.into_iter().flat_map(|j| j.encodings).collect();
                    let res = tokio::task::spawn_blocking(move || session.rerank_encodings(&flat))
                        .await
                        .map_err(|e| AppError::Internal(format!("Rerank task join error: {e}")))
                        .and_then(|r| r);
                    match res {
                        Ok((all_scores, backend)) => {
                            let mut iter = all_scores.into_iter();
                            counts
                                .into_iter()
                                .map(|n| Ok((iter.by_ref().take(n).collect(), backend.clone())))
                                .collect()
                        }
                        Err(err) => (0..job_count).map(|_| Err(err.duplicate())).collect(),
                    }
                }
            })
        })
    }

    /// Async, cross-request batched embedding inference.
    /// Returns `(embeddings, prompt_tokens, backend_that_ran, truncated_items)`.
    pub async fn embed_texts_batched(
        &self,
        texts: Vec<String>,
        truncate: Option<bool>,
    ) -> Result<(Vec<Vec<f32>>, usize, String, usize), AppError> {
        crate::engine::metrics::ModelMetrics::add(&self.session.metrics.requests, 1);
        if texts.is_empty() {
            return Ok((vec![], 0, self.session.active_provider.clone(), 0));
        }
        let session = std::sync::Arc::clone(&self.session);
        let (encodings, prompt_tokens, truncated_items) =
            tokio::task::spawn_blocking(move || session.tokenize_embed_texts(texts, truncate))
                .await
                .map_err(|e| AppError::Internal(format!("Tokenization task join error: {e}")))??;
        let weight = encodings.len().max(1);
        let (embeddings, backend) = self
            .get_embed_batcher()
            .submit(EncodingBatchJob { encodings }, weight)
            .await?;
        Ok((embeddings, prompt_tokens, backend, truncated_items))
    }

    /// Async, cross-request batched reranking inference.
    /// Returns `(scores, prompt_tokens, backend_that_ran, truncated_items)`.
    pub async fn rerank_documents_batched(
        &self,
        query: String,
        documents: Vec<String>,
        truncate: Option<bool>,
    ) -> Result<(Vec<f32>, usize, String, usize), AppError> {
        crate::engine::metrics::ModelMetrics::add(&self.session.metrics.requests, 1);
        if documents.is_empty() {
            return Ok((vec![], 0, self.session.active_provider.clone(), 0));
        }
        let session = std::sync::Arc::clone(&self.session);
        let (encodings, prompt_tokens, truncated_items) = tokio::task::spawn_blocking(move || {
            session.tokenize_rerank_documents(&query, &documents, truncate)
        })
        .await
        .map_err(|e| AppError::Internal(format!("Tokenization task join error: {e}")))??;
        let weight = encodings.len().max(1);
        let (scores, backend) = self
            .get_rerank_batcher()
            .submit(EncodingBatchJob { encodings }, weight)
            .await?;
        Ok((scores, prompt_tokens, backend, truncated_items))
    }

    pub fn embed_texts(
        &self,
        texts: Vec<String>,
    ) -> Result<(Vec<Vec<f32>>, usize, String), AppError> {
        self.session.embed_texts(texts)
    }

    pub fn rerank_documents(
        &self,
        query: &str,
        documents: &[String],
    ) -> Result<(Vec<f32>, usize, String), AppError> {
        self.session.rerank_documents(query, documents)
    }

    pub fn available_voices(&self) -> Vec<String> {
        self.session.available_voices()
    }

    pub fn synthesize_speech(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
    ) -> Result<(Vec<f32>, u32, usize), AppError> {
        self.session.synthesize_speech(text, voice, speed)
    }

    pub fn transcribe_audio(
        &self,
        pcm_samples: &[f32],
        language: Option<&str>,
    ) -> Result<(String, Vec<u32>, usize), AppError> {
        self.session.transcribe_audio(pcm_samples, language)
    }

    pub fn system_one(
        &self,
        questions: Vec<crate::protocol::system_one::PreparedQuestion>,
    ) -> Result<
        (
            std::collections::BTreeMap<String, crate::protocol::system_one::SystemOneAnswer>,
            usize,
        ),
        AppError,
    > {
        self.session.system_one(questions)
    }

    pub fn uses_openjev_contract(&self) -> bool {
        self.session.uses_openjev_contract()
    }

    pub fn uses_d1_contract(&self) -> bool {
        self.session.uses_d1_contract()
    }

    pub fn decision_contract(&self) -> crate::engine::task::DecisionContract {
        self.session.decision_contract()
    }

    pub fn system_one_openjev(
        &self,
        state: &serde_json::Value,
        questions: &std::collections::BTreeMap<
            String,
            crate::protocol::system_one::SystemOneQuestion,
        >,
    ) -> Result<
        (
            std::collections::BTreeMap<String, crate::protocol::system_one::SystemOneAnswer>,
            usize,
        ),
        AppError,
    > {
        self.session.system_one_openjev(state, questions)
    }

    pub fn system_one_d1(
        &self,
        state: &serde_json::Value,
        questions: &std::collections::BTreeMap<
            String,
            crate::protocol::system_one::SystemOneQuestion,
        >,
    ) -> Result<
        (
            std::collections::BTreeMap<String, crate::protocol::system_one::SystemOneAnswer>,
            usize,
        ),
        AppError,
    > {
        self.session.system_one_d1(state, questions)
    }
}

#[cfg(test)]
mod decision_tests {
    use super::*;

    #[test]
    fn finds_tokenizer_nested_under_source() {
        let path = std::env::temp_dir().join(format!("jetort-tok-{}", std::process::id()));
        let nested = path.join("source").join("tokenizer");
        std::fs::create_dir_all(&nested).unwrap();
        let file = nested.join("tokenizer.json");
        std::fs::write(&file, "{}").unwrap();
        let found = find_local_tokenizer_file(&path).unwrap();
        assert_eq!(found, file);
        std::fs::remove_dir_all(&path).ok();
    }

    #[test]
    fn detects_gliclass_calibrator() {
        let path = std::env::temp_dir().join(format!("jetort-systemone-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(
            path.join("config.json"),
            r#"{"model_type":"GLiClass","architectures":["GLiClassModel"]}"#,
        )
        .unwrap();
        std::fs::write(
            path.join("calibrator.json"),
            r#"{"temperature":2.5,"per_k":{"3":4.0}}"#,
        )
        .unwrap();

        let temperatures = load_decision_temperatures(&path).unwrap();
        assert_eq!(temperatures.default, 2.5);
        assert_eq!(temperatures.per_candidate_count[&3], 4.0);

        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn detects_bfc_arena_oom_errors() {
        let bfc = AppError::Inference(
            "BFCArena::AllocateRawInternal Available memory of 79048448 is smaller than requested bytes of 258355200".to_string(),
        );
        assert!(OneShotSession::is_arena_oom_error(&bfc));

        let other = AppError::Inference("Shape mismatch".to_string());
        assert!(!OneShotSession::is_arena_oom_error(&other));
    }
}
