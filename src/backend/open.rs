//! From a graph file to a running session: fix the graph, walk the backend chain, open.

use crate::backend::chain::{self, Backend, FallbackReason};
use crate::backend::precision::{self, ModelPrecision};
use crate::backend::session::Session;
use crate::backend::shape::TrtProfileBounds;
use crate::backend::{providers, tensorrt};
use crate::config::ModelConfig;
use crate::error::AppError;
use crate::memory;
use crate::model::onnx::{Inspection, QuantizationKind};
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tracing::{info, warn};

/// The graph file that will really be opened, with what the backends must know about it.
#[derive(Debug, Clone)]
pub struct Artifact {
    pub graph: PathBuf,
    pub precision: ModelPrecision,
    pub bytes: u64,
}

impl Artifact {
    /// Rewrites the graph if TensorRT would refuse its Einsum equations, and settles the precision.
    pub fn prepare(config: &ModelConfig, model: &Path, inspection: &Inspection) -> Self {
        let bytes = model.metadata().map(|m| m.len()).unwrap_or(0);
        let graph = if inspection.has_uppercase_einsum
            || precision::detect_einsum_in_file(model, 8 * 1024 * 1024)
        {
            lowercase_einsum(config, model).unwrap_or_else(|error| {
                warn!(model = %config.name, %error, "Could not rewrite Einsum equations; using the original graph");
                model.to_path_buf()
            })
        } else {
            model.to_path_buf()
        };
        // Only explicit QDQ graphs may use TensorRT INT8. For dynamic or QLinear INT8 the builder
        // would try to calibrate by itself and exhaust memory (12+ GB), so those run as FP16.
        let precision = match inspection.quantization_kind {
            QuantizationKind::ExplicitQdqInt8 => ModelPrecision::Int8,
            QuantizationKind::CpuDynamicInt8
            | QuantizationKind::StaticQLinearInt8
            | QuantizationKind::Fp16 => ModelPrecision::Fp16,
            QuantizationKind::None => precision::detect_model_precision(model),
        };
        memory::trim_allocator_heap();
        info!(model = %config.name, graph = %graph.display(), %precision, "model graph prepared");
        Self {
            graph,
            precision,
            bytes,
        }
    }
}

/// TensorRT's importer only accepts lowercase Einsum letters. The rewritten copy is reused only
/// while the original file is unchanged. It lives outside the engine cache, which may be
/// quarantined as a whole.
fn lowercase_einsum(config: &ModelConfig, model: &Path) -> std::io::Result<PathBuf> {
    let dir = PathBuf::from(format!(".cache/{}.graph", config.name));
    lowercase_einsum_in(&dir, model)
}

fn lowercase_einsum_in(dir: &Path, model: &Path) -> std::io::Result<PathBuf> {
    let copy = dir.join(model.file_name().unwrap_or("model.onnx".as_ref()));
    let stamp_file = dir.join("source");
    let meta = model.metadata()?;
    let stamp = format!(
        "{}\n{}\n{:?}",
        model.display(),
        meta.len(),
        meta.modified()?
    );
    if copy.is_file() && std::fs::read_to_string(&stamp_file).is_ok_and(|old| old == stamp) {
        return Ok(copy);
    }
    let mut bytes = std::fs::read(model)?;
    if precision::sanitize_einsum_equations(&mut bytes) == 0 {
        return Ok(model.to_path_buf());
    }
    std::fs::create_dir_all(dir)?;
    // Without a stamp a half-written copy is never trusted.
    let _ = std::fs::remove_file(&stamp_file);
    std::fs::write(&copy, &bytes)?;
    // The graph finds its external weights next to itself.
    #[cfg(unix)]
    {
        let weights = PathBuf::from(format!("{}.data", model.display()));
        let link = PathBuf::from(format!("{}.data", copy.display()));
        let _ = std::fs::remove_file(&link);
        if weights.is_file() {
            std::os::unix::fs::symlink(weights.canonicalize()?, link)?;
        }
    }
    std::fs::write(&stamp_file, stamp)?;
    Ok(copy)
}

pub struct Opened {
    pub sessions: Vec<Session>,
    pub backend: Backend,
    pub precision: Option<ModelPrecision>,
    /// Shapes the TensorRT engine accepts; `None` on every other backend.
    pub bounds: Option<TrtProfileBounds>,
}

/// Opens the graph on the first backend of the chain that works.
pub fn open(config: &ModelConfig, artifact: &Artifact) -> Result<Opened, AppError> {
    let plan = chain::selection_plan(&config.providers);
    for warning in &plan.fallback_warnings {
        warn!(model = %config.name, "{warning}");
    }
    let mut last_error = String::from("no backend available");
    for (index, &backend) in plan.walk.iter().enumerate() {
        info!(model = %config.name, backend = backend.canonical_name(), "opening session");
        let attempt = if backend == Backend::TensorRt {
            open_tensorrt(config, artifact)
        } else {
            commit(config, backend, artifact, &artifact.graph).map(|s| (s, None))
        };
        match attempt {
            Ok((first, context)) => {
                let sessions = replicate(config, backend, artifact, first, context.as_deref());
                let on_tensorrt = backend == Backend::TensorRt;
                return Ok(Opened {
                    sessions,
                    backend,
                    precision: on_tensorrt.then_some(artifact.precision),
                    bounds: on_tensorrt.then(|| {
                        let dir = tensorrt::trt_cache_dir(config);
                        tensorrt::trt_runtime_profile_bounds(&dir, config)
                    }),
                });
            }
            Err(error) => {
                memory::trim_allocator_heap();
                let next = plan
                    .walk
                    .get(index + 1)
                    .map_or("nothing", |b| b.canonical_name());
                warn!(
                    model = %config.name,
                    failed = backend.canonical_name(),
                    "{}",
                    chain::classify_provider_failure(&error).warning_line(next)
                );
                last_error = format!("{}: {error}", backend.canonical_name());
            }
        }
    }
    Err(AppError::Inference(format!(
        "Failed to load model '{}' on any of {:?}. Last error: {last_error}",
        config.name, plan.walk
    )))
}

/// Opens the first backend after TensorRT, for shapes the engine was not built for.
pub fn open_fallback(
    config: &ModelConfig,
    artifact: &Artifact,
) -> Result<(Session, Backend), AppError> {
    let mut last_error = String::from("no fallback backend available");
    for backend in chain::selection_plan(&config.providers).walk {
        if backend == Backend::TensorRt {
            continue;
        }
        match commit(config, backend, artifact, &artifact.graph) {
            Ok(session) => return Ok((session, backend)),
            Err(error) => {
                memory::trim_allocator_heap();
                last_error = format!("{}: {error}", backend.canonical_name());
            }
        }
    }
    Err(AppError::Inference(format!(
        "Failed to open a fallback session for '{}': {last_error}",
        config.name
    )))
}

/// True when this model should run on TensorRT but has no usable engine yet. Building one takes
/// minutes and several times the model's memory, so callers do it in a child process.
pub fn needs_tensorrt_build(config: &ModelConfig, artifact: &Artifact) -> bool {
    chain::selection_plan(&config.providers)
        .walk
        .contains(&Backend::TensorRt)
        && !manifest(config, artifact)
            .is_some_and(|m| tensorrt::trt_cache_is_ready(&tensorrt::trt_cache_dir(config), &m))
}

/// Builds the engine cache and closes the session again. Meant for a process that exits
/// afterwards, because the TensorRT builder keeps memory until then.
pub fn build_tensorrt(config: &ModelConfig, artifact: &Artifact) -> Result<(), AppError> {
    let dir = tensorrt::trt_cache_dir(config);
    if !needs_tensorrt_build(config, artifact) {
        return Ok(());
    }
    // ORT names engines by graph structure, so after a change of weights, driver or precision
    // the old engine would simply be loaded again.
    if tensorrt::has_cached_trt_engine(&dir) {
        let moved = tensorrt::quarantine_trt_cache(&dir)
            .map_err(|e| AppError::Internal(format!("cannot move the stale engine: {e}")))?;
        warn!(model = %config.name, moved = %moved.display(), "TensorRT cache is stale; rebuilding");
    }
    open_tensorrt(config, artifact).map_err(AppError::Inference)?;
    if tensorrt::has_cached_trt_engine(&dir) {
        Ok(())
    } else {
        Err(AppError::Inference(format!(
            "no TensorRT engine was written for '{}'",
            config.name
        )))
    }
}

fn manifest(config: &ModelConfig, artifact: &Artifact) -> Option<tensorrt::TrtCacheManifest> {
    let dir = tensorrt::trt_cache_dir(config);
    let profiles = tensorrt::applied_trt_profiles(config, &dir, Some(&artifact.graph));
    tensorrt::current_trt_manifest(
        &artifact.graph,
        &dir,
        &artifact.precision.to_string(),
        &tensorrt::trt_profile_signature_from_shapes(
            &profiles.min_shapes,
            &profiles.opt_shapes,
            &profiles.max_shapes,
        ),
    )
}

fn commit(
    config: &ModelConfig,
    backend: Backend,
    artifact: &Artifact,
    file: &Path,
) -> Result<Session, String> {
    let open = || -> Result<ort::session::Session, ort::Error> {
        providers::register(base_builder(config)?, config, backend, artifact)?
            .commit_from_file(file)
    };
    open()
        .map(|session| Session::new(session, backend))
        .map_err(|error| error.to_string())
}

/// Options every session shares, whatever the backend.
fn base_builder(config: &ModelConfig) -> Result<SessionBuilder, ort::Error> {
    Ok(ort::session::Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level1)?
        .with_intra_threads(config.intra_threads)?
        .with_inter_threads(config.inter_threads)?
        .with_config_entry("session.intra_op.allow_spinning", "0")?
        .with_config_entry("session.inter_op.allow_spinning", "0")?
        // Memory patterns leak in the BFC arena when shapes change between runs.
        .with_memory_pattern(config.enable_mem_pattern)?
        // Weights go straight to the device instead of fragmenting the arena.
        .with_device_allocated_initializers()?)
}

/// Extra sessions for `session_pool_size`. Fewer than asked for is not an error.
fn replicate(
    config: &ModelConfig,
    backend: Backend,
    artifact: &Artifact,
    first: Session,
    context: Option<&Path>,
) -> Vec<Session> {
    let config = if context.is_some() {
        without_shared_context(config)
    } else {
        config.clone()
    };
    let mut sessions = vec![first];
    while sessions.len() < config.session_pool_size {
        match commit(
            &config,
            backend,
            artifact,
            context.unwrap_or(&artifact.graph),
        ) {
            Ok(session) => sessions.push(session),
            Err(error) => {
                warn!(model = %config.name, %error, size = sessions.len(), "session pool capped");
                break;
            }
        }
    }
    sessions
}

/// ORT 1.28 never allocates execution-context memory for an EPContext engine when context memory
/// sharing is on (enqueue fails with "setDeviceMemoryV2 should be called").
fn without_shared_context(config: &ModelConfig) -> ModelConfig {
    ModelConfig {
        context_memory_sharing: false,
        ..config.clone()
    }
}

/// Returns the session and, when it came from one, the EPContext file for pool replicas.
///
/// Only one precision is tried: on unified memory every failed build keeps its workspace until
/// the process exits, so walking down the precisions ends in an out-of-memory kill.
fn open_tensorrt(
    config: &ModelConfig,
    artifact: &Artifact,
) -> Result<(Session, Option<PathBuf>), String> {
    let (feasible, reason) = tensorrt::is_trt_compilation_feasible(config, artifact.bytes);
    if !feasible {
        return Err(FallbackReason::DeviceMissing { detail: reason }.to_string());
    }
    let _progress = MemoryLog::start(&config.name);
    let dir = tensorrt::trt_cache_dir(config);

    // Taken before the commit: afterwards an engine without a manifest exists, and its profile
    // would be read as the historical 512 default.
    let current = manifest(config, artifact);
    let save = |manifest: Option<tensorrt::TrtCacheManifest>| {
        if let Some(error) = manifest.and_then(|m| tensorrt::write_trt_manifest(&dir, &m).err()) {
            warn!(model = %config.name, %error, "Failed to write TensorRT cache manifest");
        }
    };

    if current
        .as_ref()
        .is_some_and(|m| tensorrt::trt_cache_is_ready(&dir, m))
    {
        let context = tensorrt::trt_ctx_model_path(&dir);
        match commit(
            &without_shared_context(config),
            Backend::TensorRt,
            artifact,
            &context,
        ) {
            Ok(session) => {
                save(current);
                return Ok((session, Some(context)));
            }
            Err(error) => {
                warn!(model = %config.name, %error, "EPContext load failed; loading the full ONNX graph")
            }
        }
    }

    let error = match commit(config, Backend::TensorRt, artifact, &artifact.graph) {
        Ok(session) => {
            save(current);
            return Ok((session, None));
        }
        Err(error) => error,
    };
    memory::trim_allocator_heap();

    // One retry, and only against an existing cache. A missing shape profile is an option bug,
    // so the engine is kept; an unreadable engine is moved aside and rebuilt.
    if !tensorrt::has_cached_trt_engine(&dir) {
        return Err(error);
    }
    if tensorrt::is_corrupt_trt_engine_error(&error) {
        warn!(model = %config.name, %error, "TensorRT engine unreadable; quarantined, rebuilding once");
        tensorrt::quarantine_trt_cache(&dir).map_err(|e| e.to_string())?;
    } else if tensorrt::is_missing_trt_shape_profile_error(&error) {
        warn!(model = %config.name, %error, "TensorRT shape profile missing; retrying with the same cache");
    } else {
        return Err(error);
    }
    let current = manifest(config, artifact);
    let session = commit(config, Backend::TensorRt, artifact, &artifact.graph)?;
    save(current);
    Ok((session, None))
}

/// Logs memory every five seconds while a blocking TensorRT build runs.
struct MemoryLog(std::sync::Arc<AtomicBool>);

impl MemoryLog {
    fn start(model: &str) -> Self {
        let running = std::sync::Arc::new(AtomicBool::new(true));
        let (flag, model) = (running.clone(), model.to_string());
        std::thread::spawn(move || {
            for tick in 1u64.. {
                std::thread::sleep(Duration::from_millis(500));
                if !flag.load(Ordering::Relaxed) {
                    return;
                }
                if tick % 10 == 0 {
                    let snap = memory::get_memory_snapshot();
                    info!(
                        model,
                        rss_mb = snap.process_rss_mb,
                        system_available_mb = snap.system_available_mb,
                        "TensorRT session is still opening"
                    );
                }
            }
        });
        Self(running)
    }
}

impl Drop for MemoryLog {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn einsum(equation: &[u8; 10]) -> Vec<u8> {
        [
            b"prefix\x0a\x08equation\x22\x0a".as_slice(),
            equation,
            b" suffix",
        ]
        .concat()
    }

    /// A model replaced under the same name must not be served from the old rewritten copy.
    #[test]
    fn rewritten_graph_follows_its_source() {
        let root = std::env::temp_dir().join(format!("jetort-einsum-{}", std::process::id()));
        let (cache, model) = (root.join("cache"), root.join("model.onnx"));
        std::fs::create_dir_all(&root).unwrap();

        std::fs::write(&model, einsum(b"BD,BCD->BC")).unwrap();
        let copy = lowercase_einsum_in(&cache, &model).unwrap();
        assert!(std::fs::read(&copy)
            .unwrap()
            .windows(10)
            .any(|w| w == b"bd,bcd->bc"));

        let mut replaced = einsum(b"AB,BC,CD->");
        replaced.extend_from_slice(b"different weights");
        std::fs::write(&model, replaced).unwrap();
        let copy = lowercase_einsum_in(&cache, &model).unwrap();
        let bytes = std::fs::read(&copy).unwrap();
        assert!(bytes.windows(10).any(|w| w == b"ab,bc,cd->"));
        assert!(bytes.ends_with(b"different weights"));
        std::fs::remove_dir_all(root).unwrap();
    }
}
