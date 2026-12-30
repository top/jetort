//! TensorRT: engine cache, its manifest, shape profiles, build policy and the provider options.

#[cfg(feature = "tensorrt")]
use crate::backend::precision::ModelPrecision;
use crate::config::ModelConfig;
use tracing::info;
#[cfg(feature = "tensorrt")]
use tracing::warn;

/// Size of the serialized engine, if there is one.
pub fn cached_engine_bytes(config: &ModelConfig) -> Option<u64> {
    let is_engine = |path: &std::path::Path| {
        path.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| name.contains("engine"))
    };
    let total = std::fs::read_dir(trt_cache_dir(config))
        .ok()?
        .flatten()
        .filter(|entry| is_engine(&entry.path()))
        .filter_map(|entry| Some(entry.metadata().ok()?.len()))
        .sum::<u64>();
    (total > 1024).then_some(total)
}

/// Memory that must be free before building an engine, in MB.
pub fn build_memory_mb(config: &ModelConfig, file_len: u64) -> usize {
    let workspace = trt_workspace_mb(
        config,
        crate::memory::get_memory_snapshot().system_available_mb,
    );
    let is_uma = crate::memory::is_tegra_unified_memory();
    estimated_trt_build_memory_mb((file_len >> 20) as usize, workspace, is_uma).max(2500)
}

/// Checks if a valid pre-compiled TensorRT engine cache exists in the given directory.
pub fn has_cached_trt_engine(cache_dir: &str) -> bool {
    let path = std::path::Path::new(cache_dir);
    if !path.is_dir() {
        return false;
    }
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                let is_engine = p.extension().map(|ext| ext == "engine").unwrap_or(false)
                    || p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|name| name.contains("engine"))
                        .unwrap_or(false);
                let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                if is_engine && size > 1024 {
                    return true;
                }
            }
        }
    }
    false
}

pub fn trt_cache_dir(config: &ModelConfig) -> String {
    config
        .trt_cache_dir
        .clone()
        .unwrap_or_else(|| format!(".cache/{}", config.name))
}

const TRT_MANIFEST_FILE: &str = "jetort-trt-manifest.json";

/// EPContext model ORT writes next to the engine on a fresh build.
pub fn trt_ctx_model_path(cache_dir: &str) -> std::path::PathBuf {
    std::path::Path::new(cache_dir).join("ctx.onnx")
}

/// The cache can be served as-is: engine + matching manifest + EPContext model.
/// Anything less is rebuilt, because ORT names engines by graph structure and
/// would otherwise silently reload a stale engine after a weights-only change.
pub fn trt_cache_is_ready(cache_dir: &str, current: &TrtCacheManifest) -> bool {
    trt_cache_is_current(cache_dir, current) && trt_ctx_model_path(cache_dir).is_file()
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TrtCacheManifest {
    pub onnx_sha256: String,
    pub tensorrt_version: String,
    pub cuda_version: String,
    pub driver_version: String,
    pub compute_capability: String,
    pub precision: String,
    pub profile_shapes: String,
    /// Graph file size and mtime when `onnx_sha256` was computed: lets the next
    /// start skip re-hashing an unchanged file. Not part of the match.
    #[serde(default)]
    pub onnx_size: u64,
    #[serde(default)]
    pub onnx_mtime: u64,
}

pub fn trt_profile_signature_from_shapes(
    min_shapes: &str,
    opt_shapes: &str,
    max_shapes: &str,
) -> String {
    format!("min={min_shapes};opt={opt_shapes};max={max_shapes};buckets=128,256,512,1024")
}

/// Resolve the min/opt/max profile strings that will be (or were) applied to TensorRT.
/// This is the single source of truth for compile-time profiles and runtime bounds.
pub fn resolve_trt_dynamic_profiles(
    config: &ModelConfig,
    model_path: Option<&std::path::Path>,
) -> crate::backend::shape::TrtDynamicProfiles {
    if let (Some(min), Some(opt), Some(max)) = (
        config.trt_profile_min_shapes.as_deref(),
        config.trt_profile_opt_shapes.as_deref(),
        config.trt_profile_max_shapes.as_deref(),
    ) {
        return crate::backend::shape::TrtDynamicProfiles {
            min_shapes: min.to_string(),
            opt_shapes: opt.to_string(),
            max_shapes: max.to_string(),
        };
    }

    let len = crate::backend::shape::trt_compile_max_seq(
        config.effective_n_ctx().or_else(|| {
            detect_model_max_position(
                model_path.or_else(|| config.path.as_deref().map(std::path::Path::new)),
            )
        }),
        config.pad_seq_len,
    );
    let max_batch = config.max_batch_size.clamp(1, 32);
    let path_to_inspect = model_path.or_else(|| config.path.as_deref().map(std::path::Path::new));

    if config.trt_profile_min_shapes.is_none() {
        if let Some(p) = path_to_inspect {
            if let Ok(inputs) = crate::model::onnx::inspect(p).map(|found| found.inputs) {
                if !inputs.is_empty() {
                    if let Some(auto) =
                        crate::backend::shape::synthesize_trt_profiles(&inputs, max_batch, len)
                    {
                        // Allow partial overrides for opt/max when only some are set.
                        return crate::backend::shape::TrtDynamicProfiles {
                            min_shapes: config
                                .trt_profile_min_shapes
                                .clone()
                                .unwrap_or(auto.min_shapes),
                            opt_shapes: config
                                .trt_profile_opt_shapes
                                .clone()
                                .unwrap_or(auto.opt_shapes),
                            max_shapes: config
                                .trt_profile_max_shapes
                                .clone()
                                .unwrap_or(auto.max_shapes),
                        };
                    }
                }
            }
        }
    }

    let min_shapes = config
        .trt_profile_min_shapes
        .clone()
        .unwrap_or_else(|| "input_ids:1x1,attention_mask:1x1".to_string());
    let opt_shapes = config.trt_profile_opt_shapes.clone().unwrap_or_else(|| {
        let opt_seq = (len / 2).clamp(64, len);
        format!("input_ids:1x{opt_seq},attention_mask:1x{opt_seq}")
    });
    let max_shapes = config
        .trt_profile_max_shapes
        .clone()
        .unwrap_or_else(|| format!("input_ids:{max_batch}x{len},attention_mask:{max_batch}x{len}"));
    crate::backend::shape::TrtDynamicProfiles {
        min_shapes,
        opt_shapes,
        max_shapes,
    }
}

/// Read max_position_embeddings / tokenizer model_max_length from the model directory.
fn detect_model_max_position(model_path: Option<&std::path::Path>) -> Option<usize> {
    let path = model_path?;
    let dir = if path.is_file() { path.parent()? } else { path };
    for name in ["config.json", "tokenizer_config.json"] {
        let cfg_path = dir.join(name);
        let Ok(text) = std::fs::read_to_string(&cfg_path) else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        for key in [
            "max_position_embeddings",
            "max_sequence_length",
            "model_max_length",
        ] {
            if let Some(m) = v.get(key).and_then(|x| x.as_u64()) {
                if m > 0 && m < 100_000_000 {
                    return Some(m as usize);
                }
            }
        }
    }
    None
}

pub fn manifest_matches(stored: &TrtCacheManifest, current: &TrtCacheManifest) -> bool {
    // profile_shapes describes the engine that was built. A newer compile-time preference
    // (e.g. widening max seq from 512 → 2048) must not force every Jetson cache to rebuild;
    // over-profile requests fall back to CUDA at runtime instead.
    // A failed probe (nvidia-smi not ready early in boot) reports "unknown"; that
    // must not trigger a multi-minute rebuild, so unknown matches anything.
    let probed = |a: &str, b: &str| a == b || a == "unknown" || b == "unknown";
    stored.onnx_sha256 == current.onnx_sha256
        && probed(&stored.tensorrt_version, &current.tensorrt_version)
        && probed(&stored.cuda_version, &current.cuda_version)
        && probed(&stored.driver_version, &current.driver_version)
        && probed(&stored.compute_capability, &current.compute_capability)
        && stored.precision == current.precision
}

pub fn hash_file_sha256(path: &std::path::Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 1024 * 1024];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(format!("{:x}", hasher.finalize()))
}

fn size_and_mtime(path: &std::path::Path) -> Option<(u64, u64)> {
    let meta = path.metadata().ok()?;
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs();
    Some((meta.len(), mtime))
}

pub fn current_trt_manifest(
    model_path: &std::path::Path,
    cache_dir: &str,
    precision: &str,
    profile_shapes: &str,
) -> Option<TrtCacheManifest> {
    let (cuda_version, driver_version, compute_capability) = probe_nvidia_versions();
    let (onnx_size, onnx_mtime) = size_and_mtime(model_path)?;
    // ponytail: size+mtime gate on the stored hash; a same-size rewrite that
    // preserves mtime would be missed. Delete the manifest to force a re-hash.
    let graph_hash = read_trt_manifest(cache_dir)
        .filter(|m| m.onnx_size == onnx_size && m.onnx_mtime == onnx_mtime && onnx_mtime > 0)
        .and_then(|m| m.onnx_sha256.split('+').next().map(str::to_string))
        .or_else(|| hash_file_sha256(model_path))?;
    let mut onnx_sha256 = graph_hash;
    // External-data graphs keep weights in `<file>.data`; the graph alone does not
    // change when weights are re-quantized. ponytail: size+mtime, not a content hash
    // (hashing GBs on every start is too slow); other external-data names are not covered.
    let sidecar = std::path::PathBuf::from(format!("{}.data", model_path.display()));
    if let Some((len, mtime)) = size_and_mtime(&sidecar) {
        onnx_sha256 = format!("{onnx_sha256}+data:{len}:{mtime}");
    }
    Some(TrtCacheManifest {
        onnx_sha256,
        tensorrt_version: probe_tensorrt_version(),
        cuda_version,
        driver_version,
        compute_capability,
        precision: precision.to_string(),
        profile_shapes: profile_shapes.to_string(),
        onnx_size,
        onnx_mtime,
    })
}

pub fn read_trt_manifest(cache_dir: &str) -> Option<TrtCacheManifest> {
    let path = std::path::Path::new(cache_dir).join(TRT_MANIFEST_FILE);
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn write_trt_manifest(cache_dir: &str, manifest: &TrtCacheManifest) -> std::io::Result<()> {
    let dir = std::path::Path::new(cache_dir);
    std::fs::create_dir_all(dir)?;
    let path = dir.join(TRT_MANIFEST_FILE);
    let body = serde_json::to_string_pretty(manifest)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    std::fs::write(path, body)
}

/// Runtime profile bounds for a loaded (or about-to-load) TensorRT cache.
/// Prefers the manifest written at compile time; falls back to the historical
/// silent default of max_seq=512 when the manifest has empty shapes.
pub fn trt_runtime_profile_bounds(
    cache_dir: &str,
    config: &ModelConfig,
) -> crate::backend::shape::TrtProfileBounds {
    if let Some(stored) = read_trt_manifest(cache_dir) {
        if let Some(bounds) =
            crate::backend::shape::trt_profile_bounds_from_signature(&stored.profile_shapes)
        {
            return bounds;
        }
    }
    // Legacy caches / empty signatures were built with pad_seq_len.unwrap_or(512).
    let max_batch = config.max_batch_size.clamp(1, 32);
    crate::backend::shape::TrtProfileBounds {
        min_batch: 1,
        max_batch,
        min_seq: 1,
        max_seq: config.pad_seq_len.unwrap_or(512).clamp(64, 4096),
        opt_batch: 1,
        opt_seq: 256.min(config.pad_seq_len.unwrap_or(512)),
    }
}

/// Engine bytes plus a matching manifest. A missing or different manifest recompiles.
pub fn trt_cache_is_current(cache_dir: &str, current: &TrtCacheManifest) -> bool {
    has_cached_trt_engine(cache_dir)
        && read_trt_manifest(cache_dir).is_some_and(|stored| manifest_matches(&stored, current))
}

pub fn quarantine_trt_cache(cache_dir: &str) -> std::io::Result<std::path::PathBuf> {
    let src = std::path::Path::new(cache_dir);
    if !src.exists() {
        return Ok(src.to_path_buf());
    }
    let dest = std::path::PathBuf::from(format!("{cache_dir}.quarantine"));
    if dest.exists() {
        std::fs::remove_dir_all(&dest)?;
    }
    std::fs::rename(src, &dest)?;
    Ok(dest)
}

fn probe_tensorrt_version() -> String {
    if let Ok(version) = std::env::var("TENSORRT_VERSION") {
        if !version.trim().is_empty() {
            return version.trim().to_string();
        }
    }
    "unknown".to_string()
}

fn probe_nvidia_versions() -> (String, String, String) {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=driver_version,compute_cap",
            "--format=csv,noheader",
        ])
        .output();
    let Ok(output) = output else {
        return (
            "unknown".to_string(),
            "unknown".to_string(),
            "unknown".to_string(),
        );
    };
    if !output.status.success() {
        return (
            "unknown".to_string(),
            "unknown".to_string(),
            "unknown".to_string(),
        );
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut parts = text.lines().next().unwrap_or("").split(',');
    let driver = parts.next().unwrap_or("unknown").trim();
    let cap = parts.next().unwrap_or("unknown").trim();
    let cuda = std::env::var("CUDA_VERSION").unwrap_or_else(|_| "unknown".to_string());
    (
        if cuda.is_empty() {
            "unknown".to_string()
        } else {
            cuda
        },
        if driver.is_empty() {
            "unknown".to_string()
        } else {
            driver.to_string()
        },
        if cap.is_empty() {
            "unknown".to_string()
        } else {
            cap.to_string()
        },
    )
}

/// Shared TensorRT builder knobs applied by every compile/load path.
/// Jetson uses a tight policy so Myelin autotune cannot exhaust unified memory;
/// discrete-GPU targets keep ORT's higher default optimization level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrtBuilderPolicy {
    /// ORT provider option `trt_builder_optimization_level` (0–5; ORT default 3).
    pub optimization_level: u8,
    /// Hard cap for `trt_max_workspace_size` in MB (never multi-GB tactic scratch).
    pub max_workspace_mb: usize,
    /// ORT `trt_force_sequential_engine_build` — lowers peak UMA during build.
    pub force_sequential_engine_build: bool,
    /// ORT `trt_build_heuristics_enable` — prefer heuristics over heavy timing.
    pub build_heuristics: bool,
}

/// Jetson / tight unified-memory builder policy.
///
/// Level 0 (heuristic-only): ORT docs say levels below 3 trade engine quality for build
/// time; level 0 disables timing-based tactic selection. Level 1 still exercised Myelin
/// autotune hard enough to hit NvMap ENOMEM on 16GB Orin, so Jetson stays at 0.
/// There is no supported ORT `trt_tactic_sources` token that disables Myelin
/// (TRT TacticSource has no MYELIN flag), so we do not invent one.
pub fn jetson_trt_builder_policy() -> TrtBuilderPolicy {
    TrtBuilderPolicy {
        optimization_level: 0,
        max_workspace_mb: 2048,
        force_sequential_engine_build: true,
        // ORT warns this is deprecated on TRT ≥8.6 and only meaningful at level 2.
        build_heuristics: false,
    }
}

/// Discrete-GPU / non-Tegra builder policy (ORT-like defaults, still workspace-capped).
pub fn discrete_gpu_trt_builder_policy() -> TrtBuilderPolicy {
    TrtBuilderPolicy {
        optimization_level: 3,
        max_workspace_mb: 4096,
        force_sequential_engine_build: false,
        build_heuristics: false,
    }
}

/// Select the builder policy dynamically based on UMA/memory capacity rather than CPU architecture.
pub fn trt_builder_policy_for(is_uma: bool, total_mb: f64) -> TrtBuilderPolicy {
    if is_uma {
        if total_mb > 0.0 && total_mb < 24_000.0 {
            jetson_trt_builder_policy()
        } else {
            TrtBuilderPolicy {
                optimization_level: 2,
                max_workspace_mb: 4096,
                force_sequential_engine_build: true,
                build_heuristics: false,
            }
        }
    } else {
        discrete_gpu_trt_builder_policy()
    }
}

/// Select the builder policy for the current host.
pub fn trt_builder_policy() -> TrtBuilderPolicy {
    trt_builder_policy_for(
        crate::memory::is_tegra_unified_memory(),
        crate::memory::get_memory_snapshot().system_total_mb,
    )
}

fn trt_workspace_mb(config: &ModelConfig, available_mb: f64) -> usize {
    let policy = trt_builder_policy();
    if let Some(user_req) = config.trt_max_workspace_mb {
        // Honor user-specified workspace, bounded only by safe available headroom
        let safe_ceiling = if available_mb > 2000.0 {
            ((available_mb - 1500.0).max(512.0) as usize).min(policy.max_workspace_mb)
        } else {
            512
        };
        return user_req.min(safe_ceiling).max(64);
    }

    // Dynamic scaling based on available system memory
    let dynamic_target = if available_mb >= 4000.0 {
        1024
    } else if available_mb >= 2000.0 {
        768
    } else {
        512
    };
    dynamic_target.min(policy.max_workspace_mb).max(64)
}

fn estimated_trt_build_memory_mb(model_size_mb: usize, workspace_mb: usize, is_uma: bool) -> usize {
    if is_uma {
        // TensorRT duplicates weights during graph conversion and tactic selection, and
        // unified-memory SoCs share host/GPU memory so contiguous headroom is required.
        model_size_mb
            .saturating_mul(4)
            .saturating_add(workspace_mb)
            .saturating_add(2048)
    } else {
        (model_size_mb.saturating_mul(5) / 2)
            .saturating_add(workspace_mb)
            .saturating_add(512)
    }
}

/// Dynamically evaluates whether cold compilation of a TensorRT engine is physically
/// feasible without exhausting host/device memory or failing contiguous kernel allocations.
pub fn is_trt_compilation_feasible(config: &ModelConfig, file_len: u64) -> (bool, String) {
    let base_cache_dir = trt_cache_dir(config);

    // Check base dir and precision-scoped subdirectories
    let has_cache = has_cached_trt_engine(&base_cache_dir)
        || has_cached_trt_engine(&format!("{}/int8", base_cache_dir))
        || has_cached_trt_engine(&format!("{}/fp16", base_cache_dir))
        || has_cached_trt_engine(&format!("{}/fp32", base_cache_dir));

    if has_cache {
        return (
            true,
            format!(
                "Found pre-compiled TensorRT engine cache for '{}'",
                config.name
            ),
        );
    }

    let snap = crate::memory::get_memory_snapshot();
    let is_uma = crate::memory::is_tegra_unified_memory();
    let model_size_mb = (file_len / (1024 * 1024)) as usize;

    let workspace_mb = trt_workspace_mb(config, snap.system_available_mb);
    let required_mb = estimated_trt_build_memory_mb(model_size_mb, workspace_mb, is_uma);

    // Check 1: General available system memory headroom
    if snap.system_available_mb > 0.0 && snap.system_available_mb < required_mb as f64 {
        return (
            false,
            format!(
                "Insufficient system memory for cold compilation (need ~{} MB, available: {:.0} MB)",
                required_mb, snap.system_available_mb
            ),
        );
    }

    // Check 2: Unified-memory SoC (Tegra/Jetson) hard watermark for cold compilation
    if is_uma && snap.system_available_mb > 0.0 && snap.system_available_mb < 2500.0 {
        return (
            false,
            format!(
                "System available memory ({:.0} MB) is below the 2500 MB safe watermark for TensorRT cold compilation on Tegra unified memory",
                snap.system_available_mb
            ),
        );
    }

    (
        true,
        format!(
            "Memory pre-flight passed (need ~{} MB, available: {:.0} MB)",
            required_mb, snap.system_available_mb
        ),
    )
}

#[cfg(feature = "tensorrt")]
pub fn build_tensorrt_ep(
    config: &ModelConfig,
    artifact: &crate::backend::Artifact,
) -> ort::ep::TensorRT {
    let precision = artifact.precision;
    let model_path = Some(artifact.graph.as_path());
    let mut trt = ort::ep::TensorRT::default()
        .with_context_memory_sharing(config.context_memory_sharing)
        .with_layer_norm_fp32_fallback(true);

    match precision {
        ModelPrecision::Int8 => {
            info!(
                model = %config.name,
                "Enabling TensorRT INT8 precision (with FP16 mixed-precision fallback for non-quantized ops)"
            );
            trt = trt.with_int8(true).with_fp16(true);
        }
        ModelPrecision::Fp16 => {
            info!(
                model = %config.name,
                "Enabling TensorRT FP16 precision"
            );
            trt = trt.with_int8(false).with_fp16(true);
        }
        ModelPrecision::Fp32 => {
            info!(
                model = %config.name,
                "Enabling TensorRT FP32 precision (with FP16 mixed-precision acceleration)"
            );
            trt = trt.with_int8(false).with_fp16(true);
        }
    }

    let snap = crate::memory::get_memory_snapshot();
    let policy = trt_builder_policy();
    let workspace_mb = trt_workspace_mb(config, snap.system_available_mb);
    info!(
        model = %config.name,
        workspace_mb = workspace_mb,
        builder_optimization_level = policy.optimization_level,
        force_sequential_engine_build = policy.force_sequential_engine_build,
        build_heuristics = policy.build_heuristics,
        context_memory_sharing = config.context_memory_sharing,
        "Configuring TensorRT execution provider builder policy"
    );
    trt = trt
        .with_max_workspace_size(workspace_mb * 1024 * 1024)
        .with_builder_optimization_level(policy.optimization_level)
        .with_force_sequential_engine_build(policy.force_sequential_engine_build)
        .with_build_heuristics(policy.build_heuristics);

    let cache_dir = trt_cache_dir(config);

    if let Err(e) = std::fs::create_dir_all(&cache_dir) {
        warn!(
            model = %config.name,
            precision = %precision,
            "Failed to create TensorRT cache directory '{}': {}",
            cache_dir, e
        );
    } else {
        info!(
            model = %config.name,
            precision = %precision,
            cache_dir = %cache_dir,
            "Configuring TensorRT engine and timing cache"
        );
        let timing_cache_file = format!("{}/timing.cache", cache_dir);
        // A fresh build also writes an EPContext model (`ctx.onnx`) that points at
        // the engine. Loading it skips parsing the ONNX weights: on Orin this cut a
        // 1.2 GB embedding model from 6.2 GB to 2.6 GB RSS and 8 s to 1.3 s load.
        // With dumping enabled ORT resolves the engine cache path relative to the
        // ctx file's directory, hence "." — engines still land in `cache_dir`.
        trt = trt
            .with_engine_cache(true)
            .with_engine_cache_path(".")
            .with_dump_ep_context_model(true)
            .with_ep_context_file_path(trt_ctx_model_path(&cache_dir).display())
            .with_ep_context_embed_mode(0)
            .with_timing_cache(true)
            .with_timing_cache_path(timing_cache_file);
    }

    let path_to_inspect = model_path.or_else(|| config.path.as_deref().map(std::path::Path::new));
    let profiles = applied_trt_profiles(config, &cache_dir, path_to_inspect);
    info!(
        model = %config.name,
        min = %profiles.min_shapes,
        opt = %profiles.opt_shapes,
        max = %profiles.max_shapes,
        "Applying TensorRT dynamic profiles"
    );
    trt = trt
        .with_profile_min_shapes(&profiles.min_shapes)
        .with_profile_opt_shapes(&profiles.opt_shapes)
        .with_profile_max_shapes(&profiles.max_shapes);

    trt
}

/// Profiles actually fed to the TensorRT EP for this cache/config pair.
///
/// Compile and load share this builder so they cannot drift. When a cache already
/// exists, batch/seq bounds come from the manifest (or the historical [1,1]..[4,512]
/// default); shape *names* always come from ONNX introspection so every dynamic
/// input (including `position_ids`) gets a profile.
pub fn applied_trt_profiles(
    config: &ModelConfig,
    cache_dir: &str,
    model_path: Option<&std::path::Path>,
) -> crate::backend::shape::TrtDynamicProfiles {
    let path_to_inspect = model_path.or_else(|| config.path.as_deref().map(std::path::Path::new));

    // Explicit full overrides win.
    if let (Some(min), Some(opt), Some(max)) = (
        config.trt_profile_min_shapes.as_deref(),
        config.trt_profile_opt_shapes.as_deref(),
        config.trt_profile_max_shapes.as_deref(),
    ) {
        return crate::backend::shape::TrtDynamicProfiles {
            min_shapes: min.to_string(),
            opt_shapes: opt.to_string(),
            max_shapes: max.to_string(),
        };
    }

    if has_cached_trt_engine(cache_dir) {
        let bounds = trt_runtime_profile_bounds(cache_dir, config);
        if let Some(p) = path_to_inspect {
            if let Ok(inputs) = crate::model::onnx::inspect(p).map(|found| found.inputs) {
                if !inputs.is_empty() {
                    if let Some(auto) = crate::backend::shape::synthesize_trt_profiles(
                        &inputs,
                        bounds.max_batch,
                        bounds.max_seq,
                    ) {
                        info!(
                            model = %config.name,
                            max_batch = bounds.max_batch,
                            max_seq = bounds.max_seq,
                            inputs = inputs.len(),
                            "Aligning TensorRT EP profiles to cached engine bounds for all ONNX inputs"
                        );
                        return auto;
                    }
                }
            }
        }
        // Introspection failed: still emit at least the common transformer trio so
        // position_ids is not silently dropped the way a two-name legacy string was.
        return profiles_for_bounds(bounds);
    }

    resolve_trt_dynamic_profiles(config, path_to_inspect)
}

/// Universal NLP/transformer profile covering the inputs Qwen-style embedding graphs use.
fn profiles_for_bounds(
    bounds: crate::backend::shape::TrtProfileBounds,
) -> crate::backend::shape::TrtDynamicProfiles {
    let names = ["input_ids", "attention_mask", "position_ids"];
    let min = names
        .iter()
        .map(|n| format!("{n}:{}x{}", bounds.min_batch, bounds.min_seq))
        .collect::<Vec<_>>()
        .join(",");
    let opt = names
        .iter()
        .map(|n| format!("{n}:{}x{}", bounds.opt_batch, bounds.opt_seq))
        .collect::<Vec<_>>()
        .join(",");
    let max = names
        .iter()
        .map(|n| format!("{n}:{}x{}", bounds.max_batch, bounds.max_seq))
        .collect::<Vec<_>>()
        .join(",");
    crate::backend::shape::TrtDynamicProfiles {
        min_shapes: min,
        opt_shapes: opt,
        max_shapes: max,
    }
}

/// True when ORT rejected the session because EP options omitted a dynamic input's profile.
/// This is a session-config bug, not a corrupt `.engine` file.
pub fn is_missing_trt_shape_profile_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("no associated shape profiles")
        || lower.contains("has no associated shape profiles")
        || lower.contains("provide all the dynamic shape inputs")
        || (lower.contains("dynamic shape") && lower.contains("profile"))
}

/// True when the engine bytes themselves look unusable (corruption / TRT mismatch).
pub fn is_corrupt_trt_engine_error(err: &str) -> bool {
    if is_missing_trt_shape_profile_error(err) {
        return false;
    }
    let lower = err.to_ascii_lowercase();
    lower.contains("engine")
        && (lower.contains("deserialize")
            || lower.contains("corrupt")
            || lower.contains("incompatible")
            || lower.contains("version")
            || lower.contains("truncated"))
}

#[cfg(test)]
mod tests {
    use super::estimated_trt_build_memory_mb;
    use super::{
        is_corrupt_trt_engine_error, is_missing_trt_shape_profile_error, jetson_trt_builder_policy,
        manifest_matches, profiles_for_bounds, trt_builder_policy_for, trt_cache_is_current,
        TrtCacheManifest,
    };
    use crate::backend::shape::TrtProfileBounds;

    #[test]
    fn trt_build_estimate_includes_weights_workspace_and_headroom() {
        assert_eq!(estimated_trt_build_memory_mb(1024, 512, true), 6656);
        assert_eq!(estimated_trt_build_memory_mb(1024, 512, false), 3584);
    }

    #[test]
    fn jetson_builder_policy_sets_level_and_workspace() {
        let jetson = jetson_trt_builder_policy();
        assert_eq!(jetson.optimization_level, 0);
        assert_eq!(jetson.max_workspace_mb, 2048);
        assert!(jetson.force_sequential_engine_build);
        assert!(!jetson.build_heuristics);

        assert_eq!(trt_builder_policy_for(true, 16_000.0), jetson);
        assert_eq!(trt_builder_policy_for(true, 64_000.0).optimization_level, 2);
        assert!(trt_builder_policy_for(true, 64_000.0).force_sequential_engine_build);

        let discrete = trt_builder_policy_for(false, 64_000.0);
        assert_eq!(discrete.optimization_level, 3);
        assert_eq!(discrete.max_workspace_mb, 4096);
    }

    #[test]
    fn arch_manifest_match_skips_recompile() {
        let current = TrtCacheManifest {
            onnx_sha256: "abc".to_string(),
            tensorrt_version: "10.0".to_string(),
            cuda_version: "12.4".to_string(),
            driver_version: "550".to_string(),
            compute_capability: "8.7".to_string(),
            precision: "FP16".to_string(),
            profile_shapes:
                "min=input_ids:1x1;opt=input_ids:1x256;max=input_ids:4x512;buckets=128,256,512,1024"
                    .to_string(),
            onnx_size: 0,
            onnx_mtime: 0,
        };
        assert!(manifest_matches(&current, &current));
        let mut changed = current.clone();
        changed.onnx_sha256 = "def".to_string();
        assert!(!manifest_matches(&current, &changed));
        changed.onnx_sha256 = current.onnx_sha256.clone();
        changed.compute_capability = "8.9".to_string();
        assert!(!manifest_matches(&current, &changed));
        // Widening intended compile profile must not invalidate an existing cache.
        changed.compute_capability = current.compute_capability.clone();
        changed.profile_shapes = "min=input_ids:1x1;max=input_ids:4x2048".to_string();
        assert!(manifest_matches(&current, &changed));
    }

    #[test]
    fn matching_manifest_does_not_request_recompile() {
        let dir = std::env::temp_dir().join(format!(
            "jetort_trt_reuse_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        // Minimal non-empty .engine so has_cached_trt_engine succeeds (size > 1KB).
        std::fs::write(dir.join("model.engine"), vec![0u8; 2048]).unwrap();
        let stored = TrtCacheManifest {
            onnx_sha256: "abc".to_string(),
            tensorrt_version: "10.0".to_string(),
            cuda_version: "12.4".to_string(),
            driver_version: "550".to_string(),
            compute_capability: "8.7".to_string(),
            precision: "FP16".to_string(),
            profile_shapes: "min=input_ids:1x1;max=input_ids:4x512".to_string(),
            onnx_size: 0,
            onnx_mtime: 0,
        };
        super::write_trt_manifest(dir.to_str().unwrap(), &stored).unwrap();
        let mut current = stored.clone();
        // Default formula now prefers 4x2048 — must still reuse the on-disk engine.
        current.profile_shapes = "min=input_ids:1x1;max=input_ids:4x2048".to_string();
        assert!(trt_cache_is_current(dir.to_str().unwrap(), &current));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_ready_needs_ctx_and_tracks_external_data() {
        let dir = std::env::temp_dir().join(format!("jetort-ctx-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cache = dir.to_str().unwrap();
        let model = dir.join("m.onnx");
        std::fs::write(&model, b"graph").unwrap();
        std::fs::write(dir.join("x.engine"), vec![0u8; 2048]).unwrap();
        let current = super::current_trt_manifest(&model, cache, "FP16", "p").unwrap();
        super::write_trt_manifest(cache, &current).unwrap();
        assert!(trt_cache_is_current(cache, &current));
        assert!(
            !super::trt_cache_is_ready(cache, &current),
            "no ctx.onnx yet"
        );
        std::fs::write(super::trt_ctx_model_path(cache), b"ctx").unwrap();
        assert!(super::trt_cache_is_ready(cache, &current));
        // Unchanged graph file: the stored hash is reused instead of re-hashing.
        let mut fake = current.clone();
        fake.onnx_sha256 = "cached".to_string();
        super::write_trt_manifest(cache, &fake).unwrap();
        let reused = super::current_trt_manifest(&model, cache, "FP16", "p").unwrap();
        assert_eq!(reused.onnx_sha256, "cached");
        super::write_trt_manifest(cache, &current).unwrap();
        // Weights-only change in the sidecar must invalidate the cache.
        std::fs::write(format!("{}.data", model.display()), b"weights").unwrap();
        let after = super::current_trt_manifest(&model, cache, "FP16", "p").unwrap();
        assert!(!super::trt_cache_is_ready(cache, &after));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_position_ids_profile_is_config_bug_not_corrupt_engine() {
        let err = "TensorRT cache deserialize failed (User needs to provide all the dynamic shape inputs with associated profiles ... Following input(s) has no associated shape profiles provided: position_ids)";
        assert!(is_missing_trt_shape_profile_error(err));
        assert!(!is_corrupt_trt_engine_error(err));
        assert!(is_corrupt_trt_engine_error(
            "failed to deserialize cuda engine: incompatible TensorRT version"
        ));
    }

    #[test]
    fn cached_profile_builder_covers_position_ids() {
        let bounds = TrtProfileBounds {
            min_batch: 1,
            max_batch: 4,
            min_seq: 1,
            max_seq: 512,
            opt_batch: 1,
            opt_seq: 256,
        };
        let profiles = profiles_for_bounds(bounds);
        assert!(profiles.max_shapes.contains("input_ids:4x512"));
        assert!(profiles.max_shapes.contains("attention_mask:4x512"));
        assert!(profiles.max_shapes.contains("position_ids:4x512"));
        assert!(profiles.min_shapes.contains("position_ids:1x1"));
    }
}
