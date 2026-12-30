//! Turns a [`Backend`] into ONNX Runtime execution-provider options.

use crate::backend::chain::Backend;
use crate::backend::Artifact;
use crate::config::ModelConfig;
use ort::session::builder::SessionBuilder;

#[cfg(feature = "cuda")]
fn build_cuda_ep(config: &ModelConfig) -> ort::ep::CUDA {
    let mut cuda = ort::ep::CUDA::default()
        .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
        .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
        .with_conv_max_workspace(false);

    if let Some(limit_mb) = config.cuda_memory_limit_mb {
        let model_mb = config
            .path
            .as_deref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len() / (1024 * 1024))
            .unwrap_or(0);
        if model_mb > 0 && (limit_mb as u64) < model_mb.saturating_mul(2) {
            tracing::warn!(
                model = %config.name,
                limit_mb = limit_mb,
                model_mb = model_mb,
                "cuda_memory_limit_mb is tight relative to model size; BFCArena includes both weights and activations and may OOM on long sequences"
            );
        }
        tracing::info!(
            model = %config.name,
            limit_mb = limit_mb,
            "Enforcing user-configured CUDA EP memory arena limit"
        );
        cuda = cuda.with_memory_limit(limit_mb * 1024 * 1024);
    }
    cuda
}

/// Registers exactly one provider. Falling back to another one is the job of `backend::open`,
/// so `error_on_failure` makes a missing library an error instead of a silent CPU session.
pub fn register(
    builder: SessionBuilder,
    config: &ModelConfig,
    backend: Backend,
    artifact: &Artifact,
) -> Result<SessionBuilder, ort::Error> {
    let _ = (config, artifact); // a CPU-only build uses neither
    match backend {
        #[cfg(feature = "tensorrt")]
        Backend::TensorRt => {
            let ep = crate::backend::tensorrt::build_tensorrt_ep(config, artifact);
            Ok(builder.with_execution_providers([ep.build().error_on_failure()])?)
        }
        #[cfg(feature = "cuda")]
        Backend::Cuda => {
            Ok(builder
                .with_execution_providers([build_cuda_ep(config).build().error_on_failure()])?)
        }
        #[cfg(feature = "coreml")]
        Backend::CoreMl => Ok(builder
            .with_execution_providers([ort::ep::CoreML::default().build().error_on_failure()])?),
        Backend::Cpu => Ok(builder),
        #[allow(unreachable_patterns)] // reachable when a feature is off
        other => Err(ort::Error::new(format!(
            "{} was not compiled into this binary",
            other.canonical_name()
        ))),
    }
}
