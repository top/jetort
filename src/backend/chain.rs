//! One execution-provider chain for single-pass ONNX sessions.
//!
//! The name returned by [`Backend::canonical_name`] is the only provider string
//! logs, `/v1/models`, KServe metadata, and the session pool may use.
//!
//! Jetson is the supported target; CPU is for development and tests.

/// Backend this binary can actually execute on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    TensorRt,
    Cuda,
    CoreMl,
    Cpu,
}

impl Backend {
    /// Display name. This is also the value stored as `active_provider`.
    pub fn canonical_name(self) -> &'static str {
        match self {
            Backend::TensorRt => "TensorRT",
            Backend::Cuda => "CUDA",
            Backend::CoreMl => "CoreML",
            Backend::Cpu => "CPU",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        let lower = trimmed.to_ascii_lowercase();
        let head = lower
            .split('(')
            .next()
            .unwrap_or(lower.as_str())
            .trim()
            .trim_end_matches([' ', '-']);
        match head {
            "tensorrt" | "trt" => Some(Backend::TensorRt),
            "cuda" => Some(Backend::Cuda),
            "coreml" => Some(Backend::CoreMl),
            "cpu" => Some(Backend::Cpu),
            _ => None,
        }
    }

    pub fn is_compiled_in(self) -> bool {
        match self {
            Backend::Cpu => true,
            Backend::Cuda => cfg!(feature = "cuda"),
            Backend::TensorRt => cfg!(feature = "tensorrt"),
            Backend::CoreMl => cfg!(feature = "coreml"),
        }
    }
}

/// Build target. Runtime walks only the backends compiled into this binary,
/// in the order of the target the binary was built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeployTarget {
    Jetson,
    LinuxNvidia,
    Macos,
    Cpu,
}

pub fn chain_for_target(target: DeployTarget) -> &'static [Backend] {
    match target {
        DeployTarget::Jetson | DeployTarget::LinuxNvidia => {
            &[Backend::TensorRt, Backend::Cuda, Backend::Cpu]
        }
        DeployTarget::Macos => &[Backend::CoreMl, Backend::Cpu],
        DeployTarget::Cpu => &[Backend::Cpu],
    }
}

pub fn compiled_runtime_target() -> DeployTarget {
    if cfg!(target_os = "macos") {
        DeployTarget::Macos
    } else if cfg!(target_os = "linux")
        && cfg!(target_arch = "aarch64")
        && (cfg!(feature = "cuda") || cfg!(feature = "tensorrt"))
    {
        DeployTarget::Jetson
    } else if cfg!(target_os = "linux") && (cfg!(feature = "cuda") || cfg!(feature = "tensorrt")) {
        DeployTarget::LinuxNvidia
    } else {
        DeployTarget::Cpu
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FallbackReason {
    LibraryMissing { detail: String },
    DeviceMissing { detail: String },
    EpNotCompiled { detail: String },
    SessionCreateFailed { detail: String },
}

impl FallbackReason {
    pub fn kind_label(&self) -> &'static str {
        match self {
            FallbackReason::LibraryMissing { .. } => "library missing",
            FallbackReason::DeviceMissing { .. } => "device missing",
            FallbackReason::EpNotCompiled { .. } => "EP not compiled",
            FallbackReason::SessionCreateFailed { .. } => "session create failed",
        }
    }

    fn detail(&self) -> &str {
        match self {
            FallbackReason::LibraryMissing { detail }
            | FallbackReason::DeviceMissing { detail }
            | FallbackReason::EpNotCompiled { detail }
            | FallbackReason::SessionCreateFailed { detail } => detail,
        }
    }

    /// Warning text. Callers log this with `tracing::warn`.
    pub fn warning_line(&self, fallen_back_to: &str) -> String {
        format!(
            "⚠️ Falling back to {}: {} ({})",
            fallen_back_to,
            self.kind_label(),
            self.detail()
        )
    }
}

impl std::fmt::Display for FallbackReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind_label(), self.detail())
    }
}

pub fn classify_provider_failure(err: &str) -> FallbackReason {
    let lower = err.to_ascii_lowercase();
    if lower.contains("not compiled") || lower.contains("was not compiled") {
        FallbackReason::EpNotCompiled {
            detail: err.to_string(),
        }
    } else if lower.contains("libnvinfer")
        || lower.contains("library")
        || lower.contains("dlopen")
        || lower.contains("cannot open shared object")
        || lower.contains("image not found")
    {
        FallbackReason::LibraryMissing {
            detail: err.to_string(),
        }
    } else if lower.contains("no cuda")
        || lower.contains("device")
        || lower.contains("driver")
        || lower.contains("insufficient")
        || lower.contains("memory")
    {
        FallbackReason::DeviceMissing {
            detail: err.to_string(),
        }
    } else {
        FallbackReason::SessionCreateFailed {
            detail: err.to_string(),
        }
    }
}

/// The configured chain with TensorRT taken out.
pub fn without_tensorrt(configured: &[String]) -> Vec<String> {
    selection_plan(configured)
        .walk
        .into_iter()
        .filter(|backend| *backend != Backend::TensorRt)
        .map(|backend| backend.canonical_name().to_string())
        .collect()
}

#[derive(Debug, Clone)]
pub struct SelectionPlan {
    pub requested: Backend,
    pub walk: Vec<Backend>,
    pub fallback_warnings: Vec<String>,
}

/// Preferred order for this binary, then drop backends that were not compiled in.
/// Each dropped backend produces a fallback warning whose target is the next
/// backend that will actually be tried.
pub fn selection_plan(configured: &[String]) -> SelectionPlan {
    let auto = configured.is_empty()
        || configured
            .iter()
            .any(|provider| provider.eq_ignore_ascii_case("auto"));
    let preferred: Vec<Backend> = if auto {
        chain_for_target(compiled_runtime_target()).to_vec()
    } else {
        let mut list = Vec::new();
        for name in configured {
            if name.eq_ignore_ascii_case("auto") {
                continue;
            }
            if let Some(backend) = Backend::parse(name) {
                if !list.contains(&backend) {
                    list.push(backend);
                }
            }
        }
        if !list.contains(&Backend::Cpu) {
            list.push(Backend::Cpu);
        }
        list
    };

    let walk: Vec<Backend> = preferred
        .iter()
        .copied()
        .filter(|backend| backend.is_compiled_in())
        .collect();
    let mut fallback_warnings = Vec::new();
    for (index, backend) in preferred.iter().enumerate() {
        if backend.is_compiled_in() {
            continue;
        }
        let target = preferred[index + 1..]
            .iter()
            .find(|next| next.is_compiled_in())
            .or_else(|| walk.last());
        if let Some(target) = target {
            let reason = FallbackReason::EpNotCompiled {
                detail: format!(
                    "{} is not compiled into this binary",
                    backend.canonical_name()
                ),
            };
            fallback_warnings.push(reason.warning_line(target.canonical_name()));
        }
    }
    let requested = walk.first().copied().unwrap_or(Backend::Cpu);
    SelectionPlan {
        requested,
        walk,
        fallback_warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arch_selection_walks_only_compiled_backends() {
        let plan = selection_plan(&["auto".to_string()]);
        assert!(plan.walk.iter().all(|backend| backend.is_compiled_in()));
        assert_eq!(plan.walk.last().copied(), Some(Backend::Cpu));
        assert_eq!(plan.requested, plan.walk[0]);
    }

    #[test]
    fn arch_fallback_warning_names_target_and_reason() {
        let line = FallbackReason::LibraryMissing {
            detail: "libnvinfer.so".to_string(),
        }
        .warning_line("CUDA");
        assert!(line.contains('⚠'));
        assert!(line.contains("Falling back to CUDA"));
        assert!(line.contains("library missing"));
        assert!(line.contains("libnvinfer.so"));

        let device = classify_provider_failure("insufficient system memory");
        assert!(device.warning_line("CPU").contains("device missing"));
        let missing = classify_provider_failure("libnvinfer.so: cannot open shared object");
        assert!(missing.warning_line("CUDA").contains("library missing"));
        let compiled = classify_provider_failure("feature 'tensorrt' was not compiled");
        assert!(compiled.warning_line("CUDA").contains("EP not compiled"));
        let session = classify_provider_failure("IBuilder::buildSerializedNetwork failed");
        assert!(session
            .warning_line("CUDA")
            .contains("session create failed"));
    }

    #[test]
    fn without_tensorrt_always_leaves_a_backend() {
        let list = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!(without_tensorrt(&list(&["trt"])), ["CPU"]);
        assert!(!without_tensorrt(&list(&["auto"])).contains(&"TensorRT".to_string()));
        assert!(!without_tensorrt(&[]).is_empty());
    }
}
