//! Process-wide ONNX Runtime setup.

use std::env;
use tracing::info;

/// Loads the ONNX Runtime library and routes its log. Call once, before the first session.
pub fn init(configured_path: Option<&str>) -> Result<(), Box<dyn std::error::Error>> {
    let setup = |b: ort::environment::EnvironmentBuilder| {
        b.with_logger(std::sync::Arc::new(
            |level, _category, id, location, message| {
                // Suppress verbose TRT internal importer probes, tactic evaluations, and allocator noise
                let is_noisy_internal = location.contains("ModelImporter")
                    || location.contains("onnxOpCheckers")
                    || location.contains("checkFallback")
                    || location.contains("bfc_arena")
                    || location.contains("BFCArena")
                    || location.contains("defaultAllocator")
                    || location.contains("optimizer.cpp")
                    || message.contains("ModelImporter")
                    || message.contains("onnxOpCheckers")
                    || message.contains("checkFallback")
                    || message.contains("Plugin not found")
                    || message.contains("creator &&")
                    || message.contains("Tactic Device request")
                    || message.contains("Skipping tactic")
                    || message.contains("UNSUPPORTED_STATE")
                    || message.contains("End node")
                    || message.contains("--- Node of")
                    || message.contains("In node:")
                    || message.contains("BFCArena::AllocateRawInternal")
                    || message.contains("Failed to allocate memory for requested buffer")
                    || message.contains("Failed to parse ONNX model")
                    || message.contains("Builder failed to build")
                    || message.contains("defaultAllocator")
                    || message.contains("Requested amount of GPU memory")
                    || message.contains("could not be allocated")
                    || message.contains("IBuilder::buildSerializedNetwork")
                    || message.contains("Could not find any implementation for node")
                    || message.contains("Could not find a CPU kernel")
                    || message.contains("insufficient workspace")
                    || message.contains("computeCosts")
                    || message.contains("ForeignNode");

                if is_noisy_internal {
                    tracing::debug!(target: "ort::internal", id = %id, location = %location, "{message}");
                    return;
                }

                match level {
                    ort::logging::LogLevel::Verbose => tracing::trace!(target: "ort", id = %id, "{message}"),
                    ort::logging::LogLevel::Info => tracing::info!(target: "ort", id = %id, "{message}"),
                    ort::logging::LogLevel::Warning => tracing::warn!(target: "ort", id = %id, "{message}"),
                    ort::logging::LogLevel::Error | ort::logging::LogLevel::Fatal => {
                        tracing::error!(target: "ort", id = %id, "{message}");
                    }
                }
            },
        ))
    };

    // 1. Explicit path in config.yaml
    if let Some(path) = configured_path {
        info!("Loading ONNX Runtime from config: {}", path);
        setup(ort::init_from(path)?).commit();
        return Ok(());
    }

    // 2. Standard environment variable ORT_DYLIB_PATH
    if let Ok(path) = env::var("ORT_DYLIB_PATH") {
        info!("Loading ONNX Runtime from ORT_DYLIB_PATH: {}", path);
        setup(ort::init_from(&path)?).commit();
        return Ok(());
    }

    // 3. System installed library path (/usr/local/lib)
    if std::path::Path::new("/usr/local/lib/libonnxruntime.so").exists() {
        if let Ok(builder) = ort::init_from("/usr/local/lib/libonnxruntime.so") {
            info!("Loading ONNX Runtime from /usr/local/lib/libonnxruntime.so");
            setup(builder).commit();
            return Ok(());
        }
    }

    // 4. Local directory check (e.g. adjacent to binary or in ./lib)
    let local_paths = [
        "libonnxruntime.so",
        "lib/libonnxruntime.so",
        "target/release/libonnxruntime.so",
    ];
    for p in local_paths {
        if std::path::Path::new(p).exists() {
            if let Ok(builder) = ort::init_from(p) {
                info!("Loading ONNX Runtime from local path: {}", p);
                setup(builder).commit();
                return Ok(());
            }
        }
    }

    // 5. Default: load from system dynamic library paths (/usr/local/lib, /usr/lib, ldconfig cache)
    setup(ort::init()).commit();
    Ok(())
}
