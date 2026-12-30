//! How much memory a model needs before anything about it has been measured.

use crate::backend::tensorrt::cached_engine_bytes;
use crate::config::ModelConfig;
use crate::model::Description;
use std::path::{Path, PathBuf};

const UNKNOWN_MB: usize = 512;

/// Weights times 1.5 plus a fixed share. Once a TensorRT engine exists it replaces the ONNX
/// weights in memory, so its size counts instead.
pub fn estimate_mb(config: &ModelConfig, model: Option<&Description>) -> usize {
    let bytes = cached_engine_bytes(config).or_else(|| model.map(|m| weight_bytes(&m.graph)));
    bytes.map_or(UNKNOWN_MB, |bytes| {
        bytes.div_ceil(1 << 20) as usize * 3 / 2 + 256
    })
}

/// Memory to keep free on top of a model: an eighth of a quarter of the machine, in bounds.
pub fn headroom_mb(total_mb: f64) -> usize {
    (total_mb as usize / 32).clamp(256, 512)
}

/// The graph and its external weights. A `<file>.data` sidecar holds all of them; otherwise
/// every other file of the directory may, except further graphs.
fn weight_bytes(graph: &Path) -> u64 {
    let len = |path: &Path| path.metadata().map_or(0, |meta| meta.len());
    let sidecar = PathBuf::from(format!("{}.data", graph.display()));
    if sidecar.is_file() {
        return len(graph) + len(&sidecar);
    }
    let siblings = graph.parent().and_then(|dir| std::fs::read_dir(dir).ok());
    let others: u64 = siblings
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && path != graph)
        .filter(|path| path.extension().is_none_or(|ext| ext != "onnx"))
        .map(|path| len(&path))
        .sum();
    len(graph) + others
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headroom_is_bounded() {
        assert_eq!(headroom_mb(0.0), 256);
        assert_eq!(headroom_mb(16_384.0), 512);
        assert_eq!(headroom_mb(65_536.0), 512);
    }

    #[test]
    fn weights_do_not_include_other_models_of_the_bundle() {
        let dir = std::env::temp_dir().join(format!("jetort-weights-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let graph = dir.join("model.onnx");
        std::fs::write(&graph, vec![0u8; 1024]).unwrap();
        std::fs::write(dir.join("other_precision.onnx"), vec![0u8; 1 << 20]).unwrap();
        std::fs::write(dir.join("weights.bin"), vec![0u8; 10]).unwrap();
        assert_eq!(weight_bytes(&graph), 1034);
        std::fs::write(dir.join("model.onnx.data"), vec![0u8; 2048]).unwrap();
        assert_eq!(weight_bytes(&graph), 3072);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
