//! The layer rules of `docs/ARCHITECTURE.md`, checked on the source text.

use std::fs;
use std::path::{Path, PathBuf};

/// From bottom to top. A module may use its own layer and those below it.
const LAYERS: &[&[&str]] = &[
    &["error", "memory", "task", "tensor", "config"],
    &["model", "parts"],
    &["backend"],
    &["engine"],
    &["adapters"],
    &["serve"],
    &["api"],
    &["main", "lib"],
];

/// Files longer than this usually do two things.
const MAX_LINES: usize = 1000;

fn sources(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            sources(&path, found);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            found.push(path);
        }
    }
}

/// `(module, path, code without comments and tests)` of every source file.
fn files() -> Vec<(String, String, String)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut found = Vec::new();
    sources(&root, &mut found);
    found
        .into_iter()
        .map(|path| {
            let relative = path.strip_prefix(&root).unwrap();
            let first = relative
                .components()
                .next()
                .unwrap()
                .as_os_str()
                .to_string_lossy();
            let text = fs::read_to_string(&path).unwrap();
            assert!(
                text.lines().count() <= MAX_LINES,
                "{} has more than {MAX_LINES} lines: split it by responsibility",
                relative.display()
            );
            let code = text.split("#[cfg(test)]\nmod tests").next().unwrap();
            let code: Vec<&str> = code
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect();
            (
                first.trim_end_matches(".rs").to_string(),
                relative.display().to_string(),
                code.join("\n"),
            )
        })
        .collect()
}

fn layer(module: &str) -> usize {
    LAYERS
        .iter()
        .position(|layer| layer.contains(&module))
        .unwrap_or_else(|| {
            panic!("module '{module}' has no layer: add it to docs/ARCHITECTURE.md and to LAYERS")
        })
}

#[test]
fn dependencies_point_downwards() {
    for (module, path, code) in files() {
        let own = layer(&module);
        for reference in code.split("crate::").skip(1) {
            let used: String = reference
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            // `use crate::{a, b}` would hide what is used.
            assert!(
                !used.is_empty(),
                "{path}: import one module per line after 'crate::'"
            );
            let same_module = used == module;
            let below = layer(&used) < own || (own == 0 && layer(&used) == 0);
            assert!(
                same_module || below,
                "{path} uses crate::{used}, which is not below it"
            );
        }
    }
}

#[test]
fn only_the_backend_knows_onnx_runtime() {
    for (module, path, code) in files() {
        let uses_ort = code.contains("ort::") || code.contains("use ort");
        // `ort::` also ends words such as `short::`; a hit must start an identifier.
        let really = uses_ort
            && code
                .match_indices("ort::")
                .any(|(at, _)| !code[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_'));
        assert!(!really || module == "backend", "{path} uses ort directly");
    }
}

/// The promise behind "a new model needs no change in the engine".
#[test]
fn engine_and_backend_do_not_know_tasks() {
    let forbidden = [
        "ModelTask",
        "DecisionContract",
        ".task",
        "decision_contract",
        "pooling",
    ];
    for (module, path, code) in files() {
        if module == "engine" || module == "backend" {
            for word in forbidden {
                assert!(!code.contains(word), "{path} mentions '{word}'");
            }
        }
    }
}
