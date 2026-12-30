use crate::config::ModelConfig;
use crate::error::AppError;
use tracing::info;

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
            crate::model::hf::resolve_from_hf_cache(hf_repo, config.hf_file.as_deref())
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finds_tokenizer_nested_under_source() {
        let path = std::env::temp_dir().join(format!("jetort-tok-{}", std::process::id()));
        let nested = path.join("source").join("tokenizer");
        std::fs::create_dir_all(&nested).unwrap();
        let file = nested.join("tokenizer.json");
        std::fs::write(&file, "{}").unwrap();
        assert_eq!(find_local_tokenizer_file(&path).unwrap(), file);
        std::fs::remove_dir_all(&path).unwrap();
    }
}
