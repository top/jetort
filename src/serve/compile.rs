//! TensorRT engines are built in a child process: a build takes minutes and several times the
//! model's memory, and the builder gives that memory back only when its process exits.

use crate::backend::{self, Artifact};
use crate::config::ModelConfig;
use crate::error::AppError;
use crate::model::Description;
use std::process::Stdio;
use tokio::io::AsyncWriteExt;

/// Value of the hidden `--compile-model` option: read the model's configuration from stdin.
pub const FROM_STDIN: &str = "-";

/// Runs this executable again to build the engine of one model.
pub async fn compile_in_child(config: &ModelConfig) -> Result<(), AppError> {
    let failed = |error: std::io::Error| AppError::Internal(format!("engine builder: {error}"));
    let json = serde_json::to_vec(config)
        .map_err(|error| AppError::Internal(format!("engine builder: {error}")))?;
    let mut child = tokio::process::Command::new(std::env::current_exe().map_err(failed)?)
        .args(["--compile-model", FROM_STDIN])
        .stdin(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(failed)?;
    // Dropping the pipe afterwards marks the end of input.
    let mut stdin = child.stdin.take().expect("stdin is piped");
    stdin.write_all(&json).await.map_err(failed)?;
    drop(stdin);
    let status = child.wait().await.map_err(failed)?;
    if status.success() {
        Ok(())
    } else {
        Err(AppError::Inference(format!(
            "engine builder for '{}' ended with {status}",
            config.name
        )))
    }
}

/// The child's side.
pub fn compile_from_stdin() -> Result<(), AppError> {
    let config: ModelConfig = serde_json::from_reader(std::io::stdin())
        .map_err(|error| AppError::Config(format!("model configuration on stdin: {error}")))?;
    let model = Description::resolve(&config)?;
    let artifact = Artifact::prepare(&config, &model.graph, &model.inspection);
    backend::build_tensorrt(&config, &artifact)
}
