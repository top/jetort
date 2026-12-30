//! OpenAI-compatible endpoints, plus the common rerank extension.

pub mod audio;
pub mod text;
pub mod types;

use crate::error::AppError;
use crate::serve::{ModelRegistry, ModelStatus};
use crate::task::ModelTask;
use axum::extract::{Path, State};
use axum::Json;
use types::{ModelCard, ModelListResponse, ModelMeta};

pub async fn list_models(State(registry): State<ModelRegistry>) -> Json<ModelListResponse> {
    Json(ModelListResponse {
        object: "list".to_string(),
        data: registry.statuses().into_iter().map(model_card).collect(),
    })
}

/// Looking at a model never loads it.
pub async fn get_model(
    Path(name): Path<String>,
    State(registry): State<ModelRegistry>,
) -> Result<Json<ModelCard>, AppError> {
    Ok(Json(model_card(registry.status(&name)?)))
}

fn model_card(status: ModelStatus) -> ModelCard {
    let names = |specs: Vec<crate::tensor::TensorSpec>| specs.into_iter().map(|s| s.name).collect();
    ModelCard {
        id: status.public_name,
        object: "model".to_string(),
        created: status.created,
        owned_by: "jetort".to_string(),
        shutdown_date: None,
        meta: Some(ModelMeta {
            engine: "onnxruntime".to_string(),
            provider: status.backend.map(str::to_string),
            state: status.state.to_string(),
            active_requests: status.active_requests,
            context_length: status.context_len,
            size: status.file_bytes,
            inputs: names(status.graph.inputs),
            outputs: names(status.graph.outputs),
            endpoints: endpoints(status.task, &status.name),
            precision: status.precision,
        }),
    }
}

fn endpoints(task: ModelTask, name: &str) -> Vec<String> {
    let paths: &[&str] = match task {
        ModelTask::Decision => &["/v1/decision", "/v1/systemone"],
        ModelTask::Rerank => &["/v1/rerank"],
        ModelTask::Embedding => &["/v1/embeddings"],
        ModelTask::Asr => &["/v1/audio/transcriptions"],
        ModelTask::Tts => &["/v1/audio/speech"],
        ModelTask::Classification | ModelTask::Custom | ModelTask::Auto => {
            return vec![format!("/v2/models/{name}/infer")]
        }
    };
    paths.iter().map(|path| path.to_string()).collect()
}
