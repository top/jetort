//! Loading and unloading models. Only for the machine the server runs on.

use crate::config::ModelConfig;
use crate::error::AppError;
use crate::serve::ModelRegistry;
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use std::net::SocketAddr;

/// These endpoints open any file the server can read and can push out running models. They take
/// no credentials, so they answer only to a program on this machine: not to other hosts, not
/// to web pages (`Origin`), and not through a proxy that would make a stranger look local.
pub async fn local_only(request: Request, next: Next) -> Response {
    let peer = request.extensions().get::<ConnectInfo<SocketAddr>>();
    let local = peer.is_some_and(|ConnectInfo(peer)| peer.ip().to_canonical().is_loopback());
    let relayed = [header::ORIGIN.as_str(), "x-forwarded-for", "forwarded"]
        .iter()
        .any(|name| request.headers().contains_key(*name));
    if local && !relayed {
        return next.run(request).await;
    }
    let message = "model management is only available from the machine the server runs on";
    (
        StatusCode::FORBIDDEN,
        Json(serde_json::json!({ "error": message })),
    )
        .into_response()
}

pub async fn load(
    Path(name): Path<String>,
    State(registry): State<ModelRegistry>,
    Json(config): Json<ModelConfig>,
) -> Result<StatusCode, AppError> {
    // The name becomes a cache directory.
    if name.trim().is_empty() || name.starts_with('.') || name.contains(['/', '\\']) {
        return Err(AppError::InvalidInput(format!(
            "'{name}' cannot be a model name"
        )));
    }
    let config = ModelConfig { name, ..config };
    tokio::task::spawn_blocking(move || registry.load_model(config))
        .await
        .map_err(|error| AppError::Internal(error.to_string()))?;
    Ok(StatusCode::ACCEPTED)
}

pub async fn unload(
    Path(name): Path<String>,
    State(registry): State<ModelRegistry>,
) -> Result<StatusCode, AppError> {
    registry.unload_model(&name)?;
    Ok(StatusCode::OK)
}
