//! HTTP. Handlers translate between a wire format and `adapters::{TaskInput, TaskOutput}`;
//! everything else happens in `serve`.

mod admin;
mod error;
mod health;
mod kserve;
mod middleware;
mod openai;
mod system_one;

use crate::error::AppError;
use crate::serve::ModelRegistry;
use axum::extract::DefaultBodyLimit;
use axum::middleware::from_fn;
use axum::routing::{get, post};
use axum::Router;
use tower_http::cors::CorsLayer;

/// Largest audio file or raw tensor request.
const MAX_UPLOAD: usize = 50 * 1024 * 1024;

pub fn create_router(registry: ModelRegistry) -> Router {
    let large = Router::new()
        .route(
            "/v1/audio/transcriptions",
            post(openai::audio::transcriptions),
        )
        .route("/v2/models/:model_name/infer", post(kserve::infer))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD));

    let public = Router::new()
        // Models
        .route("/v1/models", get(openai::list_models))
        .route("/models", get(openai::list_models))
        .route("/v1/models/:model_name", get(openai::get_model))
        .route("/models/:model_name", get(openai::get_model))
        .route("/v2/models/:model_name", get(kserve::metadata))
        // Health
        .route("/v1/health/memory", get(health::memory))
        .route("/v2/health/memory", get(health::memory))
        .route("/health/memory", get(health::memory))
        .route("/v2/health/live", get(health::live))
        .route("/health/live", get(health::live))
        .route("/v2/health/ready", get(health::ready))
        .route("/health/ready", get(health::ready))
        .route("/metrics", get(health::metrics))
        // Text
        .route("/v1/embeddings", post(openai::text::embeddings))
        .route("/embeddings", post(openai::text::embeddings))
        .route("/v1/rerank", post(openai::text::rerank))
        .route("/rerank", post(openai::text::rerank))
        // Decisions
        .route("/v1/decision", post(system_one::decide))
        .route("/decision", post(system_one::decide))
        .route("/v1/decide", post(system_one::decide))
        .route("/decide", post(system_one::decide))
        .route("/v1/systemone", post(system_one::decide))
        .route("/systemone", post(system_one::decide))
        // Audio
        .route("/v1/audio/speech", post(openai::audio::speech))
        .route("/audio/speech", post(openai::audio::speech))
        .merge(large)
        // Browsers may use the models, but never the management routes below.
        .layer(CorsLayer::permissive());

    let admin = Router::new()
        .route("/v2/repository/models/:model_name/load", post(admin::load))
        .route(
            "/v2/repository/models/:model_name/unload",
            post(admin::unload),
        )
        .layer(from_fn(admin::local_only));

    public
        .merge(admin)
        .layer(from_fn(middleware::default_to_json))
        .layer(from_fn(middleware::log_requests))
        .with_state(registry)
}

/// The adapter answered with something other than what the request asks for.
fn unexpected() -> AppError {
    AppError::Internal("the adapter returned an answer of another kind".to_string())
}
