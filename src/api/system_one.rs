//! Closed questions (`/v1/decision`, `/v1/systemone`).

use super::unexpected;
use crate::adapters::decision::{validate_entry, Answer, Question};
use crate::adapters::{TaskInput, TaskOutput};
use crate::error::AppError;
use crate::serve::ModelRegistry;
use axum::extract::{Request, State};
use axum::http::HeaderValue;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_BODY: usize = 16 * 1024 * 1024;

#[derive(Deserialize)]
struct SystemOneRequest {
    model: String,
    state: Value,
    questions: BTreeMap<String, Question>,
}

#[derive(Serialize)]
struct SystemOneResponse {
    model: String,
    answers: BTreeMap<String, Answer>,
    usage: SystemOneUsage,
}

#[derive(Serialize)]
struct SystemOneUsage {
    input_tokens: usize,
    output_tokens: usize,
}

/// This protocol reports malformed requests as 422, and always names the request.
pub async fn decide(State(registry): State<ModelRegistry>, request: Request) -> Response {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut response = match answer(registry, request).await {
        Ok(body) => Json(body).into_response(),
        Err(error) => error.into_response(),
    };
    if let Ok(id) = HeaderValue::from_str(&format!("systemone-{nanos}")) {
        response.headers_mut().insert("x-typesafe-request-id", id);
    }
    response
}

async fn answer(registry: ModelRegistry, request: Request) -> Result<SystemOneResponse, AppError> {
    let body = axum::body::to_bytes(request.into_body(), MAX_BODY)
        .await
        .map_err(|error| {
            AppError::Unprocessable(format!("failed to read request body: {error}"))
        })?;
    let SystemOneRequest {
        model,
        state,
        questions,
    } = serde_json::from_slice(&body)
        .map_err(|error| AppError::Unprocessable(format!("invalid request body: {error}")))?;
    if model.trim().is_empty() {
        return Err(AppError::Unprocessable(
            "model must not be empty".to_string(),
        ));
    }
    validate_entry(&state, "state")?;
    if questions.is_empty() {
        return Err(AppError::Unprocessable(
            "questions must contain at least one question".to_string(),
        ));
    }

    let model = registry.acquire(&model).await?;
    let reply = model.run(TaskInput::Decide { state, questions }).await?;
    let TaskOutput::Answers(answers) = reply.output else {
        return Err(unexpected());
    };
    Ok(SystemOneResponse {
        model: model.description.public_name().to_string(),
        answers,
        usage: SystemOneUsage {
            input_tokens: reply.tokens,
            output_tokens: 0,
        },
    })
}
