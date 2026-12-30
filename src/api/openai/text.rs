//! `/v1/embeddings` and `/v1/rerank`.

use super::types::*;
use crate::adapters::{TaskInput, TaskOutput};
use crate::api::unexpected;
use crate::error::AppError;
use crate::parts::normalize;
use crate::serve::ModelRegistry;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue};
use axum::Json;

pub async fn embeddings(
    State(registry): State<ModelRegistry>,
    Json(request): Json<EmbeddingRequest>,
) -> Result<(HeaderMap, Json<EmbeddingResponse>), AppError> {
    let model = registry.acquire(&request.model).await?;
    let input = TaskInput::Embed {
        texts: request.input.into_vec(),
        truncate: request.truncate,
    };
    let reply = model.run(input).await?;
    let TaskOutput::Vectors(vectors) = reply.output else {
        return Err(unexpected());
    };
    let data = vectors
        .into_iter()
        .enumerate()
        .map(|(index, vector)| EmbeddingObject {
            object: "embedding".to_string(),
            embedding: shorten(vector, request.dimensions),
            index,
        })
        .collect();
    let body = EmbeddingResponse {
        object: "list".to_string(),
        data,
        model: request.model,
        usage: EmbeddingUsage {
            prompt_tokens: reply.tokens,
            total_tokens: reply.tokens,
        },
    };
    Ok((truncation_headers(reply.truncated), Json(body)))
}

/// Keeps the first `dimensions` values and scales them back to unit length.
fn shorten(mut vector: Vec<f32>, dimensions: Option<usize>) -> Vec<f32> {
    if let Some(dimensions) = dimensions.filter(|&d| d < vector.len()) {
        vector.truncate(dimensions);
        normalize(&mut vector);
    }
    vector
}

pub async fn rerank(
    State(registry): State<ModelRegistry>,
    Json(request): Json<RerankRequest>,
) -> Result<(HeaderMap, Json<RerankResponse>), AppError> {
    let model = registry.acquire(&request.model).await?;
    let input = TaskInput::Rerank {
        query: request.query,
        documents: request.documents.clone(),
        truncate: request.truncate,
    };
    let reply = model.run(input).await?;
    let TaskOutput::Scores(scores) = reply.output else {
        return Err(unexpected());
    };
    let mut results: Vec<RerankResult> = scores
        .into_iter()
        .zip(request.documents)
        .enumerate()
        .map(|(index, (relevance_score, document))| RerankResult {
            index,
            relevance_score,
            document: Some(document),
        })
        .collect();
    results.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
    if let Some(top_n) = request.top_n {
        results.truncate(top_n);
    }
    let tokens = reply.tokens;
    let body = RerankResponse {
        id: "rerank-0".to_string(),
        model: request.model,
        results,
        usage: RerankUsage {
            prompt_tokens: tokens,
            total_tokens: tokens,
        },
        meta: RerankMeta {
            api_version: RerankMetaApiVersion {
                version: "1".to_string(),
            },
            billed_units: serde_json::json!({ "search_units": 1 }),
            tokens: RerankTokens {
                input_tokens: tokens,
                output_tokens: 0,
            },
        },
    };
    Ok((truncation_headers(reply.truncated), Json(body)))
}

fn truncation_headers(items: usize) -> HeaderMap {
    let mut headers = HeaderMap::new();
    if items > 0 {
        headers.insert(
            HeaderName::from_static("x-jetort-truncated"),
            HeaderValue::from_static("true"),
        );
        headers.insert(
            HeaderName::from_static("x-jetort-truncated-items"),
            items.into(),
        );
    }
    headers
}
