//! Applied to every request.

use axum::extract::Request;
use axum::http::header::{HeaderValue, CONTENT_TYPE};
use axum::http::Method;
use axum::middleware::Next;
use axum::response::Response;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tracing::Instrument;

static REQUEST_SEQUENCE: AtomicU64 = AtomicU64::new(1);

/// Middleware that defaults or normalizes Content-Type to application/json
/// for POST/PUT/PATCH requests when omitted or sent as text/plain or application/x-www-form-urlencoded (e.g. raw curl -d).
pub async fn default_to_json(mut req: Request, next: Next) -> Response {
    let method = req.method();
    if method == Method::POST || method == Method::PUT || method == Method::PATCH {
        let should_force_json = match req.headers().get(CONTENT_TYPE) {
            None => true,
            Some(val) => {
                if let Ok(s) = val.to_str() {
                    s.is_empty()
                        || s.contains("application/x-www-form-urlencoded")
                        || s.contains("text/plain")
                        || s.contains("*/*")
                } else {
                    true
                }
            }
        };

        if should_force_json {
            req.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
    }

    next.run(req).await
}

pub async fn log_requests(req: Request, next: Next) -> Response {
    let request_id = req
        .headers()
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            let millis = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis();
            let sequence = REQUEST_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            format!("req-{millis:x}-{sequence:x}")
        });
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let span = tracing::info_span!(
        "http_request",
        request_id = %request_id,
        method = %method,
        path = %path
    );
    let started = Instant::now();
    tracing::info!(
        parent: &span,
        content_length = req
            .headers()
            .get(axum::http::header::CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("-"),
        "request started"
    );

    let mut abort_guard = RequestCompletionGuard {
        span: span.clone(),
        started,
        completed: false,
    };

    let mut response = next.run(req).instrument(span.clone()).await;
    abort_guard.completed = true;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let memory = crate::memory::get_memory_snapshot();
    tracing::info!(
        parent: &span,
        status = response.status().as_u16(),
        latency_ms = elapsed_ms,
        rss_mb = memory.process_rss_mb,
        system_available_mb = memory.system_available_mb,
        "request completed"
    );
    if let Ok(value) = HeaderValue::from_str(&request_id) {
        response.headers_mut().insert("x-request-id", value);
    }
    response
}

struct RequestCompletionGuard {
    span: tracing::Span,
    started: std::time::Instant,
    completed: bool,
}

impl Drop for RequestCompletionGuard {
    fn drop(&mut self) {
        if !self.completed {
            tracing::warn!(
                parent: &self.span,
                latency_ms = self.started.elapsed().as_secs_f64() * 1000.0,
                "request aborted before completion"
            );
        }
    }
}
