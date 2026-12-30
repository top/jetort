//! Liveness, readiness and metrics.

use crate::memory::get_memory_snapshot;
use crate::serve::{ModelRegistry, ModelStatus};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::IntoResponse;
use axum::Json;
use serde_json::{json, Value};
use std::fmt::Write;

pub async fn live() -> Json<Value> {
    Json(json!({ "live": true }))
}

/// 503 until the startup models had their turn. Models that are ready serve before that.
pub async fn ready(State(registry): State<ModelRegistry>) -> (StatusCode, Json<Value>) {
    let ready = registry.is_ready();
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(json!({ "ready": ready })))
}

pub async fn memory(State(registry): State<ModelRegistry>) -> Json<Value> {
    let models: Vec<Value> = registry
        .statuses()
        .into_iter()
        .filter(|status| status.metrics.is_some())
        .map(|status| {
            json!({
                "model": status.name,
                "provider": status.backend,
                "fallback_active": status.fallback,
                "memory_mb": status.memory_mb,
                "metrics": status.metrics,
            })
        })
        .collect();
    let mut body = json!(get_memory_snapshot());
    body["models"] = json!(models);
    Json(body)
}

pub async fn metrics(State(registry): State<ModelRegistry>) -> impl IntoResponse {
    let body = prometheus(&registry.statuses());
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}

/// All samples of a metric must stand together under one header.
fn prometheus(models: &[ModelStatus]) -> String {
    let snapshot = get_memory_snapshot();
    let mut out = String::new();
    let header = |out: &mut String, name: &str, kind: &str, help: &str| {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    };
    for (name, help, value) in [
        (
            "jetort_process_rss_mb",
            "Process resident set size in MiB.",
            snapshot.process_rss_mb,
        ),
        (
            "jetort_system_available_mb",
            "System available memory in MiB.",
            snapshot.system_available_mb,
        ),
    ] {
        header(&mut out, name, "gauge", help);
        let _ = writeln!(out, "{name} {value:.3}");
    }

    let label = |value: &str| {
        value
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
    };
    let resident: Vec<_> = models
        .iter()
        .filter_map(|model| {
            let labels = format!(
                "model=\"{}\",provider=\"{}\"",
                label(&model.name),
                label(model.backend.unwrap_or("none"))
            );
            Some((labels, model.metrics.as_ref()?.counters(), model.fallback))
        })
        .collect();
    let Some((_, counters, _)) = resident.first() else {
        return out;
    };
    for (index, (counter, help, _)) in counters.iter().enumerate() {
        let name = format!("jetort_model_{counter}_total");
        header(&mut out, &name, "counter", help);
        for (labels, counters, _) in &resident {
            let _ = writeln!(out, "{name}{{{labels}}} {}", counters[index].2);
        }
    }
    let name = "jetort_model_fallback_active";
    header(
        &mut out,
        name,
        "gauge",
        "Whether a fallback session is resident (1 or 0).",
    );
    for (labels, _, fallback) in &resident {
        let _ = writeln!(
            out,
            "{name}{{{labels},fallback=\"{}\"}} {}",
            fallback.unwrap_or("none"),
            u8::from(fallback.is_some())
        );
    }
    out
}
