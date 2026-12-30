use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use http_body_util::BodyExt;
use jetort::{api::create_router, config::AppConfig, serve::ModelRegistry};
use serde_json::Value;
use tower::ServiceExt;

#[tokio::test]
async fn test_health_live_endpoint() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let response = app
        .oneshot(
            Request::builder()
                .uri("/v2/health/live")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.headers().contains_key("x-request-id"));

    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["live"], true);
}

#[tokio::test]
async fn test_preserves_request_id() {
    let app = create_router(ModelRegistry::new());
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v2/health/live")
                .header("x-request-id", "caller-request-42")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(
        response.headers().get("x-request-id").unwrap(),
        "caller-request-42"
    );
}

#[tokio::test]
async fn test_health_ready_endpoint_empty_registry() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let response = app
        .oneshot(
            Request::builder()
                .uri("/v2/health/ready")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    // With 0 models loaded, service is not ready
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);

    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["ready"], false);
}

#[tokio::test]
async fn test_model_not_found_metadata() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let response = app
        .oneshot(
            Request::builder()
                .uri("/v2/models/non-existent-model")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert!(json["error"].as_str().unwrap().contains("not found"));
}

#[tokio::test]
async fn test_model_not_found_infer() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let req_body = serde_json::json!({
        "inputs": [
            {
                "name": "input_ids",
                "shape": [1, 2],
                "datatype": "INT64",
                "data": [1, 2]
            }
        ]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v2/models/unknown-model/infer")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_unloaded_model_returns_retryable_service_unavailable() {
    let config: AppConfig = serde_yaml::from_str(
        r#"
models:
  - name: lazy-model
    alias: Lazy-Public-Alias
    path: /nonexistent/model.onnx
    load_on_startup: false
"#,
    )
    .unwrap();
    let registry = ModelRegistry::new();
    registry.init_from_config(&config).await;
    let app = create_router(registry);

    let models_response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let models_body = models_response
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes();
    let models_json: Value = serde_json::from_slice(&models_body).unwrap();
    assert_eq!(models_json["data"][0]["id"], "Lazy-Public-Alias");
    assert_eq!(models_json["data"][0]["meta"]["state"], "unloaded");

    let request = serde_json::json!({
        "model": "lazy-model",
        "input": "hello"
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&request).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_ne!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_ne!(json["state"], "loading");
    let message = json["error"].as_str().unwrap_or("");
    let details = json["details"].as_str().unwrap_or("");
    assert!(
        message.contains("does not exist") || details.contains("does not exist"),
        "load failure should surface the missing file, got {json}"
    );
}

#[tokio::test]
async fn test_audio_transcriptions_model_not_found() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let req_body = serde_json::json!({
        "model": "non-existent-asr",
        "audio": [0.01, 0.02]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_openai_models_list_endpoint() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);

    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["object"], "list");
    assert!(json["data"].is_array());
    assert!(json.get("models").is_none());
}

#[tokio::test]
async fn test_system_one_validation_and_request_id() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model":"","state":"x","questions":{}}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert!(response.headers().contains_key("x-typesafe-request-id"));

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{
                        "model":"missing",
                        "state":"ticket",
                        "questions":{
                            "urgent":{"type":"noul","instructions":"Is this urgent?"}
                        }
                    }"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    assert!(response.headers().contains_key("x-typesafe-request-id"));
}

#[tokio::test]
async fn test_route_aliases() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    // 1. GET /models alias
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // 2. POST /embeddings route alias
    let req_body = serde_json::json!({
        "model": "non-existent",
        "input": "test"
    });
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert!(json["error"].as_str().unwrap().contains("not found"));
}

#[tokio::test]
async fn test_lenient_content_type_handling() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let req_body = serde_json::json!({
        "model": "non-existent",
        "input": "test query"
    });

    // 1. Completely missing Content-Type header
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .body(Body::from(serde_json::to_vec(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    // Axum handler should receive the JSON and return 404 (model not found), NOT 415 Unsupported Media Type
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert!(json["error"].as_str().unwrap().contains("not found"));

    // 2. Default curl -d header (application/x-www-form-urlencoded)
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/x-www-form-urlencoded")
                .body(Body::from(serde_json::to_vec(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);

    // 3. text/plain header
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "text/plain")
                .body(Body::from(serde_json::to_vec(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_audio_transcriptions_multipart() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let boundary = "---------------------------974767299852498929531610575";
    let mut body_bytes = Vec::new();
    body_bytes.extend_from_slice(format!("--{}\r\n", boundary).as_bytes());
    body_bytes.extend_from_slice(
        b"Content-Disposition: form-data; name=\"model\"\r\n\r\nnon-existent-asr\r\n",
    );
    body_bytes.extend_from_slice(format!("--{}\r\n", boundary).as_bytes());
    body_bytes.extend_from_slice(b"Content-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n");
    // Minimal 44-byte valid WAV header
    body_bytes.extend_from_slice(b"RIFF\x24\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data\0\0\0\0");
    body_bytes.extend_from_slice(b"\r\n");
    body_bytes.extend_from_slice(format!("--{}--\r\n", boundary).as_bytes());

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={}", boundary),
                )
                .body(Body::from(body_bytes))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert!(json["error"].as_str().unwrap().contains("not found"));
}

#[tokio::test]
async fn test_rerank_model_not_found() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let req_body = serde_json::json!({
        "model": "non-existent-reranker",
        "query": "hello",
        "documents": ["world"]
    });

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert!(json["error"].as_str().unwrap().contains("not found"));
}

#[tokio::test]
async fn test_health_memory_endpoint() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/health/memory")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);

    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert!(json.get("process_rss_mb").is_some());
    assert!(json.get("system_available_mb").is_some());
    assert!(json.get("models").is_some());
}

#[tokio::test]
async fn test_prometheus_metrics_endpoint() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    let response = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert!(text.contains("jetort_process_rss_mb"));
    assert!(text.contains("jetort_system_available_mb"));
}

#[tokio::test]
async fn test_audio_speech_validation() {
    let registry = ModelRegistry::new();
    let app = create_router(registry);

    // Empty input -> 400
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model":"tts-1","input":"   "}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // Unsupported format -> 400
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"tts-1","input":"hello","response_format":"ogg"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // Out-of-range speed -> 400
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"tts-1","input":"hello","speed":10.0}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // Valid request with no model loaded -> 404
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"tts-1","input":"hello world","response_format":"wav"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

/// Management opens arbitrary files, so only a direct local caller may use it.
#[tokio::test]
async fn management_is_local_only() {
    use axum::extract::ConnectInfo;
    use std::net::SocketAddr;

    let app = create_router(ModelRegistry::new());
    let status = |peer: Option<&str>, header: Option<(&str, &str)>| {
        let mut request = Request::builder()
            .method("POST")
            .uri("/v2/repository/models/x/unload");
        if let Some((name, value)) = header {
            request = request.header(name, value);
        }
        let mut request = request.body(Body::empty()).unwrap();
        if let Some(peer) = peer {
            let peer: SocketAddr = peer.parse().unwrap();
            request.extensions_mut().insert(ConnectInfo(peer));
        }
        let app = app.clone();
        async move { app.oneshot(request).await.unwrap() }
    };
    // Allowed through: the model simply does not exist.
    for peer in ["127.0.0.1:5000", "[::1]:5000", "[::ffff:127.0.0.1]:5000"] {
        assert_eq!(
            status(Some(peer), None).await.status(),
            StatusCode::NOT_FOUND,
            "{peer}"
        );
    }
    assert_eq!(
        status(Some("10.0.0.7:5000"), None).await.status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(status(None, None).await.status(), StatusCode::FORBIDDEN);
    for header in [
        ("origin", "http://localhost:3000"),
        ("x-forwarded-for", "10.0.0.7"),
    ] {
        let response = status(Some("127.0.0.1:5000"), Some(header)).await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN, "{header:?}");
        assert!(!response
            .headers()
            .contains_key("access-control-allow-origin"));
    }
}
