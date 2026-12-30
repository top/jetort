//! `/v1/audio/transcriptions` and `/v1/audio/speech`.

use super::types::*;
use crate::adapters::{TaskInput, TaskOutput};
use crate::api::{unexpected, MAX_UPLOAD};
use crate::error::AppError;
use crate::parts::audio::decode_audio_to_pcm;
use crate::parts::speech::{encode_pcm16, encode_wav_pcm16};
use crate::serve::ModelRegistry;
use axum::extract::{FromRequest, Multipart, Request, State};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::Json;

struct Transcription {
    model: String,
    samples: Vec<f32>,
    language: Option<String>,
    format: String,
}

async fn read_transcription(request: Request) -> Result<Transcription, AppError> {
    let bad = |what: &str, error: String| AppError::InvalidInput(format!("{what}: {error}"));
    let is_form = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.contains("multipart/form-data"));
    if !is_form {
        let body = axum::body::to_bytes(request.into_body(), MAX_UPLOAD)
            .await
            .map_err(|error| bad("cannot read the request body", error.to_string()))?;
        let request: TranscriptionJsonRequest = serde_json::from_slice(&body)
            .map_err(|error| bad("invalid JSON request", error.to_string()))?;
        return Ok(Transcription {
            model: request.model,
            samples: request.audio.unwrap_or_default(),
            language: request.language,
            format: request
                .response_format
                .unwrap_or_else(|| "json".to_string()),
        });
    }

    let form_error = |error: String| bad("invalid multipart form", error);
    let mut form = Multipart::from_request(request, &())
        .await
        .map_err(|e| form_error(e.body_text()))?;
    let mut parsed = Transcription {
        model: String::new(),
        samples: Vec::new(),
        language: None,
        format: "json".to_string(),
    };
    while let Some(field) = form
        .next_field()
        .await
        .map_err(|e| form_error(e.body_text()))?
    {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            let bytes = field.bytes().await.map_err(|e| form_error(e.body_text()))?;
            let decode = move || decode_audio_to_pcm(&bytes);
            parsed.samples = tokio::task::spawn_blocking(decode)
                .await
                .map_err(|error| AppError::Internal(error.to_string()))?
                .map_err(AppError::InvalidInput)?;
        } else if matches!(name.as_str(), "model" | "language" | "response_format") {
            let text = field.text().await.map_err(|e| form_error(e.body_text()))?;
            match name.as_str() {
                "model" => parsed.model = text,
                "language" => parsed.language = Some(text).filter(|l| !l.trim().is_empty()),
                _ => parsed.format = text,
            }
        }
    }
    Ok(parsed)
}

pub async fn transcriptions(
    State(registry): State<ModelRegistry>,
    request: Request,
) -> Result<Response, AppError> {
    let Transcription {
        model,
        samples,
        language,
        format,
    } = read_transcription(request).await?;
    let model = if model.trim().is_empty() {
        "whisper-1".to_string()
    } else {
        model
    };
    let duration = samples.len() as f64 / 16_000.0;
    let model = registry.acquire(&model).await?;
    let input = TaskInput::Transcribe {
        samples,
        language: language.clone(),
    };
    let reply = model.run(input).await?;
    let TaskOutput::Transcript { text, tokens } = reply.output else {
        return Err(unexpected());
    };

    Ok(match format.as_str() {
        "text" => text.into_response(),
        "verbose_json" => {
            let completion_tokens = tokens.len();
            Json(TranscriptionVerboseResponse {
                task: "transcribe".to_string(),
                language: language.unwrap_or_else(|| "zh".to_string()),
                duration,
                segments: vec![TranscriptionSegment {
                    id: 0,
                    seek: 0,
                    start: 0.0,
                    end: duration,
                    text: text.clone(),
                    tokens,
                    temperature: 0.0,
                    avg_logprob: 0.0,
                    compression_ratio: 1.0,
                    no_speech_prob: 0.0,
                }],
                text,
                usage: TranscriptionUsage {
                    r#type: "duration".to_string(),
                    seconds: duration,
                    prompt_tokens: reply.tokens,
                    completion_tokens,
                    total_tokens: reply.tokens + completion_tokens,
                },
            })
            .into_response()
        }
        _ => Json(TranscriptionResponse { text }).into_response(),
    })
}

pub async fn speech(
    State(registry): State<ModelRegistry>,
    Json(request): Json<SpeechRequest>,
) -> Result<Response, AppError> {
    if request.input.trim().is_empty() {
        return Err(AppError::InvalidInput(
            "Input text for /v1/audio/speech must not be empty.".to_string(),
        ));
    }
    let speed = request.speed.unwrap_or(1.0);
    if !(0.25..=4.0).contains(&speed) {
        return Err(AppError::InvalidInput(format!(
            "Invalid speed {speed}: must be within [0.25, 4.0]."
        )));
    }
    let format = request
        .response_format
        .as_deref()
        .unwrap_or("wav")
        .trim()
        .to_ascii_lowercase();
    if !matches!(format.as_str(), "wav" | "pcm" | "f32le" | "float") {
        return Err(AppError::InvalidInput(format!(
            "Unsupported response_format '{format}'. Supported formats: wav, pcm, f32le."
        )));
    }

    let name = if request.model.trim().is_empty() {
        "tts-1"
    } else {
        &request.model
    };
    let model = registry.acquire(name).await?;
    let input = TaskInput::Speak {
        text: request.input,
        voice: request.voice,
        speed,
    };
    let TaskOutput::Audio {
        samples,
        sample_rate,
    } = model.run(input).await?.output
    else {
        return Err(unexpected());
    };

    let seconds = samples.len() as f64 / f64::from(sample_rate.max(1));
    let (content_type, body) = match format.as_str() {
        "wav" => ("audio/wav", encode_wav_pcm16(&samples, sample_rate)),
        "pcm" => ("audio/pcm", encode_pcm16(&samples)),
        _ => {
            let clean = |s: &f32| {
                if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            };
            let bytes = samples
                .iter()
                .flat_map(|s| clean(s).to_le_bytes())
                .collect();
            ("application/octet-stream", bytes)
        }
    };
    let headers = [
        ("content-type", content_type.to_string()),
        ("x-audio-sample-rate", sample_rate.to_string()),
        ("x-audio-duration-seconds", format!("{seconds:.3}")),
    ];
    let mut response = (headers, body).into_response();
    if format == "wav" {
        let name = header::HeaderValue::from_static("inline; filename=\"speech.wav\"");
        response
            .headers_mut()
            .insert(header::CONTENT_DISPOSITION, name);
    }
    Ok(response)
}
