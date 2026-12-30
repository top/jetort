//! Real forward passes on the CPU with tiny graphs (`tests/fixtures/make.py`): request in,
//! numbers out, through every layer. Skipped where ONNX Runtime is not installed.

use jetort::adapters::{TaskInput, TaskOutput};
use jetort::backend::runtime;
use jetort::config::AppConfig;
use jetort::error::AppError;
use jetort::serve::{ModelRegistry, ModelState};
use jetort::tensor::{Data, Item, Tensor};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Once};

fn runtime_available() -> bool {
    static INIT: Once = Once::new();
    let found = std::env::var_os("ORT_DYLIB_PATH").is_some()
        || Path::new("/usr/local/lib/libonnxruntime.so").exists();
    if found {
        INIT.call_once(|| runtime::init(None).expect("ONNX Runtime"));
    } else {
        eprintln!("skipped: set ORT_DYLIB_PATH to run inference tests");
    }
    found
}

async fn registry(startup: bool) -> ModelRegistry {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let config: AppConfig = serde_yaml::from_str(&format!(
        r#"
models:
  - {{ name: embed, path: {root}/embed/model.onnx, ctx_size: 16, providers: [cpu], load_on_startup: {startup} }}
  - {{ name: raw, path: {root}/raw/model.onnx, providers: [cpu], load_on_startup: {startup} }}
"#
    ))
    .unwrap();
    let registry = ModelRegistry::new();
    registry.init_from_config(&config).await;
    registry
}

fn embed(texts: &[&str]) -> TaskInput {
    TaskInput::Embed {
        texts: texts.iter().map(|t| t.to_string()).collect(),
        truncate: None,
    }
}

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    assert!(
        got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-5),
        "{got:?} != {want:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn batches_keep_order_and_ignore_padding() {
    if !runtime_available() {
        return;
    }
    let registry = registry(true).await;
    let model = registry.acquire("embed").await.unwrap();
    // Seven texts of different length: several batches, sorted by length inside the engine.
    let texts = [
        "a b c",
        "a",
        "b b b b b b",
        "c",
        "a b",
        "b",
        "a a a a a a a a a a a c",
    ];
    let reply = model.run(embed(&texts)).await.unwrap();
    let TaskOutput::Vectors(vectors) = reply.output else {
        panic!("not vectors")
    };
    let (half, third) = (0.5f32.sqrt(), (1.0f32 / 3.0).sqrt());
    let long = 1.0 / 122.0f32.sqrt();
    let expected = [
        [third, third, third],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [half, half, 0.0],
        [0.0, 1.0, 0.0],
        [11.0 * long, 0.0, long],
    ];
    vectors
        .iter()
        .zip(expected)
        .for_each(|(got, want)| close(got, &want));
    assert_eq!((vectors.len(), reply.tokens, reply.truncated), (7, 26, 0));

    let long_text = "a ".repeat(20);
    assert_eq!(model.run(embed(&[&long_text])).await.unwrap().truncated, 1);
    let strict = TaskInput::Embed {
        texts: vec![long_text],
        truncate: Some(false),
    };
    assert!(matches!(model.run(strict).await, Err(AppError::TooLong(_))));
    let empty = model.run(embed(&[])).await.unwrap();
    assert!(matches!(empty.output, TaskOutput::Vectors(v) if v.is_empty()));
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_requests_get_their_own_results() {
    if !runtime_available() {
        return;
    }
    let registry = registry(true).await;
    let requests = (0..40).map(|index| {
        let registry = registry.clone();
        tokio::spawn(async move {
            let (text, want) = [("a", [1.0, 0.0, 0.0]), ("b b", [0.0, 1.0, 0.0])][index % 2];
            let model = registry.acquire("embed").await.unwrap();
            let reply = model.run(embed(&[text])).await.unwrap();
            let TaskOutput::Vectors(vectors) = reply.output else {
                panic!("not vectors")
            };
            close(&vectors[0], &want);
        })
    });
    for request in requests.collect::<Vec<_>>() {
        request.await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn raw_tensors_are_checked_and_run() {
    if !runtime_available() {
        return;
    }
    let registry = registry(false).await;
    let model = registry.acquire("raw").await.unwrap();
    let x = |shape: Vec<usize>, data| Tensor::new(shape, data).unwrap();
    let item = Item::new().with("x", x(vec![1, 2], Data::F32(vec![1.5, -2.0])));
    let outputs = model.run_tensors(item).await.unwrap();
    assert_eq!(
        outputs["doubled"],
        x(vec![1, 2], Data::F32(vec![3.0, -4.0]))
    );
    assert_eq!(outputs["shape"].data, Data::I64(vec![1, 2]));

    let two = || Data::F32(vec![1.0, 2.0]);
    for bad in [
        Item::new(),
        Item::new().with("y", x(vec![1, 2], two())),
        Item::new().with("x", x(vec![2], two())),
        Item::new().with("x", x(vec![2, 1], two())),
        Item::new().with("x", x(vec![1, 1], Data::U8(vec![1]))),
    ] {
        assert!(matches!(
            model.run_tensors(bad).await,
            Err(AppError::InvalidInput(_))
        ));
    }
    let wrong_task = model.run(embed(&["a"])).await;
    assert!(matches!(wrong_task, Err(AppError::InvalidInput(m)) if m.contains("custom")));
}

/// Asking about a model must not load it, and unloading must never pull a model away from a
/// request, nor leave it resident after it was reported as unloaded.
#[tokio::test(flavor = "multi_thread")]
async fn loading_and_unloading_do_not_race() {
    if !runtime_available() {
        return;
    }
    let registry = registry(false).await;
    let status = registry.status("embed").unwrap();
    assert_eq!(status.state, ModelState::Unloaded);
    assert_eq!(status.graph.inputs.len(), 2);

    let served = Arc::new(AtomicUsize::new(0));
    let unloads = Arc::new(AtomicUsize::new(0));
    let users = (0..8).map(|_| {
        let (registry, served, unloads) = (registry.clone(), served.clone(), unloads.clone());
        tokio::spawn(async move {
            while unloads.load(Ordering::Relaxed) < 10 {
                match registry.acquire("embed").await {
                    Ok(model) => {
                        model.run(embed(&["a b"])).await.unwrap();
                        served.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(AppError::ModelNotLoaded { .. }) => tokio::task::yield_now().await,
                    Err(error) => panic!("{error}"),
                }
            }
        })
    });
    let users: Vec<_> = users.collect();
    // Unload as soon as a load has served anything, so requests are always in flight.
    let mut seen = 0;
    while users.iter().any(|user| !user.is_finished()) {
        let now = served.load(Ordering::Relaxed);
        if now > seen {
            registry.unload_model("embed").unwrap();
            seen = now;
            unloads.fetch_add(1, Ordering::Relaxed);
        }
        tokio::time::sleep(std::time::Duration::from_micros(200)).await;
    }
    for user in users {
        user.await.unwrap();
    }
    registry.unload_model("embed").unwrap();
    let status = registry.status("embed").unwrap();
    assert_eq!(
        (status.state, status.active_requests),
        (ModelState::Unloaded, 0)
    );
    assert!(status.metrics.is_none(), "still resident");
    // And it comes back.
    assert!(registry.acquire("embed").await.is_ok());
}

/// Evicting models for one that will not fit anyway would lose them for nothing.
#[cfg(target_os = "linux")] // elsewhere available memory is unknown and everything is admitted
#[tokio::test(flavor = "multi_thread")]
async fn a_model_that_cannot_fit_evicts_nobody() {
    if !runtime_available() {
        return;
    }
    let registry = registry(true).await;
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/raw/model.onnx");
    let dir = std::env::temp_dir().join(format!("jetort-huge-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(source, dir.join("model.onnx")).unwrap();
    // Weights of one terabyte, without using the disk.
    let weights = std::fs::File::create(dir.join("model.onnx.data")).unwrap();
    weights.set_len(1 << 40).unwrap();

    let yaml = format!(
        "models: [{{ name: huge, path: {}/model.onnx, providers: [cpu], load_on_startup: false }}]",
        dir.display()
    );
    let config: AppConfig = serde_yaml::from_str(&yaml).unwrap();
    registry.register(&config);
    let refused = registry.acquire("huge").await.err();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(
        matches!(refused, Some(AppError::ModelNotLoaded { .. })),
        "{refused:?}"
    );
    assert_eq!(registry.status("embed").unwrap().state, ModelState::Loaded);
}
