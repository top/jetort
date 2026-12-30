//! Which models exist, which are resident, and who is using them.

use super::{compile, footprint, ServedModel};
use crate::backend::{self, chain, tensorrt, Artifact};
use crate::config::{AppConfig, ModelConfig};
use crate::engine::metrics::{monotonic_ms, MetricsSnapshot};
use crate::error::AppError;
use crate::memory::{self, get_memory_snapshot};
use crate::model::{describe, Description};
use crate::task::ModelTask;
use crate::tensor::GraphInfo;
use parking_lot::{Mutex, RwLock};
use serde::Serialize;
use std::collections::BTreeMap;
use std::future::Future;
use std::ops::Deref;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, UNIX_EPOCH};
use tokio::sync::{Mutex as AsyncMutex, Semaphore};
use tracing::{error, info, warn};

/// Forward passes allowed at the same time in the whole process. On an AGX Orin under mixed
/// load, 2 gave 17% more throughput and a 15% lower median latency than 1.
const CONCURRENT_FORWARDS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    Discovered,
    /// Its TensorRT engine is being built in a child process.
    Compiling,
    Loading,
    Loaded,
    /// No new requests; freed when the running ones end.
    Unloading,
    Unloaded,
    Failed,
}

impl std::fmt::Display for ModelState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Discovered => "discovered",
            Self::Compiling => "compiling",
            Self::Loading => "loading",
            Self::Loaded => "loaded",
            Self::Unloading => "unloading",
            Self::Unloaded => "unloaded",
            Self::Failed => "failed",
        })
    }
}

/// Whether a missing engine still has to be built.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Build {
    Unknown,
    Done,
    /// TensorRT is left out until the process restarts.
    Failed,
}

struct Entry {
    config: ModelConfig,
    /// `None` when the files could not be read at registration.
    description: Option<Description>,
    task: ModelTask,
    runtime: Mutex<Runtime>,
}

/// Everything that changes, under one lock. A model is only taken away while `active == 0`,
/// and a request only gets it while raising `active`, so neither can miss the other.
struct Runtime {
    state: ModelState,
    model: Option<Arc<ServedModel>>,
    active: usize,
    last_access_ms: u64,
    /// Raised by every unload, so that a load in flight knows it was cancelled.
    generation: u64,
    memory_mb: usize,
    build: Build,
    error: Option<String>,
}

impl Entry {
    fn new(config: ModelConfig) -> Self {
        let description = Description::resolve(&config)
            .inspect_err(|error| warn!(model = %config.name, %error, "model cannot be read"))
            .ok();
        let task = description
            .as_ref()
            .map(|model| model.task)
            .unwrap_or_else(|| describe::task_from_config(&config));
        let memory_mb = footprint::estimate_mb(&config, description.as_ref());
        Self {
            description,
            task,
            runtime: Mutex::new(Runtime {
                state: ModelState::Discovered,
                model: None,
                active: 0,
                last_access_ms: monotonic_ms(),
                generation: 0,
                memory_mb,
                build: Build::Unknown,
                error: None,
            }),
            config,
        }
    }

    /// The model and a claim on it, if it is resident.
    fn lease(self: &Arc<Self>) -> Option<Lease> {
        let mut runtime = self.runtime.lock();
        if runtime.state != ModelState::Loaded {
            return None;
        }
        let model = runtime.model.clone()?;
        runtime.active += 1;
        runtime.last_access_ms = monotonic_ms();
        Some(Lease {
            model: Some(model),
            entry: self.clone(),
        })
    }

    fn not_loaded(&self, state: impl std::fmt::Display) -> AppError {
        AppError::ModelNotLoaded {
            name: self.config.name.clone(),
            state: state.to_string(),
        }
    }

    /// Configuration without TensorRT once its engine could not be built.
    fn effective_config(&self) -> ModelConfig {
        let mut config = self.config.clone();
        if self.runtime.lock().build == Build::Failed {
            config.providers = chain::without_tensorrt(&config.providers);
        }
        config
    }

    /// Frees the model if nobody uses it.
    fn evict(&self) -> bool {
        let model = {
            let mut runtime = self.runtime.lock();
            if runtime.active > 0 || runtime.state != ModelState::Loaded {
                return false;
            }
            runtime.state = ModelState::Unloaded;
            runtime.model.take()
        };
        drop(model);
        memory::trim_allocator_heap();
        true
    }
}

/// Use of a resident model. It stays resident for as long as a lease exists.
pub struct Lease {
    model: Option<Arc<ServedModel>>,
    entry: Arc<Entry>,
}

impl Deref for Lease {
    type Target = ServedModel;

    fn deref(&self) -> &ServedModel {
        self.model.as_ref().expect("held until drop")
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.model.take();
        let freed = {
            let mut runtime = self.entry.runtime.lock();
            runtime.active -= 1;
            runtime.last_access_ms = monotonic_ms();
            if runtime.active > 0 || runtime.state != ModelState::Unloading {
                return;
            }
            runtime.state = ModelState::Unloaded;
            runtime.model.take()
        };
        drop(freed);
        memory::trim_allocator_heap();
        info!(model = %self.entry.config.name, "deferred model unload completed");
    }
}

/// What is known about a model without loading it.
#[derive(Debug, Clone)]
pub struct ModelStatus {
    pub name: String,
    pub public_name: String,
    pub task: ModelTask,
    pub state: ModelState,
    pub active_requests: usize,
    /// Estimated until the model was loaded once, measured from then on.
    pub memory_mb: usize,
    pub created: u64,
    pub file_bytes: u64,
    pub context_len: Option<usize>,
    pub graph: GraphInfo,
    /// The following are only known while the model is resident.
    pub backend: Option<&'static str>,
    pub precision: Option<String>,
    pub fallback: Option<&'static str>,
    pub metrics: Option<MetricsSnapshot>,
    pub error: Option<String>,
}

#[derive(Clone)]
pub struct ModelRegistry {
    inner: Arc<Inner>,
}

struct Inner {
    entries: RwLock<BTreeMap<String, Arc<Entry>>>,
    /// One load at a time, so that memory checks see the result of the previous one.
    loading: AsyncMutex<()>,
    building: AsyncMutex<()>,
    gate: Arc<Semaphore>,
    initialized: AtomicBool,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Inner {
                entries: RwLock::default(),
                loading: AsyncMutex::default(),
                building: AsyncMutex::default(),
                gate: Arc::new(Semaphore::new(CONCURRENT_FORWARDS)),
                initialized: AtomicBool::new(false),
            }),
        }
    }

    /// Makes every configured model known. Cheap; nothing is loaded.
    pub fn register(&self, config: &AppConfig) {
        for model in &config.models {
            let entry = Arc::new(Entry::new(model.clone()));
            self.inner.entries.write().insert(model.name.clone(), entry);
        }
    }

    /// Registers the configured models, then loads those marked for startup. Models with a
    /// ready engine come first, so that a slow build never delays them.
    pub async fn init_from_config(&self, config: &AppConfig) {
        self.register(config);
        self.start(config).await;
    }

    /// Configuration order: it decides who gets the memory when there is not enough for all, so
    /// a model never pushes out one that was listed before it.
    pub async fn start(&self, config: &AppConfig) {
        let started = Instant::now();
        let entries: Vec<Arc<Entry>> = {
            let known = self.inner.entries.read();
            let models = config.models.iter();
            models.filter_map(|m| known.get(&m.name).cloned()).collect()
        };
        let mut to_build = Vec::new();
        for entry in &entries {
            if entry.needs_build().await {
                to_build.push(entry);
            } else if entry.config.load_on_startup {
                self.preload(entry, false).await;
            } else {
                entry.runtime.lock().state = ModelState::Unloaded;
            }
        }
        if !to_build.is_empty() {
            for entry in to_build {
                self.build(entry).await;
            }
            // Building may have pushed out models that were already serving.
            for entry in entries.iter().filter(|entry| entry.config.load_on_startup) {
                let state = entry.runtime.lock().state;
                if state == ModelState::Unloaded {
                    self.preload(entry, false).await;
                }
            }
        }
        let count = |state| {
            entries
                .iter()
                .filter(|e| e.runtime.lock().state == state)
                .count()
        };
        info!(
            models = entries.len(),
            loaded = count(ModelState::Loaded),
            failed = count(ModelState::Failed),
            initialization_ms = started.elapsed().as_millis() as u64,
            "model registry initialization completed"
        );
        self.inner.initialized.store(true, Ordering::Release);

        let registry = self.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(30));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                ticker.tick().await;
                registry.reclaim_fallbacks(false);
            }
        });
    }

    /// Loads without a request waiting for it.
    async fn preload(&self, entry: &Arc<Entry>, evict: bool) {
        if let Err(error) = self.load(entry, evict).await {
            error!(model = %entry.config.name, %error, "model could not be loaded");
        }
    }

    pub fn is_ready(&self) -> bool {
        self.inner.initialized.load(Ordering::Acquire)
    }

    /// Finds a model by name, alias, well-known OpenAI name, or as the only one there is.
    fn find(&self, name: &str) -> Result<Arc<Entry>, AppError> {
        let entries = self.inner.entries.read();
        let named = |entry: &&Arc<Entry>| {
            let alias = entry.config.alias.as_deref();
            entry.config.name.eq_ignore_ascii_case(name)
                || alias.is_some_and(|alias| alias.eq_ignore_ascii_case(name))
        };
        entries
            .get(name)
            .or_else(|| entries.values().find(named))
            .or_else(|| {
                let any = matches!(name, "" | "default" | "auto");
                entries
                    .values()
                    .next()
                    .filter(|_| any && entries.len() == 1)
            })
            .or_else(|| {
                let task = well_known_task(name)?;
                let mut matching = entries.values().filter(|entry| entry.task == task);
                // Guessing between several decision models would change answers silently.
                if task == ModelTask::Decision {
                    return only(matching.clone()).or_else(|| {
                        only(matching.filter(|e| e.runtime.lock().state == ModelState::Loaded))
                    });
                }
                matching.next()
            })
            .cloned()
            .ok_or_else(|| AppError::ModelNotFound(name.to_string()))
    }

    /// A model to serve a request with, loaded first if necessary.
    pub async fn acquire(&self, name: &str) -> Result<Lease, AppError> {
        let entry = self.find(name)?;
        if let Some(lease) = entry.lease() {
            return Ok(lease);
        }
        let state = entry.runtime.lock().state;
        if matches!(state, ModelState::Unloading | ModelState::Compiling) {
            return Err(entry.not_loaded(state));
        }
        info!(model = %entry.config.name, %state, "loading model on demand");
        // In a task of its own: a client that disconnects must not abandon a half-done load.
        let registry = self.clone();
        tokio::spawn(async move { registry.load(&entry, true).await })
            .await
            .map_err(|error| AppError::Internal(format!("model load task failed: {error}")))?
    }

    /// With `evict`, idle models may be unloaded to make room.
    async fn load(&self, entry: &Arc<Entry>, evict: bool) -> Result<Lease, AppError> {
        let _one_at_a_time = self.inner.loading.lock().await;
        if let Some(lease) = entry.lease() {
            return Ok(lease);
        }
        if entry.needs_build().await {
            // Minutes of work: the client is told to come back instead of waiting.
            entry.runtime.lock().state = ModelState::Compiling;
            tokio::spawn(self.clone().build_and_load(entry.clone()));
            return Err(entry.not_loaded(ModelState::Compiling));
        }
        let (generation, needed_mb) = {
            let mut runtime = entry.runtime.lock();
            runtime.state = ModelState::Loading;
            runtime.error = None;
            (runtime.generation, runtime.memory_mb)
        };
        let started = Instant::now();
        let config = entry.effective_config();
        let gate = self.inner.gate.clone();
        let total_mb = get_memory_snapshot().system_total_mb;
        let mut before_mb = 0.0;
        let result = if self.free_up(needed_mb + footprint::headroom_mb(total_mb), entry, evict) {
            before_mb = get_memory_snapshot().system_available_mb;
            super::blocking(move || {
                let model = Description::resolve(&config)?;
                let artifact = Artifact::prepare(&config, &model.graph, &model.inspection);
                ServedModel::load(model, artifact, gate)
            })
            .await
        } else {
            warn!(model = %entry.config.name, needed_mb, "not enough memory to load the model");
            Err(entry.not_loaded("insufficient_memory"))
        };

        let mut runtime = entry.runtime.lock();
        if runtime.generation != generation {
            runtime.state = ModelState::Unloaded;
            info!(model = %entry.config.name, "model was unloaded while loading");
            return Err(entry.not_loaded(ModelState::Unloaded));
        }
        match result {
            Ok(model) => {
                let backend = model.graph().backend().canonical_name();
                let used_mb = before_mb - get_memory_snapshot().system_available_mb;
                // Other processes move this number too, so it only corrects the estimate.
                if used_mb > 0.0 {
                    let estimate = runtime.memory_mb;
                    runtime.memory_mb = (used_mb as usize).clamp(estimate / 2, estimate * 2);
                }
                let model = Arc::new(model);
                runtime.model = Some(model.clone());
                runtime.state = ModelState::Loaded;
                runtime.active += 1;
                runtime.last_access_ms = monotonic_ms();
                info!(
                    model = %entry.config.name,
                    backend,
                    memory_mb = runtime.memory_mb,
                    load_ms = started.elapsed().as_millis() as u64,
                    "model loaded"
                );
                Ok(Lease {
                    model: Some(model),
                    entry: entry.clone(),
                })
            }
            Err(error) => {
                runtime.state = match error {
                    // Nothing is wrong with the model; the next request may try again.
                    AppError::ModelNotLoaded { .. } => ModelState::Unloaded,
                    _ => ModelState::Failed,
                };
                runtime.error = Some(error.to_string());
                drop(runtime);
                memory::trim_allocator_heap();
                Err(error)
            }
        }
    }

    /// Boxed because it is started from `load`, which it calls in turn.
    fn build_and_load(self, entry: Arc<Entry>) -> Pin<Box<dyn Future<Output = ()> + Send>> {
        Box::pin(async move {
            let generation = entry.runtime.lock().generation;
            self.build(&entry).await;
            let cancelled = entry.runtime.lock().generation != generation;
            if !cancelled {
                self.preload(&entry, true).await;
            }
        })
    }

    /// Builds the TensorRT engine of a model that is not resident.
    async fn build(&self, entry: &Arc<Entry>) {
        entry.runtime.lock().state = ModelState::Compiling;
        let _one_at_a_time = self.inner.building.lock().await;
        let bytes = entry
            .description
            .as_ref()
            .and_then(|m| m.graph.metadata().ok());
        let needed_mb = tensorrt::build_memory_mb(&entry.config, bytes.map_or(0, |m| m.len()));
        // The builder checks for itself whether what could be freed is enough.
        self.free_up(needed_mb, entry, true);
        info!(model = %entry.config.name, needed_mb, "building the TensorRT engine");
        let result = compile::compile_in_child(&entry.config).await;
        let mut runtime = entry.runtime.lock();
        runtime.state = ModelState::Unloaded;
        runtime.build = match result {
            Ok(()) => {
                runtime.memory_mb =
                    footprint::estimate_mb(&entry.config, entry.description.as_ref());
                Build::Done
            }
            Err(error) => {
                warn!(model = %entry.config.name, %error, "no TensorRT engine; serving on the next backend until restart");
                Build::Failed
            }
        };
    }

    /// Makes `needed_mb` available, dropping idle fallback sessions first and then, if `evict`,
    /// idle models, least recently used first. False if that is not enough; in that case no
    /// model is evicted, because it would be lost for nothing.
    fn free_up(&self, needed_mb: usize, protected: &Arc<Entry>, evict: bool) -> bool {
        let available = || match get_memory_snapshot().system_available_mb {
            mb if mb > 0.0 => mb as usize,
            _ => usize::MAX, // the platform does not tell
        };
        if available() >= needed_mb {
            return true;
        }
        self.reclaim_fallbacks(true);
        loop {
            let available_mb = available();
            if available_mb >= needed_mb {
                return true;
            }
            let mut idle: Vec<(u64, usize, Arc<Entry>)> = {
                let entries = self.inner.entries.read();
                let others = entries.values().filter(|e| !Arc::ptr_eq(e, protected));
                others
                    .filter_map(|entry| {
                        let runtime = entry.runtime.lock();
                        let idle = runtime.active == 0 && runtime.state == ModelState::Loaded;
                        idle.then(|| (runtime.last_access_ms, runtime.memory_mb, entry.clone()))
                    })
                    .collect()
            };
            let evictable_mb: usize = idle.iter().map(|(_, mb, _)| mb).sum();
            if !evict || available_mb + evictable_mb < needed_mb {
                return false;
            }
            idle.sort_by_key(|(last_access, ..)| *last_access);
            let (_, _, victim) = &idle[0]; // not empty: `evictable_mb` is above zero
            if victim.evict() {
                info!(model = %victim.config.name, needed_mb, "evicted an idle model");
            }
        }
    }

    fn reclaim_fallbacks(&self, force: bool) {
        let resident: Vec<Arc<ServedModel>> = {
            let entries = self.inner.entries.read();
            entries
                .values()
                .filter_map(|entry| entry.runtime.lock().model.clone())
                .collect()
        };
        for model in resident {
            model.graph().evict_idle_fallback(force);
        }
    }

    /// Registers or replaces a model and starts loading it in the background.
    pub fn load_model(&self, config: ModelConfig) {
        let entry = Arc::new(Entry::new(config));
        self.inner
            .entries
            .write()
            .insert(entry.config.name.clone(), entry.clone());
        let registry = self.clone();
        tokio::spawn(async move { registry.preload(&entry, true).await });
    }

    pub fn unload_model(&self, name: &str) -> Result<(), AppError> {
        let entry = self.find(name)?;
        let model = {
            let mut runtime = entry.runtime.lock();
            runtime.generation += 1;
            if runtime.active > 0 {
                runtime.state = ModelState::Unloading;
                info!(model = %entry.config.name, active = runtime.active, "model unload deferred");
                return Ok(());
            }
            // A load or build in flight sets the state itself when it ends.
            if !matches!(runtime.state, ModelState::Loading | ModelState::Compiling) {
                runtime.state = ModelState::Unloaded;
            }
            runtime.model.take()
        };
        drop(model);
        memory::trim_allocator_heap();
        info!(model = %entry.config.name, "model unloaded");
        Ok(())
    }

    pub fn status(&self, name: &str) -> Result<ModelStatus, AppError> {
        Ok(self.find(name)?.status())
    }

    /// Every model, by name.
    pub fn statuses(&self) -> Vec<ModelStatus> {
        self.inner
            .entries
            .read()
            .values()
            .map(|entry| entry.status())
            .collect()
    }
}

impl Entry {
    /// Reads and hashes model files, so it runs on a blocking thread.
    async fn needs_build(self: &Arc<Self>) -> bool {
        if self.runtime.lock().build != Build::Unknown {
            return false;
        }
        let entry = self.clone();
        let check = move || {
            let Ok(model) = Description::resolve(&entry.config) else {
                return false;
            };
            let artifact = Artifact::prepare(&entry.config, &model.graph, &model.inspection);
            backend::needs_tensorrt_build(&entry.config, &artifact)
        };
        tokio::task::spawn_blocking(check).await.unwrap_or(false)
    }

    fn status(&self) -> ModelStatus {
        let runtime = self.runtime.lock();
        let resident = runtime.model.as_deref();
        let description = resident
            .map(|m| &m.description)
            .or(self.description.as_ref());
        let file = description.and_then(|m| m.graph.metadata().ok());
        ModelStatus {
            name: self.config.name.clone(),
            public_name: self.config.public_name().to_string(),
            task: self.task,
            state: runtime.state,
            active_requests: runtime.active,
            memory_mb: runtime.memory_mb,
            created: file
                .as_ref()
                .and_then(|meta| meta.created().or_else(|_| meta.modified()).ok())
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |time| time.as_secs()),
            file_bytes: file.map_or(0, |meta| meta.len()),
            context_len: description.map(|m| m.context_len),
            graph: resident
                .map(|m| m.info().clone())
                .or_else(|| description.map(|m| m.inspection.graph_info()))
                .unwrap_or_default(),
            backend: resident.map(|m| m.graph().backend().canonical_name()),
            precision: resident.and_then(|m| m.graph().precision().map(str::to_string)),
            fallback: resident
                .and_then(|m| m.graph().fallback_backend())
                .map(|backend| backend.canonical_name()),
            metrics: resident.map(|m| m.graph().metrics_snapshot()),
            error: runtime.error.clone(),
        }
    }
}

/// Names that clients send without knowing what is deployed.
fn well_known_task(name: &str) -> Option<ModelTask> {
    match name.to_ascii_lowercase().as_str() {
        "whisper-1" | "whisper" => Some(ModelTask::Asr),
        "tts-1" | "tts-1-hd" => Some(ModelTask::Tts),
        name if name.starts_with("text-embedding-") => Some(ModelTask::Embedding),
        name if name.starts_with("jev-") => Some(ModelTask::Decision),
        _ => None,
    }
}

fn only<T>(mut items: impl Iterator<Item = T>) -> Option<T> {
    items.next().filter(|_| items.next().is_none())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_model_that_cannot_load_is_reported_as_failed() {
        let config: AppConfig = serde_yaml::from_str(
            r#"
models:
  - name: lazy-model
    path: /nonexistent/model.onnx
    load_on_startup: false
  - name: embed
    alias: text-embedding-3-small
    path: /nonexistent/embed.onnx
    load_on_startup: false
"#,
        )
        .unwrap();
        let registry = ModelRegistry::new();
        assert!(!registry.is_ready());
        registry.init_from_config(&config).await;
        assert!(registry.is_ready());
        assert!(registry
            .statuses()
            .iter()
            .all(|s| s.state == ModelState::Unloaded));

        assert!(registry.acquire("lazy-model").await.is_err());
        let status = registry.status("lazy-model").unwrap();
        assert_eq!(status.state, ModelState::Failed);
        assert!(status.error.unwrap().contains("does not exist"));
        assert_eq!(
            registry.status("embed").unwrap().state,
            ModelState::Unloaded
        );

        // A well-known name reaches the model of that task, and only that one.
        assert_eq!(
            registry.status("text-embedding-ada-002").unwrap().name,
            "embed"
        );
        assert_eq!(
            registry.status("whisper-1").err(),
            Some(AppError::ModelNotFound("whisper-1".into()))
        );
    }
}
