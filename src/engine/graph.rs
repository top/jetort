//! One loaded graph and everything needed to survive running it on a small device.

use super::metrics::{monotonic_ms, MetricsSnapshot, ModelMetrics};
use super::plan::{attention_cost, plan_chunks, AdaptiveCostLimit, PlanLimits};
use super::Readout;
use crate::backend::pool::Pool;
use crate::backend::shape::{self, ShapeRoute, TrtProfileBounds};
use crate::backend::{self, Artifact, Backend, Opened, Session};
use crate::config::ModelConfig;
use crate::error::AppError;
use crate::memory;
use crate::tensor::{GraphInfo, Item, Outputs, Tensor};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::Semaphore;
use tracing::{info, warn};

pub struct Graph {
    config: ModelConfig,
    artifact: Artifact,
    info: GraphInfo,
    sessions: Pool<Session>,
    backend: Backend,
    precision: Option<String>,
    /// Shapes the primary backend was built for; `None` when it takes any shape.
    bounds: Option<TrtProfileBounds>,
    max_batch: usize,
    max_len: usize,
    /// Sequence length the graph (or `pad_seq_len`) fixes.
    fixed_len: Option<usize>,
    /// Session on the next backend, for shapes outside `bounds`. Built on first use.
    fallback: Mutex<Option<Arc<Fallback>>>,
    fallback_init: Mutex<()>,
    primary_cost: AdaptiveCostLimit,
    fallback_cost: AdaptiveCostLimit,
    gate: Arc<Semaphore>,
    pub metrics: ModelMetrics,
}

/// In use for as long as someone besides the graph holds the `Arc`.
struct Fallback {
    sessions: Pool<Session>,
    backend: Backend,
    last_used_ms: AtomicU64,
}

impl Graph {
    pub(super) fn new(
        config: &ModelConfig,
        artifact: Artifact,
        opened: Opened,
        max_len: usize,
        gate: Arc<Semaphore>,
    ) -> Self {
        let info = opened.sessions[0].graph_info();
        let fixed = |axis: usize| {
            info.inputs
                .iter()
                .filter(|spec| spec.shape.len() >= 2)
                .find_map(|spec| {
                    usize::try_from(spec.shape[axis])
                        .ok()
                        .filter(|&dim| dim > 0)
                })
        };
        let mut max_batch = config.max_batch_size.max(1);
        if let Some(bounds) = &opened.bounds {
            max_batch = max_batch.min(bounds.max_batch.max(1));
        }
        if let Some(fixed_batch) = fixed(0) {
            max_batch = max_batch.min(fixed_batch);
        }
        Self {
            sessions: Pool::new(opened.sessions),
            backend: opened.backend,
            precision: opened.precision.map(|p| p.to_string()),
            bounds: opened.bounds,
            max_batch,
            max_len,
            fixed_len: config.pad_seq_len.filter(|&len| len > 0),
            fallback: Mutex::new(None),
            fallback_init: Mutex::new(()),
            primary_cost: AdaptiveCostLimit::new(),
            fallback_cost: AdaptiveCostLimit::new(),
            gate,
            metrics: ModelMetrics::default(),
            config: config.clone(),
            artifact,
            info,
        }
    }

    pub fn info(&self) -> &GraphInfo {
        &self.info
    }

    pub fn backend(&self) -> Backend {
        self.backend
    }

    pub fn precision(&self) -> Option<&str> {
        self.precision.as_deref()
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn fallback_backend(&self) -> Option<Backend> {
        self.fallback.lock().as_ref().map(|slot| slot.backend)
    }

    pub fn metrics_snapshot(&self) -> MetricsSnapshot {
        self.metrics.snapshot()
    }

    /// Compares an item with what the graph declares and converts element types, so that a
    /// malformed request is told apart from a failing model.
    pub(super) fn check(&self, mut item: Item) -> Result<Item, AppError> {
        for spec in &self.info.inputs {
            if item.get(&spec.name).is_none() {
                return Err(AppError::InvalidInput(format!(
                    "model '{}' needs input '{}' ({} {:?}), which was not provided",
                    self.config.name, spec.name, spec.datatype, spec.shape
                )));
            }
        }
        for input in &mut item.inputs {
            let name = &input.name;
            let spec = self.info.input(name).ok_or_else(|| {
                AppError::InvalidInput(format!(
                    "model '{}' has no input '{name}'",
                    self.config.name
                ))
            })?;
            let shape = &input.tensor.shape;
            let fits = shape.len() == spec.shape.len()
                && shape
                    .iter()
                    .zip(&spec.shape)
                    .enumerate()
                    .all(|(axis, (&got, &want))| {
                        want < 0
                            || got as i64 == want
                            || (axis == 1 && input.pad.is_some() && (got as i64) < want)
                    });
            if !fits {
                return Err(AppError::InvalidInput(format!(
                    "input '{name}' has shape {shape:?}, the model expects {:?}",
                    spec.shape
                )));
            }
            if let Some(dtype) = spec.dtype {
                let empty = Tensor {
                    shape: vec![0],
                    data: crate::tensor::Data::U8(Vec::new()),
                };
                input.tensor = std::mem::replace(&mut input.tensor, empty).cast(dtype)?;
            }
        }
        Ok(item)
    }

    /// Sequence length of an item, or `None` if the graph leaves no length open.
    fn length(&self, item: &Item) -> Option<usize> {
        let axis1 = |input: &crate::tensor::Input| input.tensor.shape.get(1).copied();
        if item.is_batchable() {
            return item
                .inputs
                .iter()
                .filter(|input| input.pad.is_some())
                .filter_map(axis1)
                .max();
        }
        item.inputs
            .iter()
            .filter(|input| {
                self.info
                    .input(&input.name)
                    .is_some_and(|s| s.shape.get(1).is_some_and(|&d| d < 0))
            })
            .filter_map(axis1)
            .max()
    }

    /// Length a batch of padded items runs at.
    fn padded_len(&self, longest: usize, on_primary: bool, items: &[&Item]) -> usize {
        let declared = items.first().and_then(|item| {
            item.inputs
                .iter()
                .filter(|input| input.pad.is_some())
                .find_map(|input| {
                    let dim = *self.info.input(&input.name)?.shape.get(1)?;
                    usize::try_from(dim).ok().filter(|&dim| dim > 0)
                })
        });
        let bounds = self.bounds.as_ref().filter(|_| on_primary);
        shape::padded_len(
            longest,
            declared.or(self.fixed_len),
            Some(self.max_len),
            bounds,
        )
    }

    /// Runs items in as few forward passes as shapes and memory allow. Results keep the order
    /// of `items`; the backend is the one that ran the last out-of-bounds chunk, if any.
    pub(super) fn run(
        &self,
        items: &[Item],
        readout: &Readout,
    ) -> Result<(Vec<Outputs>, Backend), AppError> {
        let mut slots: Vec<Option<Outputs>> = items.iter().map(|_| None).collect();
        let mut used = self.backend;

        let (batchable, single): (Vec<usize>, Vec<usize>) =
            (0..items.len()).partition(|&index| items[index].is_batchable());
        let lengths: Vec<usize> = batchable
            .iter()
            .map(|&index| self.length(&items[index]).unwrap_or(1))
            .collect();
        let sample: Vec<&Item> = batchable
            .first()
            .map(|&index| &items[index])
            .into_iter()
            .collect();
        let padded =
            |longest: usize, on_primary: bool| self.padded_len(longest, on_primary, &sample);
        let chunks = plan_chunks(
            &lengths,
            &PlanLimits {
                primary_max_seq: self.bounds.map(|b| b.max_seq),
                primary_max_batch: self.max_batch,
                fallback_max_batch: self.max_batch,
                primary_cost_limit: self.primary_cost.get(),
                fallback_cost_limit: self.fallback_cost.get(),
                padded_len: &padded,
            },
        )
        .into_iter()
        .map(|chunk| {
            chunk
                .indices
                .into_iter()
                .map(|i| batchable[i])
                .collect::<Vec<_>>()
        })
        .chain(single.into_iter().map(|index| vec![index]));

        for indices in chunks {
            let chunk: Vec<&Item> = indices.iter().map(|&index| &items[index]).collect();
            let mut outputs = Vec::with_capacity(chunk.len());
            let backend = self.run_chunk(&chunk, readout, &mut outputs, true)?;
            if backend != self.backend {
                used = backend;
            }
            for (index, output) in indices.into_iter().zip(outputs) {
                slots[index] = Some(output);
            }
        }
        let outputs = slots
            .into_iter()
            .map(|slot| slot.ok_or_else(|| AppError::Internal("an item was not run".to_string())))
            .collect::<Result<_, _>>()?;
        Ok((outputs, used))
    }

    /// Runs one chunk. After an allocator failure it is halved, and a single item gets one more
    /// try on a freshly built fallback session.
    fn run_chunk(
        &self,
        chunk: &[&Item],
        readout: &Readout,
        out: &mut Vec<Outputs>,
        may_retry: bool,
    ) -> Result<Backend, AppError> {
        let fallback = self.fallback_for(chunk)?;
        let on_primary = fallback.is_none();
        let batched = chunk[0].is_batchable();
        let longest = chunk
            .iter()
            .filter_map(|item| self.length(item))
            .max()
            .unwrap_or(1);
        let len = if batched {
            self.padded_len(longest, on_primary, chunk)
        } else {
            longest
        };
        let cost = attention_cost(chunk.len(), len);
        let (backend, sessions, cost_limit, chunks) = match &fallback {
            Some(slot) => (
                slot.backend,
                &slot.sessions,
                &self.fallback_cost,
                &self.metrics.fallback_chunks,
            ),
            None => (
                self.backend,
                &self.sessions,
                &self.primary_cost,
                &self.metrics.primary_chunks,
            ),
        };
        ModelMetrics::add(chunks, 1);

        let result = self.forward(sessions, chunk, batched.then_some(len), readout);
        if let Some(slot) = &fallback {
            slot.last_used_ms.store(monotonic_ms(), Ordering::Release);
        }
        drop(fallback);

        let error = match result {
            Ok(outputs) => {
                cost_limit.on_success(cost);
                out.extend(outputs);
                return Ok(backend);
            }
            Err(error @ AppError::OutOfMemory(_)) => error,
            Err(error) => return Err(error),
        };

        ModelMetrics::add(&self.metrics.oom_events, 1);
        let limit = cost_limit.on_oom(cost);
        warn!(
            model = %self.config.name,
            backend = backend.canonical_name(),
            batch = chunk.len(),
            len,
            new_cost_limit = limit,
            "out of device memory"
        );
        if !on_primary {
            self.release_fallback(None);
        }
        if chunk.len() > 1 {
            ModelMetrics::add(&self.metrics.oom_splits, 1);
            let (left, right) = chunk.split_at(chunk.len() / 2);
            self.run_chunk(left, readout, out, true)?;
            self.run_chunk(right, readout, out, true)
        } else if !on_primary && may_retry {
            ModelMetrics::add(&self.metrics.oom_retries, 1);
            self.run_chunk(chunk, readout, out, false)
        } else {
            Err(error)
        }
    }

    fn forward(
        &self,
        sessions: &Pool<Session>,
        chunk: &[&Item],
        pad_to: Option<usize>,
        readout: &Readout,
    ) -> Result<Vec<Outputs>, AppError> {
        let inputs = match pad_to {
            None => chunk[0]
                .inputs
                .iter()
                .map(|i| (i.name.clone(), i.tensor.clone()))
                .collect(),
            Some(len) => stack(chunk, len)?,
        };
        let mut outputs = {
            // Session first, then the gate: a holder of the gate never waits for anything.
            let mut session = sessions.acquire();
            let _turn = tokio::runtime::Handle::current()
                .block_on(self.gate.acquire())
                .map_err(|_| AppError::Internal("the engine is shutting down".to_string()))?;
            session.run(inputs, &readout.outputs)?
        };
        if pad_to.is_none() {
            return Ok(vec![(readout.reduce)(chunk[0], outputs)?]);
        }
        let last = chunk.len() - 1;
        chunk
            .iter()
            .enumerate()
            .map(|(row, item)| {
                if last == 0 {
                    return (readout.reduce)(item, std::mem::take(&mut outputs));
                }
                let rows = outputs
                    .iter()
                    .map(|(name, tensor)| {
                        if tensor.shape.first() != Some(&chunk.len()) {
                            return Err(AppError::Inference(format!(
                                "output '{name}' has shape {:?} for a batch of {}",
                                tensor.shape,
                                chunk.len()
                            )));
                        }
                        Ok((name.clone(), tensor.slice_row(row)))
                    })
                    .collect::<Result<_, _>>()?;
                (readout.reduce)(item, rows)
            })
            .collect()
    }

    /// The fallback session if this chunk does not fit the primary backend.
    fn fallback_for(&self, chunk: &[&Item]) -> Result<Option<Arc<Fallback>>, AppError> {
        let Some(bounds) = &self.bounds else {
            return Ok(None);
        };
        let Some(len) = chunk.iter().filter_map(|item| self.length(item)).max() else {
            return Ok(None);
        };
        // An item that runs alone may carry a batch of its own.
        let batch = if chunk[0].is_batchable() {
            chunk.len()
        } else {
            let axis0 = |input: &crate::tensor::Input| {
                (input.tensor.shape.len() > 1).then(|| input.tensor.shape[0])
            };
            chunk[0].inputs.iter().filter_map(axis0).max().unwrap_or(1)
        };
        let reason = match shape::plan_shape_route(batch, len, bounds) {
            ShapeRoute::TensorRt { microbatch, .. } if microbatch >= batch => return Ok(None),
            ShapeRoute::TensorRt { .. } => {
                format!(
                    "batch {batch} is above the profile {}",
                    bounds.range_label()
                )
            }
            ShapeRoute::Fallback { reason, .. } => reason,
        };
        let slot = self.fallback_session()?;
        warn!(
            model = %self.config.name,
            "{}",
            shape::shape_fallback_warning(slot.backend.canonical_name(), &reason)
        );
        Ok(Some(slot))
    }

    fn fallback_session(&self) -> Result<Arc<Fallback>, AppError> {
        if let Some(slot) = self.fallback.lock().as_ref() {
            return Ok(slot.clone());
        }
        // Held while the session is built, so that concurrent requests share one.
        let _building = self.fallback_init.lock();
        if let Some(slot) = self.fallback.lock().as_ref() {
            return Ok(slot.clone());
        }
        let (session, backend) = backend::open_fallback(&self.config, &self.artifact)?;
        let slot = Arc::new(Fallback {
            sessions: Pool::new(vec![session]),
            backend,
            last_used_ms: AtomicU64::new(monotonic_ms()),
        });
        *self.fallback.lock() = Some(slot.clone());
        ModelMetrics::add(&self.metrics.fallback_created, 1);
        info!(
            model = %self.config.name,
            backend = backend.canonical_name(),
            "opened a fallback session for shapes outside the TensorRT profile"
        );
        Ok(slot)
    }

    /// Frees the fallback session if nobody uses it and it has been idle for `idle_ms`.
    /// `None` lets go of it whatever its age and users; a running pass keeps it until it ends.
    fn release_fallback(&self, idle_ms: Option<u64>) -> bool {
        let slot = {
            let mut guard = self.fallback.lock();
            let release = guard.as_ref().is_some_and(|slot| {
                idle_ms.is_none_or(|limit| {
                    let idle =
                        monotonic_ms().saturating_sub(slot.last_used_ms.load(Ordering::Acquire));
                    Arc::strong_count(slot) == 1 && idle >= limit
                })
            });
            if !release {
                return false;
            }
            guard.take()
        };
        drop(slot);
        ModelMetrics::add(&self.metrics.fallback_released, 1);
        memory::trim_allocator_heap();
        info!(model = %self.config.name, "released the fallback session");
        true
    }

    /// Periodic (`force == false`) or memory-pressure (`force == true`) cleanup.
    pub fn evict_idle_fallback(&self, force: bool) -> bool {
        match self.config.fallback_idle_secs.saturating_mul(1000) {
            0 if !force => false, // 0 keeps it resident
            limit => self.release_fallback(Some(if force { 0 } else { limit })),
        }
    }
}

/// Joins the inputs of a batch, padding the sequence inputs to `len`.
fn stack(chunk: &[&Item], len: usize) -> Result<Vec<(String, Tensor)>, AppError> {
    chunk[0]
        .inputs
        .iter()
        .map(|first| {
            let parts: Vec<&Tensor> = chunk
                .iter()
                .filter_map(|item| item.get(&first.name))
                .collect();
            if parts.len() != chunk.len() {
                return Err(AppError::Internal(
                    "items of a batch have different inputs".into(),
                ));
            }
            let tensor = Tensor::stack(&parts, first.pad.map(|side| (len, side)))?;
            Ok((first.name.clone(), tensor))
        })
        .collect()
}
