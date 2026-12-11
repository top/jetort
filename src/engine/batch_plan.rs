//! Length-aware batch planning and adaptive memory feedback.
//!
//! The planner is a pure function: it receives token lengths and limits, and returns
//! chunks of *original indices*. Callers execute chunks in any order and write results
//! back by index, so request ordering is preserved while execution order is optimized.
//!
//! No model-specific constants live here. The only memory signal is the runtime
//! allocator itself: when a forward pass fails with an arena OOM, the observed cost is
//! fed into [`AdaptiveCostLimit`] (AIMD, as in TCP congestion control), and successes
//! near the limit grow it back. The engine therefore converges to what the device can
//! actually run, instead of what a formula guessed.

use std::sync::atomic::{AtomicU64, Ordering};

/// One executable group of inputs, referenced by their positions in the request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedChunk {
    /// Positions in the original input slice, sorted by ascending token length.
    pub indices: Vec<usize>,
    /// Longest unpadded token length in this chunk.
    pub max_len: usize,
    /// True when every item fits the primary backend (e.g. the TensorRT profile).
    pub on_primary: bool,
}

/// Limits the planner must respect.
pub struct PlanLimits<'a> {
    /// Longest sequence the primary backend accepts. `None` means unbounded (no TRT profile).
    pub primary_max_seq: Option<usize>,
    pub primary_max_batch: usize,
    pub fallback_max_batch: usize,
    /// Learned ceilings, in [`attention_cost`] units.
    pub primary_cost_limit: u64,
    pub fallback_cost_limit: u64,
    /// Padded sequence length that will actually be executed for `(max_len, on_primary)`.
    pub padded_len: &'a dyn Fn(usize, bool) -> usize,
}

/// Monotone memory proxy for transformer activations: `batch * seq^2`.
/// It is only ever compared against costs observed on the same model and backend,
/// so its absolute scale does not matter.
pub fn attention_cost(batch: usize, padded_len: usize) -> u64 {
    (batch as u64)
        .saturating_mul(padded_len as u64)
        .saturating_mul(padded_len as u64)
}

/// Groups inputs into chunks:
/// 1. sort by token length (stable) so similar lengths share padding,
/// 2. never mix primary-fitting and over-profile items in one chunk,
/// 3. respect per-backend batch caps and learned cost limits.
///
/// A single item is always admitted to an empty chunk, so no input is ever dropped.
pub fn plan_chunks(lengths: &[usize], limits: &PlanLimits<'_>) -> Vec<PlannedChunk> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&i| lengths[i]);

    let mut chunks = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut current_primary = true;
    let mut current_max = 0usize;

    for idx in order {
        let len = lengths[idx].max(1);
        let primary = limits.primary_max_seq.map_or(true, |max| len <= max);

        if !current.is_empty() {
            let (cap, cost_limit) = if current_primary {
                (limits.primary_max_batch, limits.primary_cost_limit)
            } else {
                (limits.fallback_max_batch, limits.fallback_cost_limit)
            };
            let candidate = current.len() + 1;
            let cost = attention_cost(candidate, (limits.padded_len)(len, primary));
            if primary != current_primary || candidate > cap.max(1) || cost > cost_limit {
                chunks.push(PlannedChunk {
                    indices: std::mem::take(&mut current),
                    max_len: current_max,
                    on_primary: current_primary,
                });
            }
        }

        if current.is_empty() {
            current_primary = primary;
            current_max = 0;
        }
        current.push(idx);
        current_max = current_max.max(len);
    }

    if !current.is_empty() {
        chunks.push(PlannedChunk {
            indices: current,
            max_len: current_max,
            on_primary: current_primary,
        });
    }
    chunks
}

/// Additive-increase / multiplicative-decrease ceiling learned from real allocator failures.
#[derive(Debug)]
pub struct AdaptiveCostLimit {
    limit: AtomicU64,
}

impl Default for AdaptiveCostLimit {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveCostLimit {
    pub const UNBOUNDED: u64 = u64::MAX;

    pub fn new() -> Self {
        Self {
            limit: AtomicU64::new(Self::UNBOUNDED),
        }
    }

    pub fn get(&self) -> u64 {
        self.limit.load(Ordering::Relaxed)
    }

    pub fn is_bounded(&self) -> bool {
        self.get() != Self::UNBOUNDED
    }

    /// The allocator rejected `cost`: halve below it. Returns the new limit.
    pub fn on_oom(&self, cost: u64) -> u64 {
        let target = (cost / 2).max(1);
        let previous = self
            .limit
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.min(target))
            })
            .unwrap_or(target);
        previous.min(target)
    }

    /// `cost` ran fine. When it was close to the ceiling, probe upward by 1/8.
    pub fn on_success(&self, cost: u64) {
        let _ = self
            .limit
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                if cur == Self::UNBOUNDED || cost.saturating_mul(4) < cur.saturating_mul(3) {
                    return None;
                }
                let grown = cur.saturating_add((cur / 8).max(1));
                Some(grown.max(cost))
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aligned(len: usize, _primary: bool) -> usize {
        len.div_ceil(8) * 8
    }

    fn limits(pad: &dyn Fn(usize, bool) -> usize) -> PlanLimits<'_> {
        PlanLimits {
            primary_max_seq: Some(2048),
            primary_max_batch: 4,
            fallback_max_batch: 4,
            primary_cost_limit: u64::MAX,
            fallback_cost_limit: u64::MAX,
            padded_len: pad,
        }
    }

    fn flatten(chunks: &[PlannedChunk]) -> Vec<usize> {
        let mut all: Vec<usize> = chunks.iter().flat_map(|c| c.indices.clone()).collect();
        all.sort_unstable();
        all
    }

    #[test]
    fn every_index_is_planned_exactly_once() {
        let lengths = [2500, 50, 2400, 60, 7, 2048, 2049, 1];
        let pad = aligned;
        let chunks = plan_chunks(&lengths, &limits(&pad));
        assert_eq!(flatten(&chunks), (0..lengths.len()).collect::<Vec<_>>());
    }

    #[test]
    fn mixed_lengths_are_grouped_and_split_by_profile() {
        // Interleaved long/short input from the production incident.
        let lengths = [2500, 50, 2400, 60];
        let pad = aligned;
        let chunks = plan_chunks(&lengths, &limits(&pad));
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].indices, vec![1, 3]);
        assert!(chunks[0].on_primary);
        assert_eq!(chunks[0].max_len, 60);
        assert_eq!(chunks[1].indices, vec![2, 0]);
        assert!(!chunks[1].on_primary);
        assert_eq!(chunks[1].max_len, 2500);
    }

    #[test]
    fn profile_boundary_is_inclusive() {
        let lengths = [2048, 2049];
        let pad = aligned;
        let chunks = plan_chunks(&lengths, &limits(&pad));
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].on_primary);
        assert!(!chunks[1].on_primary);
    }

    #[test]
    fn batch_caps_are_respected_per_backend() {
        let lengths = vec![10; 10];
        let pad = aligned;
        let mut l = limits(&pad);
        l.primary_max_batch = 3;
        let chunks = plan_chunks(&lengths, &l);
        assert_eq!(
            chunks.iter().map(|c| c.indices.len()).collect::<Vec<_>>(),
            vec![3, 3, 3, 1]
        );
    }

    #[test]
    fn learned_cost_limit_splits_long_batches_but_never_drops_singletons() {
        let lengths = [3000, 3000, 3000];
        let pad = aligned;
        let mut l = limits(&pad);
        // Cheaper than even a single 3000-token item.
        l.fallback_cost_limit = 1_000;
        let chunks = plan_chunks(&lengths, &l);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|c| c.indices.len() == 1));
    }

    #[test]
    fn no_profile_means_everything_is_primary() {
        let lengths = [100_000, 3];
        let pad = aligned;
        let mut l = limits(&pad);
        l.primary_max_seq = None;
        let chunks = plan_chunks(&lengths, &l);
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].on_primary);
    }

    #[test]
    fn empty_input_plans_nothing() {
        let pad = aligned;
        assert!(plan_chunks(&[], &limits(&pad)).is_empty());
    }

    #[test]
    fn aimd_halves_on_oom_and_recovers_on_success() {
        let limit = AdaptiveCostLimit::new();
        assert!(!limit.is_bounded());
        // Successes while unbounded do nothing.
        limit.on_success(10_000);
        assert_eq!(limit.get(), AdaptiveCostLimit::UNBOUNDED);

        assert_eq!(limit.on_oom(1_000), 500);
        assert_eq!(limit.get(), 500);
        // A later OOM at a larger cost never raises the ceiling.
        assert_eq!(limit.on_oom(10_000), 500);

        // Small successes far below the ceiling do not probe.
        limit.on_success(100);
        assert_eq!(limit.get(), 500);
        // Success near the ceiling probes upward by 1/8.
        limit.on_success(450);
        assert_eq!(limit.get(), 562);
    }

    #[test]
    fn aimd_never_reaches_zero() {
        let limit = AdaptiveCostLimit::new();
        assert_eq!(limit.on_oom(1), 1);
        assert_eq!(limit.on_oom(0), 1);
        limit.on_success(1);
        assert!(limit.get() >= 1);
    }
}
