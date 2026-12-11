//! Lock-free per-model counters, exported as Prometheus text on `/metrics`.

use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// Milliseconds on a process-local monotonic clock (immune to wall-clock jumps).
pub fn monotonic_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

macro_rules! define_metrics {
    ($( #[doc = $help:literal] $field:ident ),* $(,)?) => {
        #[derive(Debug, Default)]
        pub struct ModelMetrics {
            $( #[doc = $help] pub $field: AtomicU64, )*
        }

        #[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
        pub struct MetricsSnapshot {
            $( pub $field: u64, )*
        }

        impl ModelMetrics {
            pub fn snapshot(&self) -> MetricsSnapshot {
                MetricsSnapshot {
                    $( $field: self.$field.load(Ordering::Relaxed), )*
                }
            }
        }

        impl MetricsSnapshot {
            /// `(name, help, value)` triples for every counter.
            pub fn counters(&self) -> Vec<(&'static str, &'static str, u64)> {
                vec![ $( (stringify!($field), $help.trim_start(), self.$field), )* ]
            }
        }
    };
}

define_metrics! {
    /// Client requests served by the scheduler.
    requests,
    /// Input items (texts or documents) across all requests.
    items,
    /// Tokens actually executed (after truncation).
    tokens,
    /// Chunks executed on the primary backend (e.g. TensorRT).
    primary_chunks,
    /// Chunks executed on the over-profile fallback backend (e.g. CUDA).
    fallback_chunks,
    /// Arena / device out-of-memory events observed during forward passes.
    oom_events,
    /// Chunks split in half after an OOM.
    oom_splits,
    /// Single-item retries on a freshly rebuilt fallback session after an OOM.
    oom_retries,
    /// Items truncated to the model context.
    truncated_items,
    /// Requests rejected because an item exceeded the context and truncation was disabled.
    rejected_too_long,
    /// Scheduler dispatches (one dispatch may merge several requests).
    dispatches,
    /// Requests that shared a dispatch with at least one other request.
    coalesced_requests,
    /// Fallback sessions created on demand.
    fallback_created,
    /// Fallback sessions released (idle timeout, memory pressure or OOM recovery).
    fallback_released,
}

impl ModelMetrics {
    #[inline]
    pub fn add(counter: &AtomicU64, n: u64) {
        counter.fetch_add(n, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_reflects_counters() {
        let m = ModelMetrics::default();
        ModelMetrics::add(&m.requests, 2);
        ModelMetrics::add(&m.oom_events, 1);
        let s = m.snapshot();
        assert_eq!(s.requests, 2);
        assert_eq!(s.oom_events, 1);
        assert_eq!(s.items, 0);
        let names: Vec<_> = s.counters().iter().map(|c| c.0).collect();
        assert!(names.contains(&"fallback_released"));
        assert_eq!(names.len(), 14);
    }

    #[test]
    fn monotonic_clock_never_goes_backwards() {
        let a = monotonic_ms();
        let b = monotonic_ms();
        assert!(b >= a);
    }
}
