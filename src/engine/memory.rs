use serde::Serialize;
#[allow(unused_imports)]
use std::fs;
use tracing::info;

#[derive(Debug, Clone, Serialize, Default)]
pub struct MemorySnapshot {
    pub process_rss_mb: f64,
    pub process_swap_mb: f64,
    pub process_peak_rss_mb: f64,
    pub system_total_mb: f64,
    pub system_available_mb: f64,
    pub system_swap_total_mb: f64,
    pub system_swap_used_mb: f64,
}

/// Retrieve current system and process memory metrics.
/// On Linux, inspects /proc/self/status and /proc/meminfo.
#[allow(unused_mut)]
pub fn get_memory_snapshot() -> MemorySnapshot {
    let mut snap = MemorySnapshot::default();

    #[cfg(target_os = "linux")]
    {
        // 1. Process memory metrics from /proc/self/status
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = parse_kb_val(rest) {
                        snap.process_rss_mb = kb / 1024.0;
                    }
                } else if let Some(rest) = line.strip_prefix("VmSwap:") {
                    if let Some(kb) = parse_kb_val(rest) {
                        snap.process_swap_mb = kb / 1024.0;
                    }
                } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb) = parse_kb_val(rest) {
                        snap.process_peak_rss_mb = kb / 1024.0;
                    }
                }
            }
        }

        // 2. System-wide memory metrics from /proc/meminfo
        if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
            let mut swap_total_kb = 0.0;
            let mut swap_free_kb = 0.0;

            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = parse_kb_val(rest) {
                        snap.system_total_mb = kb / 1024.0;
                    }
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kb) = parse_kb_val(rest) {
                        snap.system_available_mb = kb / 1024.0;
                    }
                } else if let Some(rest) = line.strip_prefix("SwapTotal:") {
                    if let Some(kb) = parse_kb_val(rest) {
                        swap_total_kb = kb;
                        snap.system_swap_total_mb = kb / 1024.0;
                    }
                } else if let Some(rest) = line.strip_prefix("SwapFree:") {
                    if let Some(kb) = parse_kb_val(rest) {
                        swap_free_kb = kb;
                    }
                }
            }

            if swap_total_kb >= swap_free_kb {
                snap.system_swap_used_mb = (swap_total_kb - swap_free_kb) / 1024.0;
            }
        }
    }

    snap
}

#[cfg(target_os = "linux")]
fn parse_kb_val(s: &str) -> Option<f64> {
    let num_str = s.trim().split_whitespace().next()?;
    num_str.parse::<f64>().ok()
}

/// Returns true when running on an NVIDIA Tegra/Jetson unified-memory SoC.
pub fn is_tegra_unified_memory() -> bool {
    #[cfg(target_os = "linux")]
    {
        if std::path::Path::new("/etc/nv_tegra_release").exists()
            || std::path::Path::new("/dev/nvhost-gpu").exists()
        {
            return true;
        }
        if let Ok(compat) = fs::read("/proc/device-tree/compatible") {
            let lower = String::from_utf8_lossy(&compat).to_ascii_lowercase();
            if lower.contains("tegra") || lower.contains("jetson") {
                return true;
            }
        }
    }
    false
}

/// Trims glibc free heap arenas back to the OS.
pub fn trim_allocator_heap() {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> std::os::raw::c_int;
        }
        unsafe {
            let _ = malloc_trim(0);
        }
    }
}

/// Log a structured memory telemetry milestone, optionally comparing against a previous snapshot.
pub fn log_memory_milestone(label: &str, before: Option<&MemorySnapshot>) -> MemorySnapshot {
    let now = get_memory_snapshot();

    if let Some(prev) = before {
        let delta_rss = now.process_rss_mb - prev.process_rss_mb;

        info!(
            milestone = %label,
            rss_mb = now.process_rss_mb,
            delta_rss_mb = delta_rss,
            swap_mb = now.process_swap_mb,
            system_available_mb = now.system_available_mb,
            system_total_mb = now.system_total_mb,
            system_swap_used_mb = now.system_swap_used_mb,
            "memory milestone"
        );
    } else {
        info!(
            milestone = %label,
            rss_mb = now.process_rss_mb,
            swap_mb = now.process_swap_mb,
            system_available_mb = now.system_available_mb,
            system_total_mb = now.system_total_mb,
            system_swap_used_mb = now.system_swap_used_mb,
            "memory milestone"
        );
    }

    now
}

/// Computes a dynamic activation/attention tile memory budget in bytes from
/// either an explicit CUDA arena limit (minus model weights) or available system memory.
pub fn estimate_tile_budget_bytes_for(
    cuda_limit_mb: Option<usize>,
    model_file_bytes: u64,
    system_available_mb: f64,
) -> usize {
    const MIB: u64 = 1024 * 1024;
    const MIN_BUDGET: u64 = 32 * MIB;
    const MAX_BUDGET: u64 = 1024 * MIB;

    if let Some(limit_mb) = cuda_limit_mb {
        let limit_bytes = (limit_mb as u64).saturating_mul(MIB);
        let headroom = limit_bytes.saturating_sub(model_file_bytes);
        return (headroom / 4).clamp(MIN_BUDGET, 512 * MIB) as usize;
    }

    if system_available_mb > 0.0 {
        let avail_bytes = (system_available_mb * MIB as f64) as u64;
        return (avail_bytes / 10).clamp(64 * MIB, MAX_BUDGET) as usize;
    }

    (256 * MIB) as usize
}

pub fn estimate_tile_budget_bytes(cuda_limit_mb: Option<usize>, model_file_bytes: u64) -> usize {
    let snap = get_memory_snapshot();
    estimate_tile_budget_bytes_for(cuda_limit_mb, model_file_bytes, snap.system_available_mb)
}

#[cfg(test)]
mod tests {
    use super::estimate_tile_budget_bytes_for;

    #[test]
    fn tile_budget_scales_with_cuda_headroom_and_system_memory() {
        const MIB: usize = 1024 * 1024;
        // 2048 MB limit with 1200 MB weights -> 848 MB headroom -> 212 MB budget
        let constrained = estimate_tile_budget_bytes_for(Some(2048), 1200 * MIB as u64, 36_000.0);
        assert_eq!(constrained, 212 * MIB);

        // Unlimited CUDA arena with 36,000 MB free -> capped at 1024 MB
        let abundant = estimate_tile_budget_bytes_for(None, 1200 * MIB as u64, 36_000.0);
        assert_eq!(abundant, 1024 * MIB);

        // Tight free memory (2000 MB) -> 200 MB budget
        let moderate = estimate_tile_budget_bytes_for(None, 0, 2000.0);
        assert_eq!(moderate, 200 * MIB);
    }
}
