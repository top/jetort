//! Shapes: which inputs a TensorRT engine accepts, how to pad to them, and when to leave it.

use crate::model::onnx::{Dim, TensorInfo};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrtDynamicProfiles {
    pub min_shapes: String,
    pub opt_shapes: String,
    pub max_shapes: String,
}
pub const TRT_PAD_BUCKETS: [usize; 4] = [128, 256, 512, 1024];

/// Hard cap when synthesizing a new TensorRT profile max sequence.
/// On tight unified-memory SoCs (<24 GB), multi-layer transformers require
/// quadratic tactic workspace; capping default auto-profile sequence to 512 prevents allocation failures.
/// Mid-size unified memory (<48 GB) caps at 2048; >=48 GB UMA or discrete GPUs allow up to 4096.
/// Longer inputs seamlessly fall back to CUDA/CPU at runtime.
pub fn trt_profile_seq_cap_for(is_uma: bool, system_total_mb: f64) -> usize {
    if is_uma && system_total_mb > 0.0 {
        if system_total_mb < 24_000.0 {
            512
        } else if system_total_mb < 48_000.0 {
            2048
        } else {
            4096
        }
    } else {
        4096
    }
}

pub fn trt_profile_seq_cap() -> usize {
    trt_profile_seq_cap_for(
        crate::memory::is_tegra_unified_memory(),
        crate::memory::get_memory_snapshot().system_total_mb,
    )
}

/// Active TensorRT optimization-profile bounds for one loaded engine.
/// Runtime must never call setInputShape outside these bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrtProfileBounds {
    pub min_batch: usize,
    pub max_batch: usize,
    pub min_seq: usize,
    pub max_seq: usize,
    pub opt_batch: usize,
    pub opt_seq: usize,
}

impl TrtProfileBounds {
    pub fn range_label(&self) -> String {
        format!(
            "[{},{}]..[{},{}]",
            self.min_batch, self.min_seq, self.max_batch, self.max_seq
        )
    }
}

/// How a request should hit the provider chain relative to the loaded TRT profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShapeRoute {
    /// Run on TensorRT. `microbatch` is the per-forward batch size (<= profile max).
    TensorRt { seq_pad: usize, microbatch: usize },
    /// Leave TensorRT; next backend in the chain handles the full request.
    Fallback {
        reason: String,
        actual_batch: usize,
        actual_seq: usize,
    },
}

/// Parse `NxM` from a TensorRT profile fragment like `input_ids:4x512`.
fn parse_batch_seq_token(token: &str) -> Option<(usize, usize)> {
    let dims = token
        .rsplit_once(':')
        .map(|(_, dims)| dims)
        .unwrap_or(token);
    let mut parts = dims.split('x');
    let batch = parts.next()?.parse::<usize>().ok()?;
    let seq = parts.next()?.parse::<usize>().ok()?;
    Some((batch, seq))
}

/// Prefer `input_ids` when present; otherwise first `BxS` pair in the shape string.
fn first_batch_seq(shapes: &str) -> Option<(usize, usize)> {
    let mut fallback = None;
    for part in shapes.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let Some((batch, seq)) = parse_batch_seq_token(part) else {
            continue;
        };
        let name = part.split(':').next().unwrap_or("").to_ascii_lowercase();
        if name.contains("input_ids") || name == "input_ids" {
            return Some((batch, seq));
        }
        if fallback.is_none() {
            fallback = Some((batch, seq));
        }
    }
    fallback
}

/// Build bounds from the min/opt/max shape strings written into the TRT manifest.
pub fn trt_profile_bounds_from_shapes(
    min_shapes: &str,
    opt_shapes: &str,
    max_shapes: &str,
) -> Option<TrtProfileBounds> {
    let (min_batch, min_seq) = first_batch_seq(min_shapes)?;
    let (opt_batch, opt_seq) = first_batch_seq(opt_shapes).unwrap_or((min_batch, min_seq));
    let (max_batch, max_seq) = first_batch_seq(max_shapes)?;
    if max_batch == 0 || max_seq == 0 {
        return None;
    }
    Some(TrtProfileBounds {
        min_batch: min_batch.max(1),
        max_batch,
        min_seq: min_seq.max(1),
        max_seq,
        opt_batch: opt_batch.max(1),
        opt_seq: opt_seq.max(1),
    })
}

/// Parse bounds from a compact manifest signature:
/// `min=...;opt=...;max=...;buckets=...` or a bare `max=` string.
pub fn trt_profile_bounds_from_signature(signature: &str) -> Option<TrtProfileBounds> {
    let mut min_s = String::new();
    let mut opt_s = String::new();
    let mut max_s = String::new();
    for part in signature.split(';') {
        let part = part.trim();
        if let Some(rest) = part.strip_prefix("min=") {
            min_s = rest.to_string();
        } else if let Some(rest) = part.strip_prefix("opt=") {
            opt_s = rest.to_string();
        } else if let Some(rest) = part.strip_prefix("max=") {
            max_s = rest.to_string();
        }
    }
    if max_s.is_empty() {
        return None;
    }
    if min_s.is_empty() {
        min_s = "input_ids:1x1".to_string();
    }
    if opt_s.is_empty() {
        opt_s = max_s.clone();
    }
    trt_profile_bounds_from_shapes(&min_s, &opt_s, &max_s)
}

/// Profile max sequence used when *compiling* a new engine.
/// Explicit `pad_seq_len` wins when set; otherwise min(model context, [`trt_profile_seq_cap()`]).
/// Never silently stick at 512 when the model advertises a larger context, and avoid
/// huge profiles on tight unified-memory devices.
pub fn trt_compile_max_seq(n_ctx: Option<usize>, pad_seq_len: Option<usize>) -> usize {
    let from_pad = pad_seq_len.filter(|v| *v > 0);
    if let Some(pad) = from_pad {
        return pad.max(64);
    }
    let from_ctx = n_ctx.filter(|v| *v > 0).unwrap_or(512);
    from_ctx.clamp(64, trt_profile_seq_cap())
}

/// Smallest pad bucket that can hold `seq_len` and still fits inside the loaded profile.
pub fn trt_pad_bucket(seq_len: usize, profile_max_seq: usize) -> Option<usize> {
    if profile_max_seq == 0 {
        return None;
    }
    TRT_PAD_BUCKETS
        .into_iter()
        .find(|bucket| *bucket >= seq_len && *bucket <= profile_max_seq)
        .or_else(|| {
            // No named bucket fits; if the real length itself is inside the profile, pad to it.
            if seq_len <= profile_max_seq {
                Some(seq_len.max(1))
            } else {
                None
            }
        })
}

/// Decide TensorRT vs next-backend for one forward shape.
///
/// - Sequence longer than profile max → fallback (never pad to an unbuilt bucket).
/// - Batch larger than profile max but sequence fits → stay on TensorRT and microbatch.
/// - Both fit → pad inside the profile only.
pub fn plan_shape_route(batch: usize, seq_len: usize, profile: &TrtProfileBounds) -> ShapeRoute {
    let batch = batch.max(1);
    let seq_len = seq_len.max(1);
    if seq_len > profile.max_seq || seq_len < profile.min_seq {
        return ShapeRoute::Fallback {
            reason: format!(
                "shape outside TensorRT profile: actual=[{batch},{seq_len}] profile={}",
                profile.range_label()
            ),
            actual_batch: batch,
            actual_seq: seq_len,
        };
    }
    let Some(seq_pad) = trt_pad_bucket(seq_len, profile.max_seq) else {
        return ShapeRoute::Fallback {
            reason: format!(
                "shape outside TensorRT profile: actual=[{batch},{seq_len}] profile={}",
                profile.range_label()
            ),
            actual_batch: batch,
            actual_seq: seq_len,
        };
    };
    let microbatch = batch.min(profile.max_batch.max(1));
    if microbatch == 0 {
        return ShapeRoute::Fallback {
            reason: format!(
                "shape outside TensorRT profile: actual=[{batch},{seq_len}] profile={}",
                profile.range_label()
            ),
            actual_batch: batch,
            actual_seq: seq_len,
        };
    }
    ShapeRoute::TensorRt {
        seq_pad: seq_pad.max(8),
        microbatch,
    }
}

/// Warning line when a request leaves TensorRT because of profile bounds.
pub fn shape_fallback_warning(fallen_back_to: &str, reason: &str) -> String {
    format!(
        "⚠️ Falling back to {}: shape outside TensorRT profile ({})",
        fallen_back_to, reason
    )
}

/// Length a padded batch runs at: a length the graph fixes, else a TensorRT bucket inside the
/// loaded profile, else the next multiple of 8 below `cap`.
pub fn padded_len(
    longest: usize,
    fixed: Option<usize>,
    cap: Option<usize>,
    profile: Option<&TrtProfileBounds>,
) -> usize {
    let longest = longest.max(1);
    if let Some(fixed) = fixed {
        return fixed;
    }
    let aligned = longest.div_ceil(8) * 8;
    let aligned = cap.map_or(aligned, |cap| aligned.min(cap.max(longest)));
    profile
        .and_then(|p| trt_pad_bucket(aligned.min(p.max_seq.max(longest)), p.max_seq))
        .unwrap_or(aligned)
}

/// Intelligently synthesizes TensorRT optimization profile shapes based on
/// tensor geometric rank, dimensionality characteristics, and domain heuristics.
///
/// Handles:
/// - Rank 0 / scalar: 1x1x...
/// - Rank 1: scalars/lengths (e.g. features_lens, qtype, language, textnorm)
/// - Rank 2: sequence models (NLP token sequences: input_ids, attention_mask, etc.)
/// - Rank 3: time-series & acoustic features (e.g. Mel-filterbank [batch, frames, 80])
/// - Rank 4: computer vision tensors ([batch, channels, height, width])
pub fn synthesize_trt_profiles(
    inputs: &[TensorInfo],
    max_batch: usize,
    default_seq_len: usize,
) -> Option<TrtDynamicProfiles> {
    // Detect if model is an acoustic / speech model (Mel-filterbanks or waveform inputs)
    let is_audio_model = inputs.iter().any(|inp| {
        (inp.dims.len() == 3
            && match inp.dims.last() {
                Some(Dim::Fixed(c)) => *c == 80 || *c == 128 || *c == 64,
                _ => false,
            })
            || inp.name == "features"
            || inp.name == "speech"
            || inp.name == "waveform"
    });

    // Audio speech models with long sequence lengths (e.g. 3000 frames = 30s) have 50+ self-attention layers.
    // Setting max batch > 1 on edge UMA hardware leads to gigabytes of scratch memory allocated per tactic.
    // For audio models, inference is serialized/single-stream; bounding batch to 1 prevents memory exhaustion.
    let batch = if is_audio_model {
        1
    } else {
        max_batch.clamp(1, 16)
    };
    let seq_len = default_seq_len.clamp(64, 4096);

    let mut min_parts = Vec::new();
    let mut opt_parts = Vec::new();
    let mut max_parts = Vec::new();

    for inp in inputs {
        let name = &inp.name;
        let rank = inp.dims.len();

        match rank {
            0 => {
                // Scalar: 1
                min_parts.push(format!("{name}:1"));
                opt_parts.push(format!("{name}:1"));
                max_parts.push(format!("{name}:1"));
            }
            1 => {
                // 1D tensor: e.g. features_lens, labels, qtype, language, textnorm
                match &inp.dims[0] {
                    Dim::Fixed(1) => {
                        min_parts.push(format!("{name}:1"));
                        opt_parts.push(format!("{name}:1"));
                        max_parts.push(format!("{name}:1"));
                    }
                    Dim::Fixed(len) => {
                        min_parts.push(format!("{name}:{len}"));
                        opt_parts.push(format!("{name}:{len}"));
                        max_parts.push(format!("{name}:{len}"));
                    }
                    Dim::Dynamic(_) => {
                        min_parts.push(format!("{name}:1"));
                        opt_parts.push(format!("{name}:1"));
                        max_parts.push(format!("{name}:{batch}"));
                    }
                }
            }
            2 => {
                // 2D tensor: e.g. [batch, seq_len] in NLP, Embedding, Reranker, or [batch, options] in Decision models
                let b_min = 1;
                let b_opt = 1;
                let b_max = match inp.dims[0] {
                    Dim::Fixed(b) => b,
                    Dim::Dynamic(_) => batch as i64,
                };

                let is_options_tensor = {
                    let lower_name = name.to_ascii_lowercase();
                    lower_name.contains("option")
                        || lower_name == "marker_pos"
                        || lower_name == "marker_mask"
                        || match &inp.dims[1] {
                            Dim::Dynamic(param) => {
                                let p = param.to_ascii_lowercase();
                                p.contains("option")
                                    || p.contains("choice")
                                    || p.contains("candidate")
                            }
                            _ => false,
                        }
                };

                let (s_min, s_opt, s_max) = match &inp.dims[1] {
                    Dim::Fixed(s) => (*s, *s, *s),
                    Dim::Dynamic(_) if is_options_tensor => {
                        // Decision models (Julia-1, Laya, etc.) evaluate 2..20 options.
                        // Bound options profile safely to avoid explosive cross-attention scratch allocations.
                        (1, 4, 32)
                    }
                    Dim::Dynamic(_) => {
                        let s_max = seq_len as i64;
                        let s_opt = ((seq_len / 2).clamp(64, seq_len)) as i64;
                        (1, s_opt, s_max)
                    }
                };

                min_parts.push(format!("{name}:{b_min}x{s_min}"));
                opt_parts.push(format!("{name}:{b_opt}x{s_opt}"));
                max_parts.push(format!("{name}:{b_max}x{s_max}"));
            }
            3 => {
                // 3D tensor: e.g. Audio Mel-features [batch, frames, channels=80]
                let b_min = 1;
                let b_opt = 1;
                let b_max = match inp.dims[0] {
                    Dim::Fixed(b) => b,
                    Dim::Dynamic(_) => batch as i64,
                };

                // Inspect dim 2: if fixed 80 or 128 (standard Log-Mel Fbank channels)
                let is_fbank_audio = match inp.dims[2] {
                    Dim::Fixed(c) => c == 80 || c == 128 || c == 64,
                    _ => false,
                };

                if is_fbank_audio {
                    // Frame rates: 1 frame = 10ms. 10 frames = 100ms, 1000 frames = 10s, 3000 frames = 30s.
                    let c = match inp.dims[2] {
                        Dim::Fixed(c) => c,
                        _ => 80,
                    };
                    min_parts.push(format!("{name}:{b_min}x10x{c}"));
                    opt_parts.push(format!("{name}:{b_opt}x1000x{c}"));
                    max_parts.push(format!("{name}:{b_max}x3000x{c}"));
                } else {
                    // General 3D tensor
                    let (d1_min, d1_opt, d1_max) = match inp.dims[1] {
                        Dim::Fixed(d) => (d, d, d),
                        Dim::Dynamic(_) => (1, seq_len as i64, seq_len as i64),
                    };
                    let (d2_min, d2_opt, d2_max) = match inp.dims[2] {
                        Dim::Fixed(d) => (d, d, d),
                        Dim::Dynamic(_) => (1, 64, 256),
                    };
                    min_parts.push(format!("{name}:{b_min}x{d1_min}x{d2_min}"));
                    opt_parts.push(format!("{name}:{b_opt}x{d1_opt}x{d2_opt}"));
                    max_parts.push(format!("{name}:{b_max}x{d1_max}x{d2_max}"));
                }
            }
            4 => {
                // 4D tensor: e.g. Computer Vision [batch, channels, height, width]
                let b_min = 1;
                let b_opt = 1;
                let b_max = match inp.dims[0] {
                    Dim::Fixed(b) => b,
                    Dim::Dynamic(_) => batch as i64,
                };

                let c = match inp.dims[1] {
                    Dim::Fixed(c) => c,
                    Dim::Dynamic(_) => 3,
                };

                let (h_min, h_opt, h_max) = match inp.dims[2] {
                    Dim::Fixed(h) => (h, h, h),
                    Dim::Dynamic(_) => (128, 224, 512),
                };
                let (w_min, w_opt, w_max) = match inp.dims[3] {
                    Dim::Fixed(w) => (w, w, w),
                    Dim::Dynamic(_) => (128, 224, 512),
                };

                min_parts.push(format!("{name}:{b_min}x{c}x{h_min}x{w_min}"));
                opt_parts.push(format!("{name}:{b_opt}x{c}x{h_opt}x{w_opt}"));
                max_parts.push(format!("{name}:{b_max}x{c}x{h_max}x{w_max}"));
            }
            _ => {
                // High dimensional or arbitrary tensor: bound dynamics safely
                let mut min_str = format!("{name}:");
                let mut opt_str = format!("{name}:");
                let mut max_str = format!("{name}:");

                for (i, dim) in inp.dims.iter().enumerate() {
                    let sep = if i == 0 { "" } else { "x" };
                    match dim {
                        Dim::Fixed(val) => {
                            min_str.push_str(&format!("{sep}{val}"));
                            opt_str.push_str(&format!("{sep}{val}"));
                            max_str.push_str(&format!("{sep}{val}"));
                        }
                        Dim::Dynamic(_) => {
                            let max_d = if i == 0 { batch } else { 64 };
                            min_str.push_str(&format!("{sep}1"));
                            opt_str.push_str(&format!("{sep}16"));
                            max_str.push_str(&format!("{sep}{max_d}"));
                        }
                    }
                }
                min_parts.push(min_str);
                opt_parts.push(opt_str);
                max_parts.push(max_str);
            }
        }
    }

    Some(TrtDynamicProfiles {
        min_shapes: min_parts.join(","),
        opt_shapes: opt_parts.join(","),
        max_shapes: max_parts.join(","),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arch_trt_pad_buckets() {
        // Buckets are constrained by the loaded profile max, not by n_ctx alone.
        assert_eq!(trt_pad_bucket(1, 512), Some(128));
        assert_eq!(trt_pad_bucket(128, 512), Some(128));
        assert_eq!(trt_pad_bucket(129, 512), Some(256));
        assert_eq!(trt_pad_bucket(512, 512), Some(512));
        assert_eq!(trt_pad_bucket(513, 512), None);
        assert_eq!(trt_pad_bucket(200, 256), Some(256));
        assert_eq!(trt_pad_bucket(200, 128), None);
        // Length 1024 vs profile max 512 must not invent a 1024 pad.
        assert_eq!(trt_pad_bucket(1024, 512), None);
        assert_eq!(trt_pad_bucket(600, 512), None);
        assert_eq!(trt_pad_bucket(600, 1024), Some(1024));

        let profile = TrtProfileBounds {
            min_batch: 1,
            max_batch: 4,
            min_seq: 1,
            max_seq: 512,
            opt_batch: 1,
            opt_seq: 256,
        };

        // Outside TensorRT: the next multiple of 8, but never past the model's context.
        assert_eq!(padded_len(100, None, Some(4096), None), 104);
        assert_eq!(padded_len(513, None, Some(514), None), 514);
        // On TensorRT: a bucket inside the profile.
        assert_eq!(padded_len(200, None, Some(4096), Some(&profile)), 256);
        assert_eq!(padded_len(509, None, Some(4096), Some(&profile)), 512);
        // A length the graph fixes always wins.
        assert_eq!(padded_len(20, Some(64), Some(4096), Some(&profile)), 64);
    }

    #[test]
    fn arch_profile_route_1024_vs_512_falls_to_cuda() {
        let profile = TrtProfileBounds {
            min_batch: 1,
            max_batch: 4,
            min_seq: 1,
            max_seq: 512,
            opt_batch: 1,
            opt_seq: 256,
        };
        match plan_shape_route(1, 1024, &profile) {
            ShapeRoute::Fallback {
                actual_batch,
                actual_seq,
                reason,
            } => {
                assert_eq!(actual_batch, 1);
                assert_eq!(actual_seq, 1024);
                assert!(reason.contains("shape outside TensorRT profile"));
                assert!(reason.contains("[1,1024]"));
                assert!(reason.contains("[1,1]..[4,512]"));
            }
            ShapeRoute::TensorRt { seq_pad, .. } => {
                panic!("must not pad to TensorRT bucket {seq_pad} outside profile")
            }
        }
        let warn = shape_fallback_warning(
            "CUDA",
            "shape outside TensorRT profile: actual=[1,1024] profile=[1,1]..[4,512]",
        );
        assert!(warn.contains('⚠'));
        assert!(warn.contains("CUDA"));
        assert!(warn.contains("shape outside TensorRT profile"));
    }

    #[test]
    fn arch_microbatch_when_batch_exceeds_profile() {
        let profile = TrtProfileBounds {
            min_batch: 1,
            max_batch: 4,
            min_seq: 1,
            max_seq: 512,
            opt_batch: 1,
            opt_seq: 256,
        };
        // 10 items, each sequence fits → stay on TensorRT with microbatch 4.
        match plan_shape_route(10, 200, &profile) {
            ShapeRoute::TensorRt {
                seq_pad,
                microbatch,
            } => {
                assert_eq!(seq_pad, 256);
                assert_eq!(microbatch, 4);
            }
            ShapeRoute::Fallback { reason, .. } => {
                panic!("batch overflow should microbatch, not fallback: {reason}")
            }
        }
        // Single item over profile max → leave TensorRT (microbatch cannot help).
        assert!(matches!(
            plan_shape_route(10, 800, &profile),
            ShapeRoute::Fallback { .. }
        ));
        // In-profile stays on TensorRT without microbatch shrink.
        match plan_shape_route(2, 100, &profile) {
            ShapeRoute::TensorRt {
                seq_pad,
                microbatch,
            } => {
                assert_eq!(seq_pad, 128);
                assert_eq!(microbatch, 2);
            }
            ShapeRoute::Fallback { .. } => panic!("in-profile must stay on TensorRT"),
        }
    }

    #[test]
    fn arch_parse_profile_bounds_from_manifest_shapes() {
        let bounds = trt_profile_bounds_from_shapes(
            "input_ids:1x1,attention_mask:1x1",
            "input_ids:1x256,attention_mask:1x256",
            "input_ids:4x512,attention_mask:4x512",
        )
        .expect("parse");
        assert_eq!(bounds.max_batch, 4);
        assert_eq!(bounds.max_seq, 512);
        assert_eq!(bounds.min_seq, 1);
        assert_eq!(bounds.opt_seq, 256);

        let from_sig = trt_profile_bounds_from_signature(
            "min=input_ids:1x1,attention_mask:1x1;opt=input_ids:1x256,attention_mask:1x256;max=input_ids:4x512,attention_mask:4x512;buckets=128,256,512,1024",
        )
        .expect("signature");
        assert_eq!(from_sig, bounds);

        let cap = trt_profile_seq_cap();
        assert_eq!(trt_compile_max_seq(Some(8192), None), cap);
        assert_eq!(trt_compile_max_seq(Some(1024), None), 1024usize.min(cap));
        assert_eq!(trt_compile_max_seq(Some(256), None), 256);
        assert_eq!(trt_compile_max_seq(None, Some(512)), 512);
        assert_eq!(trt_compile_max_seq(Some(131072), None), cap);
        assert_eq!(trt_compile_max_seq(Some(131072), Some(768)), 768);
        assert_eq!(trt_profile_seq_cap_for(true, 16_000.0), 512);
        assert_eq!(trt_profile_seq_cap_for(true, 32_000.0), 2048);
        assert_eq!(trt_profile_seq_cap_for(true, 64_000.0), 4096);
        assert_eq!(trt_profile_seq_cap_for(false, 16_000.0), 4096);
    }
}
