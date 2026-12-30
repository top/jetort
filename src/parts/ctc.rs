//! CTC decoding.

/// Standard CTC Greedy Search Decoder:
/// Picks argmax for each frame, collapses consecutive duplicate tokens, and skips blank token .
pub fn ctc_greedy_decode(
    logprobs: &[f32],
    num_frames: usize,
    vocab_size: usize,
    blank_id: usize,
) -> Vec<u32> {
    let mut tokens = Vec::new();
    let mut prev_token = None;

    for t in 0..num_frames {
        let offset = t * vocab_size;
        let mut max_val = f32::NEG_INFINITY;
        let mut max_idx = 0;

        for v in 0..vocab_size {
            let val = logprobs[offset + v];
            if val > max_val {
                max_val = val;
                max_idx = v;
            }
        }

        if max_idx != blank_id && prev_token != Some(max_idx) {
            tokens.push(max_idx as u32);
        }
        prev_token = Some(max_idx);
    }

    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ctc_greedy_decode() {
        // Vocab size 5, 4 frames
        // Frame 0: token 1
        // Frame 1: token 1 (consecutive repeat -> collapsed)
        // Frame 2: token 0 (blank -> skipped)
        // Frame 3: token 2
        let vocab_size = 5;
        let mut logprobs = vec![-10.0f32; 4 * vocab_size];

        logprobs[1] = 5.0;
        logprobs[vocab_size + 1] = 5.0;
        logprobs[2 * vocab_size] = 5.0; // blank
        logprobs[3 * vocab_size + 2] = 5.0;

        let tokens = ctc_greedy_decode(&logprobs, 4, vocab_size, 0);
        assert_eq!(tokens, vec![1, 2]);
    }
}
