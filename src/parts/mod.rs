//! Reusable pre- and post-processing. Pure functions and lookup tables: no graph, no session.

pub mod audio;
pub mod ctc;
pub mod speech;
pub mod text;

/// Scales to unit length. A zero vector stays zero.
pub fn normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        vector.iter_mut().for_each(|x| *x /= norm);
    }
}
