//! Everything specific to ONNX Runtime and its execution providers.
//!
//! In: a graph file and a configuration. Out: sessions that run tensors.
//! `ort` is used only in this module.

pub mod chain;
mod open;
pub mod pool;
pub mod precision;
mod providers;
pub mod runtime;
pub mod session;
pub mod shape;
pub mod tensorrt;

pub use chain::Backend;
pub use open::{build_tensorrt, needs_tensorrt_build, open, open_fallback, Artifact, Opened};
pub use session::Session;
