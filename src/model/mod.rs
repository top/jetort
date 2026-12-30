//! Facts about a model on disk: where it is, what its graph declares, what it is for.
//! Nothing here opens a session.

pub mod describe;
pub mod hf;
pub mod locate;
pub mod onnx;

pub use describe::Description;
