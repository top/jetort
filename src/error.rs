//! One error type for every layer. It knows nothing about HTTP; `api::error` does the mapping.

use thiserror::Error;

#[derive(Error, Debug, Clone, PartialEq)]
pub enum AppError {
    #[error("Configuration error: {0}")]
    Config(String),

    #[error("Model '{0}' not found in registry")]
    ModelNotFound(String),

    #[error("Model '{name}' is not loaded ({state})")]
    ModelNotLoaded { name: String, state: String },

    #[error("Invalid input format or dimensions: {0}")]
    InvalidInput(String),

    /// An input exceeds the model's context and may not be cut.
    #[error("Input is too long: {0}")]
    TooLong(String),

    #[error("Request validation failed: {0}")]
    Unprocessable(String),

    #[error("Inference execution error: {0}")]
    Inference(String),

    /// The device allocator refused a forward pass. The engine recovers from this by splitting.
    #[error("Out of device memory: {0}")]
    OutOfMemory(String),

    #[error("Tokenizer error: {0}")]
    Tokenizer(String),

    #[error("Internal runtime error: {0}")]
    Internal(String),
}
