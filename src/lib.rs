//! JetOrt: a server for models that answer in one forward pass.
//!
//! Dependencies between modules point downwards only; `docs/ARCHITECTURE.md` explains why and
//! `tests/architecture_test.rs` enforces it.

pub mod config;
pub mod error;
pub mod memory;
pub mod task;
pub mod tensor;

pub mod model;
pub mod parts;

pub mod backend;

pub mod engine;

pub mod adapters;

pub mod serve;

pub mod api;
