//! One ONNX Runtime session behind the engine's own tensor types. `ort` values never leave here.

use crate::backend::chain::Backend;
use crate::error::AppError;
use crate::tensor::{Data, Dtype, GraphInfo, Outputs, Tensor, TensorSpec};
use half::f16;
use ort::session::{OutputSelector, RunOptions};
use ort::value::TensorElementType;
use ort::value::{DynValue, ValueType};
use std::collections::HashMap;

pub struct Session {
    inner: ort::session::Session,
    /// Devices whose temporary memory is returned after each pass. Naming one that the
    /// session does not use makes every pass fail.
    arenas: &'static str,
}

impl Session {
    pub(super) fn new(inner: ort::session::Session, backend: Backend) -> Self {
        let arenas = match backend {
            Backend::TensorRt | Backend::Cuda => "cpu:0;gpu:0",
            Backend::CoreMl | Backend::Cpu => "cpu:0",
        };
        Self { inner, arenas }
    }

    pub fn graph_info(&self) -> GraphInfo {
        GraphInfo {
            inputs: self
                .inner
                .inputs()
                .iter()
                .map(|i| spec(i.name(), i.dtype()))
                .collect(),
            outputs: self
                .inner
                .outputs()
                .iter()
                .map(|o| spec(o.name(), o.dtype()))
                .collect(),
        }
    }

    /// One forward pass. `wanted` limits which outputs are computed; empty means all of them.
    pub fn run(
        &mut self,
        inputs: Vec<(String, Tensor)>,
        wanted: &[String],
    ) -> Result<Outputs, AppError> {
        let inputs: HashMap<String, DynValue> = inputs
            .into_iter()
            .map(|(name, tensor)| Ok((name, to_ort(tensor)?)))
            .collect::<Result<_, AppError>>()?;

        let mut options = RunOptions::new().map_err(run_error)?;
        let _ = options.set("memory.enable_memory_arena_shrinkage", self.arenas);

        let outputs = if wanted.is_empty() {
            self.inner
                .run_with_options(inputs, &options)
                .map_err(run_error)?
        } else {
            let selector = wanted
                .iter()
                .fold(OutputSelector::no_default(), |selector, name| {
                    selector.with(name)
                });
            let options = options.with_outputs(selector);
            return collect(
                self.inner
                    .run_with_options(inputs, &options)
                    .map_err(run_error)?,
            );
        };
        collect(outputs)
    }
}

fn collect(outputs: ort::session::SessionOutputs<'_>) -> Result<Outputs, AppError> {
    outputs
        .iter()
        .map(|(name, value)| Ok((name.to_string(), from_ort(name, &value)?)))
        .collect()
}

/// The only place that reads allocator messages. ONNX Runtime has no error code for this.
fn run_error(error: ort::Error) -> AppError {
    classify(error.to_string())
}

fn classify(message: String) -> AppError {
    let out_of_memory = [
        "BFCArena::AllocateRawInternal",
        "Available memory of",
        "CUDA_ERROR_OUT_OF_MEMORY",
        "out of memory",
    ];
    if out_of_memory.iter().any(|marker| message.contains(marker)) {
        AppError::OutOfMemory(message)
    } else {
        AppError::Inference(message)
    }
}

fn spec(name: &str, value: &ValueType) -> TensorSpec {
    let (dtype, datatype, shape) = match value {
        ValueType::Tensor { ty, shape, .. } => (
            match ty {
                TensorElementType::Float32 => Some(Dtype::F32),
                TensorElementType::Float16 => Some(Dtype::F16),
                TensorElementType::Int64 => Some(Dtype::I64),
                TensorElementType::Int32 => Some(Dtype::I32),
                TensorElementType::Bool => Some(Dtype::Bool),
                TensorElementType::Uint8 => Some(Dtype::U8),
                _ => None,
            },
            format!("{ty:?}"),
            shape.iter().copied().collect(),
        ),
        _ => (None, "UNKNOWN".to_string(), Vec::new()),
    };
    TensorSpec {
        name: name.to_string(),
        dtype,
        datatype,
        shape,
    }
}

fn to_ort(tensor: Tensor) -> Result<DynValue, AppError> {
    let shape = tensor.shape;
    macro_rules! build {
        ($values:expr) => {
            ort::value::Tensor::from_array((shape, $values.into_boxed_slice()))
                .map(|value| value.into_dyn())
        };
    }
    match tensor.data {
        Data::F32(v) => build!(v),
        Data::F16(v) => build!(v),
        Data::I64(v) => build!(v),
        Data::I32(v) => build!(v),
        Data::Bool(v) => build!(v),
        Data::U8(v) => build!(v),
    }
    .map_err(run_error)
}

fn from_ort(name: &str, value: &ort::value::ValueRef<'_>) -> Result<Tensor, AppError> {
    macro_rules! try_type {
        ($($ty:ty => $variant:ident),*) => {$(
            if let Ok((shape, data)) = value.try_extract_tensor::<$ty>() {
                let shape = shape.iter().map(|&d| d as usize).collect();
                return Tensor::new(shape, Data::$variant(data.to_vec()));
            }
        )*};
    }
    try_type!(f32 => F32, f16 => F16, i64 => I64, i32 => I32, bool => Bool, u8 => U8);
    Err(AppError::Inference(format!(
        "output '{name}' has an unsupported element type"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocator_failures_are_told_apart() {
        let arena = "BFCArena::AllocateRawInternal Available memory of 79048448 is smaller than requested bytes of 258355200";
        assert!(matches!(classify(arena.into()), AppError::OutOfMemory(_)));
        assert!(matches!(
            classify("Shape mismatch".into()),
            AppError::Inference(_)
        ));
    }
}
