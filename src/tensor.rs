//! The data that crosses the engine boundary, and nothing else.
//!
//! Adapters produce [`Item`]s and read [`Outputs`]; the engine and backends only ever see
//! these types. Nothing here knows what a model is for.

use crate::error::AppError;
use half::f16;
use std::borrow::Cow;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    I64,
    I32,
    Bool,
    U8,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    F16(Vec<f16>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    Bool(Vec<bool>),
    U8(Vec<u8>),
}

/// Runs `$body` with `$v` bound to the typed vector, and wraps the resulting vector back up.
macro_rules! map_data {
    ($data:expr, $v:ident => $body:expr) => {
        match $data {
            Data::F32($v) => Data::F32($body),
            Data::F16($v) => Data::F16($body),
            Data::I64($v) => Data::I64($body),
            Data::I32($v) => Data::I32($body),
            Data::Bool($v) => Data::Bool($body),
            Data::U8($v) => Data::U8($body),
        }
    };
}

impl Data {
    pub fn len(&self) -> usize {
        match self {
            Data::F32(v) => v.len(),
            Data::F16(v) => v.len(),
            Data::I64(v) => v.len(),
            Data::I32(v) => v.len(),
            Data::Bool(v) => v.len(),
            Data::U8(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dtype(&self) -> Dtype {
        match self {
            Data::F32(_) => Dtype::F32,
            Data::F16(_) => Dtype::F16,
            Data::I64(_) => Dtype::I64,
            Data::I32(_) => Dtype::I32,
            Data::Bool(_) => Dtype::Bool,
            Data::U8(_) => Dtype::U8,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Data) -> Result<Self, AppError> {
        let expected = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d));
        if expected != Some(data.len()) {
            return Err(AppError::InvalidInput(format!(
                "tensor data has {} elements, which does not match shape {shape:?}",
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }

    /// One row of integers, `[1, n]`: the usual shape of a token sequence.
    pub fn row(values: Vec<i64>) -> Self {
        Self {
            shape: vec![1, values.len()],
            data: Data::I64(values),
        }
    }

    pub fn dtype(&self) -> Dtype {
        self.data.dtype()
    }

    /// Floating-point contents as `f32`.
    pub fn floats(&self) -> Result<Cow<'_, [f32]>, AppError> {
        match &self.data {
            Data::F32(v) => Ok(Cow::Borrowed(v)),
            Data::F16(v) => Ok(Cow::Owned(v.iter().map(|x| x.to_f32()).collect())),
            other => Err(AppError::Inference(format!(
                "expected a float tensor, the model returned {:?}",
                other.dtype()
            ))),
        }
    }

    /// Converts to the type a graph input declares. Only conversions that keep the meaning of
    /// ids, masks and features are allowed.
    pub fn cast(self, to: Dtype) -> Result<Self, AppError> {
        let Tensor { shape, data } = self;
        let data = match (data, to) {
            (data, to) if data.dtype() == to => data,
            (Data::I64(v), Dtype::I32) => Data::I32(
                v.into_iter()
                    .map(i32::try_from)
                    .collect::<Result<_, _>>()
                    .map_err(|_| {
                        AppError::InvalidInput("integer does not fit in int32".to_string())
                    })?,
            ),
            (Data::I64(v), Dtype::Bool) => Data::Bool(v.into_iter().map(|x| x != 0).collect()),
            (Data::I64(v), Dtype::F32) => Data::F32(v.into_iter().map(|x| x as f32).collect()),
            (Data::I64(v), Dtype::F16) => {
                Data::F16(v.into_iter().map(|x| f16::from_f32(x as f32)).collect())
            }
            (Data::I32(v), Dtype::I64) => Data::I64(v.into_iter().map(i64::from).collect()),
            (Data::Bool(v), Dtype::I64) => Data::I64(v.into_iter().map(i64::from).collect()),
            (Data::Bool(v), Dtype::I32) => Data::I32(v.into_iter().map(i32::from).collect()),
            (Data::Bool(v), Dtype::F32) => {
                Data::F32(v.into_iter().map(|x| f32::from(u8::from(x))).collect())
            }
            (Data::F32(v), Dtype::F16) => Data::F16(v.into_iter().map(f16::from_f32).collect()),
            (Data::F16(v), Dtype::F32) => Data::F32(v.into_iter().map(|x| x.to_f32()).collect()),
            (data, to) => {
                return Err(AppError::InvalidInput(format!(
                    "cannot pass a {:?} tensor to an input of type {to:?}",
                    data.dtype()
                )))
            }
        };
        Ok(Self { shape, data })
    }

    /// Joins tensors along axis 0. With `pad`, axis 1 of each is first zero-padded to a length.
    pub fn stack(parts: &[&Tensor], pad: Option<(usize, Pad)>) -> Result<Self, AppError> {
        let mismatch = || AppError::InvalidInput("tensors in a batch do not line up".to_string());
        let first = parts.first().ok_or_else(mismatch)?;
        let mut shape = first.shape.clone();
        if shape.is_empty() {
            return if parts.len() == 1 {
                Ok((*first).clone())
            } else {
                Err(mismatch())
            };
        }
        shape[0] = parts
            .iter()
            .map(|p| p.shape.first().copied().unwrap_or(0))
            .sum();
        if let Some((len, _)) = pad {
            *shape.get_mut(1).ok_or_else(mismatch)? = len;
        }
        for part in parts {
            let fits = part.dtype() == first.dtype()
                && part.shape.len() == shape.len()
                && part.shape[1..]
                    .iter()
                    .zip(&shape[1..])
                    .enumerate()
                    .all(|(axis, (a, b))| a == b || (axis == 0 && pad.is_some() && a <= b));
            if !fits {
                return Err(mismatch());
            }
        }
        let padded_row: usize = shape[1..].iter().product();
        let total = shape[0] * padded_row;

        macro_rules! join {
            ($variant:ident, $zero:expr) => {{
                let mut out = Vec::with_capacity(total);
                for part in parts {
                    let Data::$variant(values) = &part.data else {
                        return Err(mismatch());
                    };
                    let row: usize = part.shape[1..].iter().product();
                    for r in 0..part.shape[0] {
                        let values = &values[r * row..(r + 1) * row];
                        let zeros = std::iter::repeat($zero).take(padded_row - row);
                        if matches!(pad, Some((_, Pad::Start))) {
                            out.extend(zeros);
                            out.extend_from_slice(values);
                        } else {
                            out.extend_from_slice(values);
                            out.extend(zeros);
                        }
                    }
                }
                Data::$variant(out)
            }};
        }
        let data = match first.dtype() {
            Dtype::F32 => join!(F32, 0.0),
            Dtype::F16 => join!(F16, f16::ZERO),
            Dtype::I64 => join!(I64, 0),
            Dtype::I32 => join!(I32, 0),
            Dtype::Bool => join!(Bool, false),
            Dtype::U8 => join!(U8, 0),
        };
        Ok(Self { shape, data })
    }

    /// Row `index` of axis 0, keeping that axis with size 1.
    pub fn slice_row(&self, index: usize) -> Self {
        let row: usize = self.shape[1..].iter().product();
        let mut shape = self.shape.clone();
        shape[0] = 1;
        let range = index * row..(index + 1) * row;
        Self {
            shape,
            data: map_data!(&self.data, v => v[range].to_vec()),
        }
    }
}

/// Where zero padding goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pad {
    /// For graphs that read their answer from the last position.
    Start,
    End,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Input {
    pub name: String,
    pub tensor: Tensor,
    /// Axis 1 is the sequence axis and may be zero-padded on this side.
    pub pad: Option<Pad>,
}

/// One unit of work: the inputs of a single forward pass with a batch size of one.
///
/// An item with at least one padded input is *batchable*: by adding it the adapter promises
/// that the graph ignores zero padding (through a mask) and returns one row per item.
/// An item without padded inputs always runs alone and exactly as given.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Item {
    pub inputs: Vec<Input>,
}

impl Item {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an input that must reach the graph with exactly this shape.
    pub fn with(mut self, name: impl Into<String>, tensor: Tensor) -> Self {
        self.inputs.push(Input {
            name: name.into(),
            tensor,
            pad: None,
        });
        self
    }

    /// Adds an input whose axis 1 may be zero-padded, which makes the item batchable.
    pub fn with_padded(mut self, name: impl Into<String>, tensor: Tensor, side: Pad) -> Self {
        self.inputs.push(Input {
            name: name.into(),
            tensor,
            pad: Some(side),
        });
        self
    }

    pub fn is_batchable(&self) -> bool {
        self.inputs.iter().any(|input| input.pad.is_some())
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.inputs
            .iter()
            .find(|input| input.name == name)
            .map(|input| &input.tensor)
    }
}

/// Named results of one item. A batchable item gets `[1, ...]` tensors.
pub type Outputs = BTreeMap<String, Tensor>;

/// What the graph declares about one input or output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    /// `None` for element types the engine cannot carry.
    pub dtype: Option<Dtype>,
    /// Type name as shown to API clients.
    pub datatype: String,
    /// `-1` marks a dynamic axis.
    pub shape: Vec<i64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GraphInfo {
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
}

impl GraphInfo {
    pub fn input(&self, name: &str) -> Option<&TensorSpec> {
        self.inputs.iter().find(|spec| spec.name == name)
    }

    /// The first of `preferred` that the graph produces, else its first output.
    pub fn pick_output(&self, preferred: &[&str]) -> Result<String, AppError> {
        preferred
            .iter()
            .find_map(|name| self.outputs.iter().find(|spec| spec.name == *name))
            .or_else(|| self.outputs.first())
            .map(|spec| spec.name.clone())
            .ok_or_else(|| AppError::Config("the ONNX graph declares no outputs".to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacking_pads_the_sequence_axis_and_rows_split_back() {
        let a = Tensor::row(vec![1, 2, 3]);
        let b = Tensor::row(vec![4]);
        let batch = Tensor::stack(&[&a, &b], Some((4, Pad::End))).unwrap();
        assert_eq!(batch.shape, vec![2, 4]);
        assert_eq!(batch.data, Data::I64(vec![1, 2, 3, 0, 4, 0, 0, 0]));
        assert_eq!(batch.slice_row(1).data, Data::I64(vec![4, 0, 0, 0]));
        let batch = Tensor::stack(&[&a, &b], Some((4, Pad::Start))).unwrap();
        assert_eq!(batch.data, Data::I64(vec![0, 1, 2, 3, 0, 0, 0, 4]));

        // Without padding, different lengths are an error rather than a corrupted batch.
        assert!(Tensor::stack(&[&a, &b], None).is_err());
        // A longer row never gets cut.
        assert!(Tensor::stack(&[&a, &b], Some((2, Pad::End))).is_err());
        // Trailing axes keep their place: [1, frames, features].
        let f = Tensor::new(vec![1, 1, 2], Data::F32(vec![1.0, 2.0])).unwrap();
        let padded = Tensor::stack(&[&f], Some((2, Pad::End))).unwrap();
        assert_eq!(padded.data, Data::F32(vec![1.0, 2.0, 0.0, 0.0]));
    }

    #[test]
    fn shapes_are_checked_including_overflow() {
        assert!(Tensor::new(vec![2, 2], Data::I64(vec![1, 2, 3])).is_err());
        assert!(Tensor::new(vec![1 << 40, 1 << 40], Data::I64(vec![])).is_err());
    }

    #[test]
    fn casts_only_where_the_meaning_is_kept() {
        let mask = Tensor::row(vec![1, 0]);
        assert_eq!(
            mask.clone().cast(Dtype::Bool).unwrap().data,
            Data::Bool(vec![true, false])
        );
        assert_eq!(
            mask.cast(Dtype::F32).unwrap().data,
            Data::F32(vec![1.0, 0.0])
        );
        assert!(Tensor::row(vec![i64::MAX]).cast(Dtype::I32).is_err());
        let audio = Tensor::new(vec![1], Data::F32(vec![0.5])).unwrap();
        assert!(audio.cast(Dtype::I64).is_err());
    }
}
