//! KServe v2: model metadata and raw tensor inference.

use crate::error::AppError;
use crate::serve::ModelRegistry;
use crate::tensor::{Data, Item, Outputs, Tensor, TensorSpec};
use axum::extract::{Path, State};
use axum::Json;
use half::f16;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize)]
pub struct TensorMetadata {
    pub name: String,
    pub datatype: String,
    pub shape: Vec<i64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelMetadataResponse {
    pub name: String,
    pub platform: String,
    pub active_provider: String,
    pub inputs: Vec<TensorMetadata>,
    pub outputs: Vec<TensorMetadata>,
}

/// One named tensor, with its values flattened in row-major order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KServeTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub datatype: String,
    pub data: Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InferenceRequest {
    #[serde(default)]
    pub id: Option<String>,
    pub inputs: Vec<KServeTensor>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InferenceResponse {
    pub model_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub outputs: Vec<KServeTensor>,
}

/// Never loads the model. Until it is resident the graph is described from its file.
pub async fn metadata(
    Path(name): Path<String>,
    State(registry): State<ModelRegistry>,
) -> Result<Json<ModelMetadataResponse>, AppError> {
    let status = registry.status(&name)?;
    let describe = |specs: Vec<TensorSpec>| {
        specs
            .into_iter()
            .map(|s| TensorMetadata {
                name: s.name,
                datatype: s.datatype,
                shape: s.shape,
            })
            .collect()
    };
    let provider = status.backend.unwrap_or("none").to_string();
    Ok(Json(ModelMetadataResponse {
        name: status.public_name,
        platform: provider.clone(),
        active_provider: provider,
        inputs: describe(status.graph.inputs),
        outputs: describe(status.graph.outputs),
    }))
}

pub async fn infer(
    Path(name): Path<String>,
    State(registry): State<ModelRegistry>,
    Json(request): Json<InferenceRequest>,
) -> Result<Json<InferenceResponse>, AppError> {
    let item = request.inputs.iter().try_fold(Item::new(), |item, t| {
        Ok::<_, AppError>(item.with(&t.name, parse_tensor(t)?))
    })?;
    let model = registry.acquire(&name).await?;
    let outputs = model.run_tensors(item).await?;
    Ok(Json(InferenceResponse {
        model_name: model.description.public_name().to_string(),
        id: request.id,
        outputs: write_outputs(outputs),
    }))
}

pub fn parse_tensor(tensor: &KServeTensor) -> Result<Tensor, AppError> {
    let KServeTensor {
        name,
        shape,
        datatype,
        data,
    } = tensor;
    let values = data.as_array().ok_or_else(|| {
        AppError::InvalidInput(format!("Tensor '{name}' field 'data' must be a JSON array"))
    })?;
    fn read<T>(
        name: &str,
        kind: &str,
        values: &[Value],
        convert: impl Fn(&Value) -> Option<T>,
    ) -> Result<Vec<T>, AppError> {
        let parse = |(index, value)| {
            convert(value).ok_or_else(|| {
                AppError::InvalidInput(format!(
                    "Element at index {index} in tensor '{name}' is not a valid {kind}"
                ))
            })
        };
        values.iter().enumerate().map(parse).collect()
    }
    let float = |v: &Value| v.as_f64().map(|x| x as f32);
    let data = match datatype.to_ascii_uppercase().as_str() {
        "INT64" | "I64" => Data::I64(read(name, "integer", values, Value::as_i64)?),
        "INT32" | "I32" => Data::I32(read(name, "i32", values, |v| v.as_i64()?.try_into().ok())?),
        "UINT8" | "U8" => Data::U8(read(name, "u8", values, |v| v.as_u64()?.try_into().ok())?),
        "BOOL" | "BOOLEAN" => Data::Bool(read(name, "boolean", values, Value::as_bool)?),
        "FP32" | "FLOAT" | "FLOAT32" | "F32" => Data::F32(read(name, "float", values, float)?),
        "FP16" | "FLOAT16" | "HALF" | "F16" => Data::F16(read(name, "float", values, |v| {
            float(v).map(f16::from_f32)
        })?),
        other => {
            return Err(AppError::InvalidInput(format!(
                "Unsupported datatype '{other}' for input tensor '{name}'"
            )))
        }
    };
    Tensor::new(shape.clone(), data)
        .map_err(|error| AppError::InvalidInput(format!("Tensor '{name}': {error}")))
}

pub fn write_outputs(outputs: Outputs) -> Vec<KServeTensor> {
    outputs
        .into_iter()
        .map(|(name, tensor)| {
            let (datatype, data): (_, Vec<Value>) = match tensor.data {
                Data::F32(v) => ("FP32", v.into_iter().map(Value::from).collect()),
                Data::F16(v) => ("FP16", v.into_iter().map(|x| x.to_f32().into()).collect()),
                Data::I64(v) => ("INT64", v.into_iter().map(Value::from).collect()),
                Data::I32(v) => ("INT32", v.into_iter().map(Value::from).collect()),
                Data::Bool(v) => ("BOOL", v.into_iter().map(Value::from).collect()),
                Data::U8(v) => ("UINT8", v.into_iter().map(Value::from).collect()),
            };
            KServeTensor {
                name,
                shape: tensor.shape,
                datatype: datatype.into(),
                data: data.into(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tensor(datatype: &str, shape: &[usize], data: Value) -> KServeTensor {
        KServeTensor {
            name: "x".into(),
            shape: shape.into(),
            datatype: datatype.into(),
            data,
        }
    }

    #[test]
    fn every_type_survives_a_round_trip() {
        for (datatype, data) in [
            ("INT64", json!([i64::MAX, -1])),
            ("INT32", json!([i32::MIN, 7])),
            ("UINT8", json!([0, 255])),
            ("BOOL", json!([true, false])),
            ("FP32", json!([0.5, -2.0])),
            ("FP16", json!([0.5, -2.0])),
        ] {
            let sent = tensor(datatype, &[1, 2], data);
            let parsed = parse_tensor(&sent).unwrap();
            let back = write_outputs(Outputs::from([("x".to_string(), parsed)])).remove(0);
            assert_eq!(
                (back.shape, back.datatype, back.data),
                (sent.shape, sent.datatype, sent.data)
            );
        }
    }

    #[test]
    fn bad_tensors_are_rejected() {
        for bad in [
            tensor("INT32", &[1], json!([i64::MAX])),
            tensor("UINT8", &[1], json!([256])),
            tensor("INT64", &[1], json!([1.5])),
            tensor("BOOL", &[1], json!([1])),
            tensor("FP32", &[1], json!(["1"])),
            tensor("FP32", &[2], json!([1.0])),
            tensor("FP32", &[usize::MAX, 2], json!([])),
            tensor("FP32", &[1], json!(1.0)),
            tensor("COMPLEX64", &[1], json!([1.0])),
        ] {
            assert!(
                matches!(parse_tensor(&bad), Err(AppError::InvalidInput(_))),
                "{bad:?}"
            );
        }
    }
}
