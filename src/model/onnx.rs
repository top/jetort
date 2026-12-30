//! Reads the header of an ONNX file: tensors, operators and quantization, never the weights.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::tensor::{Dtype, GraphInfo, TensorSpec};

use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dim {
    Fixed(i64),
    Dynamic(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub elem_type: i32,
    pub dims: Vec<Dim>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum QuantizationKind {
    #[default]
    None, // Standard unquantized FP32 / FP16
    CpuDynamicInt8,    // MatMulInteger / DynamicQuantizeLinear (Dynamic quantization)
    StaticQLinearInt8, // QLinearMatMul / QLinearConv (Static INT8)
    ExplicitQdqInt8,   // QuantizeLinear + DequantizeLinear (TensorRT QDQ)
    Fp16,              // Native Float16
}

fn path_has_fp16_hint(path: &std::path::Path) -> bool {
    let path_hint = path.to_string_lossy().to_ascii_lowercase();
    path_hint.contains("fp16") || path_hint.contains("half")
}

impl std::fmt::Display for QuantizationKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QuantizationKind::None => write!(f, "Standard (FP32/FP16 unquantized)"),
            QuantizationKind::CpuDynamicInt8 => {
                write!(f, "Dynamic INT8 (MatMulInteger/DynamicQuantizeLinear)")
            }
            QuantizationKind::StaticQLinearInt8 => {
                write!(f, "Static INT8 (QLinearMatMul/QLinearConv)")
            }
            QuantizationKind::ExplicitQdqInt8 => {
                write!(f, "Explicit QDQ INT8 (Tensor Core accelerated)")
            }
            QuantizationKind::Fp16 => write!(f, "Native FP16 (Float16 tensors)"),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Inspection {
    pub ir_version: Option<i64>,
    pub opset_version: Option<i64>,
    pub producer_name: Option<String>,
    pub producer_version: Option<String>,
    pub metadata_props: HashMap<String, String>,
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
    pub op_types: HashSet<String>,
    pub quantization_kind: QuantizationKind,
    pub has_uppercase_einsum: bool,
}

impl Inspection {
    /// Input and output facts as declared by the file, before any session exists.
    pub fn graph_info(&self) -> GraphInfo {
        let specs = |tensors: &[TensorInfo]| tensors.iter().map(TensorInfo::spec).collect();
        GraphInfo {
            inputs: specs(&self.inputs),
            outputs: specs(&self.outputs),
        }
    }
}

impl TensorInfo {
    fn spec(&self) -> TensorSpec {
        // Element types of `onnx.TensorProto.DataType`.
        let (dtype, datatype) = match self.elem_type {
            1 => (Some(Dtype::F32), "Float32"),
            2 => (Some(Dtype::U8), "Uint8"),
            6 => (Some(Dtype::I32), "Int32"),
            7 => (Some(Dtype::I64), "Int64"),
            9 => (Some(Dtype::Bool), "Bool"),
            10 => (Some(Dtype::F16), "Float16"),
            _ => (None, "Unknown"),
        };
        TensorSpec {
            name: self.name.clone(),
            dtype,
            datatype: datatype.to_string(),
            shape: self
                .dims
                .iter()
                .map(|dim| match dim {
                    Dim::Fixed(n) => *n,
                    Dim::Dynamic(_) => -1,
                })
                .collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming Zero-Copy ONNX Protobuf Wire-Format Parser
// ---------------------------------------------------------------------------

fn read_varint<R: Read>(reader: &mut R) -> std::io::Result<u64> {
    let mut res = 0u64;
    let mut shift = 0;
    loop {
        let mut b = [0u8; 1];
        reader.read_exact(&mut b)?;
        let byte = b[0];
        res |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            break;
        }
        shift += 7;
        if shift >= 64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Protobuf varint overflow",
            ));
        }
    }
    Ok(res)
}

fn decode_varint(buf: &[u8], offset: &mut usize) -> Option<u64> {
    let mut res = 0u64;
    let mut shift = 0;
    while *offset < buf.len() {
        let byte = buf[*offset];
        *offset += 1;
        res |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Some(res);
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
    None
}

fn skip_field_in_file(file: &mut File, wire_type: u64) -> std::io::Result<()> {
    match wire_type {
        0 => {
            // Varint
            let _ = read_varint(file)?;
        }
        1 => {
            // 64-bit
            file.seek(SeekFrom::Current(8))?;
        }
        2 => {
            // Length-delimited: read len and seek forward
            let len = read_varint(file)?;
            file.seek(SeekFrom::Current(len as i64))?;
        }
        5 => {
            // 32-bit
            file.seek(SeekFrom::Current(4))?;
        }
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported protobuf wire type: {}", wire_type),
            ));
        }
    }
    Ok(())
}

fn skip_field_in_buffer(buf: &[u8], offset: &mut usize, wire_type: u64) -> bool {
    match wire_type {
        0 => decode_varint(buf, offset).is_some(),
        1 => {
            if *offset + 8 <= buf.len() {
                *offset += 8;
                true
            } else {
                false
            }
        }
        2 => {
            if let Some(len) = decode_varint(buf, offset) {
                let len = len as usize;
                if *offset + len <= buf.len() {
                    *offset += len;
                    true
                } else {
                    false
                }
            } else {
                false
            }
        }
        5 if *offset + 4 <= buf.len() => {
            *offset += 4;
            true
        }
        _ => false,
    }
}

/// Parses an ONNX `ValueInfoProto` byte slice into `TensorInfo`.
/// ValueInfoProto schema:
/// - field 1: string name
/// - field 2: TypeProto type
///   - field 1: Tensor tensor_type
///     - field 1: int32 elem_type (varint)
///     - field 2: TensorShapeProto shape
///       - field 1: repeated Dimension dim
///         - field 1: int64 dim_value
///         - field 2: string dim_param
pub fn parse_value_info_bytes(buf: &[u8]) -> Option<TensorInfo> {
    let mut offset = 0;
    let mut name = String::new();
    let mut type_bytes: Option<&[u8]> = None;

    while offset < buf.len() {
        let tag = decode_varint(buf, &mut offset)?;
        let field_num = tag >> 3;
        let wire_type = tag & 0x7;

        match (field_num, wire_type) {
            (1, 2) => {
                let len = decode_varint(buf, &mut offset)? as usize;
                if offset + len > buf.len() {
                    return None;
                }
                name = String::from_utf8_lossy(&buf[offset..offset + len]).to_string();
                offset += len;
            }
            (2, 2) => {
                let len = decode_varint(buf, &mut offset)? as usize;
                if offset + len > buf.len() {
                    return None;
                }
                type_bytes = Some(&buf[offset..offset + len]);
                offset += len;
            }
            _ => {
                if !skip_field_in_buffer(buf, &mut offset, wire_type) {
                    return None;
                }
            }
        }
    }

    if name.is_empty() {
        return None;
    }

    let mut elem_type = 0;
    let mut dims = Vec::new();

    if let Some(t_buf) = type_bytes {
        let mut t_offset = 0;
        let mut tensor_type_bytes: Option<&[u8]> = None;

        while t_offset < t_buf.len() {
            let tag = decode_varint(t_buf, &mut t_offset)?;
            let field_num = tag >> 3;
            let wire_type = tag & 0x7;
            match (field_num, wire_type) {
                (1, 2) => {
                    let len = decode_varint(t_buf, &mut t_offset)? as usize;
                    if t_offset + len > t_buf.len() {
                        return None;
                    }
                    tensor_type_bytes = Some(&t_buf[t_offset..t_offset + len]);
                    t_offset += len;
                }
                _ => {
                    if !skip_field_in_buffer(t_buf, &mut t_offset, wire_type) {
                        return None;
                    }
                }
            }
        }

        if let Some(tt_buf) = tensor_type_bytes {
            let mut tt_offset = 0;
            let mut shape_bytes: Option<&[u8]> = None;

            while tt_offset < tt_buf.len() {
                let tag = decode_varint(tt_buf, &mut tt_offset)?;
                let field_num = tag >> 3;
                let wire_type = tag & 0x7;
                match (field_num, wire_type) {
                    (1, 0) => {
                        elem_type = decode_varint(tt_buf, &mut tt_offset)? as i32;
                    }
                    (2, 2) => {
                        let len = decode_varint(tt_buf, &mut tt_offset)? as usize;
                        if tt_offset + len > tt_buf.len() {
                            return None;
                        }
                        shape_bytes = Some(&tt_buf[tt_offset..tt_offset + len]);
                        tt_offset += len;
                    }
                    _ => {
                        if !skip_field_in_buffer(tt_buf, &mut tt_offset, wire_type) {
                            return None;
                        }
                    }
                }
            }

            if let Some(s_buf) = shape_bytes {
                let mut s_offset = 0;
                while s_offset < s_buf.len() {
                    let tag = decode_varint(s_buf, &mut s_offset)?;
                    let field_num = tag >> 3;
                    let wire_type = tag & 0x7;
                    if field_num == 1 && wire_type == 2 {
                        // Dimension
                        let len = decode_varint(s_buf, &mut s_offset)? as usize;
                        if s_offset + len > s_buf.len() {
                            return None;
                        }
                        let d_buf = &s_buf[s_offset..s_offset + len];
                        s_offset += len;

                        let mut d_offset = 0;
                        let mut dim_opt: Option<Dim> = None;

                        while d_offset < d_buf.len() {
                            let d_tag = decode_varint(d_buf, &mut d_offset)?;
                            let d_field = d_tag >> 3;
                            let d_wire = d_tag & 0x7;
                            match (d_field, d_wire) {
                                (1, 0) => {
                                    let val = decode_varint(d_buf, &mut d_offset)? as i64;
                                    dim_opt = Some(Dim::Fixed(val));
                                }
                                (2, 2) => {
                                    let d_len = decode_varint(d_buf, &mut d_offset)? as usize;
                                    if d_offset + d_len <= d_buf.len() {
                                        let p = String::from_utf8_lossy(
                                            &d_buf[d_offset..d_offset + d_len],
                                        )
                                        .to_string();
                                        dim_opt = Some(Dim::Dynamic(p));
                                        d_offset += d_len;
                                    }
                                }
                                _ => {
                                    if !skip_field_in_buffer(d_buf, &mut d_offset, d_wire) {
                                        break;
                                    }
                                }
                            }
                        }
                        dims.push(dim_opt.unwrap_or_else(|| Dim::Dynamic("".to_string())));
                    } else {
                        if !skip_field_in_buffer(s_buf, &mut s_offset, wire_type) {
                            return None;
                        }
                    }
                }
            }
        }
    }

    Some(TensorInfo {
        name,
        elem_type,
        dims,
    })
}

fn parse_string_string_entry(buf: &[u8]) -> Option<(String, String)> {
    let mut offset = 0;
    let mut key = String::new();
    let mut val = String::new();
    while offset < buf.len() {
        let tag = decode_varint(buf, &mut offset)?;
        let field_num = tag >> 3;
        let wire_type = tag & 0x7;
        match (field_num, wire_type) {
            (1, 2) => {
                let len = decode_varint(buf, &mut offset)? as usize;
                if offset + len <= buf.len() {
                    key = String::from_utf8_lossy(&buf[offset..offset + len]).to_string();
                    offset += len;
                } else {
                    return None;
                }
            }
            (2, 2) => {
                let len = decode_varint(buf, &mut offset)? as usize;
                if offset + len <= buf.len() {
                    val = String::from_utf8_lossy(&buf[offset..offset + len]).to_string();
                    offset += len;
                } else {
                    return None;
                }
            }
            _ => {
                if !skip_field_in_buffer(buf, &mut offset, wire_type) {
                    return None;
                }
            }
        }
    }
    if !key.is_empty() {
        Some((key, val))
    } else {
        None
    }
}

fn parse_opset_import(buf: &[u8]) -> Option<(String, i64)> {
    let mut offset = 0;
    let mut domain = String::new();
    let mut version = 0i64;
    while offset < buf.len() {
        let tag = decode_varint(buf, &mut offset)?;
        let field_num = tag >> 3;
        let wire_type = tag & 0x7;
        match (field_num, wire_type) {
            (1, 2) => {
                let len = decode_varint(buf, &mut offset)? as usize;
                if offset + len <= buf.len() {
                    domain = String::from_utf8_lossy(&buf[offset..offset + len]).to_string();
                    offset += len;
                } else {
                    return None;
                }
            }
            (2, 0) => {
                version = decode_varint(buf, &mut offset)? as i64;
            }
            _ => {
                if !skip_field_in_buffer(buf, &mut offset, wire_type) {
                    return None;
                }
            }
        }
    }
    Some((domain, version))
}

fn parse_node_summary(buf: &[u8]) -> (Option<String>, bool) {
    let mut offset = 0;
    let mut op_type = None;
    let mut has_uppercase_einsum = false;

    while offset < buf.len() {
        let tag = match decode_varint(buf, &mut offset) {
            Some(t) => t,
            None => break,
        };
        let field_num = tag >> 3;
        let wire_type = tag & 0x7;
        match (field_num, wire_type) {
            (4, 2) => {
                // op_type
                if let Some(len) = decode_varint(buf, &mut offset) {
                    let len = len as usize;
                    if offset + len <= buf.len() {
                        let op = String::from_utf8_lossy(&buf[offset..offset + len]).to_string();
                        offset += len;
                        op_type = Some(op);
                    }
                }
            }
            _ => {
                if !skip_field_in_buffer(buf, &mut offset, wire_type) {
                    break;
                }
            }
        }
    }

    if op_type.as_deref() == Some("Einsum")
        && buf.windows(b"->".len()).any(|w| w == b"->")
        && buf.windows(b"equation".len()).any(|w| w == b"equation")
    {
        has_uppercase_einsum = buf.iter().any(|&b| b.is_ascii_uppercase());
    }

    (op_type, has_uppercase_einsum)
}

/// Comprehensive zero-copy streaming ONNX inspection that extracts model metadata,
/// input/output shapes, operator profiles, and quantization types upfront.
pub fn inspect(path: &Path) -> std::io::Result<Inspection> {
    let mut file = File::open(path)?;

    let mut ir_version = None;
    let mut opset_version = None;
    let mut producer_name = None;
    let mut producer_version = None;
    let mut metadata_props = HashMap::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut op_types = HashSet::new();
    let mut has_uppercase_einsum = false;

    // Stream ModelProto
    loop {
        let tag = match read_varint(&mut file) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        };

        let field_num = tag >> 3;
        let wire_type = tag & 0x7;

        match (field_num, wire_type) {
            (1, 0) => {
                ir_version = Some(read_varint(&mut file)? as i64);
            }
            (2, 2) => {
                let len = read_varint(&mut file)? as usize;
                if len < 4096 {
                    let mut buf = vec![0u8; len];
                    file.read_exact(&mut buf)?;
                    producer_name = Some(String::from_utf8_lossy(&buf).to_string());
                } else {
                    file.seek(SeekFrom::Current(len as i64))?;
                }
            }
            (3, 2) => {
                let len = read_varint(&mut file)? as usize;
                if len < 4096 {
                    let mut buf = vec![0u8; len];
                    file.read_exact(&mut buf)?;
                    producer_version = Some(String::from_utf8_lossy(&buf).to_string());
                } else {
                    file.seek(SeekFrom::Current(len as i64))?;
                }
            }
            (8, 2) => {
                // opset_import: repeated OperatorSetIdProto
                let len = read_varint(&mut file)? as usize;
                if len < 65536 {
                    let mut buf = vec![0u8; len];
                    file.read_exact(&mut buf)?;
                    if let Some((_, ver)) = parse_opset_import(&buf) {
                        if opset_version.is_none() || ver > opset_version.unwrap_or(0) {
                            opset_version = Some(ver);
                        }
                    }
                } else {
                    file.seek(SeekFrom::Current(len as i64))?;
                }
            }
            (14, 2) => {
                let len = read_varint(&mut file)? as usize;
                if len < 65536 {
                    let mut buf = vec![0u8; len];
                    file.read_exact(&mut buf)?;
                    if let Some((k, v)) = parse_string_string_entry(&buf) {
                        metadata_props.insert(k, v);
                    }
                } else {
                    file.seek(SeekFrom::Current(len as i64))?;
                }
            }
            (7, 2) => {
                // Found GraphProto (field 7 in ONNX specification)
                let graph_len = read_varint(&mut file)?;
                let current_pos = file.stream_position()?;
                let graph_end = current_pos + graph_len;

                while file.stream_position()? < graph_end {
                    let g_tag = match read_varint(&mut file) {
                        Ok(t) => t,
                        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                        Err(e) => return Err(e),
                    };
                    let g_field = g_tag >> 3;
                    let g_wire = g_tag & 0x7;

                    match g_field {
                        1 if g_wire == 2 => {
                            // GraphProto.node: NodeProto
                            let node_len = read_varint(&mut file)?;
                            if node_len < 65536 {
                                let mut buf = vec![0u8; node_len as usize];
                                file.read_exact(&mut buf)?;
                                let (op, upper_einsum) = parse_node_summary(&buf);
                                if let Some(op) = op {
                                    op_types.insert(op);
                                }
                                if upper_einsum {
                                    has_uppercase_einsum = true;
                                }
                            } else {
                                file.seek(SeekFrom::Current(node_len as i64))?;
                            }
                        }
                        11 if g_wire == 2 => {
                            // GraphProto.input: ValueInfoProto
                            let input_len = read_varint(&mut file)?;
                            if input_len < 65536 {
                                let mut buf = vec![0u8; input_len as usize];
                                file.read_exact(&mut buf)?;
                                if let Some(info) = parse_value_info_bytes(&buf) {
                                    inputs.push(info);
                                }
                            } else {
                                file.seek(SeekFrom::Current(input_len as i64))?;
                            }
                        }
                        12 if g_wire == 2 => {
                            // GraphProto.output: ValueInfoProto
                            let output_len = read_varint(&mut file)?;
                            if output_len < 65536 {
                                let mut buf = vec![0u8; output_len as usize];
                                file.read_exact(&mut buf)?;
                                if let Some(info) = parse_value_info_bytes(&buf) {
                                    outputs.push(info);
                                }
                            } else {
                                file.seek(SeekFrom::Current(output_len as i64))?;
                            }
                        }
                        _ => {
                            // Skip initializers (field 5 weights) and other graph elements
                            skip_field_in_file(&mut file, g_wire)?;
                        }
                    }
                }
            }
            _ => {
                skip_field_in_file(&mut file, wire_type)?;
            }
        }
    }

    let is_dynamic_int8 =
        op_types.contains("MatMulInteger") || op_types.contains("DynamicQuantizeLinear");

    let is_static_qlinear = !is_dynamic_int8
        && (op_types.contains("QLinearMatMul") || op_types.contains("QLinearConv"));

    let is_explicit_qdq = !is_dynamic_int8
        && !is_static_qlinear
        && op_types.contains("QuantizeLinear")
        && op_types.contains("DequantizeLinear");

    let is_fp16 = !is_dynamic_int8
        && !is_static_qlinear
        && !is_explicit_qdq
        && (inputs.iter().any(|i| i.elem_type == 10)
            || outputs.iter().any(|o| o.elem_type == 10)
            || path_has_fp16_hint(path));

    let quantization_kind = if is_explicit_qdq {
        QuantizationKind::ExplicitQdqInt8
    } else if is_static_qlinear {
        QuantizationKind::StaticQLinearInt8
    } else if is_dynamic_int8 {
        QuantizationKind::CpuDynamicInt8
    } else if is_fp16 {
        QuantizationKind::Fp16
    } else {
        QuantizationKind::None
    };

    Ok(Inspection {
        ir_version,
        opset_version,
        producer_name,
        producer_version,
        metadata_props,
        inputs,
        outputs,
        op_types,
        quantization_kind,
        has_uppercase_einsum,
    })
}

/// Returns true if the ONNX graph exposes paired KV-cache tensors (`past_key_values` / `present`),
/// which indicates an autoregressive token-by-token decoder loop that JetOrt does not support.
pub fn has_paired_kv_cache(inspection: &Inspection) -> bool {
    let has_past = inspection.inputs.iter().any(|input| {
        let name = input.name.to_ascii_lowercase();
        name.starts_with("past_key_values") || name.starts_with("past_key.")
    });
    let has_present = inspection.outputs.iter().any(|output| {
        let name = output.name.to_ascii_lowercase();
        name.starts_with("present")
    });
    has_past && has_present
}
