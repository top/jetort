use std::io::Read;

/// Detected precision of an ONNX model file, used to configure execution provider precision flags
/// and drive the TensorRT precision fallback chain.
///
/// Detection strategy (see [`detect_model_precision`]):
/// 1. Byte-level scan for QDQ (QuantizeLinear/DequantizeLinear) operator nodes → INT8
/// 2. Filename convention (HuggingFace ecosystem: `_int8`, `_fp16`, etc.) → corresponding precision
/// 3. Default → FP32
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPrecision {
    Int8,
    Fp16,
    Fp32,
}

impl std::fmt::Display for ModelPrecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelPrecision::Int8 => write!(f, "INT8"),
            ModelPrecision::Fp16 => write!(f, "FP16"),
            ModelPrecision::Fp32 => write!(f, "FP32"),
        }
    }
}

/// Sanitizes uppercase Einsum equations in ONNX protobuf bytes (e.g. "BD,BCD->BC")
/// to lowercase ("bd,bcd->bc").
/// TensorRT's onnxOpCheckers.cpp strictly checks `islower(c)` for equation characters,
/// rejecting any equation with uppercase letters and causing unwanted graph partitioning.
/// Converting them in-place preserves protobuf wire format and allows TensorRT to compile
/// the Einsum node into a single unified engine.
pub fn sanitize_einsum_equations(bytes: &mut [u8]) -> usize {
    let mut modified = 0;
    // Match the full protobuf wire pattern for AttributeProto.name = "equation":
    //   tag 0x0a (field 1, wire type 2) + length 0x08 + "equation"
    let name_pattern: &[u8] = b"\x0a\x08equation";
    let len = bytes.len();
    let mut i = 0;

    while i + name_pattern.len() < len {
        if &bytes[i..i + name_pattern.len()] == name_pattern {
            let after_name = i + name_pattern.len();
            // Scan ahead for tag 0x22 = AttributeProto.s (field 4, wire type 2)
            // Other fields (e.g. type=0xa0 0x01 0x03) may appear in between.
            let scan_end = (after_name + 24).min(len);
            let mut found = false;
            let mut j = after_name;
            while j < scan_end {
                if bytes[j] == 0x22 && j + 1 < len {
                    // Decode varint length
                    let (str_len, varint_size) = decode_protobuf_varint(&bytes[j + 1..]);
                    if varint_size > 0 && str_len > 0 && str_len < 256 {
                        let data_start = j + 1 + varint_size;
                        let data_end = data_start + str_len;
                        if data_end <= len {
                            let slice = &bytes[data_start..data_end];
                            // Only modify if it looks like an Einsum equation (contains "->")
                            if slice.windows(2).any(|w| w == b"->") {
                                for b in &mut bytes[data_start..data_end] {
                                    if *b >= b'A' && *b <= b'Z' {
                                        *b = b.to_ascii_lowercase();
                                        modified += 1;
                                    }
                                }
                            }
                            i = data_end;
                            found = true;
                            break;
                        }
                    }
                    j += 1;
                } else {
                    j += 1;
                }
            }
            if !found {
                i = after_name;
            }
        } else {
            i += 1;
        }
    }
    modified
}

/// Decode a protobuf varint from a byte slice.
/// Returns (value, number_of_bytes_consumed). Returns (0, 0) on invalid input.
fn decode_protobuf_varint(bytes: &[u8]) -> (usize, usize) {
    let mut result: usize = 0;
    let mut shift = 0;
    for (idx, &b) in bytes.iter().enumerate().take(5) {
        result |= ((b & 0x7f) as usize) << shift;
        if b & 0x80 == 0 {
            return (result, idx + 1);
        }
        shift += 7;
    }
    (0, 0)
}

/// Scans up to `max_bytes` of an ONNX file in 64KB rolling windows to detect whether
/// it contains Einsum operator nodes or equations.
pub fn detect_einsum_in_file(path: &std::path::Path, max_bytes: usize) -> bool {
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return false,
    };

    const CHUNK_SIZE: usize = 64 * 1024;
    const OVERLAP: usize = 32;
    let mut buf = vec![0u8; CHUNK_SIZE + OVERLAP];
    let mut total_read = 0;
    let mut overlap_len = 0;

    while total_read < max_bytes {
        let to_read = (max_bytes - total_read).min(CHUNK_SIZE);
        if to_read == 0 {
            break;
        }
        let n = match file.read(&mut buf[overlap_len..overlap_len + to_read]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        let valid_len = overlap_len + n;
        let window = &buf[..valid_len];

        if window.windows(b"equation".len()).any(|w| w == b"equation")
            || window.windows(b"Einsum".len()).any(|w| w == b"Einsum")
        {
            return true;
        }

        total_read += n;
        if valid_len >= OVERLAP {
            buf.copy_within(valid_len - OVERLAP..valid_len, 0);
            overlap_len = OVERLAP;
        } else {
            overlap_len = 0;
        }
    }
    false
}

/// Zero-allocation streaming scanner that searches up to `max_bytes` of an ONNX file
/// for QDQ nodes using a tiny 64 KB rolling buffer. Avoids allocating multi-megabyte vectors.
pub fn detect_qdq_in_file(path: &std::path::Path, max_bytes: usize) -> bool {
    use std::io::Read;
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return false,
    };

    const BUF_SIZE: usize = 64 * 1024;
    const OVERLAP: usize = 32; // > "DequantizeLinear".len() (16)
    let mut buf = [0u8; BUF_SIZE];
    let mut total_read = 0;
    let mut has_quantize = false;
    let mut has_dequantize = false;

    let mut overlap_len = 0;
    while total_read < max_bytes {
        let to_read = (max_bytes - total_read).min(BUF_SIZE - overlap_len);
        if to_read == 0 {
            break;
        }
        let n = match file.read(&mut buf[overlap_len..overlap_len + to_read]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        let valid_len = overlap_len + n;
        let window = &buf[..valid_len];

        if !has_quantize
            && window
                .windows(b"QuantizeLinear".len())
                .any(|w| w == b"QuantizeLinear")
        {
            has_quantize = true;
        }
        if !has_dequantize
            && window
                .windows(b"DequantizeLinear".len())
                .any(|w| w == b"DequantizeLinear")
        {
            has_dequantize = true;
        }
        if has_quantize && has_dequantize {
            return true;
        }

        total_read += n;
        // Keep the last OVERLAP bytes for cross-boundary matching
        if valid_len >= OVERLAP {
            buf.copy_within(valid_len - OVERLAP..valid_len, 0);
            overlap_len = OVERLAP;
        } else {
            overlap_len = 0;
        }
    }
    has_quantize && has_dequantize
}

/// Detects the model precision using a robust two-layer strategy:
/// 1. File name / path heuristic check (fastest, zero I/O):
///    - Contains "_int8", "-int8", ".int8", "model_int8" → INT8
///    - Contains "_fp16", "-fp16", ".fp16", "half" → FP16
/// 2. If name doesn't specify (e.g. `model.onnx`), stream-scan the file header (max 4 MB) for QDQ nodes.
/// 3. Default fallback → FP32
pub fn detect_model_precision(path: &std::path::Path) -> ModelPrecision {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_lowercase();

    if detect_qdq_in_file(path, 8 * 1024 * 1024) {
        return ModelPrecision::Int8;
    }

    if file_name.contains("_int8")
        || file_name.contains("-int8")
        || file_name.contains(".int8")
        || file_name.contains("model_int8")
    {
        return ModelPrecision::Int8;
    }

    if file_name.contains("_fp16")
        || file_name.contains("-fp16")
        || file_name.contains(".fp16")
        || file_name.contains("half")
    {
        return ModelPrecision::Fp16;
    }

    if file_name.contains("_fp32") || file_name.contains("-fp32") || file_name.contains(".fp32") {
        return ModelPrecision::Fp32;
    }

    ModelPrecision::Fp32
}
