# JetOrt INT8-QDQ Quantization & Model Cooking Guide

This document details the standardization and toolchain for converting, calibrating, and bundling non-autoregressive ONNX models into TensorRT- and CPU-compatible **JetOrt Model Bundles**.

---

## 1. Why INT8-QDQ Is the Universal Standard

Traditional static quantization compresses weights and activations into integer operators (such as `MatMulInteger` or `QLinearConv`). While functional on pure CPU backends:
* **TensorRT Rejection**: TensorRT's optimization graph compiler cannot fuse or map arbitrary integer operators, leading to compilation aborts or severe memory fragmentation.
* **The Solution (Explicit QDQ)**: INT8-QDQ represents quantization explicitly as paired `QuantizeLinear` and `DequantizeLinear` nodes.
  - **NVIDIA TensorRT**: Maps QDQ nodes directly to `IQuantizeLayer` and `IDequantizeLayer`, activating INT8 Tensor Cores.
  - **Intel / AMD CPU**: Automatically accelerates QDQ using hardware VNNI and AVX-512 integer vector pipelines.
  - **ARM / Jetson CPU**: Leverages ARM NEON dot-product SIMD instructions.

---

## 2. Using `tools/cooker.py`

The `cooker.py` script prepares single-pass ONNX models into self-contained bundles:

```bash
# 1. Cook a single-pass Embedding model
python tools/cooker.py \
  --model ./raw_models/bge-small-en-v1.5/model.onnx \
  --output ./bundles/bge-small-int8-qdq \
  --quant int8_qdq \
  --type embedding

# 2. Cook a Reranker model
python tools/cooker.py \
  --model ./raw_models/bge-reranker-v2-m3/model.onnx \
  --output ./bundles/bge-reranker-int8-qdq \
  --quant int8_qdq \
  --type rerank
```

### What `cooker.py` does
1. **QDQ quantization**: Calls `onnxruntime.quantization.quantize_static` when that package imports. On failure (or `--quant none`/`fp16`), it copies the ONNX file unchanged.
2. **Companion files**: Copies `tokenizer.json`, `tokenizer_config.json`, `config.json`, `vocab.txt`, and `vocab.json` alongside the model.
3. **Metadata stamping**: When the `onnx` package is installed, it writes `jetort.task` and `jetort.quant_type` onto `model.onnx`.

---

## 3. Validating Model Bundles with `tools/validate.py`

Before deploying a bundle to production, run the diagnostic validator:

```bash
python tools/validate.py ./bundles/bge-small-int8-qdq
```

### Diagnostic Output Example:
```text
==================================================================
📁 Validating JetOrt Model Bundle: ./bundles/bge-small-int8-qdq
==================================================================
📄 Bundle Structure Audit:
   • model.onnx:              ✅ Present
   • tokenizer.json:          ✅ Present
   • tokenizer_config.json:   ✅ Present

==================================================================
🔍 Validating ONNX Model: model.onnx
==================================================================
📦 File Size: 32.40 MB
📋 ONNX IR Version: 8
📋 Producer: onnxruntime.quantization (1.19.0)
🏷️ Metadata Properties (3 entries):
   • jetort.engine_version: 2.0
   • jetort.quant_type: int8_qdq
   • jetort.task: embedding

📊 Quantization Node Census:
   • QuantizeLinear:    142
   • DequantizeLinear:  142
   • MatMulInteger:     0
   • DynamicQuantize:   0

🎯 Compatibility Verdict:
   ✅ PASS: Pure INT8-QDQ graph. Fully compatible with TensorRT acceleration and CPU VNNI fallback.
```

---

## 4. Serving in `config.yaml`

Point your JetOrt `config.yaml` to the cooked model bundle:

```yaml
server:
  host: "0.0.0.0"
  port: 11433

models:
  - name: "qwen3-embedding"
    path: "./bundles/qwen3-embedding-0.6b/model.onnx"
    providers: ["auto"]

  # Decision models use the same ONNX loading path. Contract selection is
  # explicit configuration; no quantization manifest is required at runtime.
  - name: "d1"
    path: "./bundles/d1/model.onnx"
    task: "decision"
    decision_contract: "d1"
    tokenizer_path: "./bundles/d1/tokenizer.json"
    providers: ["auto"]
```

For decision models, the runtime configuration has two decision-specific properties:

| Property | Values |
|---|---|
| `task` | `auto`, `decision`, `rerank`, `embedding`, `classification`, `asr`, `custom` |
| `decision_contract` | `auto`, `gliclass`, `openjev`, `candidate_logits`, `token_logits`, `d1` |

Use `task: decision` to select the public decision capability and
`decision_contract: d1` to select the d1 prompt/readout protocol. These fields
are optional for backward compatibility; when omitted, JetOrt keeps its
existing graph and companion-file detection.

Start the engine:
```bash
cargo run --release -- --config config.yaml
```
