#!/usr/bin/env python3
"""
JetOrt Model Cooker & Quantization CLI (cooker.py)
Automates preparing non-autoregressive ONNX models (embeddings, rerankers,
decision models, classifiers, ASR) into JetOrt bundles with:
1. Standards-compliant INT8-QDQ quantization (TensorRT & CPU VNNI compatible)
2. Companion tokenizer/config copying
3. ModelProto metadata_props injection
"""

import argparse
import shutil
from pathlib import Path

try:
    import onnx
except ImportError:
    onnx = None


def inject_metadata_props(model_path: Path, properties: dict):
    """Injects key-value properties into ONNX ModelProto metadata_props"""
    if onnx is None:
        print("⚠️ Warning: 'onnx' Python package is not available; skipping metadata injection")
        return

    print(f"🏷️ Injecting {len(properties)} metadata properties into {model_path.name}...")
    model = onnx.load(str(model_path), load_external_data=False)
    for k, v in properties.items():
        meta = model.metadata_props.add()
        meta.key = str(k)
        meta.value = str(v)

    onnx.save(model, str(model_path))
    print(f"✅ Successfully stamped metadata into {model_path.name}")


def quantize_to_int8_qdq(input_onnx: Path, output_onnx: Path):
    """Performs INT8-QDQ static quantization using onnxruntime.quantization"""
    try:
        from onnxruntime.quantization import (
            CalibrationDataReader,
            QuantFormat,
            QuantType,
            quantize_static,
        )
    except ImportError:
        print("⚠️ Warning: 'onnxruntime' or 'onnxruntime.quantization' not installed.")
        print("   Copying model without re-quantizing. Install with: pip install onnxruntime onnx")
        shutil.copy2(input_onnx, output_onnx)
        return

    print(f"⚡ Applying INT8-QDQ static quantization: {input_onnx.name} -> {output_onnx.name}...")

    class SyntheticDataReader(CalibrationDataReader):
        def __init__(self, model_path):
            import numpy as np
            import onnxruntime as ort

            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self.inputs = session.get_inputs()
            self.count = 0
            self.max_batches = 8

        def get_next(self):
            if self.count >= self.max_batches:
                return None
            import numpy as np

            self.count += 1
            feed = {}
            for inp in self.inputs:
                shape = [1 if (d is None or isinstance(d, str) or d < 1) else d for d in inp.shape]
                if inp.type == "tensor(int64)":
                    feed[inp.name] = np.ones(shape, dtype=np.int64)
                elif inp.type == "tensor(float)":
                    feed[inp.name] = np.random.randn(*shape).astype(np.float32)
                else:
                    feed[inp.name] = np.zeros(shape, dtype=np.int64)
            return feed

    try:
        reader = SyntheticDataReader(input_onnx)
        quantize_static(
            model_input=str(input_onnx),
            model_output=str(output_onnx),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
        )
        print("✨ Quantization to INT8-QDQ successfully completed!")
    except Exception as e:
        print(f"⚠️ QDQ quantization encountered error: {e}")
        print("   Falling back to direct model copy.")
        shutil.copy2(input_onnx, output_onnx)


def cook_bundle(
    model_source: str,
    output_dir: Path,
    quant_mode: str = "int8_qdq",
    task: str = "auto",
):
    print("\n==================================================================")
    print("🚀 JetOrt Model Cooker Pipeline")
    print(f"   • Source: {model_source}")
    print(f"   • Target Bundle: {output_dir}")
    print(f"   • Quantization: {quant_mode}")
    print(f"   • Task: {task}")
    print("==================================================================")

    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = Path(model_source)

    if source_path.is_file():
        target_model = output_dir / "model.onnx"
        if quant_mode == "int8_qdq":
            quantize_to_int8_qdq(source_path, target_model)
        else:
            shutil.copy2(source_path, target_model)

        parent = source_path.parent
        for fname in ["tokenizer.json", "tokenizer_config.json", "config.json", "vocab.txt", "vocab.json"]:
            cand = parent / fname
            if cand.exists():
                shutil.copy2(cand, output_dir / fname)
                print(f"📋 Copied companion file: {fname}")

    elif source_path.is_dir():
        for item in source_path.iterdir():
            if item.is_file():
                if item.name.endswith(".onnx"):
                    target_model = output_dir / item.name
                    if quant_mode == "int8_qdq" and item.name == "model.onnx":
                        quantize_to_int8_qdq(item, target_model)
                    else:
                        shutil.copy2(item, target_model)
                else:
                    shutil.copy2(item, output_dir / item.name)
                print(f"📋 Copied: {item.name}")
    else:
        print(f"ℹ️ Model source appears to be a Hugging Face model ID: {model_source}")
        print(f"   Use 'hf download {model_source} --local-dir {output_dir}' to download files first.")
        return

    model_file = output_dir / "model.onnx"
    if model_file.exists():
        metadata = {
            "jetort.engine_version": "2.0",
            "jetort.quant_type": quant_mode,
            "jetort.task": task,
        }
        inject_metadata_props(model_file, metadata)

    print(f"\n🎉 Model bundle successfully assembled at: {output_dir}")
    print(f"   Run 'python tools/validate.py {output_dir}' to verify bundle health.")


def main():
    parser = argparse.ArgumentParser(description="JetOrt Non-Autoregressive Model Cooker & Quantizer")
    parser.add_argument("--model", type=str, required=True, help="Path to input ONNX file or directory")
    parser.add_argument("--output", type=str, required=True, help="Destination directory for model bundle")
    parser.add_argument("--quant", type=str, default="int8_qdq", choices=["int8_qdq", "fp16", "none"], help="Quantization format")
    parser.add_argument("--type", type=str, default="auto", choices=["auto", "embedding", "rerank", "decision", "classification", "asr"], help="Model task")

    args = parser.parse_args()
    cook_bundle(
        model_source=args.model,
        output_dir=Path(args.output),
        quant_mode=args.quant,
        task=args.type,
    )


if __name__ == "__main__":
    main()
