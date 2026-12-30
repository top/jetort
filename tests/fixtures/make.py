"""Writes the tiny graphs used by tests/inference_test.rs.

Run from the repository root: uv run --with onnx --with numpy tests/fixtures/make.py
"""
import json
import numpy as np
from onnx import TensorProto as T, checker, helper as h, numpy_helper, save

ROOT = "tests/fixtures"


def write(path, nodes, inputs, outputs, initializers=()):
    graph = h.make_graph(nodes, "g", inputs, outputs, list(initializers))
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    checker.check_model(model)
    save(model, f"{ROOT}/{path}")


# "Embedding model": the state of token i is a fixed vector, so results are easy to predict.
# The mask only has to be accepted. Padding would show up in the mean if it were counted.
table = np.array([[9, 9, 9], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.float32)
write(
    "embed/model.onnx",
    [
        h.make_node("Gather", ["table", "input_ids"], ["states"]),
        h.make_node("Cast", ["attention_mask"], ["mask"], to=T.FLOAT),
        h.make_node("Unsqueeze", ["mask", "axis"], ["mask3"]),
        h.make_node("Mul", ["mask3", "zero"], ["nothing"]),
        h.make_node("Add", ["states", "nothing"], ["last_hidden_state"]),
    ],
    [h.make_tensor_value_info(n, T.INT64, ["batch", "seq"]) for n in ("input_ids", "attention_mask")],
    [h.make_tensor_value_info("last_hidden_state", T.FLOAT, ["batch", "seq", 3])],
    [
        numpy_helper.from_array(table, "table"),
        numpy_helper.from_array(np.array([2]), "axis"),
        numpy_helper.from_array(np.array(0, dtype=np.float32), "zero"),
    ],
)
vocab = {"[UNK]": 0, "a": 1, "b": 2, "c": 3, "d": 4}
with open(f"{ROOT}/embed/tokenizer.json", "w") as f:
    json.dump(
        {
            "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
            "normalizer": None, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None,
            "decoder": None, "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
        },
        f,
    )

# A graph no adapter knows: reachable only as raw tensors.
write(
    "raw/model.onnx",
    [h.make_node("Add", ["x", "x"], ["doubled"]), h.make_node("Shape", ["x"], ["shape"])],
    [h.make_tensor_value_info("x", T.FLOAT, [1, "n"])],
    [h.make_tensor_value_info("doubled", T.FLOAT, [1, "n"]), h.make_tensor_value_info("shape", T.INT64, [2])],
)
