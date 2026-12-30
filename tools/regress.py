#!/usr/bin/env python3
"""Golden regression check over HTTP. Standard library only.

    regress.py record  <url> <golden.json>   save every answer and its latency
    regress.py compare <url> <golden.json>   exit 1 if an answer moved beyond tolerance

Run it against the old binary, then the new one, on the same device and models.
Latency is printed, never failed on: it depends on what else the device is doing.
"""
import json
import math
import statistics
import struct
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPEATS = 5
EN = "JetOrt runs small perception models close to the sensor. "
ZH = "边缘设备上的推理服务需要稳定、可预测的延迟。"
DOCS = [
    "JetOrt is a lightweight Rust tensor inference server.",
    "The weather in Tokyo is sunny today.",
    "NVIDIA Jetson is an embedded AI platform.",
    "推理引擎负责调度、合批和内存管理。",
    "Bananas are rich in potassium. " * 12,
    "",
]
STATE = "The customer was charged twice and will cancel tomorrow."
QUESTIONS = {
    "route": {"type": "choice", "instructions": "Which team should handle this?",
              "criteria": {"billing": "Payments and refunds", "technical": "Bugs and outages",
                           "sales": "New purchases"}},
    "severity": {"type": "score", "instructions": "How urgent is this?",
                 "criteria": ["routine", "handle today", "urgent", "critical"]},
    "churn": {"type": "noul", "instructions": "The customer is likely to leave."},
}


def cases():
    embed = lambda text, **kw: ("/v1/embeddings", {"model": "embedding", "input": text, **kw})
    rerank = lambda q, docs, **kw: ("/v1/rerank", {"model": "reranker", "query": q, "documents": docs, **kw})
    speech = lambda text, **kw: ("/v1/audio/speech", {"model": "kokoro", "input": text, "response_format": "f32le", **kw})
    return {
        "embed/one": embed("High-performance edge tensor inference with Rust."),
        "embed/zh": embed(ZH),
        "embed/mixed-lengths": embed([EN, ZH * 8, EN * 20, "ok", EN * 60, ZH * 40, "a b c"]),
        "embed/dimensions": embed(EN, dimensions=256),
        "embed/truncated": embed(EN * 600),
        "embed/too-long-rejected": embed(EN * 600, truncate=False),
        "rerank/basic": rerank("What is JetOrt?", DOCS),
        "rerank/top-n": rerank("推理引擎做什么？", DOCS, top_n=2),
        "rerank/truncated": rerank("potassium", ["Bananas are rich in potassium. " * 200, DOCS[1]]),
        "decision/all": ("/v1/systemone", {"model": "d1-2b", "state": STATE, "questions": QUESTIONS}),
        "decision/invalid": ("/v1/systemone", {"model": "d1-2b", "state": STATE, "questions": {}}),
        "speech/zh": speech("你好，欢迎使用语音合成。"),
        "speech/long": speech("今天天气很好，我们去公园散步。" * 12, speed=1.2),
        "speech/bad-format": speech("你好", response_format="mp3"),
        "wrong-task/embed-on-reranker": ("/v1/embeddings", {"model": "reranker", "input": "x"}),
        "missing-model": ("/v1/embeddings", {"model": "nope", "input": "x"}),
    }


def call(url, path, body):
    data = json.dumps(body).encode()
    request = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    began = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            status, raw, kind = response.status, response.read(), response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as error:
        status, raw, kind = error.code, error.read(), error.headers.get("Content-Type", "")
    return status, raw, kind, (time.perf_counter() - began) * 1000


def answer(status, raw, kind):
    """The part of a response that must stay the same."""
    if "octet-stream" in kind:
        samples = struct.unpack(f"<{len(raw) // 4}f", raw)
        # The waveform has random phase in some vocoders: compare its length and its loudness envelope.
        hop = 2400
        envelope = [round(math.sqrt(sum(x * x for x in samples[i:i + hop]) / hop), 4)
                    for i in range(0, len(samples) - hop + 1, hop)]
        return {"status": status, "samples": len(samples), "envelope": envelope}
    body = json.loads(raw)
    if status != 200:
        return {"status": status}
    if "data" in body:
        body = {"vectors": [[round(x, 6) for x in d["embedding"]] for d in body["data"]], "usage": body["usage"]}
    elif "results" in body:
        body = {"results": [[r["index"], round(r["relevance_score"], 5)] for r in body["results"]], "usage": body["usage"]}
    return {"status": status, "body": body}


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a) * sum(y * y for y in b)) or 1.0)


def differences(old, new, path=""):
    if isinstance(old, dict) and isinstance(new, dict):
        if old.keys() != new.keys():
            return [f"{path}: keys {sorted(old)} -> {sorted(new)}"]
        return [d for k in old for d in differences(old[k], new[k], f"{path}/{k}")]
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{path}: length {len(old)} -> {len(new)}"]
        if len(old) >= 64 and all(isinstance(x, (int, float)) for x in old) and path.count("/vectors"):
            similarity = cosine(old, new)
            return [] if similarity > 0.9999 else [f"{path}: cosine {similarity:.6f}"]
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in differences(a, b, f"{path}[{i}]")]
    if isinstance(old, float) or isinstance(new, float):
        return [] if abs(old - new) <= 0.01 else [f"{path}: {old} -> {new}"]
    return [] if old == new else [f"{path}: {old!r} -> {new!r}"]


def measure(url):
    out = {}
    for name, (path, body) in cases().items():
        status, raw, kind, first = call(url, path, body)
        times = [first] if status != 200 else [call(url, path, body)[3] for _ in range(REPEATS)]
        out[name] = {"answer": answer(status, raw, kind), "ms": round(statistics.median(times), 1)}
    # Concurrent requests may share one batch: every caller must still get its own answer.
    texts = [f"{EN} request {i} " * (1 + i % 5) for i in range(16)]
    one = lambda t: answer(*call(url, "/v1/embeddings", {"model": "embedding", "input": t})[:3])
    began = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        together = list(pool.map(one, texts))
    out["embed/concurrent-16"] = {"answer": {str(i): a for i, a in enumerate(together)},
                                  "ms": round((time.perf_counter() - began) * 1000, 1)}
    return out


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("record", "compare"):
        sys.exit(__doc__)
    mode, url, path = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3]
    new = measure(url)
    if mode == "record":
        with open(path, "w") as f:
            json.dump(new, f, ensure_ascii=False, separators=(",", ":"))
        for name, result in new.items():
            print(f"{result['answer'].get('status', 'ok')!s:>4} {result['ms']:>8.1f} ms  {name}")
        return
    with open(path) as f:
        old = json.load(f)
    failed = 0
    for name, result in new.items():
        found = differences(old[name]["answer"], result["answer"]) if name in old else ["not in the golden file"]
        failed += bool(found)
        print(f"{'FAIL' if found else 'ok':>4} {old.get(name, {}).get('ms', 0):>8.1f} -> {result['ms']:>8.1f} ms  {name}")
        for line in found[:4]:
            print(f"       {line}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
