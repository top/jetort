#!/usr/bin/env bash
# Simple build wrapper for JetOrt.
# Because JetOrt loads ONNX Runtime dynamically at runtime, `cargo build --release`
# works directly without CUDA toolkits, TensorRT headers, or platform prompts.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET="auto"

usage() {
    cat <<'EOF'
Usage: build.sh [--cpu | --target auto|jetson|linux-nvidia|macos|windows-nvidia|windows-other|linux-amd|cpu]

  auto (default)  All pure-Rust EP wrappers enabled (`cargo build --release`).
                  Runtime selects TensorRT->CUDA->CPU (Linux/Windows) or CoreML->CPU (macOS).
  --cpu / cpu     CPU-only build (`cargo build --release --no-default-features`).
  windows-other   DirectML->CPU build (`--no-default-features --features directml`).
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --cpu)
            TARGET="cpu"
            ;;
        --target)
            TARGET="${2:?--target requires a value}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

command -v cargo >/dev/null || {
    echo "cargo is required. Install Rust before running build.sh." >&2
    exit 1
}

cd "$PROJECT_ROOT"
case "$TARGET" in
    cpu|linux-amd)
        echo "[build] cargo build --release --no-default-features"
        cargo build --release --no-default-features
        ;;
    windows-other)
        echo "[build] cargo build --release --no-default-features --features directml"
        cargo build --release --no-default-features --features directml
        ;;
    auto|jetson|linux-nvidia|macos|windows-nvidia)
        echo "[build] cargo build --release"
        cargo build --release
        ;;
    *)
        echo "Unknown target: $TARGET" >&2
        usage >&2
        exit 2
        ;;
esac

echo "[ok] $PROJECT_ROOT/target/release/jetort"
