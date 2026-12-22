#!/usr/bin/env bash
# One-step update for JetOrt: pull, build, and (re)start the service.
#
#   1. git pull --ff-only (skipped when the tree has local changes or no upstream)
#   2. cargo build --release (ONNX Runtime is loaded at runtime: no CUDA/TensorRT
#      headers needed at build time)
#   3. On Linux with systemd:
#      - Jetson: install jetort-gpu-awake.service (disables GPU railgating) once
#      - install ~/.config/systemd/user/jetort.service if absent (an existing unit,
#        possibly hand-edited, is kept), then restart it to run the new binary

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET="auto"
PULL=true
SERVICE=true

usage() {
    cat <<'EOF'
Usage: build.sh [--cpu | --target auto|jetson|linux-nvidia|macos|windows-nvidia|windows-other|linux-amd|cpu]
                [--no-pull] [--no-service]

  auto (default)  All pure-Rust EP wrappers enabled (`cargo build --release`).
                  Runtime selects TensorRT->CUDA->CPU (Linux/Windows) or CoreML->CPU (macOS).
  --cpu / cpu     CPU-only build (`cargo build --release --no-default-features`).
  windows-other   DirectML->CPU build (`--no-default-features --features directml`).
  --no-pull       Build the working tree as-is.
  --no-service    Build only; do not install or restart services.
EOF
}

ARGS=("$@")
while [ "$#" -gt 0 ]; do
    case "$1" in
        --cpu) TARGET="cpu" ;;
        --target)
            TARGET="${2:?--target requires a value}"
            shift
            ;;
        --no-pull) PULL=false ;;
        --no-service) SERVICE=false ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

cd "$PROJECT_ROOT"

# --- 1. Update source -------------------------------------------------------
if [ "$PULL" = true ] && ! git rev-parse --abbrev-ref '@{u}' >/dev/null 2>&1; then
    echo "[pull] skipped: no git upstream for this checkout"
elif [ "$PULL" = true ]; then
    if git diff --quiet && git diff --cached --quiet; then
        before="$(git rev-parse HEAD)"
        echo "[pull] git pull --ff-only"
        git pull --ff-only
        if [ "$(git rev-parse HEAD)" != "$before" ]; then
            # This script may itself have changed: rerun the new version.
            exec "$SCRIPT_DIR/build.sh" --no-pull ${ARGS[@]+"${ARGS[@]}"}
        fi
    else
        echo "[pull] skipped: working tree has local changes"
    fi
fi

# --- 2. Build ---------------------------------------------------------------
command -v cargo >/dev/null || {
    echo "cargo is required. Install Rust before running build.sh." >&2
    exit 1
}

case "$TARGET" in
    cpu|linux-amd) FEATURES=(--no-default-features) ;;
    windows-other) FEATURES=(--no-default-features --features directml) ;;
    auto|jetson|linux-nvidia|macos|windows-nvidia) FEATURES=() ;;
    *)
        echo "Unknown target: $TARGET" >&2
        usage >&2
        exit 2
        ;;
esac
echo "[build] cargo build --release ${FEATURES[*]+"${FEATURES[*]}"}"
cargo build --release ${FEATURES[@]+"${FEATURES[@]}"}
BIN="$PROJECT_ROOT/target/release/jetort"
echo "[ok] $BIN"

# --- 3. Services ------------------------------------------------------------
if [ "$SERVICE" = false ] || [ "$(uname -s)" != "Linux" ] || ! command -v systemctl >/dev/null; then
    exit 0
fi
if [ "$EUID" -eq 0 ]; then
    echo "[service] skipped: run as a normal user (jetort is a user-level service)" >&2
    exit 0
fi

# Jetson: without this the first request after ~1 s idle pays a GPU power-up
# (~210 ms instead of ~50 ms for a small embedding batch on AGX Orin).
AWAKE_UNIT=/etc/systemd/system/jetort-gpu-awake.service
if ls /sys/class/devfreq/*.gpu/device/railgate_enable >/dev/null 2>&1; then
    if ! cmp -s "$SCRIPT_DIR/jetort-gpu-awake.service" "$AWAKE_UNIT"; then
        echo "[service] installing $AWAKE_UNIT (sudo)"
        sudo install -m 644 "$SCRIPT_DIR/jetort-gpu-awake.service" "$AWAKE_UNIT"
        sudo systemctl daemon-reload
        sudo systemctl enable jetort-gpu-awake.service
        sudo systemctl restart jetort-gpu-awake.service
    elif ! systemctl is-active --quiet jetort-gpu-awake.service; then
        sudo systemctl enable --now jetort-gpu-awake.service
    fi
fi

USER_UNIT="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/jetort.service"
if [ ! -f "$USER_UNIT" ]; then
    ARCH_LIB_DIR="/usr/lib/$(uname -m)-linux-gnu"
    LD_PATH="/usr/local/cuda/lib64:/usr/local/lib"
    [ -d "$ARCH_LIB_DIR" ] && LD_PATH="/usr/local/cuda/lib64:$ARCH_LIB_DIR:/usr/local/lib"
    mkdir -p "$(dirname "$USER_UNIT")"
    sed \
        -e "s|@PROJECT_ROOT@|$PROJECT_ROOT|g" \
        -e "s|@JETORT_BIN@|$BIN|g" \
        -e "s|@LD_LIBRARY_PATH@|$LD_PATH|g" \
        "$SCRIPT_DIR/jetort.service" > "$USER_UNIT"
    echo "[service] installed $USER_UNIT"
fi
systemctl --user daemon-reload
systemctl --user enable jetort.service >/dev/null
systemctl --user restart jetort.service
echo "[service] jetort restarted; follow with: journalctl --user-unit jetort -f"
