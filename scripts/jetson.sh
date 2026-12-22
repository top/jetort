#!/usr/bin/env bash
# Build JetOrt on Jetson and optionally install/start the user systemd service.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
INSTALL_SERVICE=true
START_SERVICE=true

usage() {
    cat <<'EOF'
Usage: jetson.sh [--no-service] [--no-start]

Builds target/release/jetort (`cargo build --release`) and installs/starts the
user systemd service (~/.config/systemd/user/jetort.service).
On Jetson it also installs jetort-gpu-awake.service (disables GPU railgating; needs sudo).
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --no-service) INSTALL_SERVICE=false; START_SERVICE=false ;;
        --no-start) START_SERVICE=false ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

"$SCRIPT_DIR/build.sh"

# GPU railgating adds ~150 ms to the first request after an idle second.
if ls /sys/class/devfreq/*.gpu/device/railgate_enable >/dev/null 2>&1; then
    sudo install -m 644 "$SCRIPT_DIR/jetort-gpu-awake.service" /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl enable --now jetort-gpu-awake.service
fi

if [ "$INSTALL_SERVICE" = true ]; then
    if [ "$START_SERVICE" = true ]; then
        "$SCRIPT_DIR/install-user-service.sh"
    else
        "$SCRIPT_DIR/install-user-service.sh" --no-start
    fi
elif [ "$START_SERVICE" = true ]; then
    exec "$PROJECT_ROOT/target/release/jetort" --config "$PROJECT_ROOT/config.yaml"
fi
