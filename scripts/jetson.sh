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

if [ "$INSTALL_SERVICE" = true ]; then
    if [ "$START_SERVICE" = true ]; then
        "$SCRIPT_DIR/install-user-service.sh"
    else
        "$SCRIPT_DIR/install-user-service.sh" --no-start
    fi
elif [ "$START_SERVICE" = true ]; then
    exec "$PROJECT_ROOT/target/release/jetort" --config "$PROJECT_ROOT/config.yaml"
fi
