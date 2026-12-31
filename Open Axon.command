#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if [ ! -x .venv/bin/axon ] || { ( [ ! -f .runtime/bridge.so ] || [ ! -f .runtime/observe.so ] ) && [ "${AXON_SKIP_NATIVE:-0}" != "1" ]; }; then
    ./setup.sh
fi
port="${AXON_PORT:-8790}"
if curl --silent --fail --max-time 2 "http://127.0.0.1:$port/api/v1/info" | grep -q '"presets"'; then
    open "http://127.0.0.1:$port"
    exit 0
fi
exec .venv/bin/axon studio --open --port "$port"
