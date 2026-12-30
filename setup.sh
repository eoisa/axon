#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    echo "Install uv from https://docs.astral.sh/uv/ and run ./setup.sh again." >&2
    exit 1
fi
uv sync --frozen --extra transformers --no-dev
if [ "${AXON_SKIP_NATIVE:-0}" != "1" ]; then
    .venv/bin/python native/setup.py
fi
.venv/bin/axon doctor
