#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    echo "Install uv from https://docs.astral.sh/uv/ and run ./setup.sh again." >&2
    exit 1
fi
uv sync --frozen --extra transformers --no-dev
if [ "$(uname -s)" = "Darwin" ]; then
    # CPython skips .pth files with the macOS hidden flag. Some workspaces
    # apply that flag recursively after sync. Keep the console scripts and
    # MCP usable without PYTHONPATH even if it happens later.
    .venv/bin/python -I - <<'PY'
import os
import sysconfig
from pathlib import Path

root = Path.cwd()
site = Path(sysconfig.get_path("purelib")).resolve()
if not site.is_relative_to((root / ".venv").resolve()):
    raise SystemExit("Expected the project virtual environment")
module = site / "axon"
if not module.exists() and not module.is_symlink():
    module.symlink_to(os.path.relpath(root / "axon", site), target_is_directory=True)
PY
fi
if [ "${AXON_SKIP_NATIVE:-0}" != "1" ]; then
    .venv/bin/python native/setup.py
    if [ "${1:-}" = "--fast" ] || [ -f .runtime/observer-fast.so ]; then
        .venv/bin/python native/fast.py
    fi
fi
.venv/bin/axon doctor
