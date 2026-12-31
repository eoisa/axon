#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    echo "Install uv from https://docs.astral.sh/uv/ and run ./setup.sh again." >&2
    exit 1
fi
system=$(uname -s)
machine=$(uname -m)
fast=0
mlx=0
cuda=""
mode=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --fast) fast=1 ;;
        --mlx) mlx=1 ;;
        --gguf-only) mode=gguf ;;
        --cuda)
            cuda=13.5
            case "${2:-}" in
                12.8|13.5) shift; cuda=$1 ;;
            esac ;;
        --help|-h)
            echo "Usage: ./setup.sh [--fast] [--mlx] [--cuda [12.8|13.5]] [--gguf-only]"
            echo "Defaults to CPU PyTorch on Linux and MPS on Apple Silicon."
            exit 0 ;;
        *) echo "Unknown option $1. Run ./setup.sh --help." >&2; exit 2 ;;
    esac
    shift
done
if [ "$fast$mlx" != 00 ] && [ "$system-$machine" != Darwin-arm64 ]; then
    echo "The --mlx and --fast options require Apple Silicon." >&2; exit 2
fi
if [ -n "$cuda" ]; then
    case "$system-$machine-$cuda" in
        Linux-x86_64-*|Linux-aarch64-13.5) ;;
        *) echo "Use Linux x86_64 with CUDA 12.8 or 13.5, or aarch64 with 13.5." >&2; exit 2 ;;
    esac
fi
if [ "$mode" = gguf ]; then
    if [ "$mlx" = 1 ] || [ "${AXON_SKIP_NATIVE:-0}" = 1 ]; then
        echo "--gguf-only requires native setup and cannot be combined with --mlx." >&2; exit 2
    fi
    uv sync --frozen --no-dev
elif [ "$mlx" = 1 ]; then
    uv sync --frozen --extra transformers --extra mlx --no-dev
elif [ "$system" = Linux ] && [ -z "$cuda" ]; then
    uv sync --frozen --extra cpu --no-dev
else
    uv sync --frozen --extra transformers --no-dev
fi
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
    if [ -n "$cuda" ]; then
        .venv/bin/python native/setup.py --cuda "$cuda"
    else
        .venv/bin/python native/setup.py
    fi
    if [ "$fast" = 1 ] || [ -f .runtime/observer-fast.so ]; then
        .venv/bin/python native/fast.py
    fi
fi
if [ -n "$cuda" ]; then
    if [ "${AXON_SKIP_NATIVE:-0}" = 1 ]; then
        .venv/bin/axon doctor --require torch-cuda
    else
        .venv/bin/axon doctor --require gguf-cuda
    fi
elif [ "$mlx" = 1 ]; then
    .venv/bin/axon doctor --require mlx
else
    .venv/bin/axon doctor --probe
fi
