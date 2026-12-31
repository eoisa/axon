"""Explicit runtime selection. Optional engines remain lazy until a worker needs one."""

import importlib.util
import platform
from functools import lru_cache
from typing import Literal, get_args

Device = Literal["auto", "cpu", "cuda", "mlx"]
DEVICES = get_args(Device)
MLX_FAMILIES = {
    "gemma3_text",
    "granite",
    "smollm3",
    "qwen2",
    "qwen3",
    "llama",
    "mistral",
    "gemma",
    "gemma2",
    "phi3",
    "olmo2",
}


def mlx_available():
    return (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and all(importlib.util.find_spec(m) for m in ("mlx", "mlx_lm", "transformers"))
    )


def check(model, device):
    if device == "mlx":
        if model.format != "Transformers" or model.arch not in MLX_FAMILIES:
            raise ValueError("MLX requires a supported dense Transformers directory")
        if not mlx_available():
            raise ValueError("Install the MLX extra on an Apple Silicon Mac to use Metal")
    elif device == "cuda" and platform.system() != "Linux":
        raise ValueError("Select CUDA on Linux with a compatible NVIDIA GPU")


def observer(model, device):
    check(model, device)
    if device == "mlx":
        from .mlx_engine import MLXObserver

        return MLXObserver
    from .observe import Modules, Native

    return Native if model.format == "GGUF" else Modules


def inference(model, device, *, context=None):
    check(model, device)
    if device == "mlx":
        from .mlx_engine import MLXEngine

        return MLXEngine(model)
    if model.format == "GGUF":
        from .gg_engine import GGEngine

        return GGEngine(model, device, context=context)
    from .hf_engine import HFEngine

    return HFEngine(model, device, tracing=True)


REQUIREMENTS = (
    "cpu",
    "cuda",
    "metal",
    "gguf-cpu",
    "gguf-cuda",
    "gguf-metal",
    "torch-cpu",
    "torch-cuda",
    "torch-mps",
    "mlx",
)


def _isolated(action, *args):
    import json
    import subprocess
    import sys
    from pathlib import Path

    try:
        # Keep heavy imports, driver initialization and possible native failures
        # out of Studio and the agent transport. Do not forward local error logs.
        call = subprocess.run(
            [
                sys.executable,
                "-I",
                str(Path(__file__).with_name("runtime_probe.py")),
                action,
                *map(str, args),
            ],
            capture_output=True,
            timeout=12 if action in ("flags", "torch-cuda") else 60,
            check=True,
        )
        return json.loads(call.stdout.splitlines()[-1])
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Runtime check timed out") from exc
    except (OSError, IndexError, ValueError, subprocess.CalledProcessError) as exc:
        raise ValueError("Runtime failed to load or stopped during the check") from exc


def native_flags():
    from . import paths

    try:
        stat = paths.BRIDGE.stat()
    except OSError:
        return 0
    return _native_flags(str(paths.BRIDGE), stat.st_ino, stat.st_mtime_ns)


@lru_cache(maxsize=4)
def _native_flags(bridge, inode, modified):
    try:
        return _isolated("flags", bridge)
    except ValueError:
        return 0


def torch_cuda_available():
    """Discover a visible CUDA device without loading torch in Studio."""
    if platform.system() != "Linux":
        return False
    from importlib.metadata import PackageNotFoundError, version

    try:
        build = version("torch")
    except PackageNotFoundError:
        return False
    if "+cpu" in build or not importlib.util.find_spec("transformers"):
        return False
    return _torch_cuda(build)


@lru_cache(maxsize=2)
def _torch_cuda(build):
    try:
        return _isolated("torch-cuda") is True
    except ValueError:
        return False


def _check_engine(action, installed, *args):
    if not installed:
        return [{"id": action, "status": "unavailable", "message": "Optional engine not installed"}]
    try:
        return _isolated(action, *args)
    except ValueError as exc:
        return [{"id": action, "status": "failed", "message": str(exc)}]


def satisfies(checks, requirement):
    matched = {row["id"] for row in checks if row["status"] == "passed"}
    groups = {
        "cpu": {"gguf-cpu", "torch-cpu"},
        "cuda": {"gguf-cuda", "torch-cuda"},
        "metal": {"gguf-metal", "torch-mps", "mlx"},
    }
    return bool(matched & groups.get(requirement, {requirement}))


def probe(require=None):
    """Test local devices independent of the catalog, without downloading anything."""
    from . import jobs, paths

    if require is not None and require not in REQUIREMENTS:
        raise ValueError("Unknown runtime requirement")
    paths.prepare()
    try:
        with jobs.lock(paths.HOME / "runtime-probe.lock", False):
            with jobs.compute(timeout=1.5):
                checks = _check_engine("native", paths.BRIDGE.is_file(), paths.BRIDGE)
                checks.extend(
                    _check_engine(
                        "torch", all(importlib.util.find_spec(m) for m in ("torch", "transformers"))
                    )
                )
                if platform.system() == "Darwin":
                    checks.extend(_check_engine("mlx", mlx_available()))
    except BlockingIOError as exc:
        raise ValueError(
            "Compute is busy. Retry the runtime check when the current request finishes"
        ) from exc
    return {
        "system": platform.system(),
        "architecture": platform.machine(),
        "checks": checks,
        "required": require,
        "satisfied": satisfies(checks, require)
        if require
        else any(c["status"] == "passed" for c in checks),
    }
