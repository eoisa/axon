"""Runtime health checks. Executed only in a fresh interpreter, without loading model weights."""

import ctypes as c
import json
import platform
import sys
from pathlib import Path


def result(name, status, message, **facts):
    return {"id": name, "status": status, "message": message, **facts}


def native(path, compute):
    library = c.CDLL(str(path))
    library.ax_runtime.argtypes = [c.c_char_p]
    library.ax_runtime.restype = c.c_int
    flags = library.ax_runtime(bytes(path.parent / "llama-b13810"))
    if not compute:
        return flags
    library.ax_probe.argtypes = [c.c_int]
    library.ax_probe.restype = c.c_int
    out = []
    gpu = platform.system() == "Darwin"
    for target, name, mask in [
        (0, "gguf-cpu", 1),
        (1, "gguf-metal", 2) if gpu else (2, "gguf-cuda", 4),
    ]:
        if not flags & mask:
            message = "No compatible device detected"
            if target == 2:
                plugin = path.parent / "llama-b13810" / "libggml-cuda.so"
                if not plugin.is_file():
                    message = "Install the Linux CUDA bundle"
                else:
                    try:
                        c.CDLL(str(plugin))
                    except OSError as exc:
                        message = (
                            "NVIDIA driver not visible"
                            if "libcuda.so" in str(exc)
                            else "Cannot load CUDA plugin dependencies"
                        )
            out.append(result(name, "unavailable", message))
            continue
        if library.ax_probe(target) == 1:
            out.append(result(name, "passed", "Matrix product verified", version="b13810"))
        else:
            out.append(result(name, "failed", "GGML matrix check failed"))
    return out


def pytorch():
    import torch
    import transformers

    facts = dict(version=str(torch.__version__), transformers=transformers.__version__)
    out = []
    devices = ["cpu", "mps" if platform.system() == "Darwin" else "cuda"]
    for device in devices:
        name = "torch-" + device
        try:
            if device == "cuda":
                if not (torch.version.cuda and torch.cuda.is_available()):
                    out.append(
                        result(
                            name,
                            "unavailable",
                            "No CUDA device detected" if torch.version.cuda else "CPU build of PyTorch",
                            **facts,
                        )
                    )
                    continue
                props = torch.cuda.get_device_properties(0)
                facts.update(
                    gpu=props.name,
                    vram=props.total_memory,
                    capability=f"{props.major}.{props.minor}",
                    cuda=torch.version.cuda,
                )
            if device == "mps" and not torch.backends.mps.is_available():
                out.append(result(name, "unavailable", "MPS unavailable", **facts))
                continue
            with torch.inference_mode():
                a = torch.tensor([[2.0, 1.0], [3.0, -4.0]], device=device)
                y = a @ a
                if y.device.type != device or y.tolist() != [[7.0, -2.0], [-6.0, 19.0]]:
                    raise ValueError("Unexpected product or device")
            out.append(result(name, "passed", "Matrix product verified", **facts))
        except Exception as exc:
            out.append(result(name, "failed", f"Matrix check failed ({type(exc).__name__})", **facts))
    return out


def mlx():
    from importlib.metadata import version

    import mlx.core as mx
    from mlx_lm.utils import load_model

    if not mx.metal.is_available() or not callable(load_model):
        return [result("mlx", "unavailable", "Metal or MLX-LM unavailable")]
    with mx.stream(mx.gpu):
        x = mx.array([[2.0, 1.0], [3.0, -4.0]])
        y = x @ x
        mx.eval(y)
        if y.tolist() != [[7.0, -2.0], [-6.0, 19.0]]:
            return [result("mlx", "failed", "Unexpected Metal result")]
    return [
        result(
            "mlx", "passed", "Matrix product verified", version=version("mlx"), mlx_lm=version("mlx-lm")
        )
    ]


if __name__ == "__main__":
    action = sys.argv[1]
    if action in ("native", "flags"):
        data = native(Path(sys.argv[2]), action == "native")
    elif action == "torch-cuda":
        import torch

        data = bool(torch.version.cuda and torch.cuda.is_available())
    elif action == "torch":
        data = pytorch()
    elif action == "mlx":
        data = mlx()
    else:
        raise SystemExit(2)
    print(json.dumps(data))
