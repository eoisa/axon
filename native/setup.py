"""Install the checked llama.cpp release and matching headers into this checkout."""

import argparse
import ctypes
import fcntl
import hashlib
import os
import platform
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".runtime"
TAG = "b13810"
ARCHIVES = {
    ("Darwin", "arm64"): (
        "macos-arm64",
        "cd053a6d0989273f9527c96f09f9de423dabf3940d7a9f6f1572f6f0f812c192",
    ),
    ("Linux", "x86_64"): (
        "ubuntu-x64",
        "b706b790b13ab9320bcfe9e1c6ea9c7d0bd67b9f29d6859cb7fa708b3fa6438d",
    ),
    ("Linux", "aarch64"): (
        "ubuntu-arm64",
        "17571bc337de55b5fed9cb158ef2a4941b4cd63e9094097d6dc6e392bde15111",
    ),
}
CUDA = {
    ("x86_64", "12.8"): (
        "ubuntu-cuda-12.8-x64",
        "bfe0430544ec18e4cf14808b395f1ab0a96520976c927aa2cdc8050dad319a3e",
        "a0c341c72365ae22b2088f9824aaab801e3099fbfafc2270eca9b05cf7d748ad",
    ),
    ("x86_64", "13.5"): (
        "ubuntu-cuda-13.5-x64",
        "ae37ea1cc1e2cc9aeb242153aca3c4229e1f97c4c42b6e513cbe3016f14c51dd",
        "8b9041e066cc995ce8253cc4e2fcf2104ac2ef4fe26523741a25ee5d8f90c12f",
    ),
    ("aarch64", "13.5"): (
        "ubuntu-cuda-13.5-arm64",
        "a6ff0f007c9a035885b595c928d09869b4587ac017ad650253126f01a46bcd65",
        "66c9660889af75dedc323efe579928d4ed4ff5456f3a9dcb78b008812a0629a5",
    ),
}
SOURCE_SHA = "e4e8c33abd7a8c24d7b624e6f6839eda3f01177c787fbbf31be973016b8e26f6"


def checksum(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def obtain(url, filename, digest):
    dest = OUT / filename
    if not dest.is_file() or checksum(dest) != digest:
        print(f"Downloading {url}", flush=True)
        with tempfile.NamedTemporaryFile(dir=OUT, delete=False) as tmp:
            file = Path(tmp.name)
            try:
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--proto",
                        "=https",
                        "--retry",
                        "3",
                        "--connect-timeout",
                        "20",
                        url,
                        "-o",
                        str(file),
                    ],
                    check=True,
                )
                if checksum(file) != digest:
                    raise RuntimeError(f"Checksum mismatch for {filename}")
                file.replace(dest)
            finally:
                file.unlink(missing_ok=True)
    return dest


def unpack(stage, source, binary, runtime):
    with tarfile.open(source) as tar:
        headers = [
            m
            for m in tar
            if m.name.startswith((f"llama.cpp-{TAG}/include/", f"llama.cpp-{TAG}/ggml/include/"))
            and m.isfile()
        ]
        tar.extractall(stage, members=headers, filter="data")
    with tarfile.open(binary) as tar:
        tar.extractall(stage, filter="data")
    if runtime:
        # The pinned CUDA plugin uses $ORIGIN. Keep the matching redistributable
        # libraries beside it and leave the NVIDIA driver to the operating system.
        dest = stage / f"llama-{TAG}"
        with tarfile.open(runtime) as tar:
            tar.extractall(stage, filter="data")
        libs = stage / runtime.name.removesuffix(".tar.gz")
        for stem in ("libcublas", "libcublasLt", "libcudart"):
            (file,) = libs.glob(stem + ".so.*")
            file.rename(dest / file.name)
        if not (dest / "libggml-cuda.so").is_file():
            raise RuntimeError("Missing ggml CUDA plugin")


def verify(stage):
    bridge = ctypes.CDLL(str(stage / "bridge.so"))
    observer = ctypes.CDLL(str(stage / "observe.so"))
    for runtime in (bridge, observer):
        runtime.ax_runtime.restype = ctypes.c_int
        runtime.ax_runtime.argtypes = [ctypes.c_char_p]
        devices = runtime.ax_runtime(bytes(stage / f"llama-{TAG}"))
        if not devices & 1:
            raise RuntimeError("No compatible CPU backend in the GGUF runtime")
    for symbol in ("ax_open", "ax_watch", "ax_focus", "ax_read", "ax_graph_begin", "ax_graph_end"):
        getattr(observer, symbol)
    return devices


def publish(stage):
    # A clean directory matters when switching from a CUDA bundle to CPU.
    # Never overwrite a mapped shared object in place.
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        backup = Path(tmp)
        installed = []
        try:
            for name in (f"llama-{TAG}", f"llama.cpp-{TAG}", "bridge.so", "observe.so"):
                old = OUT / name
                if old.exists() or old.is_symlink():
                    old.rename(backup / name)
                installed.append(name)
                (stage / name).rename(old)
        except BaseException:
            for name in reversed(installed):
                old = OUT / name
                if old.exists():
                    old.rename(stage / name)
                if (backup / name).exists() or (backup / name).is_symlink():
                    (backup / name).rename(old)
            raise


def install(key, cuda):
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"
    runtime = None
    if cuda:
        if key[0] != "Linux" or (key[1], cuda) not in CUDA:
            raise SystemExit("CUDA needs Linux x86_64 (12.8 or 13.5) or aarch64 (13.5)")
        target, digest, runtime_digest = CUDA[key[1], cuda]
        name = f"llama-{TAG}-bin-{target}.tar.gz"
        runtime = obtain(f"{base}/cudart-{name}", "cudart-" + name, runtime_digest)
        binary = obtain(f"{base}/{name}", name, digest)
    else:
        target, digest = ARCHIVES[key]
        binary = obtain(f"{base}/llama-{TAG}-bin-{target}.tar.gz", "llama.tar.gz", digest)
    source = obtain(
        f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/{TAG}",
        "src.tar.gz",
        SOURCE_SHA,
    )
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        unpack(stage, source, binary, runtime)
        subprocess.run(
            ["sh", "native/build.sh"], cwd=ROOT, check=True, env={**os.environ, "AXON_BUILD_DIR": tmp}
        )
        devices = verify(stage)
        publish(stage)
    print(f"Native GGUF engine and synchronous observer ready ({TAG}, {target})")
    if cuda:
        print("CUDA device detected" if devices & 4 else "CUDA bundle installed, no usable CUDA device")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", choices=("12.8", "13.5"))
    key = platform.system(), platform.machine()
    if key not in ARCHIVES:
        raise SystemExit("No prebuilt GGUF backend for this platform. Use the Transformers engine.")
    OUT.mkdir(exist_ok=True)
    with (OUT / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        install(key, parser.parse_args().cuda)


if __name__ == "__main__":
    main()
