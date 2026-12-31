"""Install the checked llama.cpp release and matching headers into this checkout."""

import ctypes
import hashlib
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


def main():
    key = platform.system(), platform.machine()
    if key not in ARCHIVES:
        raise SystemExit("No prebuilt GGUF backend for this platform. Use the Transformers engine.")
    OUT.mkdir(exist_ok=True)
    target, digest = ARCHIVES[key]
    base = "https://github.com/ggml-org/llama.cpp/releases/download"
    binary = obtain(f"{base}/{TAG}/llama-{TAG}-bin-{target}.tar.gz", "llama.tar.gz", digest)
    source = obtain(
        f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/{TAG}",
        "src.tar.gz",
        SOURCE_SHA,
    )
    with tarfile.open(source) as tar:
        headers = [
            m
            for m in tar
            if m.name.startswith((f"llama.cpp-{TAG}/include/", f"llama.cpp-{TAG}/ggml/include/"))
            and m.isfile()
        ]
        tar.extractall(OUT, members=headers, filter="data")
    with tarfile.open(binary) as tar:
        tar.extractall(OUT, filter="data")
    subprocess.run(["sh", "native/build.sh"], cwd=ROOT, check=True)
    _ = ctypes.CDLL(str(OUT / "bridge.so")).ax_open
    observer = ctypes.CDLL(str(OUT / "observe.so"))
    for symbol in ("ax_open", "ax_watch", "ax_focus", "ax_read", "ax_graph_begin", "ax_graph_end"):
        getattr(observer, symbol)
    print(f"Native GGUF engine and synchronous observer ready ({TAG}, {target})")


if __name__ == "__main__":
    main()
