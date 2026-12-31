"""Build the optional retained-value observer against pinned b13810 on Apple Silicon."""

import concurrent.futures
import fcntl
import json
import platform
import subprocess
import tarfile
import tempfile
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent / ".runtime"
LIB = RUNTIME / "llama-b13810"
ARCHIVE = RUNTIME / "src.tar.gz"
WORK = RUNTIME / "observer-build"
EXPECTED = {
    ARCHIVE: "e4e8c33abd7a8c24d7b624e6f6839eda3f01177c787fbbf31be973016b8e26f6",
    LIB / "libggml.dylib": "d6761ed15d56591962c45b2f09e62d6dc0dad1529d9f7edbc634ab5665279c21",
    LIB / "libggml-metal.dylib": "36616849ed50e92ba6972049f1f2a502029c4fe37d05d07cdb76f5eb6cb0062a",
    LIB / "libggml-cpu.dylib": "4b09fa86f968b79a8746e9bf5a2452503c0b13850abd5bbc580fcf09f970d141",
    LIB / "libggml-blas.dylib": "9efcc513016dfb65996c12e273a3b1b601b1de63d9bfe42f882c24a605efbeca",
    LIB / "libggml-rpc.dylib": "36e2ea47816ee35d75dd6c0b0833f9cfac814a4570c9876ff4bef3140a744a0e",
    LIB / "libggml-base.dylib": "836f4934884528ab68fae83195a17e6c77154649239ffb37391149b70f2e106d",
}
CXX = ["/usr/bin/arch", "-arm64", "/usr/bin/c++"]
FLAGS = [
    "-std=c++17",
    "-O3",
    "-fPIC",
    "-DNDEBUG",
    "-DLLAMA_BUILD",
    "-DLLAMA_SHARED",
    "-DGGML_SHARED",
    "-Isrc",
    "-Iinclude",
    "-Iggml/include",
    "-I.",
]


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def key(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:20]


def replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Expected one instance of {old!r} in the pinned source.")
    return text.replace(old, new)


def backend_header(root):
    path = root / "ggml-backend-impl.h"
    want = "559808cf0ebe3a29ad5e08c9dac6ea458d90261cc4bb9f02294fa7071c61648f"
    if path.exists() and digest(path) == want:
        return
    with tarfile.open(ARCHIVE) as tar:
        f = tar.extractfile("llama.cpp-b13810/ggml/src/ggml-backend-impl.h")
        raw = f.read()
    if sha256(raw).hexdigest() != want:
        raise RuntimeError("Unexpected b13810 backend header")
    path.write_bytes(raw)


def context(path):
    text = (path / "src/llama-context.cpp").read_text()
    text = replace(
        text,
        "#include <unordered_map>",
        "#include <unordered_map>\n" + (HERE / "lifetimes.inc").read_text(),
    )
    for line in [
        "        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {",
        "    // initialize scheduler with the specified graph",
    ]:
        indent = line[: len(line) - len(line.lstrip())]
        text = replace(text, line, indent + "AxonLifetimes keep(gf,sched.get());\n" + line)
    call = "    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);"
    return replace(text, call, "    axon_count_buffers(sched.get());\n" + call)


def component(root, path):
    out = root / (path.stem + ".o")
    out.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        obj = Path(temp) / "item.o"
        subprocess.run([*CXX, *FLAGS, "-c", str(path), "-o", str(obj)], check=True, cwd=root)
        obj.replace(out)


def core(destination):
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        base = Path(tmp)
        sections = ("src/", "include/", "ggml/include/", "LICENSE")
        with tarfile.open(ARCHIVE) as tar:
            keep = [
                m
                for m in tar
                if m.name.startswith("llama.cpp-b13810/")
                and m.isfile()
                and m.name.split("/", 1)[1].startswith(sections)
            ]
            tar.extractall(base, members=keep, filter="data")
        root = base / "llama.cpp-b13810"
        (root / "llama-version.h").write_text(
            '#pragma once\n#define LLAMA_VERSION "b13810-axon"\n#define LLAMA_COMMIT "b13810-axon"\n'
        )
        items = [
            p.relative_to(root)
            for p in sorted((root / "src").glob("*.cpp"))
            if p.name != "llama-context.cpp"
        ]
        models = [p.relative_to(root) for p in sorted((root / "src/models").glob("*.cpp"))]
        if len(items) != 33 or len(models) != 197:
            raise RuntimeError("Unexpected b13810 source inventory")
        # Match the upstream library's unity batches of 16 for model files.
        for i in range(0, len(models), 16):
            path = Path(f"group-{i:03}.cpp")
            (root / path).write_text("".join(f'#include "{name}"\n' for name in models[i : i + 16]))
            items.append(path)
        # Keep CPU and peak memory use bounded on the same Mac as Studio.
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda p: component(root, p), items))
        root.rename(destination)


def build():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError(
            "The optional retained observer needs Apple Silicon and b13810. Use ./setup.sh for synchronous capture."
        )
    for path, want in EXPECTED.items():
        if digest(path) != want:
            raise RuntimeError(
                f"Unexpected version of {path.name}. The isolated observer requires pinned b13810."
            )
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    tag = key(
        [
            subprocess.check_output([*CXX, "--version"], text=True),
            FLAGS,
            EXPECTED[ARCHIVE],
            str(LIB),
        ]
    )
    root = WORK / tag
    with (WORK / "compile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not root.is_dir():
            core(root)
        backend_header(root)
        observer = '#define AXON_RETAIN\n#include "' + str(HERE / "observe.cpp") + '"\n'
        files = ["observe.cpp", "heads.inc", "schedule.inc", "runtime.cpp", "bridge.cpp"]
        inputs = [digest(HERE / name) for name in files]
        texts = {"context.cpp": context(root), "observer.cpp": observer + "// " + key(inputs) + "\n"}
        stamp = key([tag, texts])
        lib = RUNTIME / "observer-fast.so"
        marker = lib.with_suffix(".sha256")
        if lib.exists() and marker.exists() and stamp + " " + digest(lib) == marker.read_text().strip():
            return lib
        for filename, text in texts.items():
            p = root / filename
            if not p.exists() or p.read_text() != text or not p.with_suffix(".o").exists():
                p.write_text(text)
                component(root, Path(filename))
        obj = sorted(root.glob("*.o"))
        if len(obj) != 48:
            raise RuntimeError("Incomplete native build")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / "observer.so"
            subprocess.run(
                [
                    *CXX,
                    "-dynamiclib",
                    "-Wl,-rpath,@loader_path/llama-b13810",
                    *map(str, obj),
                    "-L" + str(LIB),
                    "-lggml",
                    "-lggml-cpu",
                    "-lggml-blas",
                    "-lggml-metal",
                    "-lggml-rpc",
                    "-lggml-base",
                    "-o",
                    str(out),
                ],
                check=True,
            )
            out.replace(lib)
        marker.write_text(stamp + " " + digest(lib) + "\n")
        return lib


if __name__ == "__main__":
    print(build())
