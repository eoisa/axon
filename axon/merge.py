"""Optional, out-of-place materialization. Never edit or rename a source shard."""

import math
import shutil
import struct
import tempfile
import time
from pathlib import Path

import gguf
import numpy as np

from . import catalog, jobs, paths, pipeline
from .recipes import Recipe


def source(run_id):
    root = jobs.directory(run_id)
    d = jobs.read(run_id)
    if d["kind"] != "experiment" or d["status"] != "completed":
        raise ValueError("Choose a completed experiment to build a standalone model")
    manifest = pipeline.verified_run(root)
    model = catalog.lookup(d["model"]["id"])
    return root, model, manifest


def adapter_tensors(path):
    meta, entries = catalog.index(path)
    rank = meta.get("adapter.lora.alpha")
    if meta.get("adapter.type") != "lora" or rank not in range(1, 17):
        raise ValueError("Expected an Axon LoRA export with alpha equal to rank")
    result = {}
    for name in entries:
        if not name.endswith(".lora_a"):
            continue
        key = name.removesuffix(".lora_a")
        a, b = entries[name], entries.get(key + ".lora_b")
        if (
            b is None
            or a.kind != 1
            or b.kind != 1
            or len(a.shape) not in (2, 3)
            or len(b.shape) != len(a.shape)
            or a.shape[1] != rank
            or b.shape[0] != rank
            or a.shape[2:] != b.shape[2:]
        ):
            raise ValueError("Expected matched FP16 factors with alpha equal to rank")
        result[key] = (a, b)
    if len(result) * 2 != len(entries) or not result:
        raise ValueError("Incomplete adapter")
    return result


def layout(file, mods):
    meta, tensors = catalog.index(file)
    align = meta.get("general.alignment", 32)

    def padded(n):
        return (n + align - 1) // align * align

    start = padded(max(t.record + 12 for t in tensors.values()))
    with file.open("rb") as f:
        header = bytearray(f.read(start))
    cursor = 0
    entries = {}
    for key, base in sorted(tensors.items(), key=lambda x: x[1].offset):
        target = base
        if key in mods:
            a, b = mods[key]
            if base.shape != (a.shape[0], b.shape[1], *a.shape[2:]):
                raise ValueError(f"Adapter and source dimensions differ at {key}")
            if base.kind != 0:
                target = base._replace(kind=1, size=math.prod(base.shape) * 2)
        struct.pack_into("<IQ", header, base.record, target.kind, cursor)
        entries[key] = (base, target._replace(offset=start + cursor))
        cursor += padded(target.size)
    return header, entries, start + cursor


def estimate(run_id):
    root, model, _ = source(run_id)
    size = model.size
    if model.format == "GGUF":
        mods = adapter_tensors(root / "export" / "adapter.gguf")
        size = sum(layout(file, mods)[2] for file in model.files)
    available = shutil.disk_usage(paths.HOME).free
    return {
        "bytes": size,
        "free": available,
        "enough": available > size + 1024**3,
        "format": "Mixed GGUF" if model.format == "GGUF" else "safetensors",
        "directory": str(paths.HOME / "exports"),
    }


def start(run_id):
    plan = estimate(run_id)
    if not plan["enough"]:
        raise ValueError("Not enough disk space for a separate model copy")
    return jobs.submit(
        {
            "kind": "merge",
            "name": "Standalone export",
            "parent": run_id,
            "model": jobs.read(run_id)["model"],
            "estimate": plan,
        }
    )


def merge_rows(source_file, dest, base, target, factors, adapter, report):
    cols, rows, *rest = base.shape
    experts = rest[0] if rest else 1
    a, b = (
        np.memmap(
            adapter, mode="r", offset=t.offset, dtype="<f2", shape=tuple(reversed(t.shape))
        ).astype(np.float32)
        for t in factors
    )
    a = a.reshape(experts, -1, cols)
    b = b.reshape(experts, rows, -1)
    stride = base.size // (experts * rows)
    step = max(1, (2**21) // cols)
    for expert in range(experts):
        for first in range(0, rows, step):
            count = min(step, rows - first)
            raw = np.frombuffer(source_file.read(count * stride), dtype=np.uint8).reshape(count, stride)
            weights = gguf.dequantize(raw, gguf.GGMLQuantizationType(base.kind)).astype(
                np.float32, copy=False
            )
            merged = weights + b[expert, first : first + count] @ a[expert]
            data = merged.astype("<f4" if target.kind == 0 else "<f2", copy=False)
            if not np.isfinite(data).all():
                raise ValueError("The merged tensor overflowed. Use the adapter instead")
            dest.write(data.tobytes())
            report(data.nbytes)


def write_gguf(model, adapter, out, report):
    mods = adapter_tensors(adapter)
    seen = set()
    for file in model.files:
        header, entries, end = layout(file, mods)
        with file.open("rb") as src, (out / file.name).open("xb") as dest:
            dest.write(header)
            for name, (base, target) in entries.items():
                src.seek(base.offset)
                dest.write(bytes(target.offset - dest.tell()))
                if name in mods:
                    merge_rows(src, dest, base, target, mods[name], adapter, report)
                    seen.add(name)
                else:
                    left = base.size
                    while left:
                        buf = src.read(min(left, 8 << 20))
                        if not buf:
                            raise ValueError("Incomplete model while copying")
                        dest.write(buf)
                        report(len(buf))
                        left -= len(buf)
                if dest.tell() != target.offset + target.size:
                    raise ValueError(f"Unexpected merged tensor size at {name}")
            dest.write(bytes(end - dest.tell()))
        _, readback = catalog.index(out / file.name)
        if any(readback[name] != target for name, (_, target) in entries.items()):
            raise ValueError("The written GGUF did not pass the layout check")
    if set(mods) != seen:
        raise ValueError("Some adapter tensors were missing in the model")


def write_hf(model, adapter, out, report):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    updates = load_file(adapter)
    for file in model.files:
        if file.suffix != ".safetensors":
            if file.name != "axon-source.json":
                shutil.copyfile(file, out / file.name)
            report(file.stat().st_size)
            continue
        with safe_open(file, framework="pt", device="cpu") as source_file:
            tensors = {}
            for key in source_file.keys():
                tensor = source_file.get_tensor(key)
                path = "base_model.model." + key.removesuffix(".weight")
                a = updates.pop(path + ".lora_A.weight", None)
                if a is not None:
                    b = updates.pop(path + ".lora_B.weight")
                    if (
                        a.ndim != 2
                        or b.ndim != 2
                        or b.shape[1] != a.shape[0]
                        or not 1 <= a.shape[0] <= 16
                        or (b.shape[0], a.shape[1]) != tuple(tensor.shape)
                    ):
                        raise ValueError(f"Adapter dimension mismatch at {key}")
                    changed = torch.empty_like(tensor)
                    for i in range(0, tensor.shape[0], 256):
                        sl = slice(i, i + 256)
                        changed[sl] = tensor[sl].float() + b[sl] @ a
                        if not torch.isfinite(changed[sl]).all():
                            raise ValueError("Non-finite result when merging")
                        report(0)
                    tensor = changed
                tensors[key] = tensor
                report(tensor.numel() * tensor.element_size())
            save_file(tensors, out / file.name, metadata=source_file.metadata())
            del tensors
    if updates:
        raise ValueError("Unmatched tensors in the PEFT adapter")


def execute(job):
    run_id = job.data["parent"]
    root, model, manifest = source(run_id)
    if pipeline.fingerprint(model, job.check) != manifest["source_files"]:
        raise ValueError("The base model changed since this experiment")
    if not estimate(run_id)["enough"]:
        raise ValueError("Insufficient free space")
    exports = paths.HOME / "exports"
    exports.mkdir(exist_ok=True)
    dest = exports / job.data["id"]
    total = job.data["estimate"]["bytes"]
    progress = 0
    last = 0.0

    def report(count):
        nonlocal progress, last
        job.check()
        progress += count
        if time.monotonic() - last > 0.5:
            last = time.monotonic()
            job.update(
                "merge",
                min(0.79, 0.8 * progress / total),
                "Writing separate model weights",
                written=progress,
            )

    with tempfile.TemporaryDirectory(dir=exports) as tmp:
        folder = Path(tmp) / "checkpoint"
        folder.mkdir()
        if model.format == "GGUF":
            write_gguf(model, root / "export" / "adapter.gguf", folder, report)
            entry = folder / model.file.name
        else:
            write_hf(model, root / "export" / "adapter_model.safetensors", folder, report)
            entry = folder
        for name in ("LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE"):
            src = (model.file.parent if model.format == "GGUF" else model.file) / name
            if src.is_file():
                shutil.copyfile(src, folder / name)
        job.update("verify", 0.81, "Checking output tensors and checksums")
        new = catalog.inspect(entry)
        files = pipeline.fingerprint(new, job.check)
        if new.reason:
            raise ValueError("The resulting model would exceed the available runtime limits")
        job.update("verify", 0.93, "Testing the standalone checkpoint")
        recipe = Recipe.model_validate_json((root / "recipe.json").read_text())
        engine = pipeline.open_engine(new, recipe.device)
        try:
            reply = engine.generate(recipe.dataset.checks[0], 24, job.check)
            if not reply:
                raise ValueError("The standalone model produced an empty response")
        finally:
            engine.close()
        job.check()
        paths.write_json(
            Path(tmp) / "provenance.json",
            {
                "source": manifest,
                "files": files,
                "note": "Separate merged checkpoint. GGUF uses float16 for changed quantized tensors. Rounding can affect generation.",
            },
        )
        # Promote only after a successful reload. TemporaryDirectory sees an empty directory on exit.
        if dest.exists():
            raise ValueError("An export already exists for this job")
        Path(tmp).rename(dest)
        job.data.update(path=str(dest / entry.relative_to(tmp)), bytes=new.size, reply=reply)
