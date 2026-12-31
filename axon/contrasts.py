"""Compare compatible storage layouts in bounded windows, including verified LoRA updates."""

import json
import math

import numpy as np
from pydantic import Field, model_validator
from safetensors import safe_open

from . import catalog, merge, tracing
from .recipes import Schema
from .structure import digest, structure, window


class Source(Schema):
    model_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    run_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{12}$")
    adapter: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def consistent(self):
        if self.adapter and not self.run_id:
            raise ValueError("An adapter digest requires a run ID")
        return self


class Delta(Schema):
    a: Source
    b: Source
    name: str | None = Field(default=None, min_length=1, max_length=512)
    layer: int | None = Field(default=None, ge=-1, le=2047, strict=True)
    row: int = Field(default=0, ge=0, strict=True)
    column: int = Field(default=0, ge=0, strict=True)
    plane: int = Field(default=0, ge=0, strict=True)
    rows: int = Field(default=8, ge=1, le=32, strict=True)
    columns: int = Field(default=16, ge=1, le=64, strict=True)
    survey: bool = False


class Checkpoint:
    def __init__(self, src):
        self.model = model = catalog.lookup(src.model_id)
        self.view = structure(model)
        if src.revision and self.view["revision"] != src.revision:
            raise ValueError("Checkpoint changed. Repeat the trace before comparing")
        self.gg = model.format == "GGUF"
        self.path = None
        self.factors = {}
        self.identity = None
        self.tensor = {t["name"]: t for t in self.view["tensors"]}
        if not src.run_id:
            return
        directory, self.identity = tracing._adapter(model, src.run_id)
        if src.adapter and self.identity != src.adapter:
            raise ValueError("Adapter changed. Repeat the trace before comparing")
        if self.gg:
            self.path = directory / "adapter.gguf"
            self.factors = merge.adapter_tensors(self.path)
        else:
            cfg = json.loads((directory / "adapter_config.json").read_text())
            if (
                cfg.get("r") not in range(1, 17)
                or cfg.get("lora_alpha") != cfg["r"]
                or cfg.get("fan_in_fan_out")
            ):
                raise ValueError("Expected standard Axon LoRA scaling")
            self.path = directory / "adapter_model.safetensors"
            with safe_open(self.path, framework="np") as f:
                keys = set(f.keys())
                for key in keys:
                    if not key.startswith("base_model.model.") or not key.endswith(".lora_A.weight"):
                        continue
                    name = (
                        key.removeprefix("base_model.model.").removesuffix(".lora_A.weight") + ".weight"
                    )
                    right = key.removesuffix(".lora_A.weight") + ".lora_B.weight"
                    if right not in keys:
                        raise ValueError("Incomplete adapter factors")
                    self.factors[name] = (key, right)
                if not self.factors or 2 * len(self.factors) != len(keys):
                    raise ValueError("Unsupported adapter factors")
        if not self.factors.keys() <= self.tensor.keys():
            raise ValueError("Adapter references a missing tensor")
        self.stamp = self.path.stat()

    def check(self):
        if digest(self.model.signature()) != self.view["revision"]:
            raise ValueError("The checkpoint changed while comparing")
        if self.path:
            st = self.path.stat()
            if (st.st_ino, st.st_ctime_ns, st.st_size) != (
                self.stamp.st_ino,
                self.stamp.st_ctime_ns,
                self.stamp.st_size,
            ):
                raise ValueError("The adapter changed while comparing")

    def dims(self, name):
        s = self.tensor[name]["shape"]
        cols, *outer = s if self.gg else s[::-1]
        return cols, outer[0] if outer else 1, math.prod(outer[1:])

    def matrices(self, name):
        """Map low-rank operands only. Never materialize the full weight update."""
        cols, rows, k = self.dims(name)
        left, right = self.factors[name]
        if self.gg:
            a, b = (
                np.memmap(
                    self.path, mode="r", offset=t.offset, dtype="<f2", shape=tuple(reversed(t.shape))
                )
                for t in (left, right)
            )
        else:
            with safe_open(self.path, framework="np") as f:
                a, b = f.get_tensor(left), f.get_tensor(right)
        rank = a.shape[-2]
        if (
            rank not in range(1, 17)
            or a.shape[-2:] != (rank, cols)
            or b.shape[-2:] != (rows, rank)
            or math.prod(a.shape[:-2]) != k
            or math.prod(b.shape[:-2]) != k
        ):
            raise ValueError("Adapter factors do not align with the checkpoint")
        return a.reshape(k, rank, cols), b.reshape(k, rows, rank)

    def tile(self, name, row, column, plane, rows, columns):
        base = window(
            self.model,
            name,
            row=row,
            column=column,
            plane=plane,
            rows=rows,
            columns=columns,
            revision=self.view["revision"],
        )
        values = np.asarray(base["values"], dtype=np.float64)
        if name in self.factors:
            a, b = self.matrices(name)
            n, m = values.shape
            values += b[plane, row : row + n].astype(np.float64) @ a[
                plane, :, column : column + m
            ].astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite effective weights")
        return values


def factor_energy(a, b, name):
    """Sum squared differences of two low-rank updates via small Gram matrices."""
    factors = [(c.matrices(name), sign) for c, sign in ((a, -1), (b, 1)) if name in c.factors]
    _, _, planes = a.dims(name)
    total = 0.0
    for i in range(planes):
        left = np.concatenate([x[i] for (x, y), sign in factors], axis=0, dtype=np.float64)
        right = np.concatenate([sign * y[i].astype(np.float64) for (x, y), sign in factors], axis=1)
        total += float(((left @ left.T) * (right.T @ right)).sum())
    if not math.isfinite(total):
        raise ValueError("Non-finite adapter factors")
    return max(0.0, total)


def overview(a, b):
    """Exact adapter energy on one source, a labeled tile sample across checkpoints."""
    same = a.model.id == b.model.id
    records = {}
    for t in a.view["tensors"]:
        if t["layer"] is None or t["layer"] >= a.model.layers:
            continue
        if not t["shape"] or not math.prod(t["shape"]):
            continue
        records.setdefault(t["layer"], []).append(t)
    rows = []
    for layer, group in sorted(records.items()):
        total = sampled = changed = 0
        energy = 0.0
        items = []
        if same:
            for t in group:
                name = t["name"]
                if name in a.factors or name in b.factors:
                    e = factor_energy(a, b, name)
                    energy += e
                    items.append(dict(name=name, energy=e, row=0, column=0, plane=0))
                    changed += int(e > 0)
                total += math.prod(t["shape"])
            sampled = total
        else:
            # At most eight stored projection windows per block. Identical
            # coordinates on both sides, independent of the observed deltas.
            targets = sorted(
                [t for t in group if len(t["shape"]) >= 2], key=lambda t: (t["role"], t["name"])
            )
            total = sum(math.prod(t["shape"]) for t in group)
            for t in targets[:8]:
                name = t["name"]
                cols, ny, nz = a.dims(name)
                row = max(0, ny // 2 - 4)
                column = max(0, cols // 2 - 8)
                plane = nz // 2
                try:
                    x = a.tile(name, row, column, plane, 8, 16)
                    y = b.tile(name, row, column, plane, 8, 16)
                except ValueError as exc:
                    if "numeric preview" in str(exc):
                        continue
                    raise
                e = float(np.square(y - x).sum())
                energy += e
                changed += int(e > 0)
                sampled += x.size
                items.append(dict(name=name, energy=e, row=row, column=column, plane=plane))
        best = max(items, key=lambda t: t["energy"], default=None)
        rows.append(
            dict(
                layer=layer,
                sampled=sampled,
                total=total,
                changed=changed,
                inspected=len(items),
                norm=math.sqrt(energy) if sampled else None,
                rms=math.sqrt(energy / sampled) if sampled else None,
                strongest=best,
            )
        )
    return dict(method="exact_low_rank" if same else "center_windows", layers=rows)


def compare(request):
    a = Checkpoint(request.a)
    b = Checkpoint(request.b)
    if a.view["topology"] != b.view["topology"] or a.view["order"] != b.view["order"]:
        raise ValueError("Compare checkpoints with identical tensor names, shapes and model topology")
    if request.survey:
        if a.model.layers > 512:
            raise ValueError("Use a single tensor window for this many decoder layers")
        result = overview(a, b)
    else:
        modified = set(a.factors) | set(b.factors)
        layer = None if request.layer == -1 else request.layer
        names = [
            k
            for k, t in a.tensor.items()
            if (request.layer is None or t["layer"] == layer) and t["shape"] and math.prod(t["shape"])
        ]
        names.sort(key=lambda k: (k not in modified, len(a.tensor[k]["shape"]) < 2, k))
        if not names or request.name is not None and request.name not in names:
            raise ValueError("Choose a stored tensor in this layer")
        name = request.name or names[0]
        width, height, planes = a.dims(name)
        args = name, request.row, request.column, request.plane, request.rows, request.columns
        x = a.tile(*args)
        y = b.tile(*args)
        d = y - x
        rms = math.sqrt(float(np.square(d).mean()))
        norm = float(np.linalg.norm(x))
        result = dict(
            name=name,
            width=width,
            height=height,
            planes=planes,
            row=request.row,
            column=request.column,
            plane=request.plane,
            a=x.tolist(),
            b=y.tolist(),
            delta=d.tolist(),
            rms=rms,
            max_abs=float(np.abs(d).max()),
            changed=int(np.count_nonzero(d)),
            elements=d.size,
            relative_l2=float(np.linalg.norm(d)) / norm if norm else None,
            updated=[k for k in names if k in modified][:4096],
            types=[c.tensor[name]["dtype"] for c in (a, b)],
            applied=[name in c.factors for c in (a, b)],
        )
    a.check()
    b.check()
    return result
