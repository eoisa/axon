"""Checkpoint-level network description and bounded numeric windows.

Shapes retain their native order. No model code runs, no inference context is
allocated and no matrix is materialized to inspect a small window.
"""

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import gguf
import numpy as np
from safetensors import SafetensorError, safe_open

from .catalog import Model, index, text_settings

BLOCK = re.compile(
    r"^(?:(?:model\.)?(?:language_model\.)?(?:model\.)?(?:layers|blocks|h)|transformer\.(?:h|blocks)|gpt_neox\.layers|model\.decoder\.layers|blk)\.(\d{1,5})\.(.+)$"
)
ROLES = (
    ("router", r"^(?:ffn_gate_inp|mlp\.gate|block_sparse_moe\.gate)(?:\.|$)"),
    ("shared", r"(_shexp|shared_expert)"),
    ("experts", r"(_exps|(?:^|\.)experts\.)"),
    ("streams", r"^(hc_|hyper_connection)"),
    ("state", r"^(ssm_|linear_attn\.|mixer\.)"),
    ("norm", r"(norm|^ln_)"),
    (
        "qkv",
        r"^(?:attn_qkv|self_attn\.qkv_proj|self_attn\.W_pack|attention\.query_key_value|attn\.c_attn)",
    ),
    ("query", r"^(attn_q\.|self_attn\.q_proj\.)"),
    ("key", r"^(attn_k\.|self_attn\.k_proj\.)"),
    ("value", r"^(attn_v\.|self_attn\.v_proj\.)"),
    ("attention", r"^(attn_|self_attn\.|attention\.|attn\.)"),
    ("mlp", r"^(ffn_|mlp\.|feed_forward\.|fc[12]\.)"),
    ("input", r"^(inp_gate|proj|layer_output_scale)\."),
    ("prediction", r"^(nextn\.|mtp\.)"),
    ("embedding", r"(token_embd|embed_tokens|embed_in|word_embeddings|\.wte\.)"),
    ("output", r"^(lm_head|output|embed_out)\."),
)
MATCH = [(role, re.compile(pattern)) for role, pattern in ROLES]
NUMPY_TYPES = {
    "F64": "<f8",
    "F32": "<f4",
    "F16": "<f2",
    "BF16": "<u2",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "i1",
    "U8": "u1",
}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Record:
    file: Path
    shard: int
    name: str
    dtype: str
    shape: tuple[int, ...]
    size: int
    offset: int
    kind: int | None = None

    def describe(self):
        match = BLOCK.match(self.name)
        key = match[2] if match else self.name
        role = next((role for role, pattern in MATCH if pattern.search(key)), "other")
        return {
            "name": self.name,
            "layer": int(match[1]) if match else None,
            "role": role,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "bytes": self.size,
            "shard": self.shard,
        }


def _safetensors(file, shard):
    # The Rust reader validates shapes, type widths and non-overlapping spans.
    # Retain byte offsets as well so BF16 windows need neither PyTorch nor a full read.
    try:
        with safe_open(file, framework="np") as handle, file.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= 100_000_000:
                raise ValueError("Invalid safetensors header length")
            header = json.loads(stream.read(length))
            for name in handle.keys():
                tensor = handle.get_slice(name)
                a, b = header[name]["data_offsets"]
                yield Record(
                    file,
                    shard,
                    name,
                    tensor.get_dtype(),
                    tuple(tensor.get_shape()),
                    b - a,
                    8 + length + a,
                )
    except (SafetensorError, KeyError, TypeError, IndexError, UnicodeError) as exc:
        raise ValueError("Invalid safetensors checkpoint") from exc


def _records(model):
    if model.format == "GGUF":
        for shard, file in enumerate(model.files, 1):
            for name, t in index(file)[1].items():
                yield Record(
                    file,
                    shard,
                    name,
                    gguf.GGMLQuantizationType(t.kind).name,
                    t.shape,
                    t.size,
                    t.offset,
                    t.kind,
                )
    else:
        files = [p for p in model.files if p.suffix == ".safetensors"]
        mapping = model.file / "model.safetensors.index.json"
        expected = json.loads(mapping.read_text())["weight_map"] if mapping.exists() else None
        count = 0
        for shard, file in enumerate(files, 1):
            for row in _safetensors(file, shard):
                if expected is not None and expected.get(row.name) != file.name:
                    raise ValueError("Safetensors shard does not match the checkpoint index")
                count += 1
                yield row
        if expected is not None and count != len(expected):
            raise ValueError("Safetensors index has missing weights")


def _settings(model):
    gg = model.format == "GGUF"
    meta = (
        index(model.file)[0]
        if gg
        else text_settings(json.loads((model.file / "config.json").read_text()))
    )

    def get(name, hf=None):
        return meta.get(model.arch + "." + name) if gg else meta.get(hf)

    def number(x):
        return x if type(x) is int and 0 < x <= 2**31 else None

    def per(value, i):
        if isinstance(value, (tuple, list)):
            return number(value[i]) if i < len(value) else None
        return number(value)

    heads = get("attention.head_count", "num_attention_heads") or get("attention.head_count", "n_head")
    kv = get("attention.head_count_kv", "num_key_value_heads")
    swa = get("attention.sliding_window_pattern")
    if not gg and isinstance(meta.get("layer_types"), list):
        types = meta["layer_types"]
        if len(types) == model.layers and all(
            t in ("sliding_attention", "full_attention") for t in types
        ):
            swa = tuple(t == "sliding_attention" for t in types)
    shared = number(get("attention.shared_kv_layers")) or 0
    start = model.layers - shared
    config = {
        "streams": number(get("hyper_connection.count")) or 1,
        "experts": number(get("expert_count", "num_local_experts"))
        or number(get("expert_count", "num_experts")),
        "top_k": number(get("expert_used_count", "num_experts_per_tok")),
        "context": number(get("context_length", "max_position_embeddings"))
        or number(get("context_length", "n_positions")),
        "auxiliary": number(get("nextn_predict_layers", "num_nextn_predict_layers")) or 0,
        "tied": get("tie_word_embeddings", "tie_word_embeddings") is True if not gg else None,
    }

    def block(i, items):
        counts = Counter(t["role"] for t in items)
        recurrent = counts["state"] > 0
        attention = bool(counts["attention"] or counts["query"] or counts["qkv"])
        # Hybrid blocks can contain a packed QKV or attention gate even when
        # their mixer is recurrent. A distinct output projection is evidence of both.
        if recurrent:
            attention = any(
                t["name"].endswith((".attn_output.weight", ".self_attn.o_proj.weight")) for t in items
            )
        mixer = (
            "hybrid"
            if attention and recurrent
            else "state"
            if recurrent
            else "attention"
            if attention
            else "unknown"
        )
        ffn = "experts" if counts["experts"] else "dense" if counts["mlp"] else "unknown"
        window = bool(swa[i]) if isinstance(swa, tuple) and i < len(swa) else None
        # Gemma 4 reuses the last local or global KV pair respectively. Only
        # attribute a source when both the header and stored weights agree.
        source = None
        if (
            gg
            and model.arch == "gemma4"
            and 2 <= start <= i < model.layers
            and window is not None
            and not (counts["key"] or counts["value"] or counts["qkv"])
        ):
            source = start - (2 if window else 1)
        return {
            "index": i,
            "mixer": mixer,
            "ffn": ffn,
            "roles": dict(counts),
            "heads": per(heads, i) if attention else None,
            "kv_heads": per(kv, i) if attention else None,
            "windowed": window,
            "kv_source": source,
            "bytes": sum(t["bytes"] for t in items),
            "tensors": len(items),
        }

    return config, block


def _vocabulary(model):
    if model.format == "GGUF":
        return index(model.file)[0].get("_axon_vocab")
    files = {}
    for p in model.files:
        if p.name in {
            "tokenizer.json",
            "tokenizer.model",
            "added_tokens.json",
            "vocab.txt",
            "vocab.json",
            "tokenizer_config.json",
        }:
            with p.open("rb") as f:
                files[p.name] = hashlib.file_digest(f, "sha256").hexdigest()
    if not any(k in files for k in ("tokenizer.json", "tokenizer.model", "vocab.txt", "vocab.json")):
        return None
    return digest(files)


@lru_cache(maxsize=8)
def _inventory(model, stamp):
    if not 1 <= model.layers <= 2048:
        raise ValueError("The checkpoint does not declare a supported decoder depth")
    records, tensors, groups = {}, [], {}
    for entry in _records(model):
        if entry.name in records or len(entry.name) > 2048 or len(records) >= 100_000:
            raise ValueError("Duplicate or excessive tensor descriptors")
        records[entry.name] = entry
        t = entry.describe()
        tensors.append(t)
        groups.setdefault(t["layer"], []).append(t)
    config, block = _settings(model)
    if model.format == "GGUF" and "token_embd.weight" in records:
        config["tied"] = None if "output.weight" not in records else False
    layers = [block(i, groups.get(i, [])) for i in range(model.layers)]
    for row in layers:
        source = row["kv_source"]
        if source is not None and not {"key", "value"}.issubset(layers[source]["roles"]):
            row["kv_source"] = None
    tensors.sort(key=lambda t: t["name"])
    view = {
        "schema": 1,
        "id": model.id,
        "arch": model.arch,
        "format": model.format,
        "width": model.width,
        "depth": model.layers,
        "config": config,
        "order": "inner-first" if model.format == "GGUF" else "outer-first",
        "layers": layers,
        "extra": [
            block(i, groups[i])
            for i in sorted(k for k in groups if k is not None and k >= model.layers)
        ],
        "tensors": tensors,
        "bytes": sum(t.size for t in records.values()),
        "elements": sum(math.prod(t.shape) for t in records.values()),
        # Equal structure can support a qualified comparison across quantizations.
        # The file revision and storage layout remain separate, stricter checks.
        "topology": digest(
            [
                model.arch,
                model.format,
                model.width,
                config,
                [{k: v for k, v in b.items() if k != "bytes"} for b in layers],
                [[t["name"], t["shape"]] for t in tensors],
            ]
        ),
        "vocabulary": _vocabulary(model),
        "layout": digest([model.arch, config, tensors, layers]),
        "revision": stamp,
    }
    if digest(model.signature()) != stamp:
        raise ValueError("Checkpoint changed during inspection")
    return records, view


def structure(model: Model):
    """Return a read-only JSON-compatible view. Callers must not mutate it."""
    return _inventory(model, digest(model.signature()))[1]


def window(model: Model, name: str, *, row=0, column=0, plane=0, rows=8, columns=16, revision=None):
    """Read a small rectangle in storage order, flattening outer axes into planes."""
    current = digest(model.signature())
    if revision is not None and current != revision:
        raise ValueError("This checkpoint changed. Refresh its structure first")
    records, layout = _inventory(model, current)
    entry = records.get(name)
    if entry is None or not entry.shape or not math.prod(entry.shape):
        raise ValueError("Choose a stored, non-empty tensor")
    if not all(type(v) is int for v in (row, column, plane, rows, columns)) or not (
        1 <= rows <= 32 and 1 <= columns <= 64
    ):
        raise ValueError("Use an integer window up to 32 rows by 64 columns")
    nx, *outer = entry.shape if entry.kind is not None else entry.shape[::-1]
    ny, nz = (outer[0], math.prod(outer[1:])) if outer else (1, 1)
    if not (0 <= column < nx and 0 <= row < ny and 0 <= plane < nz):
        raise ValueError("Requested position is outside this tensor")
    end = min(nx, column + columns)
    if entry.kind is not None:
        block, size = gguf.GGML_QUANT_SIZES[entry.kind]
    else:
        if entry.dtype not in NUMPY_TYPES:
            raise ValueError("This tensor's data type has no numeric preview")
        block, size = 1, np.dtype(NUMPY_TYPES[entry.dtype]).itemsize
    if (nx * ny * nz // block) * size != entry.size:
        raise ValueError("Tensor storage length mismatch")
    left, right = column // block, (end + block - 1) // block
    length = (right - left) * size
    values = []
    with entry.file.open("rb") as f:
        for y in range(row, min(ny, row + rows)):
            start = ((plane * ny + y) * (nx // block) + left) * size
            if start + length > entry.size:
                raise ValueError("Invalid tensor extent")
            f.seek(entry.offset + start)
            data = f.read(length)
            if len(data) != length:
                raise ValueError("Incomplete tensor data")
            if entry.kind is not None:
                try:
                    flat = gguf.quants.dequantize(
                        np.frombuffer(data, dtype=np.uint8), gguf.GGMLQuantizationType(entry.kind)
                    ).reshape(-1)
                except (NotImplementedError, ValueError, KeyError) as exc:
                    raise ValueError("No numeric preview is available for this quantization") from exc
            else:
                flat = np.frombuffer(data, dtype=NUMPY_TYPES[entry.dtype])
                if entry.dtype == "BF16":
                    flat = (flat.astype("<u4") << 16).view("<f4")
            flat = flat[column - left * block : end - left * block]
            if flat.size != end - column or not np.isfinite(flat).all():
                raise ValueError("Invalid numeric preview")
            values.append(flat.tolist())
    if digest(model.signature()) != current:
        raise ValueError("Checkpoint changed during inspection")
    return {
        "name": name,
        "dtype": entry.dtype,
        "row": row,
        "column": column,
        "plane": plane,
        "height": ny,
        "width": nx,
        "planes": nz,
        "values": values,
        "layout": layout["layout"],
    }
