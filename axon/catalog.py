"""Read local model metadata without loading weights or importing model code."""

import hashlib
import importlib.util
import json
import math
import mmap
import platform
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import gguf
import psutil

from . import paths

GGUF_ARCH = {
    "llama",
    "qwen2",
    "qwen2moe",
    "qwen3",
    "qwen3moe",
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    "mistral3",
    "gemma2",
    "gemma3",
    "gemma4",
    "phi3",
}
HF_ARCH = {
    "gemma3_text",
    "olmo2",
    "smollm3",
    "granite",
    "llama",
    "qwen2",
    "qwen3",
    "mistral",
    "gemma",
    "gemma2",
    "phi3",
}
HF_FILES = {
    "config.json",
    "generation_config.json",
    "hf_quant_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "added_tokens.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
}
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Tensor(NamedTuple):
    shape: tuple[int, ...]
    kind: int
    offset: int
    size: int
    record: int


@lru_cache(maxsize=32)
def _index(file: Path, size: int, modified: int):
    # Skip vocabulary and merge arrays without constructing a Python object per token.
    with file.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        pos = 0

        def read(fmt):
            nonlocal pos
            result = struct.unpack_from("<" + fmt, buf, pos)
            pos += struct.calcsize("<" + fmt)
            return result[0] if len(result) == 1 else result

        def string():
            nonlocal pos
            length = read("Q")
            if length > 16_777_216 or pos + length > size:
                raise ValueError("Invalid GGUF string")
            pos += length
            return buf[pos - length : pos].decode("utf8", "replace")

        magic, version, nt, nk = read("4sIQQ")
        if magic != b"GGUF" or version not in (2, 3) or nt > 1_000_000 or nk > 100_000:
            raise ValueError("Expected a complete GGUF v2 or v3 model")
        meta = {}
        vocab = None
        for _ in range(nk):
            key, kind = string(), read("I")
            if kind == 8:
                meta[key] = string()
            elif kind == 9:
                elem, n = read("IQ")
                if n > 100_000_000:
                    raise ValueError("Invalid metadata array")
                if elem == 8:
                    beginning = pos
                    for _ in range(n):
                        length = read("Q")
                        pos += length
                        if pos > size:
                            raise ValueError("Truncated vocabulary")
                    if key == "tokenizer.ggml.tokens" and n:
                        # Hash length-prefixed pieces in ID order without retaining any text.
                        vocab = hashlib.sha256(memoryview(buf)[beginning:pos]).hexdigest()
                elif (
                    n <= 2048
                    and elem in (0, 1, 2, 3, 4, 5, 7, 10, 11)
                    and key.endswith(
                        (
                            ".attention.sliding_window_pattern",
                            ".attention.head_count",
                            ".attention.head_count_kv",
                            ".feed_forward_length",
                        )
                    )
                ):
                    # Per-layer architecture metadata. Never materialize tokenizer arrays.
                    meta[key] = tuple(read(SCALAR[elem]) for _ in range(n))
                else:
                    pos += n * struct.calcsize("<" + SCALAR[elem])
            else:
                meta[key] = read(SCALAR[kind])
        # An internal field is assigned after all file-provided metadata.
        meta["_axon_vocab"] = vocab
        entries = {}
        for _ in range(nt):
            key, nd = string(), read("I")
            if not 1 <= nd <= 4:
                raise ValueError("Invalid tensor rank")
            shape = tuple(read("Q") for _ in range(nd))
            kind, offset = read("IQ")
            block, bs = gguf.GGML_QUANT_SIZES[kind]
            if not math.prod(shape) or shape[0] % block:
                raise ValueError(f"Invalid GGUF block in {key}")
            if key in entries:
                raise ValueError("Duplicate tensor name")
            entries[key] = Tensor(shape, kind, offset, math.prod(shape) // block * bs, pos - 12)
        align = int(meta.get("general.alignment", 32))
        if not 1 <= align <= 65536:
            raise ValueError("Invalid GGUF alignment")
        start = (pos + align - 1) // align * align
        tensors = {}
        for key, t in entries.items():
            if start + t.offset + t.size > size:
                raise ValueError(f"Truncated model at {key}")
            tensors[key] = t._replace(offset=start + t.offset)
        return meta, tensors


def index(file: Path):
    stat = file.stat()
    try:
        return _index(file, stat.st_size, stat.st_mtime_ns)
    except (struct.error, KeyError, OverflowError, TypeError) as exc:
        raise ValueError(f"Unsupported or incomplete GGUF metadata ({exc})") from exc


def shards(file: Path):
    match = SHARD.search(file.name)
    if not match:
        return [file]
    count = int(match[2])
    if not 1 <= count <= 512 or int(match[1]) != 1:
        raise ValueError("Choose the first shard of a complete GGUF model")
    return [
        file.with_name(file.name[: match.start()] + f"-{i:05d}-of-{count:05d}.gguf")
        for i in range(1, count + 1)
    ]


@dataclass(frozen=True)
class Model:
    file: Path
    files: tuple[Path, ...]
    name: str
    arch: str
    layers: int
    width: int
    quant: str
    format: str
    size: int
    reason: str = ""
    trace_reason: str = ""

    @property
    def traceable(self):
        return not self.trace_reason

    @property
    def id(self):
        return hashlib.sha256(bytes(self.file)).hexdigest()[:16]

    def public(self):
        return {
            "id": self.id,
            "name": self.name,
            "arch": self.arch,
            "layers": self.layers,
            "width": self.width,
            "quant": self.quant,
            "format": self.format,
            "bytes": self.size,
            "shards": len(self.files)
            if self.format == "GGUF"
            else sum(p.suffix == ".safetensors" for p in self.files),
            "source": self.file.name,
            "reason": self.reason,
            "ready": not self.reason,
            "traceable": self.traceable,
            "trace_reason": self.trace_reason,
            "estimated_memory": int(self.size * 1.12 + 1.5 * 1024**3),
        }

    def signature(self):
        return [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in self.files]


def inspect(file: Path):
    try:
        return _inspect(file)
    except (TypeError, KeyError, AttributeError, OverflowError, struct.error) as exc:
        raise ValueError(f"Invalid model metadata in {file.name}") from exc


def text_settings(config):
    """Use a nested language configuration for structure only, never for model loading."""
    section = config.get("text_config")
    if isinstance(section, dict):
        return {**config, **section}
    return config


def _inspect(file: Path):
    file = file.expanduser().resolve()
    if not file.exists():
        raise ValueError("Model path does not exist")
    reason = ""
    probe = False
    if file.is_dir():
        config = file / "config.json"
        if not config.is_file():
            raise ValueError("Choose a Transformers directory with config.json or a single GGUF file")
        cfg = json.loads(config.read_text())
        weights = sorted(
            p
            for p in file.glob("model*.safetensors")
            if re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", p.name)
        )
        if (file / "model.safetensors.index.json").exists():
            mapping = json.loads((file / "model.safetensors.index.json").read_text())["weight_map"]
            if not weights or not mapping or set(mapping.values()) != {p.name for p in weights}:
                raise ValueError("Missing or invalid safetensors shard")
        elif not weights:
            raise ValueError("This directory has no model safetensors")
        elif len(weights) > 1 or weights[0].name != "model.safetensors":
            raise ValueError("Sharded safetensors need model.safetensors.index.json")
        if (
            not (file / "tokenizer.json").exists()
            and not (file / "tokenizer.model").exists()
            and not (file / "vocab.json").exists()
        ):
            reason = "This directory has no tokenizer. Weight inspection is available"
        # Never copy unrelated files from a user's local checkpoint directory into exports.
        support = [file / name for name in HF_FILES | {"axon-source.json"} if (file / name).is_file()]
        files = tuple(sorted(weights + support))
        name = cfg.get("_name_or_path") or file.name
        source = file / "axon-source.json"
        if source.is_file():
            name = json.loads(source.read_text())["repo"].split("/")[-1]
        arch = cfg["model_type"]
        text = text_settings(cfg)
        depth = int(text.get("num_hidden_layers", text.get("n_layer", text.get("n_layers", 0))))
        width = int(text.get("hidden_size", text.get("n_embd", text.get("d_model", 0))))
        fmt = "Transformers"
        quant = (
            str(cfg.get("dtype", cfg.get("torch_dtype", "float")))
            .replace("bfloat16", "BF16")
            .replace("float16", "FP16")
        )
        packed = cfg.get("quantization") or cfg.get("quantization_config")
        if packed or (file / "hf_quant_config.json").is_file():
            bits = packed.get("bits") if isinstance(packed, dict) else None
            quant = f"{bits}-bit" if type(bits) is int and 0 < bits <= 16 else "Quantized"
            reason = "Quantized Transformers weights support inspection only. Use unquantized safetensors for inference"
        if not reason:
            if cfg.get("text_config") or cfg.get("is_encoder_decoder"):
                reason = "This configuration supports weight inspection only"
            elif not importlib.util.find_spec("transformers") or not importlib.util.find_spec("torch"):
                reason = "Install the Transformers extra with uv sync --extra transformers"
            elif arch not in HF_ARCH:
                reason = f"Transformers architecture {arch} is not supported for editing"
                # Let installed Transformers and the observed decoder decide if a
                # standard causal LM can be traced. Never run custom checkpoint code.
                probe = arch in {"gpt2", "gpt_neox", "opt", "bloom", "falcon"} or any(
                    isinstance(name, str) and name.endswith(("ForCausalLM", "LMHeadModel"))
                    for name in cfg.get("architectures") or []
                )
    else:
        if file.suffix.lower() != ".gguf":
            raise ValueError("Choose a GGUF file or a Transformers model directory")
        files = tuple(shards(file))
        if any(not p.is_file() for p in files):
            raise ValueError("Missing a GGUF shard. Keep all parts in the same folder")
        meta, tensors = index(file)
        if meta.get("general.type", "model") != "model" or not tensors:
            raise ValueError("This is not a base model")
        if meta.get("split.count", 1) != len(files):
            raise ValueError("The GGUF shard count does not match its filename")
        all_names = set(tensors)
        for i, p in enumerate(files[1:], 1):
            other, more = index(p)
            if (
                set(more) & all_names
                or other.get("general.architecture", meta["general.architecture"])
                != meta["general.architecture"]
            ):
                raise ValueError("Conflicting GGUF shards")
            all_names.update(more)
            if other.get("split.no") != i or other.get("split.count") != len(files):
                raise ValueError("Unexpected GGUF shard order")
        if meta.get("split.no", 0) != 0 or meta.get("split.tensors.count", len(all_names)) != len(
            all_names
        ):
            raise ValueError("Incomplete GGUF tensor set")
        arch = meta["general.architecture"]
        depth = meta[arch + ".block_count"] - meta.get(arch + ".nextn_predict_layers", 0)
        width = meta[arch + ".embedding_length"]
        name = meta.get("general.name") or file.stem
        if name.startswith("qwen2.5-"):
            name = name.replace("qwen2.5-0.5b-instruct", "Qwen2.5 0.5B Instruct")
        fmt = "GGUF"
        # The file-level quantization enum can be newer than the reader even
        # when every tensor's storage type and block size is known.
        try:
            quant = gguf.LlamaFileType(meta.get("general.file_type", 0)).name
            quant = quant.replace("MOSTLY_", "").replace("ALL_", "")
        except ValueError:
            quant = "Mixed / unknown"
        custom = re.search(r"(UD-[^-]+)", file.stem)
        if custom:
            quant = custom[1]
        if arch not in GGUF_ARCH:
            reason = f"GGUF architecture {arch} is not supported for editing"
        elif arch == "gemma4" and (
            meta.get("gemma4.expert_count", 0)
            or not meta.get("tokenizer.ggml.add_bos_token", True)
            or not all(
                token in meta.get("tokenizer.chat_template", "")
                for token in ("<|turn>", "<turn|>", "<|channel>", "<channel|>")
            )
        ):
            reason = "Choose a dense Gemma 4 instruct GGUF with the standard text template"
        elif not any(
            name.endswith((".ffn_down.weight", ".ffn_down_exps.weight")) for name in all_names
        ):
            reason = "This file does not contain editable feed-forward weights"
        elif not paths.BRIDGE.is_file():
            reason = "Run the native setup to enable GGUF editing"
        # Additional causal text decoders can be probed without granting
        # access to the editor. llama.cpp still checks model support at load.
        if (
            reason
            and arch != "gemma4"
            and paths.BRIDGE.is_file()
            and meta.get("tokenizer.ggml.model")
            and "token_embd.weight" in all_names
            and meta.get(arch + ".attention.causal", True)
            and any(t.startswith("blk.0.") for t in all_names)
        ):
            probe = True
    size = sum(p.stat().st_size for p in files)
    if not isinstance(arch, str) or not arch or type(depth) is not int or type(width) is not int:
        raise ValueError("Invalid decoder metadata")
    trace_reason = "" if probe else reason
    if not 1 <= depth <= 2048 or not 1 <= width <= 1_000_000:
        reason = trace_reason = "Invalid layer count or width"
    elif size * 1.12 + 1.5 * 1024**3 > psutil.virtual_memory().total:
        reason = trace_reason = "Estimated model memory exceeds this computer's RAM"
    elif not reason and depth < 3:
        reason = "Editing requires at least three decoder layers"
    return Model(file, files, str(name), arch, depth, width, quant, fmt, size, reason, trace_reason)


def catalog():
    found = {}
    roots = [paths.MODELS]
    candidates = []
    parent = paths.ROOT.parent
    manifest = parent / "models.json"
    if paths.HOME == paths.ROOT / ".axon" and manifest.is_file():
        try:
            for entry in json.loads(manifest.read_text()):
                file = (parent / entry["path"]).resolve()
                if (
                    file.is_relative_to(parent)
                    and file.suffix.lower() == ".gguf"
                    and not file.name.lower().startswith("mmproj")
                ):
                    candidates.append(file)
        except (OSError, ValueError, TypeError, KeyError):
            pass
    for root in roots:
        candidates.extend(
            p
            for p in root.rglob("*.gguf")
            if not p.name.lower().startswith("mmproj")
            and (not (m := SHARD.search(p.name)) or int(m[1]) == 1)
        )
        candidates.extend(p.parent for p in root.rglob("config.json"))
    for entry in (paths.HOME / "links").glob("*.json"):
        try:
            candidates.append(Path(json.loads(entry.read_text())["path"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for p in candidates:
        try:
            item = inspect(p)
            found[item.id] = item
        except (ValueError, KeyError, OSError):
            continue
    return sorted(found.values(), key=lambda m: (bool(m.reason), m.size, m.name))


def register(file: Path):
    model = inspect(file)
    paths.write_json(paths.HOME / "links" / (model.id + ".json"), {"path": str(model.file)})
    return model


def lookup(model_id: str):
    for model in catalog():
        if model.id == model_id:
            return model
    raise ValueError("Model unavailable. Check the original file and register it again")


def system_info():
    import subprocess

    from . import runtimes

    chip = platform.machine()
    if platform.system() == "Darwin":
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem = psutil.virtual_memory()
    return {
        "chip": chip,
        "ram": mem.total,
        "available": mem.available,
        "native": paths.BRIDGE.is_file(),
        "gguf_cpu": bool(runtimes.native_flags() & 1),
        "gguf_cuda": bool(runtimes.native_flags() & 4),
        "torch_cuda": runtimes.torch_cuda_available(),
        "mlx": runtimes.mlx_available(),
        "mlx_families": sorted(runtimes.MLX_FAMILIES),
        "observer": (paths.RUNTIME / "observe.so").is_file(),
        "retained": (paths.RUNTIME / "observer-fast.so").is_file(),
        "transformers": bool(
            importlib.util.find_spec("transformers") and importlib.util.find_spec("torch")
        ),
        "platform": platform.system(),
    }
