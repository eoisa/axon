"""GGUF inference and rank-one weight projections, without materializing dense models."""

import ctypes as c
from pathlib import Path

import gguf
import numpy as np

from . import paths
from .catalog import Model, index

P, INT, S, F = c.c_void_p, c.c_int, c.c_char_p, c.c_float


def _bridge():
    lib = c.CDLL(str(paths.BRIDGE))

    def bind(name, result, *args):
        fun = getattr(lib, "ax_" + name)
        fun.argtypes = args
        fun.restype = result

    bind("open", P, S, INT, INT, P)
    bind("close", None, P)
    bind("prompt", INT, P, S, P, INT)
    bind("encode", INT, P, S, INT, P, INT, INT)
    bind("decode", INT, P, P, INT, P, INT)
    bind("end", INT, P, INT)
    bind("forward", INT, P, P, INT, P, P, INT)
    bind("attach", INT, P, S, F)
    bind("rows", INT, P, c.c_size_t, INT, INT, INT, INT, P, P)
    return lib


def projections(model, lib, directions, scope):
    for file in model.files:
        _, tensors = index(file)
        for layer, direction in directions.items():
            d = np.ascontiguousarray(direction, dtype=np.float32)
            if d.shape != (model.width,) or not np.isfinite(d).all():
                raise ValueError("Invalid projection vector")
            found = False
            names = ["ffn_down", "ffn_down_exps", "ffn_down_shexp"]
            if scope == "both":
                names += ["attn_output", "ssm_out"]
            for stem in names:
                name = f"blk.{layer}.{stem}.weight"
                if name not in tensors:
                    continue
                t = tensors[name]
                cols, rows, *rest = t.shape
                if rows != model.width or len(rest) > 1:
                    raise ValueError(f"Incompatible projection shape for {name}")
                experts = rest[0] if rest else 1
                raw = np.memmap(file, dtype=np.uint8, mode="r", offset=t.offset, shape=(t.size,))
                a = np.empty((experts, 1, cols), dtype=np.float32)
                result = lib.ax_rows(
                    raw.ctypes.data, t.size, t.kind, cols, rows, experts, d.ctypes.data, a.ctypes.data
                )
                del raw
                if result or not np.isfinite(a).all():
                    raise ValueError(f"Cannot dequantize {name} with type {t.kind} (code {result})")
                b = np.broadcast_to(-d[None, :, None], (experts, rows, 1)).copy()
                if not rest:
                    a, b = a[0], b[0]
                found = True
                yield name, a, b
            if len(model.files) == 1 and not found:
                raise ValueError(f"No editable output weights in layer {layer}")


def write_adapter(model, lib, directions, scope, destination, strength):
    writer = gguf.GGUFWriter(destination, model.arch)
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", 1.0)
    writer.add_name("Axon • " + model.name)
    covered = set()
    for name, a, b in projections(model, lib, directions, scope):
        covered.add(int(name.split(".")[1]))
        writer.add_tensor(name + ".lora_a", a.astype(np.float16))
        writer.add_tensor(name + ".lora_b", (strength * b).astype(np.float16))
    if covered != set(directions):
        raise ValueError("The selected model lacks editable feed-forward outputs")
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


class GGEngine:
    artifact = "adapter.gguf"

    def __init__(self, model: Model, device="auto"):
        self.model = model
        self.lib = _bridge()
        dims = np.zeros(4, dtype=np.int32)
        self.ffn = model.arch == "qwen4exp"
        self.handle = self.lib.ax_open(bytes(model.file), device != "cpu", self.ffn, dims.ctypes.data)
        if not self.handle:
            raise ValueError(
                "llama.cpp could not load this file. Check its shards, quantization and free memory"
            )
        self.layers, self.width, self.vocab, self.ctx = map(int, dims)
        if self.layers != model.layers or self.width != model.width:
            self.close()
            raise ValueError(f"Native layer shape {dims[:2]} disagrees with GGUF metadata")
        self.device = "llama.cpp • " + ("CPU" if device == "cpu" else "GPU auto")
        self.capture_site = "feed-forward output" if self.ffn else "residual stream"
        self.cache = {}

    def close(self):
        if self.handle:
            self.lib.ax_close(self.handle)
            self.handle = None

    def encode(self, text, special=False):
        data = text.encode("utf8")
        ids = np.empty(max(512, len(data) + 32), dtype=np.int32)
        n = self.lib.ax_encode(self.handle, data, len(data), ids.ctypes.data, len(ids), special)
        if n < 1:
            raise ValueError("The tokenizer could not encode this text")
        return ids[:n]

    def render(self, prompt):
        if self.model.arch in {"qwen35", "qwen35moe", "qwen4exp", "qwen3", "qwen3moe"}:
            suffix = "<think></think>" if self.ffn else "<think>\n\n</think>\n\n"
            return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n" + suffix
        buf = c.create_string_buffer(65536)
        n = self.lib.ax_prompt(self.handle, prompt.encode(), buf, len(buf))
        if n <= 0 or n >= len(buf):
            raise ValueError("This GGUF chat template is not supported. Use an instruct checkpoint")
        return buf.raw[:n].decode()

    def tokens(self, prompt):
        if prompt not in self.cache:
            ids = self.encode(self.render(prompt), True)
            if len(ids) > min(self.ctx - 256, 512):
                raise ValueError("Shorten the prompt to fit the 512-token evaluation window")
            self.cache[prompt] = ids
        return self.cache[prompt]

    def step(self, ids, hidden=None, reset=True):
        logits = np.empty(self.vocab, dtype=np.float32)
        result = self.lib.ax_forward(
            self.handle,
            ids.ctypes.data,
            len(ids),
            logits.ctypes.data,
            hidden.ctypes.data if hidden is not None else None,
            reset,
        )
        if result or not np.isfinite(logits).all():
            raise ValueError(
                f"Invalid native forward pass (code {result}). Try less strength or CPU mode"
            )
        return logits

    def capture(self, prompt):
        hidden = np.full((self.layers, self.width), np.nan, dtype=np.float32)
        self.step(self.tokens(prompt), hidden)
        # Some graphs alias their last residual as the final output.
        if not np.isfinite(hidden[:-1]).all():
            missing = np.where(~np.isfinite(hidden[:-1]).all(axis=1))[0]
            raise ValueError(f"This graph did not expose the expected layer outputs {missing.tolist()}")
        return hidden[:-1]

    def logits(self, prompt):
        return self.step(self.tokens(prompt))

    def generate(self, prompt, limit, check=lambda: None):
        return self.respond(prompt, limit, check)[1]

    def respond(self, prompt, limit, check=lambda: None):
        first = logits = self.logits(prompt)
        result = []
        for i in range(limit):
            check()
            token = int(logits.argmax())
            if self.lib.ax_end(self.handle, token):
                break
            result.append(token)
            if i + 1 < limit:
                logits = self.step(np.array([token], dtype=np.int32), reset=False)
        if not result:
            return first, "", False
        ids = np.array(result, dtype=np.int32)
        buf = c.create_string_buffer(len(ids) * 512 + 16)
        n = self.lib.ax_decode(self.handle, ids.ctypes.data, len(ids), buf, len(buf))
        if n < 0:
            raise ValueError("Unable to decode the generated tokens")
        return first, buf.raw[:n].decode("utf8", errors="replace").strip(), len(result) == limit

    def write(self, directions, scope, directory: Path, strength=1.0):
        directory.mkdir(parents=True, exist_ok=True)
        write_adapter(self.model, self.lib, directions, scope, directory / self.artifact, strength)

    def attach(self, directory: Path | None, scale=1.0):
        file = bytes(directory / self.artifact) if directory else None
        if self.lib.ax_attach(self.handle, file, scale):
            raise ValueError("The native runtime rejected the adapter")
