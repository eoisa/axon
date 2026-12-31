"""GGUF inference and low-rank weight projections without materializing dense models."""

import ctypes as c
import os
from collections import OrderedDict
from pathlib import Path

import gguf
import numpy as np

from . import paths
from .basis import basis_rows, scales
from .catalog import Model, index

P, INT, S, F = c.c_void_p, c.c_int, c.c_char_p, c.c_float


def _bridge(library=None):
    lib = c.CDLL(str(library or paths.BRIDGE))

    def bind(name, result, *args):
        fun = getattr(lib, "ax_" + name)
        fun.argtypes = args
        fun.restype = result

    if hasattr(lib, "ax_runtime"):
        bind("runtime", INT, S)
        root = Path(library or paths.BRIDGE).parent / "llama-b13810"
        lib.ax_devices = lib.ax_runtime(bytes(root))
        if not lib.ax_devices & 1:
            raise ValueError(
                "No compatible GGUF CPU backend. Reinstall the native runtime with ./setup.sh"
            )
    elif os.uname().sysname == "Linux":
        raise ValueError("Run ./setup.sh to enable Linux backend discovery")
    bind("open", P, S, INT, INT, P)
    bind("close", None, P)
    if hasattr(lib, "ax_context"):
        bind("context", INT, P, INT)
        bind("dialog", INT, P, P, P, INT, P, INT)
    if hasattr(lib, "ax_threads"):
        bind("threads", INT, P, INT)
    bind("prompt", INT, P, S, P, INT)
    bind("encode", INT, P, S, INT, P, INT, INT)
    bind("decode", INT, P, P, INT, P, INT)
    bind("end", INT, P, INT)
    bind("forward", INT, P, P, INT, P, P, INT)
    bind("attach", INT, P, S, F)
    bind("rows", INT, P, c.c_size_t, INT, INT, INT, INT, P, P)
    if hasattr(lib, "ax_rows_k"):
        bind("rows_k", INT, P, c.c_size_t, INT, INT, INT, INT, INT, P, P)
        bind("site", INT, P, INT)
    if hasattr(lib, "ax_pair"):
        bind("pair", INT, P, P, INT, P, P, P)
    return lib


class ProjectionCache:
    """Keep only A factors. A change to strengths or spans need not read GB again."""

    def __init__(self, budget=192 << 20):
        self.budget = budget
        self.used = 0
        self.data = OrderedDict()

    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)
            return self.data[key]

    def put(self, key, value):
        if value.nbytes > self.budget:
            return
        while self.used + value.nbytes > self.budget:
            self.used -= self.data.popitem(last=False)[1].nbytes
        self.data[key] = value
        self.used += value.nbytes


def projections(model, lib, directions, scope, cache=None):
    for file in model.files:
        _, tensors = index(file)
        for layer, direction in directions.items():
            found = False
            names = ["ffn_down", "ffn_down_exps", "ffn_down_shexp"]
            if scope == "both":
                names += ["attn_output", "ssm_out"]
            for stem in names:
                name = f"blk.{layer}.{stem}.weight"
                if name not in tensors:
                    continue
                d = basis_rows(direction, model.width, ffn=stem.startswith("ffn"))
                rank = len(d)
                t = tensors[name]
                cols, rows, *rest = t.shape
                if rows != model.width or len(rest) > 1:
                    raise ValueError(f"Incompatible projection shape for {name}")
                experts = rest[0] if rest else 1
                key = (file, name, d.tobytes())
                a = cache.get(key) if cache else None
                if a is None:
                    raw = np.memmap(file, dtype=np.uint8, mode="r", offset=t.offset, shape=(t.size,))
                    a = np.empty((experts, rank, cols), dtype=np.float32)
                    args = raw.ctypes.data, t.size, t.kind, cols, rows, experts
                    if rank == 1:
                        result = lib.ax_rows(*args, d.ctypes.data, a.ctypes.data)
                    elif hasattr(lib, "ax_rows_k"):
                        result = lib.ax_rows_k(*args, rank, d.ctypes.data, a.ctypes.data)
                    else:
                        raise ValueError("Rebuild the GGUF engine to use multi-direction adapters")
                    del raw
                    if result or not np.isfinite(a).all():
                        raise ValueError(f"Cannot dequantize {name} with type {t.kind} (code {result})")
                    if cache:
                        cache.put(key, a)
                b = np.broadcast_to(-d.T, (experts, rows, rank)).copy()
                if not rest:
                    a, b = a[0], b[0]
                found = True
                yield name, a, b
            if len(model.files) == 1 and not found:
                raise ValueError(f"No editable output weights in layer {layer}")


def write_adapter(model, lib, directions, scope, destination, strength, cache=None):
    gains = scales(directions, model.width, strength)
    writer = gguf.GGUFWriter(destination, model.arch)
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(len(gains)))
    writer.add_name("Axon • " + model.name)
    covered = set()
    for name, a, b in projections(model, lib, directions, scope, cache):
        covered.add(int(name.split(".")[1]))
        a = a.astype(np.float16)
        b = (gains * b).astype(np.float16)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Adapter overflow in {name}")
        writer.add_tensor(name + ".lora_a", a)
        writer.add_tensor(name + ".lora_b", b)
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

    def __init__(self, model: Model, device="auto", *, library=None, context=None):
        self.model = model
        self.lib = _bridge(library) if library is not None else _bridge()
        dims = np.zeros(4, dtype=np.int32)
        self.ffn = model.arch == "qwen4exp"
        devices = getattr(self.lib, "ax_devices", 3)
        if device == "cuda" and not devices & 4:
            raise ValueError(
                "No visible CUDA device in llama.cpp. Check the NVIDIA driver and CUDA bundle"
            )
        offload = 2 if device == "cuda" else int(device != "cpu" and bool(devices & 2))
        self.handle = self.lib.ax_open(bytes(model.file), offload, self.ffn, dims.ctypes.data)
        if not self.handle:
            raise ValueError(
                "llama.cpp could not load this file. Check its shards, quantization and free memory"
            )
        self.layers, self.width, self.vocab, self.ctx = map(int, dims)
        if context is not None:
            if not hasattr(self.lib, "ax_context"):
                self.close()
                raise ValueError("Rebuild the GGUF engine to use chat")
            self.ctx = self.lib.ax_context(self.handle, context)
            if self.ctx <= 0:
                self.close()
                raise ValueError("Could not allocate this context. Choose a smaller window")
        if self.layers != model.layers or self.width != model.width:
            self.close()
            raise ValueError(f"Native layer shape {dims[:2]} disagrees with GGUF metadata")
        self.device = "llama.cpp • " + ("CPU", "GPU auto", "CUDA")[offload]
        if setting := os.getenv("AXON_THREADS"):
            if not (
                setting.isascii()
                and setting.isdigit()
                and len(setting) <= 3
                and 1 <= int(setting) <= 128
            ):
                self.close()
                raise ValueError("Set AXON_THREADS to an integer from 1 to 128")
            if not hasattr(self.lib, "ax_threads") or self.lib.ax_threads(self.handle, int(setting)):
                self.close()
                raise ValueError("Run ./setup.sh to enable explicit thread counts")
            self.device += f" • {int(setting)} CPU threads"
        self.capture_site = "feed-forward output" if self.ffn else "residual stream"
        self.cache = {}
        self.projections = ProjectionCache()
        self.mode = "classic"
        self.modes = ("direct",)
        meta = index(model.file)[0]
        self.multistream = meta.get(f"{model.arch}.hyper_connection.count", 1) > 1
        template = meta.get("tokenizer.chat_template", "")
        self.raw_prompt = False
        self.has_template = bool(template) or model.arch in {
            "qwen35",
            "qwen35moe",
            "qwen4exp",
            "qwen3",
            "qwen3moe",
        }
        self.effort_header = "Reasoning effort is set to " in template and "<|im_start|>" in template
        self.channel_start = None
        if model.arch == "gemma4":
            try:
                # The native C formatter does not know Gemma 4's delimiters. Require
                # each control to be one special token after the automatic BOS.
                controls = ("<|turn>", "<turn|>", "<|channel>", "<channel|>")
                thinking = "<|think|>" in template
                if thinking:
                    controls += ("<|think|>",)
                pairs = [self.encode(t, True).tolist() for t in controls]
                if (
                    not all(
                        len(pair) == 2 and pair[0] == meta["tokenizer.ggml.bos_token_id"]
                        for pair in pairs
                    )
                    or len({pair[1] for pair in pairs}) != len(controls)
                    or not self.lib.ax_end(self.handle, pairs[1][1])
                ):
                    raise ValueError("This Gemma 4 tokenizer does not expose standard text controls")
                self.channel_start = pairs[2][1]
                if thinking:
                    self.modes += ("thinking",)
            except Exception:
                self.close()
                raise
        elif self.effort_header or (
            "enable_thinking" in template and model.arch in {"qwen35", "qwen35moe", "qwen3", "qwen3moe"}
        ):
            self.modes += ("thinking",)

    def configure(self, site=None):
        if site is None:
            site = "next mixer" if self.multistream else "residual stream"
        sites = ("residual stream", "feed-forward output", "FFN mixer", "next mixer", "stream mean")
        if not hasattr(self.lib, "ax_site"):
            raise ValueError("Rebuild the GGUF engine to use adaptive capture")
        if site not in sites or self.lib.ax_site(self.handle, sites.index(site)):
            raise ValueError("Invalid capture site")
        self.capture_site = site
        self.set_mode("direct")

    def set_mode(self, mode):
        if mode not in self.modes:
            raise ValueError("Unsupported reasoning mode")
        if self.mode != mode:
            self.cache.clear()
            self.mode = mode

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

    def decode(self, result):
        if not result:
            return ""
        ids = np.asarray(result, dtype=np.int32)
        buf = c.create_string_buffer(len(ids) * 512 + 16)
        n = self.lib.ax_decode(self.handle, ids.ctypes.data, len(ids), buf, len(buf))
        if n < 0:
            raise ValueError("Could not decode the generated text")
        return buf.raw[:n].decode("utf8", errors="replace")

    def render(self, prompt):
        if self.model.arch == "gemma4":
            thinking = self.mode == "thinking"
            prefix = "<|turn>system\n<|think|>\n<turn|>\n" if thinking else ""
            return prefix + "<|turn>user\n" + prompt.strip() + "<turn|>\n<|turn>model\n"
        if self.mode != "classic" and self.effort_header:
            effort = "high" if self.mode == "thinking" else "off"
            prefix = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
            ending = "<think>" if self.mode == "thinking" else "<think></think>"
            return (
                prefix + "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n" + ending
            )
        if self.model.arch in {"qwen35", "qwen35moe", "qwen4exp", "qwen3", "qwen3moe"}:
            suffix = "<think></think>" if self.ffn else "<think>\n\n</think>\n\n"
            if self.mode == "thinking":
                suffix = "<think>\n" if self.model.arch in {"qwen35", "qwen35moe"} else ""
            return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n" + suffix
        buf = c.create_string_buffer(65536)
        n = self.lib.ax_prompt(self.handle, prompt.encode(), buf, len(buf))
        if n <= 0 or n >= len(buf):
            raise ValueError("This GGUF chat template is not supported. Use an instruct checkpoint")
        return buf.raw[:n].decode()

    def tokens(self, prompt):
        if prompt not in self.cache:
            ids = self.encode(prompt if self.raw_prompt else self.render(prompt), True)
            if len(ids) > min(self.ctx if self.raw_prompt else self.ctx - 256, 512):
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

    def capture_stages(self, prompt):
        if not self.multistream:
            return self.capture(prompt)[:, None, :]
        if not hasattr(self.lib, "ax_pair"):
            raise ValueError("Rebuild the GGUF engine to capture both residual mixers")
        ids = self.tokens(prompt)
        logits = np.empty(self.vocab, dtype=np.float32)
        pair = np.full((2, self.layers, self.width), np.nan, dtype=np.float32)
        result = self.lib.ax_pair(
            self.handle,
            ids.ctypes.data,
            len(ids),
            logits.ctypes.data,
            pair[0].ctypes.data,
            pair[1].ctypes.data,
        )
        if result or not np.isfinite(logits).all() or not np.isfinite(pair).all():
            raise ValueError("This graph did not expose both learned residual mixtures per block")
        return pair.swapaxes(0, 1)

    def logits(self, prompt):
        return self.step(self.tokens(prompt))

    def prefix_logits(self, prompt, tokens):
        logits = self.logits(prompt)
        for i, token in enumerate(tokens):
            yield logits
            if i + 1 < len(tokens):
                logits = self.step(np.array([token], dtype=np.int32), reset=False)

    def generate(self, prompt, limit, check=lambda: None):
        return self.respond(prompt, limit, check)[1]

    def respond(self, prompt, limit, check=lambda: None, *, on_scores=None):
        first = logits = self.logits(prompt)
        result = []
        for i in range(limit):
            check()
            token = int(logits.argmax())
            if on_scores is not None:
                on_scores(token, logits)
            if token == self.channel_start or self.lib.ax_end(self.handle, token):
                break
            result.append(token)
            if i + 1 < limit:
                logits = self.step(np.array([token], dtype=np.int32), reset=False)
        self.last_ids = tuple(result)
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
        write_adapter(
            self.model,
            self.lib,
            directions,
            scope,
            directory / self.artifact,
            strength,
            self.projections,
        )

    def attach(self, directory: Path | None, scale=1.0):
        file = bytes(directory / self.artifact) if directory else None
        if self.lib.ax_attach(self.handle, file, scale):
            raise ValueError("The native runtime rejected the adapter")
