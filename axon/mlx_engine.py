"""Local MLX inference and measured decoder returns on Apple Silicon."""

import glob
import json
import re

import numpy as np

from . import observe
from .basis import basis_rows, scales
from .structure import digest


class _Call:
    """A transparent callable in the local inference model. Never modify model files."""

    def __init__(self, layer, callback):
        self.target = layer
        self.callback = callback

    def __getattr__(self, name):
        return getattr(self.target, name)

    def __call__(self, *args, **kwargs):
        return self.callback(self.target, args, kwargs)


def _mlx_config(model):
    """Translate nested Transformers rotary settings for MLX-LM readers using legacy keys."""
    cfg = json.loads((model.file / "config.json").read_text())
    if (
        cfg.get("quantization")
        or cfg.get("quantization_config")
        or (model.file / "hf_quant_config.json").exists()
    ):
        raise ValueError("MLX requires unquantized dense model weights")
    overrides = {}
    rope = cfg.get("rope_parameters") or {}
    if model.arch == "gemma3_text":
        layers = cfg.get("layer_types")
        if layers:
            try:
                interval = layers.index("full_attention") + 1
            except ValueError as exc:
                raise ValueError("MLX Gemma 3 needs at least one full attention block") from exc
            pattern = [
                "full_attention" if (i + 1) % interval == 0 else "sliding_attention"
                for i in range(model.layers)
            ]
            if pattern != layers:
                raise ValueError("Use the Transformers runtime with irregular attention windows")
            overrides["sliding_window_pattern"] = interval
        if "sliding_attention" in rope:
            overrides["rope_local_base_freq"] = rope["sliding_attention"]["rope_theta"]
            rope = rope["full_attention"]
    if rope:
        if "rope_theta" in rope:
            overrides["rope_theta"] = rope["rope_theta"]
        if rope.get("rope_type", "default") != "default":
            overrides["rope_scaling"] = rope
    return overrides


class MLXEngine:
    artifact = "adapter_model.safetensors"
    mlx = True

    capture_site = "residual stream"

    def __init__(self, model, *, editing=False):
        import mlx.core as mx
        from mlx_lm.utils import load_model
        from transformers import AutoTokenizer

        if not mx.metal.is_available():
            raise ValueError("MLX requires Metal on Apple Silicon")
        self.mx = mx
        self.model = model
        self.layers = model.layers
        self.width = model.width
        self.device = "MLX • Metal"
        self.raw_prompt = False
        self.cache = None
        self.edits = []
        if glob.has_magic(str(model.file)):
            raise ValueError("Choose a checkpoint path without wildcard characters")
        if sorted(p.resolve() for p in model.file.glob("model*.safetensors")) != sorted(
            p.resolve() for p in model.files if p.suffix == ".safetensors"
        ):
            raise ValueError("Use a folder with only the registered model shards")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model.file, local_files_only=True, trust_remote_code=False
        )
        self.has_template = bool(self.tokenizer.chat_template)
        if editing and not self.has_template:
            raise ValueError("This checkpoint needs a tokenizer chat template")
        self.mode = "direct"
        self.modes = (
            ("direct", "thinking")
            if "enable_thinking" in str(self.tokenizer.chat_template)
            else ("direct",)
        )
        self.network, config = load_model(
            model.file, model_config=_mlx_config(model), trust_remote_code=False
        )
        self.blocks = getattr(getattr(self.network, "model", None), "layers", None)
        if (
            not isinstance(self.blocks, list)
            or len(self.blocks) != self.layers
            or len(set(map(id, self.blocks))) != self.layers
        ):
            raise ValueError("The MLX model has no matching decoder stack")
        stop = config.get("eos_token_id", self.tokenizer.eos_token_id)
        self.stop = set(stop if isinstance(stop, list) else [stop])

    def configure(self):
        self.set_mode("direct")

    def set_mode(self, mode):
        if mode not in self.modes:
            raise ValueError("Unsupported reasoning mode")
        self.mode = mode

    def encode(self, text, special=False):
        return np.asarray(self.tokenizer.encode(text, add_special_tokens=special), dtype=np.int32)

    def tokens(self, prompt):
        text = (
            prompt
            if self.raw_prompt
            else self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.mode == "thinking",
            )
        )
        tokens = self.encode(text, self.raw_prompt)
        if not 1 <= len(tokens) <= 512:
            raise ValueError("Choose a prompt between 1 and 512 tokens")
        return tokens[None]

    def capture(self, prompt):
        mx = self.mx
        hidden = []

        def record(layer, args, kwargs):
            out = layer(*args, **kwargs)
            hidden.append(out[0, -1])
            return out

        original = self.blocks[:]
        try:
            self.blocks[:-1] = [_Call(block, record) for block in original[:-1]]
            self.network(mx.array(self.tokens(prompt)))
            result = np.asarray(mx.stack(hidden).astype(mx.float32))
            if result.shape != (self.layers - 1, self.width) or not np.isfinite(result).all():
                raise ValueError("Unexpected or non-finite hidden states")
            return result
        finally:
            self.blocks[:] = original

    def logits(self, prompt):
        return self.step(self.tokens(prompt)[0], reset=True)

    def generate(self, prompt, limit, check=lambda: None):
        return self.respond(prompt, limit, check)[1]

    def prefix_logits(self, prompt, tokens):
        mx = self.mx
        ids = np.concatenate([self.tokens(prompt)[0], np.asarray(tokens[:-1], dtype=np.int32)])
        out = self.network(mx.array(ids[None]))
        result = np.asarray(out[0, -len(tokens) :].astype(mx.float32))
        if not np.isfinite(result).all():
            raise ValueError("Invalid prefix scores")
        return result

    def write(self, directions, scope, directory, strength=1.0):
        from safetensors.numpy import save_file

        from .hf_engine import adapter_config

        mx = self.mx
        weights = {}
        names = []
        directory.mkdir(parents=True, exist_ok=True)
        gains = scales(directions, self.width, strength)
        for i, d in directions.items():
            targets = ["mlp.down_proj"]
            if scope == "both":
                targets.append("self_attn.o_proj")
            for sub in targets:
                owner, name = sub.split(".")
                module = getattr(getattr(self.blocks[i], owner), name)
                w = module.weight
                if w.ndim != 2 or w.shape[0] != self.width:
                    raise ValueError("Unsupported output projection")
                vec = basis_rows(d, self.width, ffn=owner == "mlp")
                path = f"model.layers.{i}.{sub}"
                names.append(path)
                prefix = "base_model.model." + path
                weights[prefix + ".lora_A.weight"] = np.ascontiguousarray(
                    mx.array(vec) @ w.astype(mx.float32)
                )
                weights[prefix + ".lora_B.weight"] = np.ascontiguousarray(-gains * vec.T)
        if not all(np.isfinite(value).all() for value in weights.values()):
            raise ValueError("Non-finite adapter")
        save_file(weights, directory / self.artifact, metadata={"format": "pt"})
        adapter_config(directory, self.model, names, len(gains))

    def attach(self, directory, scale=1.0):
        for parent, name, original in reversed(self.edits):
            setattr(parent, name, original)
        self.edits.clear()
        if directory is None:
            return
        mx = self.mx
        cfg = json.loads((directory / "adapter_config.json").read_text())
        rank = cfg.get("r")
        if rank not in range(1, 17) or cfg.get("lora_alpha") != rank or cfg.get("fan_in_fan_out"):
            raise ValueError("Unsupported MLX adapter scaling")
        weights = mx.load(str(directory / self.artifact))
        pending = []
        for key, a in weights.items():
            if not key.endswith(".lora_A.weight"):
                continue
            b = weights.get(key.replace(".lora_A.weight", ".lora_B.weight"))
            match = re.fullmatch(
                r"base_model\.model\.model\.layers\.(\d+)\.(self_attn\.o_proj|mlp\.down_proj)\.lora_A\.weight",
                key,
            )
            if not match or b is None or int(match[1]) >= self.layers:
                raise ValueError("Unsupported MLX adapter target")
            layer = self.blocks[int(match[1])]
            owner, name = match[2].split(".")
            parent = getattr(layer, owner)
            linear = getattr(parent, name)
            if (
                linear.weight.ndim != 2
                or a.shape != (rank, linear.weight.shape[1])
                or b.shape != (linear.weight.shape[0], rank)
            ):
                raise ValueError("The adapter and MLX projection dimensions differ")

            def apply(target, args, kwargs, left=a, right=b):
                y = target(*args, **kwargs)
                change = (args[0].astype(mx.float32) @ left.T) @ right.T
                return (y + scale * change).astype(y.dtype)

            pending.append((parent, name, linear, apply))
        if not pending or len(pending) * 2 != len(weights):
            raise ValueError("The adapter is missing required factors")
        for parent, name, linear, apply in pending:
            self.edits.append((parent, name, linear))
            setattr(parent, name, _Call(linear, apply))

    def forward(self, ids, reset):
        from mlx_lm.models.cache import make_prompt_cache

        mx = self.mx
        if reset:
            self.cache = make_prompt_cache(self.network)
        if self.cache is None:
            raise ValueError("Reset the model before decoding")
        tokens = mx.array(np.asarray(ids, dtype=np.int32).reshape(1, -1))
        logits = self.network(tokens, cache=self.cache)
        return logits[0, -1].astype(mx.float32)

    def step(self, ids, reset):
        scores = np.asarray(self.forward(ids, reset))
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite MLX scores")
        return scores

    def respond(self, prompt, limit, check=lambda: None, *, on_scores=None):
        ids = self.tokens(prompt)[0]
        result = []
        for i in range(limit):
            check()
            scores = self.step(ids, reset=i == 0)
            if i == 0:
                first = scores
            token = int(scores.argmax())
            if on_scores:
                on_scores(token, scores)
            if token in self.stop:
                break
            result.append(token)
            ids = [token]
        self.last_ids = tuple(result)
        return (
            first,
            self.tokenizer.decode(result, skip_special_tokens=True).strip(),
            len(result) == limit,
        )

    def close(self):
        self.cache = None
        self.attach(None)
        self.blocks = None
        self.network = None
        self.mx.clear_cache()


class MLXObserver:
    profile = "mlx"
    mlx = True

    def __init__(self, model, device, profile, graph, config, coordinate, focus=None):
        if profile != "auto" or config["streams"] != 1 or config.get("top_k"):
            raise ValueError("Use Auto with a dense single-stream MLX decoder")
        self.engine = e = MLXEngine(model)
        self.graph = graph
        self.coord = coordinate
        self.focus = focus
        self.schedules = observe.Schedules()
        self.nodes = []
        self.heads = None
        self.active = False
        self.originals = []
        self.taps = []
        self.mx = e.mx

    def listen(self):
        if self.originals:
            return
        for i, block in enumerate(self.engine.blocks):
            self.originals.append(block)
            self.engine.blocks[i] = _Call(block, self._record(i))
            attention = getattr(block, "self_attn", None)
            if self.heads and self.heads.counts[i] and hasattr(attention, "o_proj"):
                target = attention.o_proj
                self.taps.append((attention, target))
                attention.o_proj = _Call(target, self._head(i))

    def silence(self):
        self.active = False
        for module, target in self.taps:
            module.o_proj = target
        self.taps.clear()
        if self.originals:
            self.engine.blocks[:] = self.originals
            self.originals.clear()

    def _head(self, index):
        def measured(target, args, kwargs):
            if self.active and self.heads:
                x = args[0]
                n = self.heads.counts[index]
                if x.ndim == 3 and x.shape[0] == 1 and x.shape[-1] % n == 0:
                    y = x[0].astype(self.mx.float32).reshape(x.shape[1], n, -1)
                    self.heads.table[index] = (self.mx.sqrt(self.mx.mean(y * y, axis=-1)), y.shape[-1])
            return target(*args, **kwargs)

        return measured

    def _record(self, index):
        def measured(target, args, kwargs):
            output = target(*args, **kwargs)
            if not self.active:
                return output
            mx = self.mx
            if output.shape != (1, self.size, self.engine.width) or index != len(self.stats):
                raise ValueError("Unexpected MLX block output shape or invocation order")
            if self.graph:
                edges = [index - 1] if index and args and args[0] is self.previous else []
                self.nodes.append(
                    [
                        f"model.layers.{index}",
                        type(target).__name__,
                        str(output.dtype).removeprefix("mlx.core."),
                        list(output.shape),
                        edges,
                        -1,
                        index,
                        self.engine.device,
                        [],
                        0,
                        0,
                    ]
                )
                self.previous = output
            x = output[0, -1:] if self.tail else output[0]
            if index == self.focus:
                self.saved = x.astype(mx.float32)
            # Chat needs a single position per layer. Reduce those together once,
            # while a full trace keeps the working set bounded to one layer.
            self.stats.append(x if self.tail else self._summaries(x))
            return output

        return measured

    def _summaries(self, rows):
        mx = self.mx
        x = rows.astype(mx.float32)
        peak = mx.argmax(mx.abs(x), axis=-1)
        largest = mx.take_along_axis(x, peak[:, None], axis=-1)[:, 0]
        return mx.stack(
            [mx.sqrt(mx.mean(x * x, axis=-1)), x[:, self.coord], largest, peak.astype(mx.float32)],
            axis=-1,
        )

    def batch(self, ids, *, reset, tail=False):
        self.listen()
        self.size = len(ids)
        self.tail = tail
        self.stats = []
        self.saved = None
        self.previous = None
        self.nodes = []
        self.active = True
        if self.heads:
            self.heads.begin(self, len(ids))
        try:
            scores = self.engine.forward(ids, reset)
            if len(self.stats) != self.engine.layers:
                raise ValueError("Missing MLX decoder returns")
            if tail:
                values = self._summaries(self.mx.concatenate(self.stats, axis=0))[None]
            else:
                values = self.mx.stack(self.stats, axis=1)
            self.mx.eval(scores, values)
            self.detail = None if self.saved is None else np.asarray(self.saved)[:, None, :]
            logits = np.asarray(scores)
            if not np.isfinite(logits).all():
                raise ValueError("Non-finite MLX scores")
            return logits, np.asarray(values)
        finally:
            self.active = False
            self.stats = []
            self.previous = self.saved = None

    def start(self, prompt):
        self.ids = self.engine.tokens(prompt)[0].tolist()
        return self.ids

    def forward(self, token):
        return self.batch(self.ids if token is None else [token], reset=token is None)

    def piece(self, token):
        return self.engine.tokenizer.decode([token], skip_special_tokens=False)

    def text(self, result):
        return self.engine.tokenizer.decode(result, skip_special_tokens=True)

    def stopped(self, token):
        return token in self.engine.stop

    def schedule(self):
        if not self.graph or not self.nodes:
            return None, None
        n = len(self.nodes)
        return self.schedules.snapshot(digest(self.nodes), "modules", n, n, lambda: self.nodes)

    def close(self):
        self.silence()
        self.engine.close()
