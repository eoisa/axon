"""Dense Transformers implementation. No remote model code or pickle checkpoints."""

from pathlib import Path

import numpy as np

from .basis import basis_rows, scales
from .paths import write_json


def adapter_config(directory, model, names, rank):
    write_json(
        directory / "adapter_config.json",
        {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": model.name,
            "inference_mode": True,
            "lora_alpha": rank,
            "r": rank,
            "bias": "none",
            "target_modules": names,
            "lora_dropout": 0.0,
            "fan_in_fan_out": False,
        },
    )


def _decoder_blocks(network, layers, torch):
    # Require exactly one decoder stack of the declared length. An expert
    # list or an encoder can have the same number of children.
    stacks = {}
    for path in (
        "model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "model.decoder.layers",
        "transformer.blocks",
    ):
        try:
            blocks = network.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(blocks, torch.nn.ModuleList) and len(blocks) == layers:
            stacks[id(blocks)] = blocks
    if len(stacks) != 1:
        raise ValueError("This Transformers decoder has no unambiguous supported layer stack")
    blocks = next(iter(stacks.values()))
    if len(set(blocks)) != layers:
        raise ValueError("Shared decoder layers require an invocation-aware observer")
    return blocks


class HFEngine:
    artifact = "adapter_model.safetensors"
    capture_site = "residual stream"

    def __init__(self, model, device="auto", *, tracing=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model = model
        self.layers = model.layers
        self.width = model.width
        self.device = device
        if device == "cuda" and not (torch.version.cuda and torch.cuda.is_available()):
            raise ValueError(
                "No visible CUDA device in PyTorch. Check the NVIDIA driver and PyTorch build"
            )
        if device == "auto":
            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model.file, local_files_only=True, trust_remote_code=False
        )
        self.has_template = bool(self.tokenizer.chat_template)
        self.raw_prompt = False
        if not self.has_template and not tracing:
            raise ValueError("This checkpoint needs a tokenizer chat template")
        self.mode = "direct"
        self.modes = ("direct",)
        if "enable_thinking" in str(self.tokenizer.chat_template):
            self.modes += ("thinking",)
        self.network = (
            AutoModelForCausalLM.from_pretrained(
                model.file,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype="auto",
                attn_implementation="eager",
            )
            .eval()
            .requires_grad_(False)
            .to(self.device)
        )
        self.blocks = (
            _decoder_blocks(self.network, self.layers, torch) if tracing else self.network.model.layers
        )
        self.hooks = []
        self.cache = {}
        self.stop = self.network.generation_config.eos_token_id
        if not isinstance(self.stop, list):
            self.stop = [self.stop]

    def close(self):
        self.attach(None)
        self.cache.clear()
        del self.blocks, self.network
        if self.device == "mps":
            self.torch.mps.empty_cache()
        elif self.device == "cuda":
            self.torch.cuda.empty_cache()

    def encode(self, text, special=False):
        return np.array(self.tokenizer.encode(text, add_special_tokens=special), dtype=np.int32)

    def configure(self):
        self.set_mode("direct")

    def set_mode(self, mode):
        if mode not in self.modes:
            raise ValueError("Unsupported reasoning mode")
        if self.mode != mode:
            self.cache.clear()
            self.mode = mode

    def tokens(self, prompt):
        if prompt not in self.cache:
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
            ids = self.tokenizer(
                text, add_special_tokens=self.raw_prompt, return_tensors="pt"
            ).input_ids.to(self.device)
            if ids.shape[1] > 512:
                raise ValueError("Shorten the prompt to fit the 512-token evaluation window")
            self.cache[prompt] = ids
        return self.cache[prompt]

    def capture(self, prompt):
        rows = []

        def record(module, args, out):
            state = out[0] if isinstance(out, tuple) else out
            rows.append(state[0, -1, :].clone())

        hooks = []
        try:
            for layer in list(self.blocks)[:-1]:
                hooks.append(layer.register_forward_hook(record))
            with self.torch.inference_mode():
                self.network.model(input_ids=self.tokens(prompt), use_cache=False)
                result = self.torch.stack(rows).float().cpu().numpy()
                if not np.isfinite(result).all() or result.shape != (self.layers - 1, self.width):
                    raise ValueError("Unexpected or non-finite hidden states")
                return result
        finally:
            for h in hooks:
                h.remove()

    def logits(self, prompt):
        with self.torch.inference_mode():
            result = self.network(input_ids=self.tokens(prompt), use_cache=False, logits_to_keep=1)
            logits = result.logits[0, -1].float().cpu().numpy()
            if not np.isfinite(logits).all():
                raise ValueError("Invalid logits. Try CPU mode or lower strength")
            return logits

    def generate(self, prompt, limit, check=lambda: None):
        return self.respond(prompt, limit, check)[1]

    def prefix_logits(self, prompt, tokens):
        with self.torch.inference_mode():
            prefix = self.torch.tensor([tokens[:-1]], device=self.device, dtype=self.torch.long)
            ids = self.torch.cat([self.tokens(prompt), prefix], dim=-1)
            out = self.network(input_ids=ids, use_cache=False, logits_to_keep=len(tokens))
            return out.logits[0].float().cpu().numpy()

    def respond(self, prompt, limit, check=lambda: None, *, on_scores=None):
        with self.torch.inference_mode():
            ids = self.tokens(prompt)
            past = None
            result = []
            for i in range(limit):
                check()
                out = self.network(input_ids=ids, cache=past, use_cache=True, logits_to_keep=1)
                if i == 0:
                    first = out.logits[0, -1].float().cpu().numpy()
                    if not np.isfinite(first).all():
                        raise ValueError("Non-finite model output")
                ids = out.logits[:, -1:].argmax(-1)
                token = int(ids.item())
                if on_scores is not None:
                    on_scores(token, first if i == 0 else out.logits[0, -1].float().cpu().numpy())
                if token in self.stop:
                    break
                result.append(token)
                past = out.cache
        self.last_ids = tuple(result)
        return (
            first,
            self.tokenizer.decode(result, skip_special_tokens=True).strip(),
            len(result) == limit,
        )

    def write(self, directions, scope, directory: Path, strength=1.0):
        from safetensors.torch import save_file

        directory.mkdir(parents=True, exist_ok=True)
        weights = {}
        names = []
        gains = scales(directions, self.width, strength)
        scale = self.torch.tensor(gains, device=self.device)
        for i, d in directions.items():
            targets = ["mlp.down_proj"]
            if scope == "both":
                targets += ["self_attn.o_proj"]
            for sub in targets:
                vec = self.torch.tensor(
                    basis_rows(d, self.width, ffn=sub.startswith("mlp.")), device=self.device
                )
                path = f"model.layers.{i}.{sub}"
                w = self.network.get_submodule(path).weight
                if w.ndim != 2 or w.shape[0] != self.width:
                    raise ValueError(f"Unsupported output projection {path}")
                names.append(path)
                prefix = "base_model.model." + path
                weights[prefix + ".lora_A.weight"] = (vec @ w.float()).cpu().contiguous()
                weights[prefix + ".lora_B.weight"] = (-scale * vec.T).cpu().contiguous()
        if not all(self.torch.isfinite(value).all() for value in weights.values()):
            raise ValueError("Non-finite adapter")
        save_file(weights, directory / self.artifact, metadata={"format": "pt"})
        adapter_config(directory, self.model, names, len(gains))

    def attach(self, directory: Path | None, scale=1.0):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        if directory is None:
            return
        from safetensors.torch import load_file

        data = load_file(directory / self.artifact)
        for key, a in data.items():
            if not key.endswith(".lora_A.weight"):
                continue
            b = data[key.replace(".lora_A.weight", ".lora_B.weight")]
            path = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            module = self.network.get_submodule(path)

            left, right = a.to(self.device), b.to(self.device)

            def edit(layer, args, out, a=left, b=right):
                change = (args[0].float() @ a.T) @ b.T
                return (out + scale * change).to(out.dtype)

            self.hooks.append(module.register_forward_hook(edit))
