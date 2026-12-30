"""Dense Transformers implementation. No remote model code or pickle checkpoints."""

from pathlib import Path

import numpy as np

from .paths import write_json


class HFEngine:
    artifact = "adapter_model.safetensors"
    capture_site = "residual stream"

    def __init__(self, model, device="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model = model
        self.layers = model.layers
        self.width = model.width
        self.device = device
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
        if not self.tokenizer.chat_template:
            raise ValueError("This checkpoint needs a tokenizer chat template")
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
        self.blocks = self.network.model.layers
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

    def tokens(self, prompt):
        if prompt not in self.cache:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(
                self.device
            )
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

    def respond(self, prompt, limit, check=lambda: None):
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
                if token in self.stop:
                    break
                result.append(token)
                past = out.cache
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
        for i, d in directions.items():
            targets = ["mlp.down_proj"]
            if scope == "both":
                targets += ["self_attn.o_proj"]
            vec = self.torch.tensor(d, device=self.device, dtype=self.torch.float32)
            for sub in targets:
                path = f"model.layers.{i}.{sub}"
                w = self.network.get_submodule(path).weight
                if w.ndim != 2 or w.shape[0] != self.width:
                    raise ValueError(f"Unsupported output projection {path}")
                names.append(path)
                prefix = "base_model.model." + path
                weights[prefix + ".lora_A.weight"] = (vec[None, :] @ w.float()).cpu().contiguous()
                weights[prefix + ".lora_B.weight"] = (-strength * vec[:, None]).cpu().contiguous()
        save_file(weights, directory / self.artifact, metadata={"format": "pt"})
        write_json(
            directory / "adapter_config.json",
            {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "base_model_name_or_path": self.model.name,
                "inference_mode": True,
                "lora_alpha": 1,
                "r": 1,
                "bias": "none",
                "target_modules": names,
                "lora_dropout": 0.0,
                "fan_in_fan_out": False,
            },
        )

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
