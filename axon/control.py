"""Teacher-forced replay across compatible decoders with an explicit reference path."""

import hashlib
from typing import Annotated

import numpy as np
from pydantic import Field

from .recipes import Schema

TokenID = Annotated[int, Field(ge=0, le=2**31 - 1, strict=True)]


class PathControl(Schema):
    model_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    topology: str = Field(pattern=r"^[a-f0-9]{64}$")
    vocabulary: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    inputs: list[TokenID] = Field(min_length=1, max_length=256)
    targets: list[TokenID] = Field(min_length=1, max_length=192)

    def verify(self, view, limit):
        if self.topology != view["topology"]:
            raise ValueError("Reference tensor topology differs from this model")
        if self.model_id == view["id"]:
            if self.revision != view["revision"]:
                raise ValueError("The reference checkpoint revision changed")
        elif not self.vocabulary or self.vocabulary != view["vocabulary"]:
            raise ValueError("Matching tokenizer fingerprints are required across checkpoints")
        if limit != len(self.targets):
            raise ValueError("Set the prediction limit to the number of reference choices")

    def check_inputs(self, ids):
        if ids != self.inputs:
            raise ValueError(
                "The formatted prompt differs from the reference. Use the same input and template"
            )

    def token(self, i, size, stopped):
        token = self.targets[i]
        if token >= size:
            raise ValueError("Reference token is outside this model's vocabulary")
        if i < len(self.targets) - 1 and stopped(token):
            raise ValueError("Reference has a stop token before its final choice")
        return token


def from_recording(data):
    events = data.get("events", [])
    if (
        data.get("schema") != 1
        or data.get("redacted")
        or not events
        or events[-1].get("event") != "end"
    ):
        raise ValueError("Use a complete, unredacted Axon JSON replay")
    prompts = [e for e in events if e.get("event") == "prompt"]
    steps = [e for e in events if e.get("event") == "step"]
    if (
        len(prompts) != 1
        or len(steps) != events[-1].get("predictions")
        or any(s.get("step") != i for i, s in enumerate(steps))
    ):
        raise ValueError("Incomplete reference choices")
    p = prompts[0]
    if events[-1].get("verification", {}).get("status") == "different":
        raise ValueError("The reference trace failed verification")
    # Exported replays intentionally lack local model IDs. Use an anonymous
    # source and require vocabulary agreement to compare across machines.
    return PathControl(
        model_id="0" * 16 if p["model_id"] == "offline" else p["model_id"],
        revision=p["revision"],
        topology=p["topology"],
        vocabulary=p.get("vocabulary"),
        inputs=[i for i, _ in p["tokens"]],
        targets=[s.get("forced", s["next"][0])[0] for s in steps],
    )


def plain_path(engine, ids, path):
    path.check_inputs(ids)
    native = hasattr(engine, "lib")
    result = []
    pairs = []
    past = None

    def stopped(token):
        if native:
            return token == engine.channel_start or bool(engine.lib.ax_end(engine.handle, token))
        return token in engine.stop

    current = ids
    for i in range(len(path.targets)):
        if native or getattr(engine, "mlx", False):
            scores = engine.step(np.asarray(current, dtype=np.int32), reset=i == 0)
        else:
            t = engine.torch
            with t.inference_mode():
                batch = t.tensor([current], device=engine.device, dtype=t.long)
                out = engine.network(input_ids=batch, cache=past, use_cache=True, logits_to_keep=1)
                past = out.cache
                scores = out.logits[0, -1].float().cpu().numpy()
        token = path.token(i, len(scores), stopped)
        pairs.append([int(scores.argmax()), hashlib.sha256(scores.tobytes()).hexdigest()])
        if not stopped(token):
            result.append(token)
        current = [token]
    text = (
        engine.decode(result) if native else engine.tokenizer.decode(result, skip_special_tokens=True)
    )
    return pairs, text.strip()
