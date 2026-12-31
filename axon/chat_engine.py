"""A chat engine keeps weights resident but always rebuilds a turn from explicit input."""

import ctypes as c
import hashlib
import time
from typing import Literal

import numpy as np
from pydantic import ConfigDict, Field, model_validator

from . import catalog, tracing
from .recipes import Schema
from .structure import digest, structure


class Message(Schema):
    model_config = ConfigDict(str_strip_whitespace=False)
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=32768)


class Chat(Schema):
    model_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    run_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{12}$")
    messages: list[Message] = Field(min_length=1, max_length=129)
    tokens: int = Field(default=384, ge=1, le=1024, strict=True)
    context: Literal[2048, 4096, 8192] = 4096
    device: Literal["cpu", "auto"] = "auto"
    sampling: Literal["overview", "every", "off"] = "overview"
    input_format: Literal["auto", "raw", "chat"] = "auto"

    @model_validator(mode="after")
    def conversation(self):
        if len(self.messages) % 2 != 1 or any(
            m.role != ("assistant" if i % 2 else "user") for i, m in enumerate(self.messages)
        ):
            raise ValueError("Alternate user and assistant messages and finish with the user's turn")
        if any(not m.content.strip() or "\0" in m.content for m in self.messages):
            raise ValueError("Messages must have text and no null characters")
        if len(self.model_dump_json().encode()) > 512 * 1024:
            raise ValueError("Start a new chat or shorten the history")
        return self

    def key(self):
        return (
            self.model_id,
            self.revision,
            self.run_id,
            self.device,
            self.context,
            self.sampling == "off",
        )


def prepare(request):
    model = catalog.lookup(request.model_id)
    if not model.traceable:
        raise ValueError(model.trace_reason)
    view = structure(model)
    if request.revision and request.revision != view["revision"]:
        raise ValueError("The checkpoint changed. Refresh Studio before starting another chat")
    if request.run_id:
        from . import jobs

        d = jobs.read(request.run_id)
        if (
            not model.public()["ready"]
            or d["kind"] != "experiment"
            or d["status"] != "completed"
            or d["model"]["id"] != model.id
        ):
            raise ValueError("Choose a completed adapter for this checkpoint")
    cfg = view["config"]
    if request.sampling != "off" and (
        cfg["streams"] > 32
        or (cfg["top_k"] or 0) > 128
        or model.layers * (4 * cfg["streams"] + 2 * (cfg["top_k"] or 0)) > 3000
    ):
        raise ValueError("Use text only for this model size")
    return model, view


def native_format(engine, messages):
    if len(messages) == 1:
        return engine.render(messages[0].content)
    if engine.model.arch == "gemma4":
        parts = [
            "<|turn>"
            + ("model" if m.role == "assistant" else "user")
            + "\n"
            + m.content.strip()
            + "<turn|>\n"
            for m in messages
        ]
        return "".join(parts) + "<|turn>model\n"
    if engine.effort_header or engine.model.arch in {
        "qwen35",
        "qwen35moe",
        "qwen4exp",
        "qwen3",
        "qwen3moe",
    }:
        prefix = (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            if engine.effort_header
            else ""
        )
        history = "".join(f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in messages)
        ending = "<think></think>" if engine.effort_header or engine.ffn else "<think>\n\n</think>\n\n"
        return prefix + history + "<|im_start|>assistant\n" + ending
    n = len(messages)
    roles = (c.c_char_p * n)(*(m.role.encode() for m in messages))
    texts = (c.c_char_p * n)(*(m.content.encode() for m in messages))
    out = c.create_string_buffer(1024 * 1024)
    size = engine.lib.ax_dialog(engine.handle, roles, texts, n, out, len(out))
    if not 0 < size < len(out):
        raise ValueError("This chat template is unavailable. Try raw transcript format")
    return out.raw[:size].decode()


class Conversation:
    def __init__(self, request):
        from .gg_engine import GGEngine
        from .hf_engine import HFEngine
        from .observe import Modules, Native

        model, view = prepare(request)
        self.model = model
        self.key = request.key()
        self.gg = model.format == "GGUF"
        self.cfg = view["config"]
        self.revision = view["revision"]
        self.observer = None
        directory = None
        self.adapter = None
        if request.run_id:
            directory, self.adapter = tracing._adapter(model, request.run_id)
        if request.sampling == "off":
            self.engine = (
                GGEngine(model, request.device, context=request.context)
                if self.gg
                else HFEngine(model, request.device, tracing=True)
            )
        else:
            args = (model, request.device, "auto", False, self.cfg, 0)
            self.observer = Native(*args, context=request.context) if self.gg else Modules(*args)
            self.engine = self.observer.engine
        try:
            self.engine.configure()
            if directory:
                self.engine.attach(directory)
            self.context = min(
                request.context,
                self.cfg["context"] or 2048,
                getattr(self.engine, "ctx", request.context),
            )
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.observer:
            self.observer.close()
        else:
            self.engine.close()

    def encode(self, messages, raw):
        e = self.engine
        if raw:
            text = (
                messages[0].content
                if len(messages) == 1
                else "\n".join(f"{m.role.title()}: {m.content}" for m in messages) + "\nAssistant:"
            )
        elif self.gg:
            text = native_format(e, messages)
        else:
            text = e.tokenizer.apply_chat_template(
                [m.model_dump() for m in messages],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        if self.gg:
            return e.encode(text, True)
        return e.encode(text, raw)

    def inputs(self, request):
        if request.input_format == "chat" and not self.engine.has_template:
            raise ValueError("Choose auto or raw transcript for a model without a chat template")
        raw = request.input_format == "raw" or not self.engine.has_template
        removed = 0
        while True:
            ids = self.encode(request.messages[removed * 2 :], raw)
            if len(ids) > 0 and len(ids) + request.tokens <= self.context:
                return ids, removed, raw
            if len(request.messages) <= 2 * removed + 1:
                raise ValueError(
                    "The latest message and reply limit exceed the context. Shorten either or use a larger window"
                )
            removed += 1

    def step(self, ids, reset, measure):
        e = self.engine
        o = self.observer
        if self.gg:
            if measure:
                scores, values = o.batch(ids, reset=reset, tail=True)
            else:
                scores = e.step(ids, reset=reset)
        else:
            t = e.torch
            with t.inference_mode():
                batch = t.as_tensor(ids, dtype=t.long, device=e.device).unsqueeze(0)
                if measure:
                    o.listen()
                    try:
                        o.ids = batch
                        o.past = self.past
                        scores, values = o.forward(None)
                        self.past = o.past
                    finally:
                        o.silence()
                else:
                    out = e.network(input_ids=batch, cache=self.past, use_cache=True, logits_to_keep=1)
                    self.past = out.cache
                    scores = out.logits[0, -1].float().cpu().numpy()
                    if not np.isfinite(scores).all():
                        raise ValueError("Non-finite model scores. Try CPU mode")
        cell = tracing._rows(values[-1:], self.cfg, self.model.width)[0][0] if measure else None
        return scores, cell

    def text(self, result):
        if not result:
            return ""
        if not self.gg:
            return self.engine.tokenizer.decode(result, skip_special_tokens=True)
        return self.engine.decode(result)

    def turn(self, req, reused=False, *, audit=None):
        if req.key() != self.key or digest(self.model.signature()) != self.revision:
            raise ValueError("Chat settings or checkpoint changed. Reload the model")
        if req.run_id and reused and tracing._adapter(self.model, req.run_id)[1] != self.adapter:
            raise ValueError("The adapter changed. Reload the model")
        ids, dropped, raw = self.inputs(req)
        interval = {"off": 0, "every": 1, "overview": 16}[req.sampling]
        yield dict(
            event="ready",
            reused=reused,
            context=self.context,
            inputs=len(ids),
            dropped=dropped,
            device=self.engine.device,
            interval=interval,
            format="raw" if raw else "chat",
            observer=self.observer.profile if self.observer else "off",
        )
        self.past = None
        result = []
        measured = 0
        begin = time.perf_counter()
        first = None
        batch = 512
        try:
            for start in range(0, len(ids), batch):
                final = start + batch >= len(ids)
                scores, cells = self.step(
                    ids[start : start + batch], start == 0, final and interval > 0
                )
                if not final:
                    yield dict(event="prefill", processed=start + batch)
            for i in range(req.tokens):
                if i:
                    scores, cells = self.step(
                        np.array([result[-1]], dtype=np.int32),
                        False,
                        interval > 0 and i % interval == 0,
                    )
                token = int(scores.argmax())
                if audit is not None:
                    audit.append(hashlib.sha256(scores.tobytes()).hexdigest())
                if first is None:
                    first = time.perf_counter()
                stop = (
                    (
                        token == self.engine.channel_start
                        or bool(self.engine.lib.ax_end(self.engine.handle, token))
                    )
                    if self.gg
                    else token in self.engine.stop
                )
                if not stop:
                    result.append(token)
                measured += int(cells is not None)
                yield dict(
                    event="token", step=i, id=token, text=self.text(result), stop=stop, cells=cells
                )
                if stop:
                    break
            if digest(self.model.signature()) != self.revision:
                raise ValueError("The checkpoint changed during generation")
            now = time.perf_counter()
            yield dict(
                event="end",
                reason="stop" if stop else "limit",
                generated=len(result),
                predictions=i + 1,
                samples=measured,
                elapsed_ms=(now - begin) * 1000,
                first_ms=(first - begin) * 1000,
                rate=i / (now - first) if i and now > first else None,
            )
        finally:
            self.past = None
            if self.observer and not self.gg:
                self.observer.past = None
                self.observer.ids = None
                self.observer.stats = {}
                self.observer.gates = {}
