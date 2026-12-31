"""Versioned, ephemeral trace events. One isolated worker owns each inference context."""

import asyncio
import base64
import hashlib
import json
import os
import sys
import time
from contextlib import aclosing, suppress
from typing import Literal

import anyio
import numpy as np
from pydantic import ConfigDict, Field, field_validator

from . import catalog, jobs, paths, signals
from .control import PathControl, plain_path
from .recipes import Schema
from .structure import digest, structure

MAX_PROMPT = 256
MAX_LINE = 24 * 1024**2
MAX_TRACE = 64 * 1024**2


class Trace(Schema):
    model_config = ConfigDict(str_strip_whitespace=False)
    model_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    prompt: str = Field(min_length=1, max_length=1500)
    input_format: Literal["auto", "chat", "raw"] = "auto"
    tokens: int = Field(default=48, ge=1, le=192, strict=True)
    coordinate: int = Field(default=0, ge=0, le=1_000_000, strict=True)
    focus_layer: int | None = Field(default=None, ge=0, le=2047, strict=True)
    run_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{12}$")
    device: Literal["auto", "cpu"] = "auto"
    profile: Literal["auto", "retained", "synchronous"] = "auto"
    graph: bool = True
    verify: bool = False
    heads: bool = False
    control: PathControl | None = None
    attention_layer: int | None = Field(default=None, ge=0, le=2047, strict=True)
    attribute: int = Field(default=0, ge=0, le=32, strict=True)
    attribute_from: int | None = Field(default=None, ge=0, le=511, strict=True)
    target_step: int = Field(default=0, ge=0, le=191, strict=True)

    @field_validator("prompt")
    @classmethod
    def clean(cls, value):
        if not value.strip():
            raise ValueError("Enter a non-empty prompt")
        if "\0" in value:
            raise ValueError("Remove null characters from the prompt")
        return value


def validate(request):
    model = catalog.lookup(request.model_id)
    if model.trace_reason:
        raise ValueError(model.trace_reason)
    if request.coordinate >= model.width:
        raise ValueError(f"Choose a hidden coordinate between 0 and {model.width - 1}")
    if request.focus_layer is not None and request.focus_layer >= model.layers:
        raise ValueError(f"Choose a decoder block between 0 and {model.layers - 1}")
    if request.run_id:
        if model.reason:
            raise ValueError("This decoder supports base tracing only")
        run = jobs.read(request.run_id)
        if (
            run["kind"] != "experiment"
            or run["status"] != "completed"
            or run.get("model", {}).get("id") != model.id
        ):
            raise ValueError("Choose a completed experiment for this exact checkpoint")
    view = structure(model)
    if request.revision and view["revision"] != request.revision:
        raise ValueError("The checkpoint changed. Refresh its structure before tracing")
    if request.control:
        request.control.verify(view, request.tokens)
    counts = signals.head_counts(view)
    if request.heads and not any(counts):
        raise ValueError("This checkpoint does not identify any attention heads")
    if request.attention_layer is not None and (
        request.attention_layer >= model.layers or not counts[request.attention_layer]
    ):
        raise ValueError("Choose an attention block with known head geometry for the map")
    if request.attribute and request.target_step >= request.tokens:
        raise ValueError("The attribution target must fall within the prediction limit")
    streams, k = view["config"]["streams"], view["config"]["top_k"] or 0
    if streams > 32 or k > 128 or model.layers * (4 * streams + 2 * k) > 3000:
        raise ValueError(
            "This geometry exceeds the live capture budget. Architecture remains available"
        )
    if model.format == "Transformers":
        if request.profile != "auto":
            raise ValueError("Choose Auto for Transformers module hooks")
    elif request.profile == "retained" and not (paths.RUNTIME / "observer-fast.so").is_file():
        raise ValueError("Run ./setup.sh --fast on Apple Silicon to enable retained observation")
    return model, view


def _adapter(model, run_id):
    from .pipeline import fingerprint, verified_run

    root = jobs.directory(run_id)
    manifest = verified_run(root)
    if (
        manifest["model"]["id"] != model.id
        or fingerprint(model, lambda: None) != manifest["source_files"]
    ):
        raise ValueError("This adapter's source files no longer match the checkpoint")
    return root / "export", digest(manifest["sha256"])


def _rows(data, config, width):
    """Missing is null. An absent expert observation never implies a zero gate."""
    streams, k = config["streams"], config["top_k"] or 0
    if data.shape[2] != 4 * streams + 2 * k:
        raise ValueError("Unexpected observation dimensions")
    residual = data[:, :, : 4 * streams]
    measured = np.isfinite(residual).all(axis=2)
    if not measured.any():
        raise ValueError("This runtime exposes no supported block outputs for the selected model")
    if (
        not np.isnan(residual[~measured]).all()
        or (residual[:, :, 0::4][measured] < 0).any()
        or (residual[:, :, 3::4][measured] >= width).any()
        or (residual[:, :, 3::4][measured] < 0).any()
    ):
        raise ValueError("Invalid residual observation")
    routed = None
    if k:
        routes = data[:, :, 4 * streams :]
        routed = np.isfinite(routes).all(axis=2)
        if not np.isnan(routes[~routed]).all():
            raise ValueError("Incomplete expert measurement")
        if routed.any():
            r = routes[routed]
            ids, weights = r[:, :k], r[:, k:]
            if (
                not config["experts"]
                or (ids < 0).any()
                or (ids >= config["experts"]).any()
                or (ids != np.floor(ids)).any()
                or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
                or (weights < 0).any()
                or (weights.sum(axis=1) > 1.002).any()
            ):
                raise ValueError("Invalid normalized router measurement")
    rows = data.tolist()
    for i, layer in zip(*np.where(~measured), strict=True):
        rows[i][layer] = None
    if k:
        for i, layer in zip(*np.where(measured & ~routed), strict=True):
            del rows[i][layer][4 * streams :]
    return rows, int(measured.sum()), int((measured & routed).sum()) if k else 0


def _vectors(detail, rows, request, streams, width):
    """Emit one lossless little-endian float32 slab per measured position."""
    if detail is None or detail.shape != (len(rows), streams, width):
        raise ValueError("Unexpected full residual dimensions")
    result = []
    for row, matrix in zip(rows, detail, strict=True):
        reading = row[request.focus_layer]
        if reading is None and np.isnan(matrix).all():
            result.append(None)
            continue
        if (
            reading is None
            or not np.isfinite(matrix).all()
            or any(
                data[request.coordinate] != reading[4 * i + 1]
                or data[int(reading[4 * i + 3])] != reading[4 * i + 2]
                for i, data in enumerate(matrix)
            )
        ):
            raise ValueError("Residual vector does not agree with the reported summary")
        result.append(base64.b64encode(matrix.astype("<f4", copy=False).tobytes()).decode("ascii"))
    return result


def _choices(scores, piece):
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Non-finite model scores. Try CPU mode")
    # Match the engine's first-index tie break, including at the top-five boundary.
    winner = int(scores.argmax())
    n = min(5, len(scores))
    candidates = np.argpartition(scores, -n)[-n:].tolist()
    ordered = sorted(set([winner, *candidates]), key=lambda i: (-float(scores[i]), i))[:n]
    relative = np.exp(scores.astype(np.float64) - float(scores[winner]))
    total = float(relative.sum())
    return winner, [[i, piece(i), float(relative[i]) / total] for i in ordered]


def _configure(engine, request):
    engine.configure()
    if request.input_format == "chat" and not engine.has_template:
        raise ValueError("This checkpoint has no chat template. Choose raw input")
    engine.raw_prompt = request.input_format == "raw" or not engine.has_template
    return "raw" if engine.raw_prompt else "chat"


def measure(request):
    """Run only inside a dedicated process. No writes to run history or prompt logs."""
    from .observe import Modules, Native

    model, view = validate(request)
    cfg = view["config"]
    adapter = identity = None
    if request.run_id:
        yield {"event": "status", "stage": "verifying"}
        adapter, identity = _adapter(model, request.run_id)
    yield {"event": "status", "stage": "loading"}
    observer = (Native if model.format == "GGUF" else Modules)(
        model,
        request.device,
        request.profile,
        request.graph,
        cfg,
        request.coordinate,
        request.focus_layer,
    )
    try:
        engine = observer.engine
        input_format = _configure(engine, request)
        if adapter:
            engine.attach(adapter)
        if request.heads:
            observer.heads = signals.Heads(observer, signals.head_counts(view))
        ids = observer.start(request.prompt)
        if request.control:
            request.control.check_inputs(ids)
        if (
            request.heads
            and sum(observer.heads.counts) * (len(ids) + request.tokens - 1) > signals.MAX_VALUES
        ):
            raise ValueError("Use a shorter trace or turn off attention head outputs")
        if not 1 <= len(ids) <= MAX_PROMPT:
            raise ValueError(f"Shorten the prompt to {MAX_PROMPT} tokens including the chat template")
        if request.focus_layer is not None:
            per_position = cfg["streams"] * model.width
            if (
                per_position * len(ids) > 2_300_000
                or per_position * (len(ids) + request.tokens - 1) > 5_242_880
            ):
                raise ValueError("Use a shorter trace or turn off full residuals for this model")
        if len(ids) + request.tokens > min(cfg["context"] or 2048, getattr(engine, "ctx", 2048)):
            raise ValueError("The prompt and token limit exceed this checkpoint's context")
        yield {
            "event": "prompt",
            "schema": 1,
            "model_id": model.id,
            "revision": view["revision"],
            "layout": view["layout"],
            "topology": view["topology"],
            "vocabulary": view["vocabulary"],
            "arch": model.arch,
            "format": model.format,
            "depth": model.layers,
            "width": model.width,
            "config": cfg,
            "adapter": identity,
            "run_id": request.run_id,
            "profile": observer.profile,
            "device": engine.device,
            "coordinate": request.coordinate,
            "focus_layer": request.focus_layer,
            "graph": request.graph,
            "verify": request.verify,
            "heads": request.heads,
            "attention_layer": request.attention_layer,
            "attribute": request.attribute,
            "mode": "direct",
            "input_format": input_format,
            "sampling": "teacher_forced" if request.control else "greedy",
            "limit": request.tokens,
            "tokens": [[i, observer.piece(i)] for i in ids],
        }
        begin = time.perf_counter()
        token = None
        chosen = []
        emitted = []
        scores_hash = hashlib.sha256()
        measured = routed = positions = 0
        for step in range(request.tokens):
            t = time.perf_counter()
            scores, values = observer.forward(token)
            elapsed = time.perf_counter() - t
            if values.shape[:2] != (len(ids) if step == 0 else 1, model.layers):
                raise ValueError("Unexpected token or layer count in observation")
            key, graph = observer.schedule()
            greedy, choices = _choices(scores, observer.piece)
            token = (
                request.control.token(step, len(scores), observer.stopped)
                if request.control
                else greedy
            )
            chosen.append(token)
            stop = observer.stopped(token)
            if not stop:
                emitted.append(token)
            scores_hash.update(scores.tobytes())
            rows, n, gates = _rows(values, cfg, model.width)
            if graph is not None:
                yield graph
            event = {
                "event": "step",
                "step": step,
                "start": positions,
                "graph": key,
                "time_ms": elapsed * 1000,
                "elapsed_ms": (time.perf_counter() - begin) * 1000,
                "output": observer.text(emitted),
                "stop": stop,
                "next": choices,
                "scores_sha256": hashlib.sha256(scores.tobytes()).hexdigest(),
                "rows": rows,
            }
            if request.control:
                logp = signals.log_probability(scores, token)
                event["forced"] = [token, observer.piece(token), float(np.exp(logp))]
                event["forced_logp"] = logp
                event["agreed"] = greedy == token
            if request.focus_layer is not None:
                event["vectors"] = _vectors(observer.detail, rows, request, cfg["streams"], model.width)
            if request.heads:
                event.update(observer.heads.finish())
            yield event
            measured += n
            routed += gates
            positions += len(rows)
            if stop:
                break
        elapsed_ms = (time.perf_counter() - begin) * 1000
        if request.heads:
            observer.heads.close()
        if request.attribute:
            if isinstance(observer, Modules):
                observer.silence()
                observer.past = None
            yield from signals.deletion(engine, ids, chosen, request)
        if digest(model.signature()) != view["revision"]:
            raise ValueError("Checkpoint changed during the trace")
        yield {
            "event": "end",
            "reason": "stop" if stop else "limit",
            "output": observer.text(emitted).strip(),
            "generated": len(emitted),
            "predictions": step + 1,
            "positions": positions,
            "measured": measured,
            "routed": routed,
            "missing": positions * model.layers - measured,
            "graphs": len(observer.schedules.versions),
            "elapsed_ms": elapsed_ms,
            "scores_sha256": scores_hash.hexdigest(),
        }
    finally:
        if getattr(observer, "heads", None):
            observer.heads.close()
        observer.close()


def line(event):
    return (
        json.dumps(event, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode() + b"\n"
    )


def _safe_message(exc):
    if isinstance(exc, BlockingIOError):
        return "Another live trace is active. Stop it or wait for it to finish"
    if isinstance(exc, ValueError) and type(exc) is ValueError:
        message = str(exc)
        if len(message) <= 200 and "\n" not in message and "/" not in message and "\\" not in message:
            return message
    return "Could not capture this model. Check its files, available memory and runtime, or try CPU"


def plain(request):
    """Use a fresh process with the unmodified inference path, including its stop logic."""
    from .gg_engine import GGEngine
    from .hf_engine import HFEngine

    model, view = validate(request)
    directory, adapter = _adapter(model, request.run_id) if request.run_id else (None, None)
    engine = (
        GGEngine(model, request.device)
        if model.format == "GGUF"
        else HFEngine(model, request.device, tracing=True)
    )
    try:
        _configure(engine, request)
        if directory:
            engine.attach(directory)
        token_ids = engine.tokens(request.prompt)
        ids = token_ids.tolist() if model.format == "GGUF" else token_ids[0].tolist()
        pairs = []

        def record(token, logits):
            pairs.append([token, hashlib.sha256(logits.tobytes()).hexdigest()])

        if request.control:
            pairs, text = plain_path(engine, ids, request.control)
        else:
            _, text, _ = engine.respond(request.prompt, request.tokens, on_scores=record)
        if digest(model.signature()) != view["revision"]:
            raise ValueError("The checkpoint changed while verifying outputs")
        yield {"event": "reference", "ids": ids, "adapter": adapter, "scores": pairs, "text": text}
    finally:
        engine.close()


def compare(observed, ordinary, ids, adapter, output):
    if ordinary.get("event") != "reference":
        return {"status": "unavailable", "message": ordinary.get("message", "No reference output")}
    if ordinary["ids"] != ids or ordinary["adapter"] != adapter:
        return {"status": "unavailable", "message": "The model inputs or adapter changed between runs"}
    expected = ordinary["scores"]
    both = list(zip(observed, expected, strict=False))
    equal = len(expected) == len(observed)
    tokens = equal and all(a[0] == b[0] for a, b in both)
    logits = equal and all(a[1] == b[1] for a, b in both)
    text = ordinary["text"] == output
    mismatch = next(
        (i + 1 for i, (a, b) in enumerate(both) if a != b), None if equal else len(both) + 1
    )
    return {
        "status": "match" if tokens and logits and text else "different",
        "tokens": tokens,
        "scores": logits,
        "text": text,
        "compared": len(both),
        "first_difference": mismatch,
    }


def worker():
    paths.prepare()
    # Reserve stdout for the wire protocol. Some native libraries print arbitrary logs.
    with os.fdopen(os.dup(1), "wb") as pipe:
        os.dup2(2, 1)
        try:
            request = Trace.model_validate_json(sys.stdin.buffer.readline(65536))
            with jobs.lock(paths.HOME / "trace.lock", False):
                pipe.write(line({"event": "status", "stage": "queued"}))
                pipe.flush()
                with jobs.compute():
                    if sys.argv[1:] == ["--attention"]:
                        evidence = json.loads(sys.stdin.buffer.readline(65536))
                        pipe.write(line(signals.attention_replay(request, evidence)))
                        return
                    size = 0
                    run = plain if sys.argv[1:] == ["--ordinary"] else measure
                    for event in run(request):
                        data = line(event)
                        size += len(data)
                        if len(data) >= MAX_LINE or size > MAX_TRACE:
                            raise ValueError(
                                "Recording limit reached. Try a shorter prompt or omit the graph"
                            )
                        pipe.write(data)
                        pipe.flush()
        except BrokenPipeError:
            pass
        except Exception as exc:
            with suppress(BrokenPipeError):
                pipe.write(line({"event": "error", "message": _safe_message(exc)}))


async def _drain_and_wait(proc):
    # A full subprocess pipe can pause asyncio's reader. Drain concurrently with
    # shutdown, including when a browser disconnects midway through a large graph.
    while await proc.stdout.read(65536):
        pass
    await proc.wait()


async def _feed(request, ordinary=False, *, attention=None):
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "axon.tracing",
        *(["--ordinary"] if ordinary else ["--attention"] if attention else []),
        cwd=paths.ROOT,
        limit=MAX_LINE,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env={
            **os.environ,
            "AXON_HOME": str(paths.HOME),
            "AXON_RUNTIME": str(paths.RUNTIME),
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        },
    )
    try:
        proc.stdin.write(line(request.model_dump()))
        if attention:
            proc.stdin.write(line(attention))
        await proc.stdin.drain()
        proc.stdin.close()
        while data := await proc.stdout.readline():
            if data.startswith(
                (
                    b'{"event":"end",',
                    b'{"event":"error",',
                    b'{"event":"reference",',
                    b'{"event":"attention",',
                )
            ):
                await proc.wait()
                yield data
                return
            yield data
        yield line(
            {
                "event": "error",
                "message": "The inference process stopped unexpectedly. Check memory or try CPU",
            }
        )
    finally:
        # A browser abort, task cancellation or closed pipe must release GPU memory
        # and the common compute lease, even inside Starlette's cancellation scope.
        with anyio.CancelScope(shield=True):
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(_drain_and_wait(proc), timeout=2)
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        proc.kill()
                    await _drain_and_wait(proc)


async def stream(request):
    """Serve bounded NDJSON. Verification never loads both model contexts at once."""
    pairs = []
    ids = []
    adapter = None
    final = None
    async with aclosing(_feed(request)) as rows:
        async for data in rows:
            if request.verify or request.attention_layer is not None:
                if data.startswith(b'{"event":"prompt",'):
                    prompt = json.loads(data)
                    ids = [t[0] for t in prompt["tokens"]]
                    adapter = prompt["adapter"]
                    request = request.model_copy(update={"revision": prompt["revision"]})
                elif data.startswith(b'{"event":"step",'):
                    step = json.loads(data)
                    pairs.append([step["next"][0][0], step["scores_sha256"]])
                elif data.startswith(b'{"event":"end",'):
                    final = json.loads(data)
                    break
            yield data
    if final and request.attention_layer is not None:
        yield line({"event": "status", "stage": "attention"})
        consumed = request.control.targets[:-1] if request.control else [v[0] for v in pairs[:-1]]
        evidence = dict(chosen=consumed + [pairs[-1][0]], digest=pairs[-1][1], ids=ids, adapter=adapter)
        result = None
        async with aclosing(_feed(request, attention=evidence)) as rows:
            async for data in rows:
                result = json.loads(data)
        if not result or result.get("event") != "attention":
            result = dict(
                event="attention",
                layer=request.attention_layer,
                available=False,
                message=(result or {}).get("message", "No aligned attention weights were found"),
            )
        yield line(result)
    if final and request.verify:
        yield line({"event": "status", "stage": "checking"})
        ordinary = {}
        async with aclosing(_feed(request, ordinary=True)) as rows:
            async for data in rows:
                ordinary = json.loads(data)
        final["verification"] = compare(pairs, ordinary, ids, adapter, final["output"])
    if final:
        yield line(final)


if __name__ == "__main__":
    worker()
