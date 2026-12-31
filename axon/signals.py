"""Measured attention outputs, explicit attention replay and token deletion studies."""

import base64
import ctypes as c
import hashlib
import time

import numpy as np

from . import paths
from .structure import digest

MAX_VALUES = 2_500_000
SOURCES = {1: "kqv_out", 2: "attn_pregate", 3: "projection_input"}


def head_counts(view):
    return [
        b["heads"] if b["mixer"] in ("attention", "hybrid") and b["heads"] and b["heads"] <= 1024 else 0
        for b in view["layers"]
    ]


def attention_module(block):
    found = [
        getattr(block, name, None) for name in ("self_attn", "attn", "self_attention", "attention")
    ]
    matches = [m for m in found if m is not None and hasattr(m, "register_forward_hook")]
    return matches[0] if len(matches) == 1 else None


class Heads:
    """One RMS per query head, preserving missing and pruned positions as nulls."""

    def __init__(self, observer, counts):
        self.counts = counts
        self.pitch = sum(counts)
        self.depth = len(counts)
        self.offsets = np.cumsum([0] + counts)
        self.handles = []
        self.table = {}
        self.native = hasattr(observer, "lib")
        self.mlx = getattr(observer, "mlx", False)
        self.last = None
        if self.native:
            lib = observer.lib
            if not hasattr(lib, "ax_heads"):
                raise ValueError("Rebuild the GGUF runtime to inspect attention heads")
            lib.ax_heads.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_size_t, c.c_void_p]
            lib.ax_heads.restype = c.c_int
            self.count_buffer = np.asarray(counts, dtype=np.int32)
        elif not self.mlx:
            for block, i in observer.blocks.items():
                if not counts[i]:
                    continue
                attention = attention_module(block)
                candidates = [
                    getattr(attention, k, None)
                    for k in ("o_proj", "out_proj", "dense", "c_proj", "o", "proj")
                ]
                modules = [
                    m for m in candidates if m is not None and hasattr(m, "register_forward_pre_hook")
                ]
                if len(modules) == 1:
                    self.handles.append(
                        modules[0].register_forward_pre_hook(self.hook(i, observer.torch))
                    )

    def hook(self, i, t):
        count = self.counts[i]

        def record(module, args):
            if i in self.table:
                self.table[i] = None
                return
            x = args[0] if args else None
            if (
                t.is_tensor(x)
                and x.ndim == 3
                and x.shape[0] == 1
                and x.shape[-1] % count == 0
                and x.shape[-1] >= count
            ):
                a = x[0].float().reshape(x.shape[1], count, -1)
                self.table[i] = (a.square().mean(dim=-1).sqrt(), a.shape[-1])

        return record

    def begin(self, o, n):
        if not 0 < n * self.pitch <= MAX_VALUES:
            raise ValueError("The head array exceeds the observation budget")
        self.raw = np.full((n, self.pitch), np.nan, dtype=np.float32)
        self.info = np.zeros((self.depth, 2), dtype=np.int32)
        self.table.clear()
        if self.native and o.lib.ax_heads(
            o.engine.handle,
            self.count_buffer.ctypes.data,
            self.raw.ctypes.data,
            self.raw.size,
            self.info.ctypes.data,
        ):
            raise ValueError("Invalid attention head geometry")

    def finish(self):
        for i, pair in self.table.items():
            if pair is None:
                continue
            val, width = pair
            if val.shape[0] in (1, len(self.raw)):
                self.raw[-val.shape[0] :, self.offsets[i] : self.offsets[i + 1]] = (
                    np.asarray(val) if self.mlx else val.float().cpu().numpy()
                )
                self.info[i] = [width, 3]
        self.table.clear()
        out = [[None] * self.depth for _ in range(len(self.raw))]
        sites = [None] * self.depth
        for i, (width, source) in enumerate(self.info):
            if int(width) < 1 or int(source) not in SOURCES:
                continue
            a = self.raw[:, self.offsets[i] : self.offsets[i + 1]]
            valid = np.isfinite(a).all(axis=1)
            if np.any(~np.isnan(a[~valid])) or (a[valid] < 0).any():
                raise ValueError("Invalid head output")
            sites[i] = [int(width), SOURCES[int(source)]]
            for j in np.flatnonzero(valid):
                out[j][i] = a[j].tolist()
        return dict(heads=out, head_sites=sites)

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.table.clear()


def score_prefix(engine, ids):
    """Score one explicit, contiguous prefix, resetting the cache each time."""
    if not 1 <= len(ids) <= 512:
        raise ValueError("Choose between one and 512 input tokens")
    if hasattr(engine, "lib") or getattr(engine, "mlx", False):
        scores = engine.step(np.asarray(ids, dtype=np.int32), reset=True)
    else:
        t = engine.torch
        with t.inference_mode():
            tok = t.tensor([ids], device=engine.device, dtype=t.long)
            scores = (
                engine.network(input_ids=tok, use_cache=False, logits_to_keep=1)
                .logits[0, -1]
                .float()
                .cpu()
                .numpy()
            )
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite prefix scores")
    return scores


def log_probability(scores, token):
    x = scores.astype(np.float64)
    x -= x.max()
    return float(x[token] - np.log(np.exp(x).sum()))


def deletion(engine, ids, chosen, request):
    """Positive impact means deleting the input lowered the target's log probability."""
    step = request.target_step
    e = {"event": "attribution", "method": "delete_one", "step": step}
    if step >= len(chosen):
        yield e | dict(available=False, message="Generation stopped before the selected prediction")
        return
    prefix = [*ids, *chosen[:step]]
    n = len(prefix)
    offset = request.attribute_from
    if offset is None:
        offset = max(0, n - request.attribute)
    if n < 2 or offset >= n:
        yield e | dict(
            available=False, message="Choose a position inside a prefix with at least two tokens"
        )
        return
    start = time.perf_counter()
    length = min(request.attribute, n - offset)
    token = chosen[step]
    yield dict(event="status", stage="attributing", done=0, total=length)
    base = score_prefix(engine, prefix)
    lp = log_probability(base, token)
    rows = []
    for i in range(offset, offset + length):
        fresh = score_prefix(engine, prefix[:i] + prefix[i + 1 :])
        masked = log_probability(fresh, token)
        rows.append([i, lp - masked, masked, bool(int(fresh.argmax()) == token)])
        yield dict(event="status", stage="attributing", done=len(rows), total=length)
    yield e | dict(
        available=True,
        prefix=n,
        baseline=lp,
        top=bool(int(base.argmax()) == token),
        rows=rows,
        elapsed_ms=(time.perf_counter() - start) * 1000,
    )


def native_map(engine, ids, layer, count, queries):
    lib = engine.lib
    lib.ax_weights.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_size_t]
    lib.ax_weights.restype = c.c_int
    lib.ax_weights_end.argtypes = []
    lib.ax_weights_end.restype = c.c_int
    buf = np.empty((queries, count, len(ids)), dtype=np.float32)
    if lib.ax_weights(engine.handle, layer, len(ids), queries, count, buf.ctypes.data, buf.size):
        raise ValueError("Unsupported attention map shape")
    try:
        scores = score_prefix(engine, ids)
    finally:
        calls = lib.ax_weights_end()
    if calls != 1:
        raise ValueError("This decoder did not expose one unambiguous softmax for the block")
    return buf, scores


def module_map(engine, ids, layer, count, queries):
    attention = attention_module(engine.blocks[layer])
    t = engine.torch
    seen = []

    def record(module, args, out):
        weights = out[1] if isinstance(out, tuple) and len(out) >= 2 else None
        if t.is_tensor(weights) and weights.shape == (1, count, len(ids), len(ids)):
            seen.append(weights[0, :, -queries:, :].transpose(0, 1).float().cpu().numpy().copy())

    if attention is None:
        raise ValueError("Could not identify the attention module")
    hook = attention.register_forward_hook(record)
    try:
        scores = score_prefix(engine, ids)
    finally:
        hook.remove()
    if len(seen) != 1:
        raise ValueError("This module did not return per-head attention weights")
    return seen[0], scores


def checked_map(buf):
    # Some shared-KV decoders expose only the last query. Never pad with zero measurements.
    live = ~np.isnan(buf).all(axis=(1, 2))
    if not live.any():
        raise ValueError("No attention weights available for this block")
    x = buf[np.flatnonzero(live)[0] :]
    n = x.shape[2]
    sums = x.sum(axis=2)
    if (
        not np.isfinite(x).all()
        or (x < 0).any()
        or (x > 1.001).any()
        or (sums < 0.99).any()
        or (sums > 1.01).any()
    ):
        raise ValueError("Attention weight rows are missing or do not sum to one")
    for pos, row in enumerate(x, n - len(x)):
        if (row[:, pos + 1 :] > 1e-6).any():
            raise ValueError("Could not align attention keys with causal input positions")
    return x


def attention_replay(request, evidence):
    """A fresh isolated forward may choose different kernels. Report the last-logit check."""
    from . import runtimes, tracing
    from .gg_engine import GGEngine

    model, view = tracing.validate(request)
    layer = request.attention_layer
    counts = head_counts(view)
    count = counts[layer]
    gg = model.format == "GGUF"
    engine = None
    begin = time.perf_counter()
    source = "unfused GGUF" if gg else "eager Transformers"
    fn = native_map if gg else module_map
    if request.device == "mlx":
        from .mlx_attention import mlx_map

        fn = mlx_map
        source = "unfused MLX"
    try:
        if gg:
            path = paths.RUNTIME / "observe.so"
            lib = c.CDLL(str(path))
            if not hasattr(lib, "ax_unfused"):
                raise ValueError("Rebuild the native engine to inspect attention maps")
            lib.ax_unfused.restype = None
            lib.ax_unfused.argtypes = []
            lib.ax_unfused()
            engine = GGEngine(model, request.device, library=path)
        else:
            engine = runtimes.inference(model, request.device)
        tracing._configure(engine, request)
        if request.run_id:
            directory, fingerprint = tracing._adapter(model, request.run_id)
            if fingerprint != evidence["adapter"]:
                raise ValueError("The adapter changed. Repeat the trace")
            engine.attach(directory)
        initial = engine.tokens(request.prompt)
        if (initial.tolist() if gg else initial[0].tolist()) != evidence["ids"]:
            raise ValueError("Input tokens changed between trace and attention replay")
        ids = [*evidence["ids"], *evidence["chosen"][:-1]]
        n = len(ids)
        if not 0 < n <= 512 or not count:
            raise ValueError("Attention weights are unavailable")
        queries = min(n, MAX_VALUES // (n * count))
        values, scores = fn(engine, ids, layer, count, queries)
        selected = checked_map(values)
        if digest(model.signature()) != view["revision"]:
            raise ValueError("The checkpoint changed")
        return dict(
            event="attention",
            available=True,
            source=source,
            layer=layer,
            heads=count,
            keys=n,
            first=n - len(selected),
            weights=base64.b64encode(selected.astype("<f4", copy=False).tobytes()).decode("ascii"),
            scores_match=hashlib.sha256(scores.tobytes()).hexdigest() == evidence["digest"],
            token_match=int(scores.argmax()) == evidence["chosen"][-1],
            elapsed_ms=(time.perf_counter() - begin) * 1000,
        )
    finally:
        if engine is not None:
            engine.close()
