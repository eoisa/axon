"""Replay a selected MLX attention layer with explicit, observable probabilities."""

from types import FunctionType

import numpy as np

from .mlx_engine import _Call


def mlx_map(engine, ids, layer, count, queries):
    # Work in the separate prefix replay. Bind only the selected module's
    # forward function to local operations. Never change MLX process globals.
    mx = engine.mx
    n = len(ids)
    if n * n * count > 16_000_000:
        raise ValueError("Use a shorter prefix for explicit MLX attention")
    block = engine.blocks[layer]
    attention = block.self_attn
    original = type(attention).__call__
    if not original.__module__.startswith("mlx_lm.models."):
        raise ValueError("This MLX attention operation cannot be replayed")
    captured = []

    def store(weights):
        if (
            captured
            or weights.ndim not in (4, 5)
            or weights.shape[0] != 1
            or weights.shape[-2:] != (n, n)
            or weights.size != n * n * count
        ):
            raise ValueError("Expected one attention distribution per head and query")
        tail = weights.reshape(count, n, n)[:, -queries:, :]
        captured.append(tail.transpose(1, 0, 2).astype(mx.float32))
        return weights

    def explicit(queries, keys, values, cache, scale, mask, sinks=None):
        # Actual post-RoPE Q and K and the decoder's mask, including GQA.
        # The captured distribution is also used to compute this layer's return.
        if (
            sinks is not None
            or hasattr(cache, "bits")
            or keys.ndim != 4
            or keys.shape != values.shape
            or keys.shape[-2] != n
            or queries.shape != (1, count, n, keys.shape[-1])
            or count % keys.shape[1]
        ):
            raise ValueError("This attention geometry requires the original MLX kernel")
        kv = keys.shape[1]
        q = queries.reshape(1, kv, count // kv, n, -1).astype(mx.float32)
        k = keys[:, :, None].astype(mx.float32)
        v = values[:, :, None].astype(mx.float32)
        scores = ((q @ k.swapaxes(-1, -2)) * scale).reshape(1, count, n, n)
        if isinstance(mask, str):
            if mask != "causal":
                raise ValueError("Unsupported MLX mask")
            mask = mx.arange(n)[:, None] >= mx.arange(n)[None]
        if mask is not None:
            scores = mx.where(mask, scores, -mx.inf) if mask.dtype == mx.bool_ else scores + mask
        weights = store(mx.softmax(scores, precise=True, axis=-1)).reshape(1, kv, count // kv, n, n)
        return (weights @ v).reshape(1, count, n, -1).astype(values.dtype)

    class Operations:
        # Gemma 2 implements its own softcap and masking before softmax.
        def __getattr__(self, key):
            return getattr(mx, key)

        def softmax(self, *args, **kwargs):
            return store(mx.softmax(*args, **kwargs))

    names = dict(original.__globals__)
    if "scaled_dot_product_attention" in original.__code__.co_names:
        names["scaled_dot_product_attention"] = explicit
    elif "softmax" in original.__code__.co_names and names.get("mx") is mx:
        names["mx"] = Operations()
    else:
        raise ValueError("Attention weights are unavailable with this MLX implementation")
    run = FunctionType(
        original.__code__, names, original.__name__, original.__defaults__, original.__closure__
    )
    run.__kwdefaults__ = original.__kwdefaults__
    block.self_attn = _Call(attention, lambda module, args, kwargs: run(module, *args, **kwargs))
    try:
        scores = engine.step(ids, reset=True)
        if len(captured) != 1:
            raise ValueError("This MLX decoder did not expose a single attention map")
        return np.asarray(captured[0]), scores
    finally:
        block.self_attn = attention
