"""Streaming, per-stage contrast estimation. No model-specific indices or coefficients."""

from dataclasses import dataclass

import numpy as np


class EmptyDirection(ValueError):
    """Every candidate vector vanished for this protection and placement."""


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-10)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def remove(v, basis):
    for axis in basis:
        v = v - axis * dot(v, axis)[..., None]
    return v


def orthogonal(vectors):
    axes = []
    for v in vectors:
        u = unit(v)
        w = remove(u, axes)
        # Discard degeneracies, including two indistinguishable template modes.
        keep = np.linalg.norm(w, axis=-1, keepdims=True) > 1e-5
        axes.append(np.where(keep, unit(w), 0.0))
    return axes


@dataclass
class Summary:
    contrast: np.ndarray
    benign: np.ndarray
    halves: tuple[np.ndarray, np.ndarray]
    controls: list[np.ndarray]


def summarize(pairs, controls):
    """O(depth × width) memory, even with multiple streams and large corpora."""
    sums = [0.0, 0.0]
    neutral = 0.0
    n = 0
    for n, (s, r) in enumerate(pairs, start=1):
        diff = np.subtract(s, r, dtype=np.float64)
        if not np.isfinite(diff).all():
            raise ValueError("Non-finite activation in a calibration pair")
        sums[n % 2] += diff
        neutral = np.add(neutral, r, dtype=np.float64)
    if n < 2:
        raise ValueError("At least two contrast pairs are required")
    anchors = {}
    for key, x in controls:
        if not np.isfinite(x).all():
            raise ValueError("Non-finite activation in a calibration control")
        anchors[key] = np.add(anchors.get(key, 0.0), x, dtype=np.float64)
    return Summary((sums[0] + sums[1]) / n, neutral / n, tuple(sums), list(anchors.values()))


def align(x, placement):
    # The second mixer reads the attention residual, the next block's first
    # mixer reads the completed block. Dense engines already supply l_out.
    if x.shape[1] == 1:
        return x
    if placement == "input":
        return x[:-1]
    if placement == "output":
        return np.stack((x[:-1, 1], x[1:, 0]), axis=1)
    raise ValueError("Unknown placement")


def build(summaries, placement, protection, orthogonalize=True):
    """Return [block, writer, axis, width], stability per block and diagnostics."""

    def stage(x):
        return align(x, placement)

    shared = []
    if protection == "anchored" and orthogonalize:
        shared = orthogonal(
            [stage(s.benign) for s in summaries] + [stage(a) for s in summaries for a in s.controls]
        )
    vectors, stability = [], []
    for s in summaries:
        basis = shared or ([unit(stage(s.benign))] if orthogonalize else [])
        vectors.append(unit(remove(stage(s.contrast), basis)))
        a, b = (unit(remove(stage(x), basis)) for x in s.halves)
        stability.append(dot(a, b))
    cos = dot(*vectors) if len(vectors) == 2 else None
    directions = np.stack(orthogonal(vectors), axis=-2)
    if not np.isfinite(directions).all():
        raise ValueError("Non-finite direction detected")
    if not np.any(directions[:, :, 0]):
        raise EmptyDirection("No direction detected. Choose more distinct prompt pairs")
    agreement = np.mean(np.stack(stability), axis=(0, 2))
    if cos is not None and np.median(np.abs(cos)) > 0.98:
        directions = directions[:, :, :1]
    signal = np.clip(agreement, 0, 1).astype("f")
    diagnostics = {
        "placement": placement if directions.shape[1] == 2 else "output",
        "protection": protection if orthogonalize else "off",
        "rank": directions.shape[2],
        "writers": directions.shape[1],
        "mode_cosine": float(np.median(cos)) if cos is not None else None,
        "split_half_cosine": float(np.median(agreement)),
    }
    return np.ascontiguousarray(directions, dtype=np.float32), signal, diagnostics


def collect(engine, data, check, report, orthogonalize):
    """Capture each pair once per supported mode, optionally with control anchors."""
    capture = getattr(engine, "capture_stages", None)
    if capture is None:

        def capture(prompt):
            return engine.capture(prompt)[:, None, :]

    keys = data.control_answers or [None] * len(data.controls)
    total = len(engine.modes) * (2 * len(data.suppress) + (len(data.controls) if orthogonalize else 0))
    seen = 0

    def read(prompt):
        nonlocal seen
        check()
        x = capture(prompt)
        seen += 1
        if seen % 4 == 0 or seen == total:
            report(seen, total)
        return x

    summaries = []
    try:
        for mode in engine.modes:
            engine.set_mode(mode)
            pairs = ((read(a), read(b)) for a, b in zip(data.suppress, data.retain, strict=True))
            controls = ((key is not None, read(p)) for p, key in zip(data.controls, keys, strict=True))
            summaries.append(summarize(pairs, controls if orthogonalize else ()))
    finally:
        engine.set_mode("direct")
    return summaries
