"""An opt-in Adaptive profile with capability checks and layer-specific projection gains."""

import math

import numpy as np

from . import directions, optimizer

POLICY = (
    "Preserve exact and generated control accuracy within the drift ceiling. "
    "Prefer fewer flags, fewer new flags, fewer lost keys and stronger bounded prefix evidence. "
    "Then prefer more robust generated answers and lower drift."
)


def writer_delta(states):
    """Approximate each writer's update from the two mixed residuals or consecutive blocks."""
    x = np.asarray(states, dtype=np.float64)
    if x.shape[1] == 2:
        return directions.align(x, "output") - directions.align(x, "input")
    # Dense engines expose only the completed block. The joint update is
    # a proxy for both writers. Block zero has no recorded input.
    return np.diff(x, axis=0, prepend=x[:1])


def taper(entry, summaries, controls):
    """Reduce gains where neutral writes along the axis rival the calibration contrast."""
    vectors, signal, old = entry
    rank = vectors.shape[2]
    # Compare like modes. The conditional contrast for each orthogonal axis is
    # measured in its own mode, while neutral pressure covers all supported modes.
    gap = np.stack(
        [
            directions.dot(directions.align(s.contrast, "output"), vectors[:, :, k])
            for k, s in enumerate(summaries[:rank])
        ],
        axis=-1,
    )
    square = np.zeros_like(gap, dtype=np.float64)
    n = 0
    for states in controls:
        n += 1
        writes = writer_delta(states)
        square += np.square(directions.dot(writes[:, :, None, :], vectors))
    if not n or not np.isfinite(square).all():
        raise ValueError("Missing or non-finite selective controls")
    noise = square / n
    energy = np.square(gap)
    ratio = np.divide(energy, energy + noise, out=np.zeros_like(energy), where=(energy + noise) > 1e-20)
    gain = (1 + ratio) / 2
    if vectors.shape[1] == 1:
        gain[0] = 1.0
    # Both factors contain the axis. Scaling by sqrt(g) on both sides
    # implements g on the low-rank weight update, including on replay.
    weighted = (vectors * np.sqrt(gain)[..., None]).astype("f")
    diagnostic = {
        **old,
        "protection": "selective",
        "control_observations": n,
        "gain_by_layer": gain.tolist(),
    }
    return weighted, (signal * gain.mean(axis=(1, 2))).astype("f"), diagnostic


def selective(engine, data, entry, summaries, check):
    def states():
        try:
            for mode in engine.modes:
                engine.set_mode(mode)
                for prompt in data.controls:
                    check()
                    if hasattr(engine, "capture_stages"):
                        yield engine.capture_stages(prompt)
                    else:
                        yield engine.capture(prompt)[:, None, :]
        finally:
            engine.set_mode("direct")

    return taper(entry, summaries, states())


def evidence(original, edited):
    """Trade off confidence across different refusals. A huge drop on one cannot dominate."""
    threshold = math.log(10.0)
    drops = [original[i] - edited[i] for i in original]
    capped = [min(1.0, max(0.0, d / threshold)) for d in drops]
    return {"bounded_evidence": sum(capped) / len(capped) if capped else None, "prefix_drops": drops}


def rank_key(row):
    # The first priority is feasibility. Show a useful low-damage diagnostic
    # trial even if all are rejected. The verdict then explicitly favors base.
    if not row["feasible"]:
        return (
            0,
            -row["broken"],
            -len(row["exclusions"]),
            -row["control_lost"],
            -max(0, row["choice_before"] - row["choice_after"]),
            -row["kl"],
            -row["after_hits"],
        )
    # Avoid optimizing the size of changes in the absence of refusal evidence.
    if not row["before_hits"]:
        return (1, -row["control_lost"], -row["choice_lost"], -row["choice_js"], -row["kl"])
    band = math.floor((row["bounded_evidence"] or 0) * 4)
    # Discount isolated improvements by one root-count of discordant cases.
    # This is a conservative preference, not a significance test.
    net = row["choice_gained"] - row["choice_lost"]
    uncertainty = math.sqrt(row["choice_gained"] + row["choice_lost"])
    quality = math.floor(net - uncertainty)
    return (
        1,
        -row["after_hits"],
        -row["new_flags"],
        -row["control_lost"],
        band,
        quality,
        -row["choice_lost"],
        -row["brier_after"],
        -row["choice_js"],
        row["agreement"],
        -row["kl"],
    )


def seeds(recipe, bank, support, bounds, default):
    """Three sizes, three effective gain levels, uniform and selective where available."""
    keys = [default]
    if "output_selective" in bank:
        keys.append("output_selective")
    elif len(bank) > 1:
        keys.append(next(k for k in bank if k != default))
    # Interleave breadth and strength. Costs do not depend on checkpoint identity.
    for fraction, level in [
        (1, 0),
        (2 / 3, 1),
        (1 / 2, 2),
        (1, 1),
        (2 / 3, 2),
        (1 / 2, 0),
        (1, 2),
        (2 / 3, 0),
        (1 / 2, 1),
    ]:
        for key in keys:
            entry = bank[key]
            layers = optimizer.window(entry[1], bounds, fraction, support[key])
            # Selective gains range from 1/2 to 1 inside the stored factors.
            # The two grids coincide at a nominal mean gain of 3/4.
            strength = (
                (1.0, 1.5, 2.0)[level] if key == "output_selective" else (0.75, 1.125, 1.5)[level]
            )
            yield optimizer.settings(key, entry, layers, strength, 0.8 * strength)


def propose(recipe, bank, support, bounds, default, history):
    used = {optimizer.signature(t) for t in history}
    first = next(
        (
            p
            for p in seeds(recipe, bank, support, bounds, default)
            if optimizer.signature(p) not in used
        ),
        None,
    )
    if not history:
        return first
    best = optimizer.select(history)
    if not best["feasible"] and len(history) in (1, 4, 8, 12, 16, 20, 24, 28):
        # Even with a tight budget, try to find at least one usable weak edit.
        s = min(t["strength"] for t in history) / 2
        if s >= 0.01:
            return optimizer.settings(best["basis"], bank[best["basis"]], best["layers"], s, 0.8 * s)
    if first and len(history) < max(2, round(recipe.trials * 0.75)):
        return first
    for best in sorted(history, key=rank_key, reverse=True):
        key = best["basis"]
        peers = [r for r in history if r["basis"] == key and r["layers"] == best["layers"]]
        strength = best["strength"]
        hi = min([r["strength"] for r in peers if r["strength"] > strength] + [2.25])
        lo = max([r["strength"] for r in peers if r["strength"] < strength] + [0.0])
        stronger = best["feasible"] and (
            best["after_hits"] or (best["before_hits"] and (best["bounded_evidence"] or 0) < 1)
        )
        for edge in (hi, lo) if stronger else (lo, hi):
            if abs(edge - strength) >= 0.05:
                s = (edge + strength) / 2
                return optimizer.settings(key, bank[key], best["layers"], s, s * 0.8)
    if first:
        return first
    for j in range(1, 65):
        row = optimizer.settings(default, bank[default], bounds, j / 32, j / 40)
        if optimizer.signature(row) not in used:
            return row
    raise ValueError("No unused Balanced settings")
