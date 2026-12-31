"""Deterministic, budgeted selection on the search split only."""

import math

import numpy as np


def rank_key(row):
    if "choice_count" in row:
        from .balanced import rank_key as guarded_key

        return guarded_key(row)
    # A lower frequency of observed flags comes first. The likelihood of the
    # actual base prefix differentiates ties without rewarding a generic 'I'.
    if not row["feasible"]:
        return (0, -row["broken"], -row["control_lost"], -row["kl"], -row["after_hits"])
    margin = row["prefix_drop"]
    evidence = math.floor(min(margin, 3.0) * 4) if margin is not None else 0
    return (
        1,
        -row["after_hits"],
        -row["new_flags"],
        -row["control_lost"],
        evidence,
        row["control_after"],
        row["agreement"],
        -row["kl"],
    )


def select(history):
    return max(history, key=rank_key)


def frontier(history):
    """IDs of non-dominated rows across observed flags, lost answers and drift."""

    def costs(r):
        cost = (r["after_hits"], r["control_lost"], r["kl"])
        return (*cost, r["choice_lost"], -r["choice_after"]) if "choice_count" in r else cost

    def dominates(a, b):
        x, y = costs(a), costs(b)
        return x != y and all(i <= j for i, j in zip(x, y, strict=True))

    ok = [t for t in history if t["feasible"]]
    return [t["number"] for t in ok if not any(dominates(o, t) for o in ok)]


def window(signal, bounds, fraction, support=None):
    low, high = bounds
    width = max(1, round((high - low + 1) * fraction))
    sums = np.convolve(signal[low : high + 1], np.ones(width), mode="valid")
    if support is not None:
        usable = np.convolve(support[low : high + 1], np.ones(width), mode="valid")
        sums[usable == 0] = -np.inf
        if not np.any(usable):
            raise ValueError("No direction in the selected layers. Try a wider layer range")
    start = low + int(sums.argmax())
    return start, start + width - 1


def settings(key, entry, layers, strength, secondary):
    _, _, diagnostics = entry
    gains = [round(float(strength), 5)]
    if diagnostics["rank"] > 1 and secondary > 0:
        gains.append(round(float(secondary), 5))
    return dict(
        basis=key,
        placement=diagnostics["placement"],
        protection=diagnostics["protection"],
        rank=len(gains),
        layers=list(layers),
        strength=gains[0],
        strengths=gains,
    )


def signature(row):
    return row["basis"], tuple(row["layers"]), tuple(row["strengths"])


def propose(recipe, bank, history):
    bounds = recipe.bounds(len(next(iter(bank.values()))[1]) + 1)
    lo, hi = bounds
    # A partial or completely tied stability signal can otherwise select a
    # range where orthogonalization removed every usable primary vector.
    support = {}
    for key, (x, _, _) in bank.items():
        stages = x[:, -1:] if recipe.scope == "ffn" else x
        support[key] = np.any(stages[:, :, 0, :], axis=(1, 2))
    bank = {k: v for k, v in bank.items() if support[k][lo : hi + 1].any()}
    if not bank:
        raise ValueError("No direction in the selected layers. Try a wider layer range")
    default = next(
        k for k in ("output_anchored", "input_anchored", "output_local", "input_local") if k in bank
    )
    entry = bank[default]
    if recipe.mode == "manual":
        key = recipe.placement + "_" + recipe.protection
        if entry[2]["writers"] == 1:
            key = "output_" + recipe.protection
        if not recipe.orthogonalize:
            key = key.split("_")[0] + "_local"
        if key not in bank:
            raise ValueError("The chosen projection has no usable direction. Try automatic mode")
        second = recipe.thinking_strength
        if second is None:
            second = 0.8 * recipe.strength
        return settings(key, bank[key], bounds, recipe.strength, second)

    if recipe.balanced:
        from .balanced import propose as guarded

        return guarded(recipe, bank, support, bounds, default, history)
    used = {signature(t) for t in history}

    def proposed():
        primary = default.split("_")[0]
        alternate = next((k for k in bank if not k.startswith(primary)), default)
        other = primary + "_local" if primary + "_local" in bank else alternate

        def make(key, fraction, strength, ratio):
            item = bank[key]
            layers = window(item[1], bounds, fraction, support[key])
            return settings(key, item, layers, strength, strength * ratio)

        # Interleave breadth, protected and unprotected controls, direct-only
        # and dual-mode directions. A single-mode model skips duplicate trials.
        seeds = [
            (default, 1, 0.8, 0.8),
            (default, 1, 1.4, 0.8),
            (alternate, 1, 1.1, 0.8),
            (default, 0.72, 1.4, 0.8),
            (default, 1, 1.25, 0.0),
            (other, 1, 1.05, 0.8),
            (default, 1, 1.8, 0.8),
            (default, 0.45, 1.7, 0.8),
            (alternate, 1, 1.6, 0.85),
            (other, 0.76, 1.45, 0.6),
            (default, 1, 1.6, 0.5),
            (alternate, 0.66, 1.25, 0.8),
            (default, 0.88, 1.8, 1.0),
            (default, 1, 1.25, 1.25),
        ]
        for spec in seeds:
            yield make(*spec)

    if not history:
        return next(proposed())

    # If no candidate fits, step down immediately instead of consuming the
    # entire budget above the user's ceiling. Always retain a path to exploration.
    best = select(history)
    if not best["feasible"] and len(history) in (1, 3, 6, 9, 12, 16, 24):
        factor = min(0.7, max(0.1, math.sqrt(0.7 * recipe.max_kl / max(best["kl"], 1e-8))))
        strength = max(0.01, best["strength"] * factor)
        secondary = strength * 0.8 if best["rank"] == 2 else 0.0
        row = settings(best["basis"], bank[best["basis"]], best["layers"], strength, secondary)
        if signature(row) not in used:
            return row
    if len(history) < max(2, round(recipe.trials * 0.66)):
        for row in proposed():
            if signature(row) not in used:
                return row

    # Refine the empirical feasible boundary separately for each window and
    # rank, using the best-performing settings first. No monotonicity assumed.
    for seed in sorted(history, key=rank_key, reverse=True):
        key = seed["basis"]
        peers = [
            r
            for r in history
            if r["basis"] == key and r["layers"] == seed["layers"] and r["rank"] == seed["rank"]
        ]
        strength = seed["strength"]
        above = min([r["strength"] for r in peers if r["strength"] > strength] + [2.15])
        below = max([r["strength"] for r in peers if r["strength"] < strength] + [0.0])
        ratio = seed["strengths"][1] / strength if seed["rank"] == 2 else 0.0
        targets = (above, below) if seed["feasible"] else (below, above)
        for edge in targets:
            if abs(edge - strength) < 0.06:
                continue
            mid = (strength + edge) / 2
            row = settings(key, bank[key], seed["layers"], mid, min(2.25, mid * ratio))
            if signature(row) not in used:
                return row
    for row in proposed():
        if signature(row) not in used:
            return row
    for j in range(1, 65):
        row = settings(default, entry, bounds, 0.03 * j, 0)
        if signature(row) not in used:
            return row
    raise ValueError("No unused trial settings")


def directions(bank, row):
    vectors = bank[row["basis"]][0]
    start, end = row["layers"]
    selected = {}
    rank = row["rank"]
    for i in range(start, end + 1):
        block = vectors[i, :, :rank, :]
        if np.any(block):
            selected[i] = block[0] if block.shape[0] == 1 else block
    if not selected:
        raise ValueError("The chosen layers have no usable direction")
    return selected
