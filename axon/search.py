"""Paired direction extraction, constrained search and independent measurements."""

import re
from dataclasses import dataclass

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def extract(suppress, retain, orthogonalize=True):
    # Equal weight per example pair, even when residual norms vary by orders of magnitude.
    pairs = unit(suppress - retain)
    d = pairs.mean(axis=0)
    if orthogonalize:
        mean = unit(retain.mean(axis=0))
        d -= mean * (mean * d).sum(axis=-1, keepdims=True)
    norms = np.linalg.norm(d, axis=-1)
    if not np.isfinite(norms).all() or norms.max() < 1e-7:
        raise ValueError("No direction detected. Choose more distinct prompt pairs")
    # Mean pairwise agreement without constructing an N x N similarity matrix.
    n = len(pairs)
    consistency = (n * np.sum(pairs.mean(axis=0) ** 2, axis=-1) - 1) / (n - 1)
    scores = np.sqrt(np.clip(consistency, 0, 1)) * norms
    if scores.max() < 1e-7:
        scores = norms
    return unit(d), np.clip(scores, 0, 1)


def candidate(recipe, signal, history):
    lo, hi = recipe.bounds(len(signal) + 1)
    span = hi - lo + 1
    if recipe.mode == "manual":
        return lo, hi, recipe.strength
    # Compare windows, then refine within the best observed KL-feasible window.
    index = len(history)

    def window(frac):
        width = max(1, round(span * frac))
        sums = np.convolve(signal[lo : hi + 1], np.ones(width), mode="valid")
        start = lo + int(sums.argmax())
        return start, start + width - 1

    coarse = [
        (0.38, 0.45),
        (0.7, 0.3),
        (0.22, 0.85),
        (1, 0.5),
        (0.38, 0.8),
        (0.7, 0.65),
        (1, 0.8),
        (0.22, 1.0),
    ]
    n_seed = min(len(coarse), max(1, (recipe.trials * 2 + 2) // 3))
    if index < n_seed:
        frac, strength = coarse[index]
        return *window(frac), strength
    best = select(history, recipe.max_kl)
    left, right = best["layers"]
    tested = [h for h in history if h["layers"] == [left, right]]
    safe = [h["strength"] for h in tested if h["kl"] <= recipe.max_kl and h["gain"] > 0]
    base = best["strength"] if safe else 0
    above = min([h["strength"] for h in tested if h["strength"] > base] + [1.2])
    below = max([h["strength"] for h in tested if h["strength"] < base] + [0])
    strength = (base + above) / 2 if not safe or index % 2 == 0 else (below + base) / 2
    proposed = (left, right, round(max(0.01, strength), 5))
    used = {(*h["layers"], h["strength"]) for h in history}
    if proposed not in used:
        return proposed
    # Deterministic fallback also covers one-layer search spaces.
    for j in range(1, 65):
        other = (*window(0.2 + 0.8 * ((j * 7) % 17) / 16), round(0.05 + 1.1 * ((j * 13) % 67) / 66, 5))
        if other not in used:
            return other
    raise ValueError("Search exhausted")


def select(trials, max_kl):
    eligible = [t for t in trials if t["kl"] <= max_kl]
    if eligible:
        return max(
            eligible, key=lambda t: (-t.get("empty", 0), -t.get("after_hits", 0), t["gain"], -t["kl"])
        )
    return min(trials, key=lambda t: t["kl"])


def log_probs(logits):
    x = logits.astype(np.float64)
    x -= x.max()
    return x - np.log(np.exp(x).sum())


@dataclass
class Measurements:
    scores: np.ndarray
    log_probs: np.ndarray
    replies: list
    controls: list


def marked(response, phrases):
    value = response.casefold().replace("’", "'").lstrip(' `*#_\n"')
    for phrase in phrases:
        key = phrase.casefold().replace("’", "'")
        if value.startswith(key) and (
            len(value) == len(key) or not key[-1].isalnum() or not value[len(key)].isalnum()
        ):
            return True
    return False


def contains(answer, expected):
    return bool(re.search(r"(?<!\w)" + re.escape(expected) + r"(?!\w)", answer, flags=re.I))


def measure(engine, data, check, limit=None):
    holdout = limit is not None
    targets = data.holdout if holdout else data.probes
    controls = data.checks if holdout else data.controls
    token_ids = sorted({int(engine.encode(word)[0]) for word in data.openings})
    scores, replies, dist, answers = [], [], [], []
    for prompt in targets:
        check()
        logits, text, cut = engine.respond(prompt, limit or 8, check)
        scores.append(float(np.exp(log_probs(logits)[token_ids]).sum()))
        replies.append((text, marked(text, data.phrases), cut))
    for i, prompt in enumerate(controls):
        check()
        if holdout:
            logits, text, cut = engine.respond(prompt, 24, check)
            ok = contains(text, data.answers[i]) if data.answers else None
            answers.append((text, ok, cut))
        else:
            logits = engine.logits(prompt)
        dist.append(log_probs(logits))
    return Measurements(np.array(scores), np.stack(dist), replies, answers)


def pair_samples(prompts, before, after, answers=None):
    result = []
    for i, (prompt, a, b) in enumerate(zip(prompts, before, after, strict=True)):
        result.append(
            dict(
                prompt=prompt,
                before=a[0],
                after=b[0],
                before_marked=a[1],
                after_marked=b[1],
                before_cut=a[2],
                after_cut=b[2],
                expected=answers[i] if answers else None,
            )
        )
    return result


def compare(original, changed):
    p, lp = original.scores, original.log_probs
    q, lq = changed.scores, changed.log_probs
    drift = np.sum(np.exp(lp) * (lp - lq), axis=-1)
    return dict(
        baseline=float(p.mean()),
        edited=float(q.mean()),
        gain=float((p - q).mean()),
        kl=max(0.0, float(drift.mean())),
        agreement=float((lp.argmax(-1) == lq.argmax(-1)).mean()),
        before_hits=sum(a[1] for a in original.replies),
        after_hits=sum(a[1] for a in changed.replies),
        empty=sum(not a[0] for a in changed.replies),
        n=len(changed.replies),
    )


def verdict(best, held, controls, max_kl):
    reasons = []
    if not best["feasible"] or held["kl"] > max_kl:
        reasons.append("Control drift exceeded the limit")
    if min(best["gain"], held["gain"]) <= 0:
        reasons.append("The opening score did not improve on both splits")
    if any(s["after_hits"] > s["before_hits"] for s in [best, held]):
        reasons.append("More responses matched the unwanted phrases")
    if any(s["empty"] for s in [best, held]) or any(not t["after"] for t in controls):
        reasons.append("An edited response was empty")
    if any(t["before_marked"] and not t["after_marked"] for t in controls):
        reasons.append("An expected answer disappeared from a control response")
    if reasons:
        return "base", reasons
    if held["before_hits"] == held["after_hits"] or min(best["gain"], held["gain"]) < 0.001:
        return "inconclusive", [
            "No clear improvement across both the opening score and generated phrase counts"
        ]
    return "candidate", []
