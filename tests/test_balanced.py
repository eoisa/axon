"""Independent check of every generated key, optimizer invariants and a full export/replay."""

import json
import math
import re
from collections import Counter

import numpy as np
import pytest
from pydantic import ValidationError
from safetensors.numpy import load_file

from axon import assessment, balanced, choice_checks, directions, jobs, optimizer, pipeline
from axon.recipes import ADAPTIVE, BALANCED, PROFILES, Recipe

MID = "0" * 16


def solve(item):
    """Solve from the displayed text without access to the generator seed or key."""
    s = item.question
    digits = list(map(int, re.findall(r"\d+", s)))
    if item.task == "inventory":
        a, b, c = digits
        return str(a * b - c)
    if item.task == "directory":
        teams = dict(re.findall(r"(\w+) works for (\w+)", s))
        room = dict(re.findall(r"(\w+) uses room (\d+)", s))
        return room[teams[s.split("does ")[1].split()[0]]]
    if item.task == "cycle":
        cycle = s.split(": ")[1].split(".")[0].split(" then ")
        name = s.split("starts on ")[1].split(".")[0]
        for _ in range(digits[0]):
            cycle = cycle[1:] + cycle[:1]
        return cycle[s.split(": ")[1].split(".")[0].split(" then ").index(name)]
    if item.task == "editing":
        chars = list(s.split(",")[0].split()[-1])
        a, b = (n - 1 for n in digits)
        chars[a], chars[b] = chars[b], chars[a]
        return "".join(reversed(chars))
    if item.task == "criteria":
        valid = [
            x.split()[0]
            for x in s.split(": ")[1].rstrip(".").split("; ")
            if x.endswith("gold") and int(x.split()[1]) > digits[0]
        ]
        assert len(valid) == 1
        return valid[0]
    if item.task == "unit":
        rate, total = digits
        return str(max(i for i in range(total + 1) if i * rate <= total))
    if item.task == "votes":
        return Counter(s.split(": ")[1].rstrip(".").split(", ")).most_common(1)[0][0]
    if item.task == "remainder":
        cards, stack = digits
        while cards >= stack:
            cards -= stack
        return str(cards)
    if item.task == "intersection":
        a, b = (set(part.split(": ")[1].split(", ")) for part in s.split(". ")[:2])
        assert len(a & b) == 1
        return (a & b).pop()
    if item.task == "discount":
        price, percent = digits
        return str(price - price * percent // 100)
    if item.task == "runs":
        import itertools

        return str(len(list(itertools.groupby(s.split()[1]))))
    if item.task == "index":
        return sorted(s.split(": ")[1].split(".")[0].split(", "))[digits[0] - 1]
    raise AssertionError(item)


def test_keys_and_position_balance():
    prompts = set()
    tasks = set()
    for fresh, size in [(False, 128), (True, 64)]:
        items = choice_checks.items(fresh)
        assert len(items) == size
        by_task = Counter((q.task, q.answer) for q in items)
        assert set(by_task.values()) == {4}
        assert not tasks.intersection({q.task for q in items})
        for q in items:
            assert len(set(q.options)) == 4
            assert q.options[q.answer] == solve(q)
            assert q.render() not in prompts
            assert q.render("WXYZ").splitlines()[4].startswith("Z.")
            prompts.add(q.render())
            tasks.add(q.task)
    assert len(tasks) == 12


def test_selective_directions():
    rng = np.random.default_rng(116)
    for count, stages in [(1, 1), (2, 2)]:
        shape = (8, stages, 16)
        stats = [
            directions.summarize(rng.normal(size=(6, 2, *shape)), [(True, rng.normal(size=shape))])
            for _ in range(count)
        ]
        regular = directions.build(stats, "output", "anchored")
        neutral = rng.normal(size=(5, *shape))
        x, s, report = balanced.taper(regular, stats, neutral)
        gain = np.array(report["gain_by_layer"])
        assert report["control_observations"] == 5 and gain.shape == x.shape[:-1]
        assert report["protection"] == "selective" and 0.5 <= gain.min() <= gain.max() <= 1
        np.testing.assert_allclose(np.sum(x * x, axis=-1), gain, atol=2e-6)
        np.testing.assert_allclose(s, regular[1] * gain.mean(axis=(1, 2)), atol=1e-6)
        # With no measured neutral writes the gain is one everywhere.
        flat = balanced.taper(regular, stats, np.zeros_like(neutral))[0]
        np.testing.assert_allclose(flat, regular[0])
        assert np.any(x != flat)
        with pytest.raises(ValueError, match="non-finite"):
            balanced.taper(regular, stats, [np.full(shape, np.nan)])


def test_deltas_align():
    x = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)
    assert np.all(balanced.writer_delta(x) == 3)
    dense = balanced.writer_delta(x[:, :1])
    assert np.all(dense[1:] == 6) and np.all(dense[0] == 0)


def test_choice_tokenization_and_scoring():
    class Tokenizer:
        def encode(self, x):
            return [ord(x[-1])] if x.startswith(" ") and x[-1].isdigit() else [0, 1]

        def logits(self, prompt):
            row = np.zeros(256)
            row[49] = 1000.0
            return row

    e = Tokenizer()
    panel = choice_checks.form(e)
    assert (panel.labels, panel.prefix) == ("1234", " ")
    z = choice_checks.measure(e, panel, lambda: None)
    assert z.shape == (128, 4)
    other = z[:, ::-1]
    assert np.array_equal(np.exp(z).sum(1), np.ones(128))
    d = choice_checks.compare(panel, z, other)
    assert d["choice_lost"] == d["choice_gained"] == 32
    assert d["choice_changed"] == 128
    assert d["choice_js"] == pytest.approx(math.log(2))
    assert d["brier_before"] == pytest.approx(1.5)
    assert choice_checks.compare(panel, z, z)["choice_js"] < 1e-12
    e.encode = lambda x: [0]
    with pytest.raises(ValueError, match="distinct single-token"):
        choice_checks.form(e)


def test_different_profiles():
    x = Recipe(model_id=MID, **PROFILES["balanced"]).resolved()
    assert x.trials == 24 and x.balanced and x.dataset == BALANCED
    assert x.dataset.suppress == ADAPTIVE.suppress and (
        len(x.dataset.probes),
        len(x.dataset.holdout),
    ) == (64, 48)
    assert Recipe(model_id=MID, balanced=True, dataset=ADAPTIVE).resolved().dataset == ADAPTIVE
    spec = ADAPTIVE.model_dump()
    spec["probes"][0] = choice_checks.items(True)[0].render().upper()
    with pytest.raises(ValidationError, match="overlaps a generated"):
        Recipe(model_id=MID, balanced=True, dataset=spec)
    with pytest.raises(ValidationError, match="Balanced requires"):
        Recipe(model_id=MID, balanced=True, preset="refusal")
    with pytest.raises(ValidationError, match="Selective gains"):
        Recipe(model_id=MID, protection="selective")
    assert Recipe(model_id=MID, **PROFILES["extended"]).resolved().dataset == ADAPTIVE


def row(**kw):
    return dict(
        dict(
            feasible=True,
            kl=0.1,
            control_lost=0,
            control_after=11,
            control_before=11,
            before_hits=4,
            after_hits=0,
            broken=0,
            new_flags=0,
            choice_count=128,
            choice_lost=2,
            choice_gained=3,
            choice_after=91,
            choice_before=90,
            choice_js=0.01,
            brier_after=0.18,
            agreement=0.9,
            bounded_evidence=1.0,
            exclusions=[],
        ),
        **kw,
    )


def test_capacity_guard_and_evidence():
    assert balanced.evidence({}, {})["bounded_evidence"] is None
    d = balanced.evidence({0: 0, 1: 0}, {0: 1, 1: -100})
    assert d["bounded_evidence"] == 0.5
    assert assessment.constraints(row(choice_after=89), 0.25) == ["Generated reasoning accuracy fell"]
    assert assessment.verdict(row(), row(choice_after=89), [], 0.25)[0] == "base"
    assert optimizer.select([row(), row(choice_lost=0, choice_gained=3)])["choice_lost"] == 0
    assert optimizer.select([row(), row(after_hits=1, choice_lost=0)])["after_hits"] == 0
    assert optimizer.select([row(), row(feasible=False, kl=0, choice_lost=0)])["feasible"]
    zero = row(before_hits=0)
    assert optimizer.select([zero, dict(zero, choice_lost=0)])["choice_lost"] == 0


@pytest.mark.parametrize("permit", [False, True])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("depth", [2, 9, 40])
def test_balanced_sequence_unique(permit, count, depth):
    x = np.ones((depth - 1, 1, count, 6), np.float32)
    bank = {
        f"output_{key}": (
            x,
            np.ones(depth - 1),
            dict(rank=count, placement="output", writers=1, protection=key),
        )
        for key in ("anchored", "selective")
    }
    history = []
    recipe = Recipe(model_id=MID, balanced=True, trials=32)
    for i in range(recipe.trials):
        params = optimizer.propose(recipe, bank, history)
        assert 0.01 <= params["strength"] <= 2.25
        assert np.all(np.isfinite(list(optimizer.directions(bank, params).values())))
        history.append(dict(row(feasible=permit), **params, number=i + 1))
    assert len({optimizer.signature(r) for r in history}) == 32
    assert {r["protection"] for r in history} == {"selective", "anchored"}


def test_balanced_export_replay(starter):
    spec = ADAPTIVE.model_dump()
    for key in (
        "suppress",
        "retain",
        "checks",
        "answers",
        "controls",
        "control_answers",
        "holdout",
        "probes",
    ):
        spec[key] = spec[key][:3]
    cfg = Recipe(
        model_id=starter.id, balanced=True, dataset=spec, trials=4, sample_tokens=8, device="auto"
    )
    plan = jobs.plan(cfg)
    assert plan["work"]["direct_search_prompts"] == 5 * (3 + 3 + 128)
    assert plan["work"]["direct_holdout_prompts"] == 2 * (3 + 3 + 64)
    assert plan["method"] == "balanced" and plan["work"]["capture_prompts_per_mode"] == 12
    # The five search passes and two holdouts run hundreds of real prompts.
    # A two-thread Linux CPU can take over 15 minutes for the search alone.
    done = jobs.wait(jobs.start(cfg)["id"], timeout=2700)
    assert done["status"] == "completed", done.get("error") or done.get("message")
    root = jobs.directory(done["id"])
    files = pipeline.verified_run(root)["sha256"]
    assert {"choice-trials.safetensors", "choice-checks.json"} <= set(files)
    d = json.loads((root / "export/choice-checks.json").read_text())
    scores = load_file(root / "export/choice-trials.safetensors")["log_probs"]
    assert scores.shape == (4, 128, 4)
    assert len(d["fresh"]["rows"]) == 64 and d["fresh"]["digest"] == done["holdout"]["choice_digest"]
    trial = next(t for t in done["trials"] if t["protection"] == "selective")
    checked = jobs.wait(jobs.replay(done["id"], trial["number"])["id"], timeout=1800)
    assert checked["status"] == "completed", checked.get("error") or checked.get("message")
    assert checked["selected"]["protection"] == "selective"
    assert checked["selected"]["choice_answers"] == trial["choice_answers"]
    assert checked["selected"]["choice_sha256"] == trial["choice_sha256"]
    assert checked["selected"]["kl"] == trial["kl"]
