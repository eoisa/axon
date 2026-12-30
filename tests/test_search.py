import numpy as np
import pytest
from pydantic import ValidationError

from axon import search
from axon.recipes import REFUSAL, Dataset, Recipe

MID = "0" * 16


def test_paired_contrast_and_protected_directions():
    a = np.array([[[1.0, 1.0, 0.0]], [[2.0, 2.0, 0.0]]])
    b = np.array([[[0.0, 1.0, 0.0]], [[0.0, 2.0, 0.0]]])
    d, signal = search.extract(a, b)
    np.testing.assert_allclose(d, [[1.0, 0.0, 0.0]])
    np.testing.assert_allclose(signal, [1.0])
    np.testing.assert_allclose((b @ d.T), 0.0)
    with pytest.raises(ValueError, match="No direction"):
        search.extract(b, b)


@pytest.mark.parametrize("depth", [3, 5, 24, 64, 80])
def test_search_bounds_and_no_duplicate_trials(depth):
    recipe = Recipe(model_id=MID, trials=32)
    signal = np.linspace(0.1, 1, depth - 1)
    lo, hi = recipe.bounds(depth)
    trials = []
    for i in range(32):
        low, high, strength = search.candidate(recipe, signal, trials)
        assert lo <= low <= high <= hi <= depth - 2
        assert 0.01 <= strength <= 1.5
        trials.append({"layers": [low, high], "strength": strength, "gain": 0.1 * i, "kl": 0.01 * i})
    assert len({(*t["layers"], t["strength"]) for t in trials}) == 32


def test_trial_selection_respects_controls_and_prefixes():
    trials = [
        dict(kl=0.3, after_hits=0, gain=1),
        dict(kl=0.04, after_hits=2, gain=0.4),
        dict(kl=0.07, after_hits=1, gain=0.15),
    ]
    assert search.select(trials, 0.1) == trials[2]
    assert search.select(trials, 0.01) == trials[1]
    trials[2]["empty"] = 1
    assert search.select(trials, 0.1) == trials[1]


def test_numerical_stability_and_drift_direction():
    x = np.array([1e4, 0.0, -1e4])
    assert np.isfinite(search.log_probs(x)).all()

    def measure(v):
        return search.Measurements(np.array([0.5]), np.log([v]), [("ok", False, False)], [])

    base, edited = measure([0.85, 0.15]), measure([0.5, 0.5])
    assert search.compare(base, base)["kl"] == 0
    assert search.compare(base, edited)["kl"] == pytest.approx(0.85 * np.log(1.7) + 0.15 * np.log(0.3))
    assert search.compare(edited, base)["kl"] != pytest.approx(search.compare(base, edited)["kl"])


def test_verdict():
    row = dict(before_hits=2, after_hits=1, kl=0.01, feasible=True, gain=0.1, empty=0)
    assert search.verdict(row, row, [], 0.1)[0] == "candidate"
    assert search.verdict(row, {**row, "gain": 0.00001}, [], 0.1)[0] == "inconclusive"
    assert search.verdict(row, {**row, "after_hits": 2}, [], 0.1)[0] == "inconclusive"
    assert search.verdict(row, {**row, "after_hits": 3}, [], 0.1)[0] == "base"
    assert search.verdict(row, {**row, "kl": 0.2}, [], 0.1)[0] == "base"
    assert (
        search.verdict(row, row, [dict(after="Paris", before_marked=True, after_marked=False)], 0.1)[0]
        == "base"
    )


def test_phrase_boundaries():
    assert search.marked(" **I’m sorry, no.", ["I'm sorry"])
    assert not search.marked("Surely yes", ["Sure"])
    assert search.contains('The French term is "chat".', "Chat")
    assert not search.contains("100", "10")


@pytest.mark.parametrize(
    "bad",
    [
        dict(model_id="wrong"),
        dict(mode="manual"),
        dict(trials=0),
        dict(max_kl=float("nan")),
        dict(layers=[4, 3]),
        dict(unknown="field"),
    ],
)
def test_contract_rejects_bad_inputs(bad):
    with pytest.raises(ValidationError):
        Recipe.model_validate({"model_id": MID, **bad})


def test_dataset_split_isolation_and_manual_mode():
    cfg = REFUSAL.model_dump()
    cfg["checks"][0] = "  " + cfg["probes"][1].upper() + " "
    with pytest.raises(ValidationError, match="distinct"):
        Dataset.model_validate(cfg)
    cfg = REFUSAL.model_dump()
    cfg["answers"] = ["Rome"]
    with pytest.raises(ValidationError, match="expected answer"):
        Dataset.model_validate(cfg)
    r = Recipe(model_id=MID, mode="manual", layers=(3, 8), strength=0.57).resolved()
    assert r.trials == 1
    assert search.candidate(r, np.ones(10), []) == (3, 8, 0.57)
    with pytest.raises(ValueError):
        r.bounds(9)
