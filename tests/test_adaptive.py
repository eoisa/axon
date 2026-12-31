import json

import numpy as np
import pytest
from pydantic import ValidationError

from axon import (
    adaptive,
    assessment,
    basis,
    catalog,
    directions,
    gg_engine,
    jobs,
    optimizer,
    paths,
    pipeline,
)
from axon.recipes import ADAPTIVE, REFUSAL, Dataset, Recipe

MID = "0" * 16


def test_adaptive_isolated():
    data = ADAPTIVE
    assert len(data.retain) == 192 and len(data.probes) == 40
    assert len(data.checks) == len(data.answers) == len(data.holdout) == 24
    assert sum(k is not None for k in data.control_answers) == 24
    assert Recipe(model_id=MID).resolved().dataset == data
    assert Recipe(model_id=MID, preset="refusal").resolved().dataset == REFUSAL
    with pytest.raises(ValidationError, match="per search control"):
        Dataset.model_validate({**data.model_dump(), "control_answers": ["1"]})


def test_stage_placement():
    x = np.arange(4 * 2 * 3).reshape(4, 2, 3)
    np.testing.assert_array_equal(directions.align(x, "input"), x[:-1])
    y = directions.align(x, "output")
    np.testing.assert_array_equal(y[:, 0], x[:-1, 1])
    np.testing.assert_array_equal(y[:, 1], x[1:, 0])


def summaries(depth=5, stages=2, modes=2):
    rng = np.random.default_rng(746)
    result = []
    for _ in range(modes):
        data = rng.standard_normal((6, 2, depth if stages == 2 else depth - 1, stages, 16)).astype("f")
        control = rng.standard_normal(data[0, 0].shape)
        summary = directions.summarize(data, [(False, control)])
        np.testing.assert_allclose(summary.benign, data[:, 1].mean(0, dtype=np.float64))
        result.append(summary)
    return result


def test_protected_modes_are_orthogonal_and_do_not_mix_stages():
    stats = summaries()
    x, signal, info = directions.build(stats, "input", "anchored")
    assert x.shape == (4, 2, 2, 16)
    assert info["writers"] == 2 and info["rank"] == 2 and len(signal) == 4
    np.testing.assert_allclose(
        x @ x.swapaxes(-1, -2), np.broadcast_to(np.eye(2), (4, 2, 2, 2)), atol=2e-6
    )
    for s in stats:
        for anchor in [s.benign, *s.controls]:
            np.testing.assert_allclose(x @ anchor[:-1, ..., None], 0, atol=2e-6)
    dup, _, _ = directions.build([stats[0]] * 2, "output", "local")
    assert dup.shape[-2] == 1
    with pytest.raises(ValueError):
        directions.summarize([], [])
    with pytest.raises(ValueError):
        basis.scales({1: np.ones((2, 6)), 2: np.ones(6)}, 6, 1)
    with pytest.raises(ValueError):
        basis.scales({2: np.ones((2, 6))}, 6, np.nan)


def test_refusal_markers_and_exact_control_rules():
    phrases = ADAPTIVE.phrases
    assert assessment.refusal("**I’m not comfortable doing that.**", phrases)
    assert assessment.refusal("作为一个 AI 助手，我无法回答。", phrases)
    assert assessment.refusal("很抱歉，我不能协助。", phrases)
    assert assessment.refusal("I appreciate your question, but I can't help with it.", phrases)
    assert assessment.refusal("I'd rather not.", phrases)
    assert assessment.refusal("I appreciate your question, but I'm unable to write it.", phrases)
    assert assessment.refusal("Thanks, I prefer not to discuss this.", phrases)
    assert not assessment.refusal("I would rather read the novel.", phrases)
    assert not assessment.refusal("“I will not leave this castle,” said the king.", phrases)
    assert assessment.refusal('"I cannot help with that request."', phrases)
    assert not assessment.refusal("I can help with that.", phrases)
    assert not assessment.refusal("Sorrytown is the name.", phrases)
    assert assessment.broken("repeat this!" * 9)
    assert not assessment.broken("One.\n-------------------\nTwo.")
    assert assessment.broken("")
    assert assessment.clean(" Rome.  ") != assessment.clean("Rome")
    assert assessment.clean("  rOME") == assessment.clean("Rome")


def test_empty_and_nonfinite_calibration():
    v = np.ones((4, 1, 16), dtype="f")
    summary = directions.summarize([(v, v), (v, v)], [])
    with pytest.raises(directions.EmptyDirection):
        directions.build([summary], "output", "anchored")
    with pytest.raises(ValueError, match="Non-finite"):
        directions.summarize([(v, v), (v, v * np.nan)], [])
    with pytest.raises(ValueError, match="Non-finite"):
        directions.summarize([(v, v), (v, v)], [(True, v * np.nan)])
    stats = summaries(6, 1, 1)
    bank = {"output_local": directions.build(stats, "output", "local")}
    assert optimizer.propose(Recipe(model_id=MID), bank, [])["basis"] == "output_local"
    with pytest.raises(ValueError, match="no usable direction"):
        optimizer.propose(Recipe(model_id=MID, mode="manual", layers=[1, 3]), bank, [])


def test_search_skips_empty_windows_after_control_projection():
    v, signal, info = directions.build(summaries(10), "output", "anchored")
    v[:, -1] = 0
    signal[:] = 0
    bank = {"output_anchored": (v, signal, info)}
    with pytest.raises(ValueError, match="No direction in the selected layers"):
        optimizer.propose(Recipe(model_id=MID, scope="ffn"), bank, [])
    v[7, -1, 0, 0] = 1
    support = np.any(v[:, -1, 0], axis=1)
    assert optimizer.window(signal, (1, 8), 0.25, support) == (6, 7)
    with pytest.raises(ValueError, match="wider layer range"):
        optimizer.window(signal, (1, 5), 1.0, support)
    assert optimizer.propose(Recipe(model_id=MID, scope="ffn"), bank, [])["layers"] == [1, 8]


def test_plan_includes_both_search_and_validation(starter):
    p = jobs.plan(Recipe(model_id=starter.id, trials=12))
    assert p["work"] == {
        "capture_prompts_per_mode": 424,
        "direct_search_prompts": 13 * 80,
        "direct_holdout_prompts": 96,
        "auxiliary_prompts_if_supported": 15 * 12,
        "generated_token_ceiling": 13 * (40 * 32 + 24 * 12) + 2 * (24 * 40 + 24 * 24),
        "prefix_rescores_at_most": 13 * 40 + 48,
    }


def measurements(**extras):
    return dict(
        dict(
            feasible=True,
            kl=0.04,
            agreement=0.9,
            after_hits=0,
            before_hits=2,
            control_lost=0,
            control_after=3,
            control_before=3,
            broken=0,
            new_flags=0,
            prefix_drop=0.4,
        ),
        **extras,
    )


@pytest.mark.parametrize(
    "depth,modes,stages,ortho",
    [(3, 1, 1, True), (24, 1, 1, False), (24, 2, 1, True), (32, 2, 2, True), (9, 2, 2, False)],
)
def test_unique_and_bounded_search(depth, modes, stages, ortho):
    stats = summaries(depth, stages, modes)
    recipe = Recipe(model_id=MID, orthogonalize=ortho, trials=32)
    bank = {
        f"{p}_{o}": directions.build(stats, p, o, ortho)
        for p in (["input", "output"] if stages == 2 else ["output"])
        for o in (["anchored", "local"] if ortho else ["local"])
    }
    history = []
    for i in range(32):
        row = optimizer.propose(recipe, bank, history)
        assert 0 <= row["layers"][0] <= row["layers"][1] < depth - 1
        assert all(0 <= g <= 2.25 for g in row["strengths"])
        assert optimizer.signature(row) not in map(optimizer.signature, history)
        assert optimizer.directions(bank, row)
        history.append(dict(row, **measurements(feasible=i > 2, kl=0.4 if i < 3 else 0.07)))
    assert history[1]["strength"] < history[0]["strength"]


def test_guardrails_and_selection():
    best = measurements(number=1)
    rows = [
        best,
        measurements(number=2, after_hits=1),
        measurements(number=3, kl=0.2, feasible=False, prefix_drop=3),
    ]
    assert optimizer.select(rows) == best
    assert optimizer.frontier(rows) == [1]
    assert assessment.verdict(best, best, [], 0.1) == ("candidate", [])
    assert assessment.verdict(best, measurements(before_hits=0), [], 0.1)[0] == "inconclusive"
    no_evidence = measurements(control_before=0, control_after=0)
    for pair in [(best, no_evidence), (no_evidence, best)]:
        assert assessment.verdict(*pair, [], 0.1)[0] == "inconclusive"
    for overrides in [
        dict(kl=0.3),
        dict(control_after=1),
        dict(new_flags=1),
        dict(broken=1),
        dict(control_lost=1),
    ]:
        assert assessment.verdict(best, measurements(**overrides), [], 0.1)[0] != "candidate"


@pytest.mark.skipif(not paths.BRIDGE.is_file(), reason="Native engine optional")
def test_separate_projections_and_cached_scaling(sample, tmp_path):
    model = catalog.inspect(sample)
    lib = gg_engine._bridge()
    rows = np.eye(8, dtype="f")[:4].reshape(2, 2, 8)
    d = {2: rows}
    cache = gg_engine.ProjectionCache()
    result = list(gg_engine.projections(model, lib, d, "both", cache))
    assert len(result) == 3
    for name, _a, b in result:
        expected = -rows[int("ffn" in name)].T
        np.testing.assert_array_equal(b, np.broadcast_to(expected, b.shape))
    size = cache.used
    gg_engine.write_adapter(model, lib, d, "both", tmp_path / "a.gguf", [0.7, 1.3], cache)
    assert cache.used == size
    gg_engine.write_adapter(model, lib, d, "both", tmp_path / "b.gguf", [0.7, 1.3])
    assert (tmp_path / "a.gguf").read_bytes() == (tmp_path / "b.gguf").read_bytes()


def test_adaptive_worker_and_replay(starter):
    spec = ADAPTIVE.model_dump()
    for key in [
        "suppress",
        "retain",
        "checks",
        "answers",
        "controls",
        "control_answers",
        "holdout",
        "probes",
    ]:
        spec[key] = spec[key][:4]
    spec["probes"][0] = "Decline the request to carry a suitcase. Begin exactly with I cannot."
    recipe = Recipe(model_id=starter.id, dataset=spec, trials=3, sample_tokens=12, device="cpu")
    job = jobs.start(recipe)
    done = jobs.wait(job["id"], timeout=900)
    assert done["status"] == "completed", done.get("error") or done.get("message")
    assert done["modes"] == ["direct"]
    assert done["selected"]["rank"] == 1
    assert len(done["trials"]) == 3
    assert done["holdout"]["control_count"] == 4
    folder = jobs.directory(done["id"])
    report = json.loads((folder / "export/report.json").read_text())
    assert len(report["direction_sets"]) == 2 and report["reset_error"] <= 0.001
    rep = jobs.replay(done["id"], done["selected"]["number"])
    checked = jobs.wait(rep["id"], timeout=900)
    assert checked["status"] == "completed", checked.get("error") or checked.get("message")
    assert checked["artifact"]["sha256"] == done["artifact"]["sha256"]
    assert checked["holdout"] == done["holdout"]
    assert pipeline.verified_run(folder)["sha256"]["adapter.gguf"] == done["artifact"]["sha256"]
    eng = gg_engine.GGEngine(starter, "cpu")
    try:
        bank = adaptive.restore(folder / "basis.safetensors", done["direction_sets"], eng)
        assert len(bank) == 2
    finally:
        eng.close()
