"""Numerical and provenance checks for the matched-path comparison."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from axon import catalog, contrasts, control, gg_engine, paths, recording, tracing
from axon.api import create_app
from axon.structure import structure


def test_weight_contract_and_bounds(sample):
    m = catalog.register(sample)
    base = {"model_id": m.id}
    q = {
        "a": base,
        "b": base,
        "layer": 2,
        "name": "blk.2.ffn_down_exps.weight",
        "plane": 2,
        "column": 12,
    }
    client = TestClient(create_app())
    endpoint = "/api/v1/weights/compare"
    assert client.post(endpoint, json=q).status_code == 403

    def post(**extra):
        return client.post(endpoint, headers={"X-Axon": "1"}, json=q | extra)

    response = post()
    assert response.status_code == 200
    tile = response.json()
    assert tile["a"] == tile["b"] and tile["a"][0][0] == 268 and tile["elements"] == 32
    assert tile["rms"] == tile["max_abs"] == tile["changed"] == 0
    assert post(survey=True).json()["method"] == "exact_low_rank"
    for extra in (
        {"layer": 1},
        {"plane": 3},
        {"columns": 65},
        {"rows": 33},
        {"row": True},
        {"a": base | {"adapter": "a" * 64}},
        {"b": base | {"revision": "e" * 64}},
    ):
        assert post(**extra).status_code == 422


def test_gram_matches_explicit_updates_different_ranks_and_experts():
    rng = np.random.default_rng(42)

    def checkpoint(rank):
        x = rng.normal(size=(5, rank, 32))
        y = rng.normal(size=(5, 16, rank))
        return SimpleNamespace(
            factors={"a": True}, dims=lambda name: (32, 16, 5), matrices=lambda name: (x, y)
        ), y @ x

    a, x = checkpoint(1)
    b, y = checkpoint(4)
    assert contrasts.factor_energy(a, b, "a") == pytest.approx(np.square(y - x).sum(), rel=1e-12)
    assert contrasts.factor_energy(a, a, "a") == pytest.approx(0, abs=1e-10)


@pytest.mark.skipif(not paths.BRIDGE.is_file(), reason="Native engine optional")
def test_weight_deltas_apply_real_adapter_on_selected_expert(sample, tmp_path, monkeypatch):
    m = catalog.register(sample)
    original = sample.read_bytes()
    d = np.arange(1, 9, dtype=np.float32)
    d /= np.linalg.norm(d)
    adapter = tmp_path / "adapter.gguf"
    gg_engine.write_adapter(m, gg_engine._bridge(), {1: d}, "both", adapter, [0.75])
    monkeypatch.setattr(tracing, "_adapter", lambda model, r: (tmp_path, "a" * 64))
    a = contrasts.Source(model_id=m.id)
    b = contrasts.Source(model_id=m.id, run_id="0" * 12, adapter="a" * 64)
    q = contrasts.Delta(a=a, b=b, layer=1, plane=2, name="blk.1.ffn_down_exps.weight")
    tile = contrasts.compare(q)
    x, y = contrasts.Checkpoint(b).matrices(q.name)
    np.testing.assert_allclose(tile["delta"], y[2].astype(float) @ x[2].astype(float), atol=1e-10)
    assert tile["changed"] and tile["applied"] == [False, True]
    stats = contrasts.compare(q.model_copy(update={"survey": True}))
    assert [r["changed"] for r in stats["layers"]] == [0, 3, 0, 0]
    with pytest.raises(ValueError, match="Adapter changed"):
        contrasts.Checkpoint(b.model_copy(update={"adapter": "b" * 64}))
    assert sample.read_bytes() == original


def test_reference_invariants():
    path = control.PathControl(
        model_id="a" * 16,
        revision="b" * 64,
        topology="c" * 64,
        vocabulary="d" * 64,
        inputs=[1, 2],
        targets=[3, 4],
    )
    view = {
        "id": path.model_id,
        "revision": path.revision,
        "topology": path.topology,
        "vocabulary": path.vocabulary,
    }
    path.verify(view, 2)
    path.verify(view | {"id": "f" * 16}, 2)
    for extra in ({"revision": "f" * 64}, {"topology": "e" * 64}, {"id": "f" * 16, "vocabulary": None}):
        with pytest.raises(ValueError):
            path.verify(view | extra, 2)
    with pytest.raises(ValueError, match="prediction limit"):
        path.verify(view, 3)
    with pytest.raises(ValueError, match="formatted prompt"):
        path.check_inputs([1, 1])
    with pytest.raises(ValueError, match="outside"):
        path.token(1, 4, lambda t: False)
    with pytest.raises(ValueError, match="stop token"):
        path.token(0, 9, lambda t: True)
    with pytest.raises(ValidationError):
        control.PathControl(**(path.model_dump() | {"targets": [True]}))


@pytest.mark.skipif(not (paths.RUNTIME / "observe.so").exists(), reason="Native observer optional")
def test_follow_an_alternate_choice_and_replay_through_cli(starter, tmp_path):
    async def run(spec):
        events = [json.loads(line) async for line in tracing.stream(spec)]
        assert events[-1]["event"] == "end", events[-1]
        assert events[-1]["verification"]["status"] == "match"
        return events

    trace = tracing.Trace(
        model_id=starter.id,
        graph=False,
        prompt="Write a short poem about a rainbow and a river.",
        tokens=4,
        verify=True,
    )
    view = structure(starter)
    events = asyncio.run(run(trace))
    path = control.from_recording(recording.recording(view, events))
    choices = next(e["next"] for e in events if e["event"] == "step")
    path.targets[0] = choices[1][0]
    forced = asyncio.run(run(trace.model_copy(update={"control": path})))
    steps = [e for e in forced if e["event"] == "step"]
    assert steps[0]["agreed"] is False
    assert steps[0]["next"][0] == choices[0]
    assert steps[0]["forced"][2] == pytest.approx(choices[1][2], rel=1e-5)
    assert [e["forced"][0] for e in steps] == path.targets
    hidden = recording.recording(view, forced, redact=True)
    assert all(e["forced"][:2] == [None, ""] for e in hidden["events"] if e["event"] == "step")
    with pytest.raises(ValueError, match="unredacted"):
        control.from_recording(hidden)
    replay = tmp_path / "follow.json"
    replay.write_text(json.dumps(recording.recording(view, forced)))
    command = [
        str(Path(sys.executable).parent / "axon"),
        "trace",
        "--model",
        starter.id,
        "--prompt",
        trace.prompt,
        "--follow",
        str(replay),
        "--verify",
        "--no-graph",
    ]
    result = json.loads(
        subprocess.run(command, capture_output=True, check=True, text=True, timeout=90).stdout
    )
    assert result["sampling"] == "teacher_forced"
    assert result["predictions"] == len(path.targets) > result["matched_choices"]
    assert result["verification"]["status"] == "match"
