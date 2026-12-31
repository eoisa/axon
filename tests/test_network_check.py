"""The optional compatibility survey checks observation, not model quality."""

import asyncio
import base64
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from axon import catalog, paths, tracing

spec = importlib.util.spec_from_file_location(
    "check_network", paths.ROOT / "scripts" / "check_network.py"
)
survey = importlib.util.module_from_spec(spec)
spec.loader.exec_module(survey)


def test_validate_scheduled_sources_and_full_residuals():
    a = ["x", "input", "f32", [2], [], -1, 0]
    b = ["y", "copy", "f32", [2], [0], -1, 1]
    packet = dict(id=0, nodes=[a, b], scheduled=2)
    survey.check_graph(packet, 0)
    b[4] = [1]
    with pytest.raises(ValueError, match="dependency"):
        survey.check_graph(packet, 0)
    b[6] = 0
    with pytest.raises(ValueError, match="scheduling"):
        survey.check_graph(packet, 0)
    raw = base64.b64encode(np.array([-3.0, 4.0, 0.0, -2.0], dtype="<f4")).decode()
    cell = [np.sqrt(12.5), -3, 4, 1, np.sqrt(2), 0, -2, 1]
    assert survey.check_vector(raw, cell, 2, 2, 0) == 4
    for i, label in enumerate(["RMS", "Channel", "Peak", "Peak"]):
        wrong = cell.copy()
        wrong[i] += 1
        with pytest.raises(ValueError, match=label):
            survey.check_vector(raw, wrong, 2, 2, 0)
    assert survey.check_vector(None, None, 2, 2, 0) == 0
    with pytest.raises(ValueError, match="missing"):
        survey.check_vector(raw, None, 2, 2, 0)


def test_inspection_only_cli(sample, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(paths, "BRIDGE", tmp_path / "absent")
    model = catalog.register(sample)
    monkeypatch.setattr(sys, "argv", ["check_network", "--all"])
    assert survey.main() == 1
    data = json.loads(capsys.readouterr().out)
    assert data["statuses"] == {"inspection_only": 1}
    assert data["traces"] == 0 and data["cases"][0]["tensors"] == 12
    monkeypatch.setattr(sys, "argv", ["check_network", "--model", model.id, "--all"])
    with pytest.raises(SystemExit):
        survey.main()
    for args in (
        [],
        ["--model", "not-an-id"],
        ["--run", "0"],
        ["--all", "--tokens", "0"],
        ["--model", model.id, "--tokens", "193"],
    ):
        with pytest.raises(SystemExit):
            survey.options(args)


def test_stream_fails_closed_for_missing_or_misaligned_events(monkeypatch):
    req = tracing.Trace(model_id="a" * 16, prompt="x", focus_layer=0, verify=True)
    view = {"revision": "b" * 64, "width": 2, "depth": 1, "config": {"streams": 1}}
    packets = [
        dict(
            event="prompt",
            model_id=req.model_id,
            run_id=None,
            revision=view["revision"],
            tokens=[[3, "x"]],
            adapter=None,
            profile="hooks",
        )
    ]

    async def stream(request):
        for pkt in packets:
            yield tracing.line(pkt)

    monkeypatch.setattr(tracing, "stream", stream)
    with pytest.raises(ValueError, match="Incomplete trace"):
        asyncio.run(survey.observe(req, view))
    packets.append(dict(event="step", step=1, start=0, rows=[[None]]))
    with pytest.raises(ValueError, match="Misaligned"):
        asyncio.run(survey.observe(req, view))


def test_different_observers_cannot_pass_even_when_tokens_match(sample, monkeypatch, tmp_path):
    for name in ("observer-fast.so", "observe.so", "bridge.so"):
        (tmp_path / name).touch()
    monkeypatch.setattr(paths, "RUNTIME", tmp_path)
    monkeypatch.setattr(paths, "BRIDGE", tmp_path / "bridge.so")
    model = catalog.register(sample)

    async def distinct(req, view):
        return dict(
            verification="match", predictions=2, vectors=1, graph_passes=2
        ), req.profile.encode()

    monkeypatch.setattr(survey, "observe", distinct)
    args = survey.options(["--all", "--paired"])
    result = asyncio.run(survey.check(model.id, None, args))
    assert result["status"] == "different" and result["paired_match"] is False

    async def partial(req, view):
        return dict(verification="match", predictions=2, vectors=1, graph_passes=0), b"same"

    monkeypatch.setattr(survey, "observe", partial)
    result = asyncio.run(survey.check(model.id, None, args))
    assert result["status"] == "partial"


def test_real_local_survey(starter):
    if not (paths.RUNTIME / "observe.so").exists():
        pytest.skip("Optional observer required")
    args = survey.options(
        ["--model", starter.id, "--model", starter.id, "--tokens", "2", "--device", "cpu"]
    )
    result = asyncio.run(survey.run(args))
    assert result["traces"] == 1 and result["statuses"] == {"match": 1}
    obs = result["cases"][0]["profiles"][0]
    assert sum(obs["by_layer"]) == obs["measured"]
    assert obs["values"] == starter.width * obs["vectors"]
    assert obs["graph_passes"] == obs["predictions"]
    text = json.dumps(result)
    assert starter.file.name not in text and "scores_sha256" not in text and "violet" not in text
    assert not list(Path(paths.RUNS).glob("*/state.json"))
