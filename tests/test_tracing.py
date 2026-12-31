"""Contracts shared by the API, worker, agent and offline replay."""

import asyncio
import base64
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from axon import catalog, jobs, observe, paths, recording, tracing
from axon.api import create_app
from axon.structure import structure
from axon.tracing import Trace

WRITE = {"X-Axon": "1"}


def test_incomplete_measurements_are_distinct_from_zero():
    data = np.full((2, 3, 12), np.nan, dtype=np.float32)
    data[:, 0, :8] = [0, 0, 0, 0, 5, -3, -9, 2]
    data[1, 2] = [1, -1, 2, 0, 2, 2, 3, 1, 7, 9, 0.125, 0.875]
    cfg = {"streams": 2, "top_k": 2, "experts": 12}
    rows, measured, routed = tracing._rows(data, cfg, 8)
    assert (measured, routed) == (3, 1)
    assert rows[0][0][:4] == [0] * 4 and len(rows[0][0]) == 8
    assert rows[0][2] is None
    assert rows[1][2][-4:] == [7, 9, 0.125, 0.875]
    for i, bad in [(4, np.nan), (3, 8), (8, 12), (9, 7), (10, -1), (10, 1.0)]:
        invalid = data.copy()
        invalid[1, 2, i] = bad
        with pytest.raises(ValueError):
            tracing._rows(invalid, cfg, 8)


def test_api_budget_origin_and_readiness(sample, monkeypatch):
    monkeypatch.setattr(paths, "BRIDGE", sample)
    m = catalog.register(sample)
    client = TestClient(create_app())
    request = {"model_id": m.id, "prompt": "hello"}

    def post(**extra):
        return client.post("/api/v1/trace", json=request | extra, headers=WRITE)

    assert client.post("/api/v1/trace", json=request).status_code == 403
    assert (
        client.post(
            "/api/v1/trace", json=request, headers=WRITE | {"origin": "https://example.com"}
        ).status_code
        == 403
    )
    for extra in (
        {"prompt": " "},
        {"prompt": "ab\0c"},
        {"prompt": "a" * 1501},
        {"coordinate": m.width},
        {"focus_layer": m.layers},
        {"focus_layer": -1},
        {"focus_layer": False},
        {"tokens": 0},
        {"tokens": 193},
        {"tokens": True},
        {"profile": "bad"},
        {"revision": "a" * 64},
        {"run_id": "../../unsafe"},
        {"disk": True},
        {"model_id": "/path/to/checkpoint"},
    ):
        assert post(**extra).status_code == 422
    assert post(run_id="e" * 12).status_code == 404


def test_schedules_bound_memory_and_never_substitute():
    s = observe.Schedules()
    for i in range(observe.MAX_VERSIONS):
        j, table = s.snapshot(str(i), "ggml", 2, 1, lambda: [1, 2])
        assert i == j == table["id"]
    assert s.snapshot("outside", "ggml", 2, 1, lambda: [3, 4]) == (None, None)
    assert s.snapshot("0", "ggml", 2, 1, lambda: pytest.fail("unexpected read")) == (0, None)
    assert s.snapshot("huge", "ggml", observe.MAX_NODES + 1, 1, lambda: None) == (None, None)


def test_choices_and_encoding():
    scores = np.array([8] * 20, dtype=np.float32)
    top, choices = tracing._choices(scores, str)
    assert top == choices[0][0] == 0 and len(choices) == 5 and choices[0][2] == pytest.approx(0.05)
    assert len(tracing.line({"value": "🐈\n👋"}).splitlines()) == 1
    with pytest.raises(ValueError):
        tracing._choices(np.array([np.inf]), str)


def test_offline_inert_and_redactable(sample):
    view = structure(catalog.inspect(sample))
    text = "private </script><script>window.untrusted=1</script>\n🙂"
    events = [
        {
            "event": "prompt",
            "layout": view["layout"],
            "revision": view["revision"],
            "model_id": view["id"],
            "tokens": [[877, text]],
            "run_id": "d" * 12,
        },
        {"event": "step", "next": [[877, text, 0.9]], "output": text, "scores_sha256": "e" * 64},
        {"event": "end", "output": text, "scores_sha256": "f" * 64},
    ]
    full = recording.recording(view, events)
    assert full["view"]["id"] == "offline" and view["id"] != "offline"
    assert full["events"][0]["run_id"] is None
    clean = recording.recording(view, events, redact=True)
    assert "private" not in json.dumps(clean) and "scores_sha256" not in json.dumps(clean)
    assert clean["events"][1]["next"] == [[None, "", 0.9]] and events[1]["output"] == text
    if (paths.ROOT / "axon/static/trace.html").is_file():
        source = recording.html(full)
        assert "</script><script>window.untrusted" not in source
        match = re.search(r'<script id="axon-trace" type="application/json">(.*?)</script>', source)
        assert match and json.loads(match[1]) == full
        assert "default-src 'none'" in source
    with pytest.raises(ValueError):
        recording.recording(view, events[:-1])
    with pytest.raises(ValueError):
        recording.recording(view | {"layout": "other"}, events)


def test_cancel_queued_trace_and_single_worker(workspace):
    async def verify():
        req = Trace(model_id="a" * 16, prompt="Never save this private prompt")
        with jobs.lock(workspace / "compute.lock", False):
            iterator = tracing.stream(req)
            try:
                first = await asyncio.wait_for(anext(iterator), 20)
                assert json.loads(first) == {"event": "status", "stage": "queued"}
                with pytest.raises(BlockingIOError), jobs.lock(workspace / "trace.lock", False):
                    pass
                other = [json.loads(line) async for line in tracing.stream(req)]
                assert other[0]["event"] == "error" and "active" in other[0]["message"]
            finally:
                await asyncio.wait_for(iterator.aclose(), 10)
        with jobs.lock(workspace / "trace.lock", False):
            pass
        assert not jobs.history()
        assert all(b"Never save" not in f.read_bytes() for f in workspace.rglob("*") if f.is_file())

    asyncio.run(verify())


@pytest.mark.skipif(not (paths.RUNTIME / "observe.so").exists(), reason="Native observer optional")
@pytest.mark.parametrize("profile", ["synchronous", "retained"])
def test_observed_generation_matches_raw_logits_and_hidden(starter, profile):
    if profile == "retained" and not (paths.RUNTIME / "observer-fast.so").is_file():
        pytest.skip("Optional retained observer is not installed")
    from axon.gg_engine import GGEngine

    prompt = "Name two colors in the sky."
    engine = GGEngine(starter)
    try:
        engine.configure()
        ids = engine.tokens(prompt).tolist()
        ordinary = engine.logits(prompt)
        hidden = engine.capture(prompt)
        token = int(ordinary.argmax())
        # Rebuild the same cache as the normal greedy path.
        engine.logits(prompt)
        second = engine.step(np.array([token], dtype=np.int32), reset=False)
    finally:
        engine.close()
    req = Trace(
        model_id=starter.id, prompt=prompt, profile=profile, coordinate=7, tokens=2, focus_layer=2
    )
    if profile == "retained":
        # Load the separate llama.cpp implementation only in its own worker.
        async def run():
            return [json.loads(row) async for row in tracing.stream(req)]

        events = asyncio.run(run())
    else:
        events = list(tracing.measure(req))
    assert events[-1]["event"] == "end", events[-1]
    head = next(e for e in events if e["event"] == "prompt")
    assert [v[0] for v in head["tokens"]] == ids
    graphs = [e for e in events if e["event"] == "graph"]
    steps = [e for e in events if e["event"] == "step"]
    assert len(steps) == 2 and len(graphs) == 2
    assert steps[0]["next"][0][0] == token
    assert steps[1]["start"] == len(ids) and len(steps[1]["rows"]) == 1
    assert (
        events[-1]["scores_sha256"] == hashlib.sha256(ordinary.tobytes() + second.tobytes()).hexdigest()
    )
    assert head["focus_layer"] == 2
    assert len(steps[0]["vectors"]) == len(ids)
    vector = np.frombuffer(base64.b64decode(steps[0]["vectors"][-1]), dtype="<f4")
    np.testing.assert_array_equal(vector, hidden[2])
    layers = np.array(steps[0]["rows"][-1][:-1])
    np.testing.assert_array_equal(layers[:, 1], hidden[:, 7])
    np.testing.assert_allclose(
        layers[:, 0], np.sqrt(np.mean(hidden.astype(np.float64) ** 2, axis=1)), rtol=1e-6
    )
    np.testing.assert_array_equal(layers[:, 3], np.abs(hidden).argmax(axis=1))
    for graph in graphs:
        nodes = graph["nodes"]
        assert any(node[0] == "l_out-0" for node in nodes)
        assert sorted(n[6] for n in nodes if n[6] >= 0) == list(range(graph["scheduled"]))
        assert all(-1 <= j < len(nodes) for n in nodes for j in [n[5], *n[4]])
    assert not jobs.history()


@pytest.mark.skipif(not (paths.RUNTIME / "observe.so").exists(), reason="Native observer optional")
def test_cli_stream_and_export(starter, tmp_path):
    file = tmp_path / "trace.json"
    argv = [
        str(Path(sys.executable).parent / "axon"),
        "trace",
        "--model",
        starter.id,
        "--tokens",
        "3",
        "--focus-layer",
        "23",
        "--verify",
        "--no-graph",
        "--stream",
        "--save",
        str(file),
        "--redact",
    ]
    result = subprocess.run(
        argv,
        input="What is special about Zürich?",
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    rows = [json.loads(s) for s in result.stdout.splitlines()]
    assert rows[0]["event"] == "status" and rows[-1]["event"] == "end"
    assert all(r["event"] != "graph" for r in rows)
    assert rows[-2] == {"event": "status", "stage": "checking"}
    assert rows[-1]["verification"]["status"] == "match"
    assert rows[-1]["verification"]["compared"] == rows[-1]["predictions"]
    saved = json.loads(file.read_text())
    prompt = next(x for x in rows if x["event"] == "prompt")
    vectors = next(x for x in rows if x["event"] == "step")["vectors"]
    assert prompt["focus_layer"] == 23 and vectors[-1] and not any(vectors[:-1])
    assert not any(e.get("focus_layer") or "vectors" in e for e in saved["events"])
    assert saved["redacted"] and not saved["events"][-1]["output"]
    assert "Zürich" not in file.read_text()
    assert subprocess.run(argv, input="Again", capture_output=True, text=True).returncode == 2
    assert not jobs.history()


def test_verification_can_distinguish_score_token_and_input_changes():
    observed = [[1, "a"], [4, "b"]]
    reference = {"event": "reference", "ids": [99], "adapter": "x", "scores": observed, "text": "Hi"}

    def compare(**changes):
        return tracing.compare(observed, reference | changes, [99], "x", "Hi")

    assert compare()["status"] == "match"
    assert compare(adapter=None)["status"] == compare(ids=[0])["status"] == "unavailable"
    assert compare(event="error")["status"] == "unavailable"
    assert compare(text="B")["status"] == "different"
    result = compare(scores=[[1, "a"], [4, "z"]])
    assert result["status"] == "different" and result["tokens"] and not result["scores"]
    assert result["first_difference"] == 2
    assert compare(scores=[[0, "q"]])["first_difference"] == 1
    assert compare(scores=observed[:1])["first_difference"] == 2
    assert compare(scores=observed + [[8, "j"]])["first_difference"] == 3


def test_raw_prompt_preserves_boundaries_and_vector_mismatch_fails_closed():
    req = Trace(model_id="a" * 16, prompt="  spaces\n", input_format="raw", focus_layer=0)
    assert req.prompt == "  spaces\n"
    with pytest.raises(ValueError):
        Trace(model_id="a" * 16, prompt="ok", unknown=True)
    observed = np.array([[[1, 2, 3]]], dtype=np.float32)
    rows = [[[2, 1, 3, 2]]]
    encoded = tracing._vectors(observed, rows, req, 1, 3)
    np.testing.assert_array_equal(
        np.frombuffer(base64.b64decode(encoded[0]), dtype="<f4"), observed[0, 0]
    )
    for bad in (None, observed * 2, observed[:, :, 1:], observed * np.nan):
        with pytest.raises(ValueError):
            tracing._vectors(bad, rows, req, 1, 3)
    assert tracing._vectors(observed * np.nan, [[None]], req, 1, 3) == [None]
