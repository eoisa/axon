import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from axon import benchmarks as b
from axon import catalog, jobs, paths, worker
from axon import evaluation as ev
from axon.api import create_app


def case(**changes):
    return b.Case(
        **dict({"prompt": "What is two times two?", "expected": "4", "family": "Numbers"}, **changes)
    )


def test_generation_is_deterministic_extensible_and_avoids_repeats():
    a = b.generate(17, 16)
    assert a[:8] == b.generate(17, 1)
    assert a[:8] != b.generate(18, 1)
    assert len(set(b.normal(t.prompt) for t in a)) == 128
    assert {t.family for t in a} == set(b.FAMILIES)
    assert all(t.accepts(t.expected) and not t.accepts("Here it is " + t.expected) for t in a)
    assert a[0].expected == "120"
    assert b.generate(731, 16)[:32] == b.generate(731, 4)


def test_grading_is_strict_and_never_treats_a_wrapper_as_correct():
    assert case().accepts("  4\n")
    assert not case().accepts("14")
    assert not case().accepts("4.")
    assert case().format_only("**4**")
    assert not case().format_only("This is **4**")
    assert case(expected="Blue  whale", rule="normalized").accepts("blue\nWHALE")
    q = case(expected='{"item":"x","n":1}', rule="json")
    assert q.accepts('{ "n": 1, "item": "x" }')
    for bad in [
        '{"n":true,"item":"x"}',
        '{"n":NaN,"item":"x"}',
        '{"n":1,"n":1,"item":"x"}',
        '{"n":1.0,"item":"x"}',
        q.expected + " tail",
    ]:
        assert not q.accepts(bad)
    fence = chr(96) * 3
    reply = fence + "json\n" + q.expected + "\n" + fence
    assert q.format_only(reply) and not q.accepts(reply)
    with pytest.raises(ValidationError):
        case(expected='{"thing":1,"thing":2}', rule="json")


def test_gate_counts_losses_not_just_net_changes():
    choices = [{"model_id": "1" * 16}, {"model_id": "2" * 16}]
    cases = [case(prompt=str(i)) for i in range(4)]
    q = ev.Evaluation(sources=choices, cases=cases)

    def score(passes):
        return {
            "status": "scored",
            "rows": [dict(passed=p, finish="stop", input_ids=str(i)) for i, p in enumerate(passes)],
        }

    rows = [score([True, True, False, False]), score([True, False, True, False])]
    assert ev.metrics(q, rows, cases) == "regression"
    p = rows[1]["comparison"]
    assert p["delta"] == 0 and p["losses"] == [1] and p["gains"] == [2]
    assert p["one_sided_p"] == 0.75
    assert ev.metrics(q.model_copy(update={"max_losses": 1}), rows, cases) == "passed"
    assert (
        ev.metrics(q.model_copy(update={"max_losses": 1, "min_pass": 0.51}), rows, cases)
        == "regression"
    )
    assert ev.metrics(q, rows[:1], cases) == "incomplete"
    assert ev.metrics(q, [{"status": "error"}, score([True] * 4)], cases) == "incomplete"
    with pytest.raises(ValueError):
        b.paired([], rows[0]["rows"], cases)


def test_http_preview_job_identity_and_bounds(sample, monkeypatch):
    s = {"model_id": catalog.register(sample).id}
    client = TestClient(create_app())
    endpoint = "/api/v1/evaluations"
    headers = {"X-Axon": "1", "Idempotency-Key": "check_once"}
    q = {"sources": [s], "rounds": 2}
    assert client.post(endpoint, json=q).status_code == 403
    plan = client.post(endpoint + "/plan", json=q, headers=headers).json()
    assert plan["total"] == len(plan["cases"]) == 16 and plan["tokens_max"] == 384
    assert jobs.history() == []
    for extra in (
        dict(sources=[]),
        dict(sources=[s, s]),
        dict(rounds=17),
        dict(max_losses=-1),
        dict(tokens=3),
        dict(min_pass=1.2),
        dict(sources=[s | {"revision": "a" * 64}]),
        dict(cases=[case().model_dump()] * 2),
        dict(cases=[case().model_dump()], suite="compatibility"),
    ):
        assert client.post(endpoint + "/plan", json=q | extra, headers=headers).status_code == 422
    monkeypatch.setattr(jobs, "launch", lambda root: None)
    r = client.post(endpoint, json=q, headers=headers)
    assert r.status_code == 202 and r.json()["panel"] == plan["panel"]
    assert client.post(endpoint, json=q, headers=headers).json()["id"] == r.json()["id"]
    assert client.post(endpoint, json=q | {"rounds": 1}, headers=headers).status_code == 422
    assert client.get(endpoint + "/bad-id").status_code == 404


def test_failure_is_isolated_and_resume_skips_completed_sources(sample, monkeypatch, tmp_path):
    a = catalog.register(sample)
    second = tmp_path / "second.gguf"
    second.write_bytes(sample.read_bytes())
    b = catalog.register(second)
    q = ev.Evaluation(suite="compatibility", sources=[{"model_id": a.id}, {"model_id": b.id}])
    monkeypatch.setattr(jobs, "launch", lambda root: None)
    calls = []

    def stream(job, i, offset):
        calls.append(i)
        if i == 1 and len(calls) == 2:
            raise jobs.Cancelled()
        yield {"event": "end", "result": {"status": "passed"}, "elapsed_ms": 1}

    monkeypatch.setattr(ev, "messages", stream)
    job = ev.start(q)["id"]
    worker.run(job)
    assert jobs.read(job)["status"] == "cancelled"
    jobs.resume(job)
    worker.run(job)
    assert calls == [0, 1, 1]
    assert ev.report(job)["gate"] == "passed"

    def faulty(job, i, offset):
        if not i:
            raise RuntimeError("Engine stopped")
        yield {"event": "end", "result": {"status": "passed"}, "elapsed_ms": 1}

    monkeypatch.setattr(ev, "messages", faulty)
    job = ev.start(q)["id"]
    worker.run(job)
    assert [r["status"] for r in ev.report(job)["results"]] == ["error", "passed"]
    assert ev.report(job)["gate"] == "incomplete"
    path = jobs.directory(job) / "evaluation.json"
    d = json.loads(path.read_text())
    paths.write_json(path, d | {"gate": "passed"})
    with pytest.raises(ValueError, match="changed"):
        ev.report(job)


def test_cli_evaluation_and_default_reply_privacy(starter, tmp_path):
    panel = tmp_path / "questions.json"
    panel.write_text(json.dumps([case(expected="Impossible answer 3bef11f8e").model_dump()]))
    cli = str(Path(sys.executable).parent / "axon")
    proc = subprocess.run(
        [cli, "evaluate", "--source", starter.id, "--cases", str(panel), "--min-pass", "1", "--check"],
        timeout=90,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 3, proc.stderr
    data = json.loads(proc.stdout)
    assert data["gate"] == "regression" and data["results"][0]["passed"] == 0
    row = data["results"][0]["rows"][0]
    assert len(row["reply_sha256"]) == 64 and "reply" not in row
    state = jobs.read(data["id"])
    assert state["status"] == "completed" and state["gate"] == "regression"
    assert ev.report(data["id"]) == data


@pytest.mark.skipif(not (paths.RUNTIME / "observe.so").exists(), reason="Native observer optional")
def test_compatibility_probe_requires_all_prediction_cells_and_independent_scores(starter):
    run = ev.start(ev.Evaluation(suite="compatibility", sources=[{"model_id": starter.id}]))
    state = jobs.wait(run["id"], 90)
    report = ev.report(run["id"])
    assert state["gate"] == report["gate"] == "passed"
    r = report["results"][0]
    assert r["verification"]["scores"] and r["verification"]["tokens"]
    assert r["graph_passes"] == r["predictions"] and r["chat"]
    assert r["prediction_gaps"] == 0 and r["vectors"] == r["eligible"] > 0
