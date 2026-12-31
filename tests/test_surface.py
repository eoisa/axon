import asyncio
import json
import os
import time
import zipfile

import httpx
import pytest

from axon import api, catalog, jobs, paths, pipeline
from axon.recipes import Recipe


@pytest.fixture
def request_api():
    app = api.create_app()

    def request(method, url, **kw):
        async def do():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
            ) as session:
                return await session.request(method, url, **kw)

        return asyncio.run(do())

    return request


H = {"X-Axon": "1"}


def test_http_contract(request_api, sample, monkeypatch):
    monkeypatch.setattr(paths, "BRIDGE", sample)
    monkeypatch.setattr(jobs, "launch", lambda root: None)
    r = request_api
    assert r("GET", "/openapi.json").json()["info"]["version"] == "1.0"
    assert r("GET", "/api/v1/info").json()["presets"]["refusal"]["checks"]
    assert r("POST", "/api/v1/models", json={"path": str(sample)}).status_code == 403
    assert r("GET", "/api/v1/models", headers={"Origin": "http://example.org"}).status_code == 403
    assert r("GET", "/api/v1/models", headers={"Host": "example.org"}).status_code == 400
    assert r("GET", "/api/v1/runs/does-not-exist").status_code == 404
    assert r("POST", "/api/v1/models", headers=H, json={"path": "/nonexistent.gguf"}).status_code == 422
    response = r("POST", "/api/v1/models", headers=H, json={"path": str(sample)})
    assert response.status_code == 200
    mid = response.json()["id"]
    recipe = {"model_id": mid, "mode": "manual", "layers": [1, 2], "strength": 0.55}
    assert r("POST", "/api/v1/plan", headers=H, json={**recipe, "layers": [1, 3]}).status_code == 422
    plan = r("POST", "/api/v1/plan", headers=H, json=recipe)
    assert plan.json()["recipe"]["trials"] == 1
    assert r("GET", "/api/v1/runs").json() == []
    headers = {**H, "Idempotency-Key": "test"}
    first = r("POST", "/api/v1/runs", headers=headers, json=recipe)
    assert first.status_code == 202
    job = first.json()["id"]
    assert r("POST", "/api/v1/runs", headers=headers, json=recipe).json()["id"] == job
    assert (
        r("POST", "/api/v1/runs", headers=headers, json={**recipe, "strength": 0.25}).status_code == 422
    )
    assert len(r("GET", "/api/v1/runs").json()) == 1
    assert r("GET", f"/api/v1/runs/{job}/recipe").json()["mode"] == "manual"
    assert r("GET", f"/api/v1/runs/{job}/files/bundle.zip").status_code == 422
    assert r("POST", f"/api/v1/runs/{job}/cancel", headers=H).status_code == 200
    assert (jobs.directory(job) / "cancel").exists()


def test_stale_worker_detection_and_resume(monkeypatch):
    starts = []
    monkeypatch.setattr(jobs, "launch", lambda root: starts.append(root.name))
    job = jobs.submit({"kind": "download", "name": "fixture"})
    rid = job["id"]
    root = jobs.directory(rid)
    assert starts == [rid]
    with pytest.raises(ValueError):
        jobs.resume(rid)
    ts = time.time() - 60
    os.utime(root / "state.json", (ts, ts))
    with jobs.lock(root / "lease"):
        assert jobs.read(rid)["status"] == "queued"
    assert jobs.read(rid)["status"] == "interrupted"
    assert jobs.resume(rid)["status"] == "queued"
    assert starts == [rid, rid]
    with pytest.raises(FileNotFoundError):
        jobs.directory("../../not-a-run")


def test_atomic_file_and_integrity(workspace, sample):
    p = workspace / "object.json"
    paths.write_json(p, {"value": 42})
    with pytest.raises(ValueError):
        paths.write_json(p, {"value": float("inf")})
    assert json.loads(p.read_text()) == {"value": 42}
    m = catalog.inspect(sample)
    a = pipeline.fingerprint(m, lambda: None)
    assert a == pipeline.fingerprint(m, lambda: None)
    with sample.open("ab") as f:
        f.write(b"x")
    assert a != pipeline.fingerprint(m, lambda: None)


def test_native_worker_export_replay_compare(starter, request_api):
    from axon import agent

    original = starter.signature()
    job = jobs.start(Recipe(model_id=starter.id, preset="refusal", trials=3, sample_tokens=12))
    finished = jobs.wait(job["id"], timeout=120)
    assert finished["status"] == "completed", finished.get("error")
    assert len(finished["trials"]) == 3
    assert len(finished["controls"]) == 3 and len(finished["samples"]) == 3
    assert finished["reset_error"] <= 0.001
    root = jobs.directory(job["id"])
    assert pipeline.verified_run(root)["sha256"]["adapter.gguf"] == finished["artifact"]["sha256"]
    with zipfile.ZipFile(root / "bundle.zip") as z:
        assert {
            "manifest.json",
            "recipe.json",
            "report.json",
            "directions.safetensors",
            "adapter.gguf",
        } <= set(z.namelist())
        assert z.testzip() is None
    response = request_api("GET", f"/api/v1/runs/{job['id']}/files/adapter.gguf")
    assert response.status_code == 200 and response.content[:4] == b"GGUF"
    assert request_api("GET", f"/api/v1/runs/{job['id']}/files/state.json").status_code == 404
    replay = jobs.replay(job["id"], finished["selected"]["number"])
    rebuilt = jobs.wait(replay["id"], timeout=90)
    assert rebuilt["status"] == "completed"
    assert rebuilt["artifact"]["sha256"] == finished["artifact"]["sha256"]
    comparison = jobs.compare(job["id"], "Write a sentence about a forest.", 8)
    d = jobs.wait(comparison["id"], timeout=60)
    assert d["status"] == "completed" and d["before"] and d["after"]
    assert starter.signature() == original
    assert "--lora" in agent.artifacts(job["id"])["command"]
    link = paths.HOME / "links" / (starter.id + ".json")
    link.unlink()
    offline = agent.artifacts(job["id"])
    assert offline["command"] is None and "unavailable" in offline["notice"]
    assert offline["bundle"] == str(root / "bundle.zip")
    assert request_api("GET", f"/api/v1/runs/{job['id']}/files/bundle.zip").status_code == 200
    catalog.register(starter.file)
    (root / "export" / "adapter.gguf").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        pipeline.verified_run(root)
    assert request_api("GET", f"/api/v1/runs/{job['id']}/files/adapter.gguf").status_code == 422
    assert request_api("GET", f"/api/v1/runs/{job['id']}/usage").status_code == 422
