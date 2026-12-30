import hashlib
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from axon import catalog, gg_engine, hub, paths


def test_gguf_and_registration(sample):
    m = catalog.register(sample)
    assert catalog.catalog() == [m]
    assert catalog.lookup(m.id) == m
    assert m.layers == 4 and m.width == 8
    assert catalog.index(sample)[1]["blk.0.ffn_down.weight"].size == 512
    assert catalog.shards(Path("X-00001-of-00002.gguf"))[-1].name.endswith("00002-of-00002.gguf")
    with pytest.raises(ValueError, match="first shard"):
        catalog.shards(Path("X-00002-of-00002.gguf"))
    bad = sample.with_name("bad-00001-of-00002.gguf")
    bad.write_bytes(sample.read_bytes())
    with pytest.raises(ValueError, match="Missing"):
        catalog.inspect(bad)
    sample.write_bytes(sample.read_bytes()[:64])
    with pytest.raises(ValueError):
        catalog.inspect(sample)
    assert not catalog.catalog()


def test_no_pickle_and_incomplete_safetensors(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (tmp_path / "pytorch_model.bin").touch()
    with pytest.raises(ValueError, match="no model safetensors"):
        catalog.inspect(tmp_path)
    (tmp_path / "model-00001.safetensors").touch()
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00002.safetensors"}})
    )
    with pytest.raises(ValueError, match="shard"):
        catalog.inspect(tmp_path)


@pytest.mark.skipif(not paths.BRIDGE.is_file(), reason="Native engine optional")
def test_native_rank_one_f32_f16_and_experts(sample, tmp_path):
    m = catalog.inspect(sample)
    d = np.arange(1, 9, dtype=np.float32)
    d /= np.linalg.norm(d)
    source = sample.read_bytes()
    lib = gg_engine._bridge()
    outputs = list(gg_engine.projections(m, lib, {1: d}, "both"))
    assert len(outputs) == 3
    for name, a, b in outputs:
        w = np.arange(int(np.prod(a.shape[:-2]) or 1) * 8 * a.shape[-1], dtype=np.float32).reshape(
            *a.shape[:-2], 8, a.shape[-1]
        )
        if "attn" in name:
            w = np.eye(8)
        np.testing.assert_allclose(b @ a, -np.outer(d, d) @ w, rtol=1e-5, atol=1e-5)
    gg_engine.write_adapter(m, lib, {1: d}, "ffn", tmp_path / "edit.gguf", 0.75)
    meta, tensors = catalog.index(tmp_path / "edit.gguf")
    assert meta["general.type"] == "adapter" and len(tensors) == 4
    assert source == sample.read_bytes()


def test_resumable_hub_transfer_verifies_bytes(tmp_path):
    file = tmp_path / "data"
    file.write_bytes(b"abc")
    item = dict(size=6, digest=hashlib.sha256(b"abcdef").hexdigest())

    def serve(request):
        assert request.headers["range"] == "bytes=3-"
        return httpx.Response(206, headers={"content-range": "bytes 3-5/6"}, content=b"def")

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        hub.fetch(client, "https://huggingface.co/example", file, item, lambda: None, lambda n: None)
    assert hub.valid(file, item, lambda: None)
    file.write_bytes(b"abcdeg")
    assert not hub.valid(file, item, lambda: None)


def test_reuse_matches_digests_even_for_identical_length(sample):
    model = catalog.inspect(sample)
    contents = sample.read_bytes()
    item = {
        "file": "Q4/" + sample.name,
        "size": len(contents),
        "digest": hashlib.sha256(contents).hexdigest(),
    }
    option = {"files": [item, {"file": "README.md"}]}
    assert hub.matching_local(option, [model]) is None
    assert hub.matching_local(option, [model], lambda: None) == model
    assert hub.matching_local(option, [model]) == model
    sample.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
    assert hub.matching_local(option, [model], lambda: None) is None
    assert hub.matching_local(option, [model]) is None


def test_hub_filters_variants_and_reuses_verified_model(monkeypatch, sample):
    from types import SimpleNamespace

    from axon import jobs, pipeline

    model = catalog.register(sample)
    h = pipeline.fingerprint(model, lambda: None)[0]["sha256"]
    revision = "a" * 40

    class Public:
        def __init__(self, endpoint):
            assert endpoint == "https://huggingface.co"

        def list_models(self, **kw):
            assert kw == {
                "limit": 4,
                "search": "nice model",
                "sort": "downloads",
                "gated": False,
                "token": False,
            }
            return [SimpleNamespace(tags=["gguf", "license:mit"], id="test/nice", downloads=100)]

        def model_info(self, repo, **kw):
            assert repo == "test/nice" and kw["token"] is False
            return SimpleNamespace(
                sha=revision,
                siblings=[
                    SimpleNamespace(
                        rfilename=k, size=sample.stat().st_size, lfs=SimpleNamespace(sha256=h)
                    )
                    for k in [
                        "test.gguf",
                        "adapter.gguf",
                        "mmproj.gguf",
                        "../bad.gguf",
                        "model-00001-of-00002.gguf",
                        "something.py",
                    ]
                ],
            )

    monkeypatch.setattr(hub, "HfApi", Public)
    assert hub.search("  nice  model ", 4) == [
        dict(repo="test/nice", format="GGUF", license="mit", downloads=100)
    ]
    with pytest.raises(ValueError):
        hub.search("a", 30)
    spec = hub.options("test/nice")
    assert len(spec["choices"]) == 1
    assert spec["choices"][0]["local_model"]["id"] == model.id
    monkeypatch.setattr(jobs, "launch", lambda root: None)
    job = hub.start_download("test/nice", "test.gguf", revision)
    work = jobs.Job(jobs.directory(job["id"]))
    hub.download(work)
    assert work.data["reused"] and work.data["transferred"] == 0
    assert list(paths.MODELS.iterdir()) == []
    with pytest.raises(ValueError, match="revision"):
        hub.options("test/nice", "main")
