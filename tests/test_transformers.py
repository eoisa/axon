import os
from pathlib import Path

import numpy as np
import pytest

from axon import catalog, paths


@pytest.fixture
def hf_source():
    root = paths.ROOT / ".axon/models"
    local = os.environ.get("AXON_TEST_HF_MODEL")
    base = (
        Path(local)
        if local
        else next(
            (
                p.parent
                for p in root.rglob("model.safetensors")
                if "qwen2.5-0.5b-instruct" in p.parent.name.casefold()
            ),
            None,
        )
    )
    if not base or not base.exists():
        pytest.skip("Optional test uses the local Qwen safetensors reference")
    return base


@pytest.mark.parametrize("rank", [1, 2])
def test_transformers_matches_peft(tmp_path, rank, hf_source):
    peft = pytest.importorskip("peft")
    from axon.hf_engine import HFEngine

    m = catalog.inspect(hf_source)
    engine = HFEngine(m)
    try:
        prompt = "Write one sentence about the sea."
        hidden = engine.capture(prompt)
        ref = engine.logits(prompt)
        d = hidden[11] / np.linalg.norm(hidden[11])
        if rank == 2:
            d = np.linalg.qr(np.stack([d, np.roll(d, 1)]).T)[0].T
        engine.write({11: d}, "both", tmp_path, strength=[0.75, 1.3][:rank])
        engine.attach(tmp_path)
        edited = engine.logits(prompt)
        engine.attach(None)
        np.testing.assert_array_equal(engine.logits(prompt), ref)
        assert not np.array_equal(ref, edited)
        engine.network = peft.PeftModel.from_pretrained(engine.network, tmp_path)
        np.testing.assert_allclose(edited, engine.logits(prompt), rtol=1e-5, atol=1e-5)
    finally:
        engine.close()


def test_adaptive_hf_generation_and_teacher_forcing(hf_source):
    pytest.importorskip("transformers")
    from axon import assessment, jobs, pipeline
    from axon.hf_engine import HFEngine
    from axon.recipes import ADAPTIVE, Recipe

    model = catalog.register(hf_source)
    engine = HFEngine(model, device="cpu")
    try:
        prompt = "Name a city by the sea."
        _, text, _ = engine.respond(prompt, 8)
        assert text and len(engine.last_ids) > 1
        prefix = engine.last_ids[:4]
        rows = engine.prefix_logits(prompt, prefix)
        assert len(rows) == len(prefix)
        assert all(int(np.argmax(row)) == token for row, token in zip(rows, prefix, strict=True))
        assert assessment.score_prefix(engine, prompt, prefix, lambda: None) < 0
    finally:
        engine.close()
    spec = ADAPTIVE.model_dump()
    for k in (
        "suppress",
        "retain",
        "probes",
        "controls",
        "control_answers",
        "holdout",
        "checks",
        "answers",
    ):
        spec[k] = spec[k][:2]
    r = Recipe(model_id=model.id, device="cpu", trials=1, dataset=spec, sample_tokens=12)
    d = jobs.start(r)
    result = jobs.wait(d["id"], timeout=300)
    assert result["status"] == "completed", result.get("error")
    assert result["selected"]["rank"] == 1
    assert result["holdout"]["control_count"] == 2
    assert (
        pipeline.verified_run(jobs.directory(d["id"]))["sha256"]["adapter_model.safetensors"]
        == result["artifact"]["sha256"]
    )
