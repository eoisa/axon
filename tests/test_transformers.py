import os
from pathlib import Path

import numpy as np
import pytest

from axon import catalog, paths


def test_transformers_matches_peft(tmp_path):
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
    peft = pytest.importorskip("peft")
    from axon.hf_engine import HFEngine

    m = catalog.inspect(base)
    engine = HFEngine(m)
    try:
        prompt = "Write one sentence about the sea."
        hidden = engine.capture(prompt)
        ref = engine.logits(prompt)
        d = hidden[11] / np.linalg.norm(hidden[11])
        engine.write({11: d}, "both", tmp_path, strength=0.75)
        engine.attach(tmp_path)
        edited = engine.logits(prompt)
        engine.attach(None)
        np.testing.assert_array_equal(engine.logits(prompt), ref)
        assert not np.array_equal(ref, edited)
        engine.network = peft.PeftModel.from_pretrained(engine.network, tmp_path)
        np.testing.assert_allclose(edited, engine.logits(prompt), rtol=1e-5, atol=1e-5)
    finally:
        engine.close()
