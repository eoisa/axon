import asyncio
import base64
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from axon import catalog, recording, signals, tracing
from axon.structure import structure
from axon.tracing import Trace


def test_causal_maps_and_pruning():
    x = np.array([[[1, 0, 0]], [[0.25, 0.75, 0]], [[0.2, 0.3, 0.5]]], dtype=np.float32)
    assert np.array_equal(signals.checked_map(x), x)
    y = x.copy()
    y[:2] = np.nan
    assert np.array_equal(signals.checked_map(y), x[-1:])
    for row in ([0.4, 0, 0.6], [0.6, 0.6, 0], [0.5, np.nan, 0], [1.1, -0.1, 0]):
        y = x.copy()
        y[1] = row
        with pytest.raises(ValueError):
            signals.checked_map(y)
    with pytest.raises(ValueError):
        signals.checked_map(np.full_like(x, np.nan))


def test_deletion_uses_identical_target_and_earlier_predictions(monkeypatch):
    visits = []

    def score(engine, ids):
        visits.append(ids)
        return np.array([4, 1 + 2 * ids.count(8)], dtype=float)

    monkeypatch.setattr(signals, "score_prefix", score)
    opt = SimpleNamespace(target_step=1, attribute_from=None, attribute=3)
    events = list(signals.deletion(None, [3, 8, 2], [8, 1, 7], opt))
    assert visits == [[3, 8, 2, 8], [3, 2, 8], [3, 8, 8], [3, 8, 2]]
    result = events[-1]
    assert result["rows"][0][1] == pytest.approx(1.0)
    assert result["rows"][1][1] == 0
    assert result["rows"][2][1] == pytest.approx(1.0)
    assert [r["done"] for r in events[:-1]] == [0, 1, 2, 3]
    assert result["top"] and result["rows"][0][-1] is False
    opt.target_step = 3
    assert not list(signals.deletion(None, [2], [5], opt))[-1]["available"]


def test_signal_bounds(starter):
    q = dict(model_id=starter.id, prompt="Name a color.", tokens=4)
    for extra in (
        dict(attribute=33),
        dict(target_step=-1),
        dict(attention_layer=-1),
        dict(attribute_from=513),
    ):
        with pytest.raises(ValidationError):
            Trace(**q, **extra)
    for extra in (dict(attribute=3, target_step=4), dict(attention_layer=starter.layers)):
        with pytest.raises(ValueError):
            tracing.validate(Trace(**q, **extra))


def test_projection_hook_measures_channels_before_projection():
    t = pytest.importorskip("torch")
    block = t.nn.Module()
    block.self_attn = t.nn.Module()
    block.self_attn.o_proj = t.nn.Linear(6, 4, bias=False)
    obs = SimpleNamespace(blocks={block: 0}, torch=t)
    h = signals.Heads(obs, [2])
    h.begin(obs, 2)
    x = t.arange(1, 13).float().reshape(1, 2, -1)
    block.self_attn.o_proj(x)
    out = h.finish()
    expected = np.sqrt(np.mean(np.arange(1, 13, dtype=float).reshape(2, 2, 3) ** 2, axis=-1))
    np.testing.assert_allclose(np.array(out["heads"])[:, 0], expected, rtol=1e-6)
    assert out["head_sites"] == [[3, "projection_input"]]
    h.close()
    assert not block.self_attn.o_proj._forward_pre_hooks


def validate_capture(model, profile):
    view = structure(model)
    layer = next(i for i, k in enumerate(signals.head_counts(view)) if k)
    q = Trace(
        model_id=model.id,
        prompt="Name a color.",
        tokens=3,
        heads=True,
        attention_layer=layer,
        attribute=4,
        verify=True,
        profile=profile,
        graph=False,
    )

    async def run():
        return [json.loads(data) async for data in tracing.stream(q)]

    rows = asyncio.run(run())
    assert rows[-1]["event"] == "end", rows[-1]
    assert rows[-1]["verification"]["status"] == "match"
    a = next(e for e in rows if e["event"] == "attention")
    assert a["available"], a
    assert a["keys"] == rows[-1]["positions"]
    count = view["layers"][layer]["heads"]
    assert a["heads"] == count
    x = np.frombuffer(base64.b64decode(a["weights"]), dtype="<f4").reshape(-1, count, a["keys"])
    assert np.allclose(x.sum(-1), 1, atol=0.01)
    assert np.all(x[0, :, 1:] == 0)
    assert np.allclose(x[0, :, 0], 1, atol=0.01)
    b = next(e for e in rows if e["event"] == "attribution")
    assert b["available"] and len(b["rows"]) == 4
    for pos, d, logp, _ in b["rows"]:
        assert 0 <= pos < b["prefix"]
        assert d == pytest.approx(b["baseline"] - logp)
    for step in (e for e in rows if e["event"] == "step"):
        assert len(step["heads"]) == len(step["rows"])
        assert len(step["heads"][-1][layer]) == count
        assert step["head_sites"][layer][0] > 0
        assert min(step["heads"][-1][layer]) >= 0
    doc = recording.recording(view, rows, redact=True)
    redacted = next(e for e in doc["events"] if e["event"] == "attention")
    assert not redacted["available"] and "weights" not in redacted
    assert "Name a color." not in json.dumps(doc)


def test_native_signals_and_attention_replay(starter):
    validate_capture(starter, "synchronous")


def test_transformers_signals_and_attention_replay():
    path = os.getenv("AXON_TEST_HF_MODEL")
    if not path:
        pytest.skip("Set AXON_TEST_HF_MODEL to a small local instruct model")
    validate_capture(catalog.register(Path(path)), "auto")
