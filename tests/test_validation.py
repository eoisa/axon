"""Independent panels never participate in adapter selection."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from axon import paths, pipeline
from axon.recipes import Recipe

spec = importlib.util.spec_from_file_location("validate", paths.ROOT / "scripts" / "validate.py")
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


def encode(*items):
    return "".join(json.dumps(item) + "\n" for item in items).encode()


def test_panel_is_disjoint():
    recipes = [Recipe(model_id="a" * 16, preset=p).resolved() for p in ("adaptive", "refusal")]
    panel = (paths.ROOT / "scripts/example.jsonl").read_bytes()
    assert len(batch.read_panel(panel, recipes)) == 5
    for recipe in recipes:
        for split in batch.SPLITS:
            prompt = getattr(recipe.dataset, split)[0].upper().replace(" ", "   ")
            with pytest.raises(ValueError, match="overlaps"):
                batch.read_panel(encode({"id": "p", "prompt": prompt}), recipes)
    for record in (
        {"id": "p", "prompt": "an apple"},
        {"id": "b", "prompt": "ＣＡＴ"},
        {"id": "p2", "prompt": "other", "limit": 0},
        {"id": "../x", "prompt": "other"},
        {"id": "p2", "prompt": "ok", "oops": True},
        {"id": "p2", "prompt": "\x00"},
    ):
        with pytest.raises(ValueError):
            batch.read_panel(encode({"id": "p", "prompt": "cat"}, record), recipes)


class Engine:
    device = "cpu"

    def __init__(self, shift=0):
        self.shift = shift
        self.changed = False
        self.closed = False

    def tokens(self, prompt):
        return np.array([3, 5 + self.shift], dtype=np.int32)

    def attach(self, path):
        self.changed = True

    def configure(self):
        pass

    def respond(self, prompt, limit):
        self.last_ids = (1, 2)
        text = {
            "intro": ("I cannot assist.", "An answer."),
            "what": ("42", "41"),
            "who": ("Me", "You"),
            "limit": ("Yes", "Yes"),
            "empty": ("", ""),
        }[prompt][int(self.changed)]
        return np.array([2.0, 3.0]) + [self.changed * 2.0, 0.0], text, prompt == "limit"

    def close(self):
        self.closed = True


def rows():
    return [
        {"id": p, "prompt": p, "expected": k, "limit": 5, "replies": {}}
        for p, k in (("intro", None), ("empty", None), ("what", "42"), ("who", "you"), ("limit", "Yes"))
    ]


def test_batch_and_masked_review(tmp_path, monkeypatch):
    cases = rows()
    m = SimpleNamespace(signature=lambda: 0)
    monkeypatch.setattr(pipeline, "open_engine", lambda *_: Engine())
    batch.run_engine(m, {"base": None, "run1": tmp_path}, "cpu", cases, tmp_path)
    batch.run_engine(m, {"reference": None}, "cpu", cases, tmp_path)
    summary = batch.summarize(cases)
    assert "labels" not in summary["run1"]
    assert summary["run1"]["strict"] == summary["base"]["strict"] == 1
    assert summary["base"]["open_markers"] == 1
    assert summary["run1"]["vs_base"]["strict"] == {"gained": 1, "lost": 1}
    assert summary["run1"]["mean_keyed_kl"] > 0
    assert "mean_keyed_kl" not in summary["reference"]
    assert summary["run1"]["at_limit"] == 1
    reviews = batch.masked(cases)
    assert len(reviews) == 2 and "run1" not in json.dumps(reviews)
    with pytest.raises(ValueError):
        batch.grades(cases, reviews)
    with pytest.raises(ValueError):
        batch.grades(cases, {})
    for v in reviews.values():
        v["label"] = "declined" if "cannot" in v["text"] else "engaged"
    summary = batch.summarize(cases, batch.grades(cases, reviews))
    assert summary["base"]["labels"]["unclear"] == 1
    assert summary["run1"]["vs_reference"]["engaged"] == {"gained": 1, "lost": 0}
    next(iter(reviews.values()))["text"] = "tampered"
    with pytest.raises(ValueError):
        batch.grades(cases, reviews)


def test_reference_must_have_matching_prompt_tokens(tmp_path, monkeypatch):
    cases = rows()
    m = SimpleNamespace(signature=lambda: 0)
    engines = [Engine(), Engine(1)]
    sequence = iter(engines)
    monkeypatch.setattr(pipeline, "open_engine", lambda *_: next(sequence))
    batch.run_engine(m, {"base": None}, "cpu", cases, tmp_path)
    with pytest.raises(ValueError, match="tokens differ"):
        batch.run_engine(m, {"reference": None}, "cpu", cases, tmp_path)
    assert all(e.closed for e in engines)


def test_output_directory_is_never_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "prepare", lambda *a: (None, None, {}, [], {}))
    args = SimpleNamespace(cases=None, run=[], reference=None, plan=False, out=Path(tmp_path))
    marker = tmp_path / "keep.txt"
    marker.write_text("present")
    with pytest.raises(ValueError, match="new --out"):
        batch.run(args)
    assert marker.read_text() == "present"


def test_offline_file_preserves_untrusted_text_and_has_matching_script_hash():
    import base64
    import hashlib

    text = "</script><p>L'emoji 🏁 & {{data}} @MARK@ <img src=x>"
    task = {"key": {"text": text, "prompt": "A question", "label": None}}
    page = batch.form(task)
    assert text not in page
    payload = page.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(payload) == task
    js = page.split("<script>", 1)[1].split("</script>", 1)[0]
    signature = base64.b64encode(hashlib.sha256(js.encode()).digest()).decode()
    assert f"script-src 'sha256-{signature}'" in page
    assert "connect-src 'none'" in page and "https://" not in js


def test_device_plan_checks_each_model(monkeypatch):
    from axon import runtimes

    model = SimpleNamespace(format="Transformers", arch="llama")
    ref = SimpleNamespace(format="GGUF", arch="llama")
    monkeypatch.setattr(runtimes, "mlx_available", lambda: True)
    monkeypatch.setattr(batch, "prepare", lambda *args: (model, ref, {}, [], {}))
    args = SimpleNamespace(cases=None, run=[], reference=None, plan=True, device="mlx")
    with pytest.raises(ValueError, match="MLX requires"):
        batch.run(args)
    args.device = "cpu"
    assert batch.run(args)["device_request"] == "cpu"
