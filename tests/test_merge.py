import json

import numpy as np
import pytest

from axon import catalog, gg_engine, merge, paths


def matrix(file, t):
    return np.memmap(
        file,
        mode="r",
        offset=t.offset,
        dtype="<f4" if t.kind == 0 else "<f2",
        shape=tuple(reversed(t.shape)),
    )


@pytest.mark.skipif(not paths.BRIDGE.is_file(), reason="Native engine optional")
def test_merge_keeps_original_and_applies_persisted_factors(sample, tmp_path):
    m = catalog.inspect(sample)
    orig = sample.read_bytes()
    d = np.arange(1, 9, dtype=np.float32)
    d /= np.linalg.norm(d)
    adapter = tmp_path / "edit.gguf"
    gg_engine.write_adapter(m, gg_engine._bridge(), {1: d}, "both", adapter, 0.75)
    out = tmp_path / "out"
    out.mkdir()
    mods = merge.adapter_tensors(adapter)
    assert len(mods) == 3
    expected_size = merge.layout(sample, mods)[2]
    merge.write_gguf(m, adapter, out, lambda _: None)
    copied = out / sample.name
    assert copied.stat().st_size == expected_size
    assert sample.read_bytes() == orig
    src = catalog.index(sample)[1]
    result = catalog.index(copied)[1]
    assert src.keys() == result.keys()
    for name in src:
        old = matrix(sample, src[name])
        new = matrix(copied, result[name])
        if name in mods:
            a, b = (matrix(adapter, t).astype("f4") for t in mods[name])
            np.testing.assert_array_equal(new, (old.astype("f4") + b @ a).astype(new.dtype))
        else:
            assert old.tobytes() == new.tobytes()


def test_hf_merge_only_includes_checkpoint_files(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_size": 4, "num_hidden_layers": 3})
    )
    (base / "tokenizer.json").write_text("{}")
    (base / "notes.txt").write_text("private")
    (base / "personal.json").write_text("{}")
    (base / "model-cache.safetensors").write_text("private")
    key = "model.layers.0.mlp.down_proj"
    weights = torch.arange(16).reshape(4, 4).to(torch.bfloat16)
    save_file({key + ".weight": weights, "unchanged": weights.clone()}, base / "model.safetensors")
    adapter = tmp_path / "edit.safetensors"
    save_file(
        {
            "base_model.model." + key + ".lora_A.weight": torch.ones(1, 4),
            "base_model.model." + key + ".lora_B.weight": torch.ones(4, 1),
        },
        adapter,
    )
    out = tmp_path / "out"
    out.mkdir()
    merge.write_hf(catalog.inspect(base), adapter, out, lambda _: None)
    assert {p.name for p in out.iterdir()} == {"config.json", "tokenizer.json", "model.safetensors"}
    merged = load_file(out / "model.safetensors")
    assert torch.equal(merged["unchanged"], weights)
    assert torch.equal(merged[key + ".weight"], weights + 1)
    assert torch.equal(load_file(base / "model.safetensors")[key + ".weight"], weights)
