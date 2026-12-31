"""Independent small geometry and weight fixtures. No network downloads."""

import json
from pathlib import Path

import gguf
import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from axon import catalog
from axon.api import create_app
from axon.structure import structure, window


def test_native_geometry_and_weight_limits(sample):
    initial = sample.read_bytes()
    model = catalog.register(sample)
    view = structure(model)
    assert view["order"] == "inner-first" and len(view["layers"]) == 4
    assert len(view["tensors"]) == 12 and not view["extra"]
    assert view["elements"] == 4 * (128 + 64 + 384)
    assert view["bytes"] == 4 * (128 * 4 + 64 * 2 + 384 * 2)
    assert all(b["mixer"] == "attention" and b["ffn"] == "experts" for b in view["layers"])
    assert str(sample.parent) not in json.dumps(view)
    name = "blk.1.ffn_down_exps.weight"
    out = window(model, name, row=6, column=13, plane=2)
    assert out["values"] == [[365, 366, 367], [381, 382, 383]]
    assert (out["width"], out["height"], out["planes"]) == (16, 8, 3)
    assert window(model, "blk.2.ffn_down.weight", row=1, column=4, rows=1, columns=2)["values"] == [
        [20, 21]
    ]
    for params in (
        {"row": -1},
        {"column": 16},
        {"plane": 3},
        {"columns": 65},
        {"rows": 33},
        {"row": 1.1},
        {"revision": "invalid"},
    ):
        with pytest.raises(ValueError):
            window(model, name, **params)
    with pytest.raises(ValueError):
        window(model, "../config.json")
    assert sample.read_bytes() == initial


def test_quantized_block_boundary(tmp_path):
    p = tmp_path / "quant.gguf"
    w = gguf.GGUFWriter(p, "llama")
    w.add_block_count(3)
    w.add_embedding_length(8)
    kind = gguf.GGMLQuantizationType.Q8_0
    q = gguf.quants.quantize(np.linspace(-4, 3, 8 * 96, dtype=np.float32).reshape(8, 96), kind)
    for i in range(3):
        w.add_tensor(f"blk.{i}.ffn_down.weight", q, raw_dtype=kind)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    model = catalog.inspect(p)
    actual = window(model, "blk.2.ffn_down.weight", row=1, column=31, rows=3, columns=36)
    np.testing.assert_array_equal(actual["values"], gguf.quants.dequantize(q, kind)[1:4, 31:67])


def test_inspection_does_not_require_edit_support(tmp_path):
    p = tmp_path / "unfamiliar.gguf"
    w = gguf.GGUFWriter(p, "future_decoder")
    w.add_block_count(4)
    w.add_embedding_length(12)
    w.add_uint32("future_decoder.nextn_predict_layers", 1)
    w.add_uint32("future_decoder.hyper_connection.count", 3)
    w.add_uint32("future_decoder.expert_count", 15)
    w.add_uint32("future_decoder.expert_used_count", 2)
    for name in [
        "blk.0.ssm_out.weight",
        "blk.0.attn_qkv.weight",
        "blk.1.attn_qkv.weight",
        "blk.2.odd.weight",
        "blk.3.nextn.eh_proj.weight",
        "output.weight",
    ]:
        w.add_tensor(name, np.ones((12, 12), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    model = catalog.register(p)
    assert model.reason
    client = TestClient(create_app())
    response = client.get(f"/api/v1/models/{model.id}/structure")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    d = response.json()
    assert [b["mixer"] for b in d["layers"]] == ["state", "attention", "unknown"]
    assert d["config"]["streams"] == 3 and d["config"]["top_k"] == 2
    assert d["extra"][0]["index"] == 3 and d["extra"][0]["roles"] == {"prediction": 1}
    url = f"/api/v1/models/{model.id}/window"
    assert client.get(url, params={"name": "output.weight", "plane": 1}).status_code == 422
    assert (
        client.get(url, params={"name": "output.weight", "revision": d["revision"]}).json()["values"][0]
        == [1] * 12
    )
    req = {"model_id": model.id, "prompt": "Hello"}
    assert client.post("/api/v1/trace", json=req, headers={"X-Axon": "1"}).status_code == 422


def test_shared_kv_requires_both_metadata_and_weights(tmp_path):
    p = tmp_path / "shared.gguf"
    w = gguf.GGUFWriter(p, "gemma4")
    w.add_block_count(6)
    w.add_embedding_length(4)
    w.add_uint32("gemma4.attention.shared_kv_layers", 3)
    w.add_array("gemma4.attention.sliding_window_pattern", [True, True, False, True, False, True])
    w.add_array("gemma4.attention.head_count", [8, 8, 4, 8, 4, 8])
    for i in range(6):
        for op in "qkv" if i < 3 or i == 5 else "q":
            w.add_tensor(f"blk.{i}.attn_{op}.weight", np.ones((4, 4), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    layers = structure(catalog.inspect(p))["layers"]
    assert [b["heads"] for b in layers] == [8, 8, 4, 8, 4, 8]
    assert [b["kv_source"] for b in layers] == [None, None, None, 1, 2, None]


def test_sharded_safetensors_order_and_mapping(tmp_path: Path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "hidden_size": 3,
                "num_hidden_layers": 3,
                "tie_word_embeddings": True,
                "num_attention_heads": 3,
            }
        )
    )
    (tmp_path / "tokenizer.json").write_text("{}")
    weights = {}
    for i in (0, 1):
        name = f"model.layers.{i}.self_attn.q_proj.weight"
        path = tmp_path / f"model-{i + 1:05d}-of-00002.safetensors"
        weights[name] = path.name
        save_file({name: np.arange(12, dtype=np.float16).reshape(3, 4) + i}, path)
    table = tmp_path / "model.safetensors.index.json"
    table.write_text(json.dumps({"weight_map": weights}))
    m = catalog.inspect(tmp_path)
    view = structure(m)
    assert view["order"] == "outer-first" and view["config"]["tied"] is True
    assert view["tensors"][1]["shape"] == [3, 4] and view["tensors"][1]["shard"] == 2
    assert window(m, list(weights)[1], row=1, column=2)["values"] == [[7, 8], [11, 12]]
    table.write_text(
        json.dumps({"weight_map": dict(zip(weights, reversed(list(weights.values())), strict=True))})
    )
    with pytest.raises(ValueError, match="does not match"):
        structure(catalog.inspect(tmp_path))


def test_vocabulary_and_topology_do_not_depend_on_storage_precision(tmp_path):
    def make(name, tokens, dtype=np.float16, width=8):
        file = tmp_path / name
        w = gguf.GGUFWriter(file, "llama")
        w.add_embedding_length(width)
        w.add_block_count(3)
        w.add_token_list(tokens)
        for i in range(3):
            w.add_tensor(f"blk.{i}.attn_q.weight", np.eye(width, dtype=dtype))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return structure(catalog.inspect(file))

    a = make("one.gguf", ["red", "blue"])
    b = make("two.gguf", ["red", "blue"], np.float32)
    c = make("three.gguf", ["blue", "red"])
    d = make("four.gguf", ["red", "blue"], width=12)
    assert a["layout"] != b["layout"] and a["topology"] == b["topology"]
    assert a["vocabulary"] == b["vocabulary"] != c["vocabulary"]
    assert a["topology"] != d["topology"]
    assert "blue" not in json.dumps(a)


@pytest.mark.parametrize("marker", ["quantization_config", "quantization", "hf_quant_config.json"])
def test_converted_weights_are_inspection_only(tmp_path, marker):
    config = dict(model_type="llama", num_hidden_layers=3, hidden_size=4, num_attention_heads=1)
    if marker.endswith(".json"):
        (tmp_path / marker).write_text("{}")
    else:
        config[marker] = {"bits": 4}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "tokenizer.json").write_text("{}")
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": np.eye(4, dtype=np.uint32)},
        tmp_path / "model.safetensors",
    )
    m = catalog.inspect(tmp_path)
    assert m.quant == ("Quantized" if marker.endswith(".json") else "4-bit")
    assert not m.traceable and not m.public()["ready"] and "inspection only" in m.reason
    assert structure(m)["layers"][0]["tensors"] == 1
