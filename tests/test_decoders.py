"""Small local networks exercise different decoder stacks without downloading weights."""

import asyncio
import base64
import json

import numpy as np
import pytest

from axon import catalog, tracing
from axon.structure import structure


def tiny_model(path, kind):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    codec = Tokenizer(
        models.WordLevel(
            {"<unk>": 0, "<eos>": 1, "<bos>": 2, "ocean": 3, "sky": 4, "red": 5, "blue": 6, "a": 7},
            unk_token="<unk>",
        )
    )
    codec.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=codec, unk_token="<unk>", bos_token="<bos>", eos_token="<eos>"
    )
    tokenizer.save_pretrained(path)
    common = dict(vocab_size=8, bos_token_id=2, eos_token_id=1, pad_token_id=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(100)
        if kind == "gpt2":
            config = transformers.GPT2Config(n_layer=2, n_embd=16, n_head=2, n_positions=64, **common)
            network = transformers.GPT2LMHeadModel(config)
        elif kind == "mixtral":
            config = transformers.MixtralConfig(
                hidden_size=16,
                num_hidden_layers=3,
                num_attention_heads=2,
                num_key_value_heads=1,
                intermediate_size=24,
                head_dim=8,
                max_position_embeddings=64,
                num_local_experts=4,
                num_experts_per_tok=2,
                **common,
            )
            network = transformers.MixtralForCausalLM(config)
        else:
            config = transformers.Qwen3MoeConfig(
                hidden_size=16,
                num_hidden_layers=3,
                num_attention_heads=2,
                num_key_value_heads=1,
                intermediate_size=24,
                head_dim=8,
                max_position_embeddings=64,
                num_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=8,
                mlp_only_layers=[1],
                norm_topk_prob=False,
                **common,
            )
            network = transformers.Qwen3MoeForCausalLM(config)
        network.eval().save_pretrained(path)
    return catalog.register(path)


@pytest.mark.parametrize("kind", ["gpt2", "qwen3_moe", "mixtral"])
def test_probe_standard_causal_decoder_without_editing(tmp_path, kind):
    model = tiny_model(tmp_path, kind)
    assert model.reason and model.traceable and not model.public()["ready"]
    view = structure(model)
    assert all(b["mixer"] == "attention" and b["heads"] == 2 for b in view["layers"])
    assert view["width"] == 16 and view["config"]["context"] == 64
    req = tracing.Trace(
        model_id=model.id,
        prompt="ocean sky red blue",
        tokens=3,
        focus_layer=1,
        coordinate=7,
        verify=True,
        device="cpu",
    )

    async def run():
        return [json.loads(data) async for data in tracing.stream(req)]

    events = asyncio.run(run())
    end = events[-1]
    assert end["event"] == "end", end
    head = next(e for e in events if e["event"] == "prompt")
    assert head["input_format"] == "raw"
    assert [i for i, _ in head["tokens"]] == [3, 4, 5, 6]
    assert end["verification"]["status"] == "match"
    assert end["measured"] == end["positions"] * model.layers
    if kind != "gpt2":
        import torch
        from transformers import AutoModelForCausalLM

        # Independently take the return values of the first router in an
        # uninstrumented decoder. Some gates deliberately keep less than unit mass.
        net = AutoModelForCausalLM.from_pretrained(
            tmp_path, local_files_only=True, use_safetensors=True, attn_implementation="eager"
        ).eval()
        outputs = []
        handle = net.model.layers[0].mlp.gate.register_forward_hook(
            lambda m, args, out: outputs.append(out)
        )
        with torch.inference_mode():
            net(input_ids=torch.tensor([[3, 4, 5, 6]]), use_cache=True, logits_to_keep=1)
        handle.remove()
        _, scores, ids = outputs[0]
        rows = next(e["rows"] for e in events if e["event"] == "step")
        np.testing.assert_array_equal([row[0][4:6] for row in rows], ids.numpy())
        np.testing.assert_allclose([row[0][6:] for row in rows], scores.numpy(), rtol=1e-6)
        kinds = ["experts", "dense", "experts"] if kind == "qwen3_moe" else ["experts"] * 3
        assert end["routed"] == kinds.count("experts") * end["positions"]
        assert [b["ffn"] for b in view["layers"]] == kinds
    else:
        assert end["routed"] == 0 and model.layers == 2
        assert any(t["role"] == "qkv" and t["layer"] == 0 for t in view["tensors"])
    for step in (e for e in events if e["event"] == "step"):
        for b64, row in zip(step["vectors"], step["rows"], strict=True):
            vector = np.frombuffer(base64.b64decode(b64), dtype="<f4")
            assert vector[7] == row[1][1] and np.abs(vector).argmax() == row[1][3]
            if kind != "gpt2":
                for cell, ffn in zip(row, kinds, strict=True):
                    if ffn == "dense":
                        assert len(cell) == 4
                        continue
                    assert len(cell) == 8 and cell[4] != cell[5] and all(0 <= i < 4 for i in cell[4:6])
                    if kind == "mixtral":
                        assert sum(cell[6:]) == pytest.approx(1, abs=1e-5)
                    else:
                        assert 0 < sum(cell[6:]) < 1
    forced = req.model_copy(update={"input_format": "chat"})
    with pytest.raises(ValueError, match="chat template"):
        list(tracing.measure(forced))


def test_nested_language_config_without_tokenizer_is_inspectable(tmp_path):
    from safetensors.numpy import save_file

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "future_multimodal",
                "text_config": {"num_hidden_layers": 2, "hidden_size": 10, "num_attention_heads": 2},
            }
        )
    )
    save_file(
        {
            "model.language_model.layers.0.self_attn.q_proj.weight": np.eye(10, dtype=np.float16),
            "vision_model.layers.0.norm.weight": np.ones(10, dtype=np.float16),
        },
        tmp_path / "model.safetensors",
    )
    model = catalog.register(tmp_path)
    assert model.reason and not model.traceable
    view = structure(model)
    assert view["depth"] == 2 and view["width"] == 10
    assert view["layers"][0]["heads"] == 2 and view["layers"][0]["tensors"] == 1
    assert view["tensors"][1]["layer"] is None
