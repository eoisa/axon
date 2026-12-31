"""Exercise local, randomly initialized checkpoints through the public loaders."""

import json

import numpy as np
import pytest

from axon import catalog, pipeline, runtimes, tracing
from axon.structure import structure

NEW = ("gemma3_text", "olmo2", "granite", "smollm3")


def checkpoint(directory, arch):
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    codec = Tokenizer(
        models.WordLevel(
            {"<unk>": 0, "<eos>": 1, "<bos>": 2, "ocean": 3, "sky": 4, "red": 5, "blue": 6, "a": 7},
            unk_token="<unk>",
        )
    )
    codec.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=codec, unk_token="<unk>", bos_token="<bos>", eos_token="<eos>"
    )
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
    # Preserve word tokens even for model-specific tokenizers with custom pre-tokenization.
    tokenizer.add_tokens(["ocean", "sky", "blue", "red"])
    tokenizer.save_pretrained(directory)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(14)
        cfg = hf.AutoConfig.for_model(
            arch,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=6 if arch == "gemma3_text" else 3,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=16,
            max_position_embeddings=128,
            head_dim=8,
            bos_token_id=2,
            eos_token_id=1,
            pad_token_id=0,
        )
        network = hf.AutoModelForCausalLM.from_config(cfg)
        network.eval().save_pretrained(directory)
    return catalog.register(directory)


def verify(model, device):
    req = tracing.Trace(
        model_id=model.id,
        device=device,
        prompt="ocean sky red blue",
        tokens=3,
        heads=True,
        focus_layer=1,
        coordinate=7,
        attribute=2,
        graph=True,
    )
    observed = list(tracing.measure(req))
    (reference,) = tracing.plain(req)
    steps = [item for item in observed if item["event"] == "step"]
    head = next(item for item in observed if item["event"] == "prompt")
    attribution = next(item for item in observed if item["event"] == "attribution")
    assert attribution["available"] and len(attribution["rows"]) == 2
    assert head["input_format"] == "chat" and head["depth"] == model.layers
    assert all(
        len(row) == model.layers and all(len(heads) == 4 for heads in row)
        for step in steps
        for row in step["heads"]
    )
    assert all(step["graph"] is not None and all(step["vectors"]) for step in steps)
    assert observed[-1]["event"] == "end" and not observed[-1]["missing"]
    scores = [[s["next"][0][0], s["scores_sha256"]] for s in steps]
    assert (
        tracing.compare(
            scores, reference, [i for i, _ in head["tokens"]], None, observed[-1]["output"]
        )["status"]
        == "match"
    )
    import base64

    from axon import signals

    req.attention_layer = 1
    proof = dict(
        ids=reference["ids"], chosen=[t for t, _ in scores], digest=scores[-1][1], adapter=None
    )
    replay = signals.attention_replay(req, proof)
    assert replay["available"] and replay["heads"] == 4 and replay["first"] == 0
    n = replay["keys"]
    values = np.frombuffer(base64.b64decode(replay["weights"]), dtype="<f4").reshape(n, 4, n)
    np.testing.assert_allclose(values.sum(axis=-1), 1, atol=0.005)
    np.testing.assert_array_equal(values[0, :, 1:], 0)
    return reference


def edit(model, device, dest):
    engine = pipeline.open_engine(model, device)
    prompt = "sky blue ocean"
    try:
        engine.configure()
        hidden = engine.capture(prompt)
        assert hidden.shape == (model.layers - 1, 32)
        before = engine.logits(prompt)
        basis = np.linalg.qr(np.stack([hidden[0], hidden[1]]).T)[0].T
        engine.write({1: basis}, "both", dest, strength=[0.6, 1.3])
        engine.attach(dest)
        after = engine.logits(prompt)
        assert not np.array_equal(before, after)
        engine.attach(None)
        np.testing.assert_array_equal(engine.logits(prompt), before)
        assert sorted(json.loads((dest / "adapter_config.json").read_text())["target_modules"]) == [
            "model.layers.1.mlp.down_proj",
            "model.layers.1.self_attn.o_proj",
        ]
        return before, after
    finally:
        engine.close()


@pytest.mark.parametrize("arch", NEW)
def test_dense_transformers_architectures(tmp_path, arch):
    model = checkpoint(tmp_path / "local", arch)
    assert model.arch == arch and model.traceable and not model.reason
    view = structure(model)
    assert all((b["heads"], b["kv_heads"], b["ffn"]) == (4, 2, "dense") for b in view["layers"])
    if arch == "gemma3_text":
        assert [b["windowed"] for b in view["layers"]] == [True] * 5 + [False]
    verify(model, "cpu")
    edit(model, "cpu", tmp_path / "edit")


@pytest.mark.skipif(not runtimes.mlx_available(), reason="Optional MLX extra on Apple Silicon")
@pytest.mark.parametrize("arch", sorted(runtimes.MLX_FAMILIES))
def test_mlx_backends_and_adapter_portability(tmp_path, arch):
    m = checkpoint(tmp_path / "local", arch)
    sig = m.signature()
    reference = verify(m, "mlx")
    observer = runtimes.observer(m, "mlx")(m, "mlx", "auto", False, structure(m)["config"], 3, 1)
    try:
        # Batched chat reductions must reproduce the last row of the full trace.
        scores, full = observer.batch(reference["ids"], reset=True)
        detail = observer.detail.copy()
        tail_scores, tail = observer.batch(reference["ids"], reset=True, tail=True)
        np.testing.assert_array_equal(scores, tail_scores)
        np.testing.assert_allclose(full[-1:], tail, atol=1e-6, rtol=1e-6)
        np.testing.assert_array_equal(detail[-1:], observer.detail)
    finally:
        observer.close()
    dest = tmp_path / "edit"
    before, edited = edit(m, "mlx", dest)
    torch_engine = pipeline.open_engine(m, "cpu")
    try:
        prompt = "sky blue ocean"
        torch_base = torch_engine.logits(prompt)
        torch_engine.attach(dest)
        torch_edit = torch_engine.logits(prompt)
        assert not np.array_equal(torch_base, torch_edit)
        # Hardware kernels can round differently. Check the full output distribution and
        # decision on Metal, then check both implementations on the same CPU backend.
        for actual, expected in ((before, torch_base), (edited, torch_edit)):
            assert np.argmax(actual) == np.argmax(expected)
            assert np.linalg.norm(actual - expected) < 0.01 * np.linalg.norm(expected)
        import mlx.core as mx

        with mx.stream(mx.cpu):
            control = pipeline.open_engine(m, "mlx")
            try:
                np.testing.assert_allclose(
                    control.logits(prompt), torch_base, rtol=0.0001, atol=0.00001
                )
                control.attach(dest)
                np.testing.assert_allclose(
                    control.logits(prompt), torch_edit, rtol=0.0001, atol=0.00001
                )
            finally:
                control.close()
    finally:
        torch_engine.close()
    assert m.signature() == sig
