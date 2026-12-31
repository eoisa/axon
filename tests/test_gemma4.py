"""Gemma 4 text turns and control-token checks. No external files required."""

import ctypes
from types import SimpleNamespace

import gguf
import numpy as np
import pytest

from axon import catalog, gg_engine, paths

TEMPLATE = "<|turn>user <turn|> <|turn>model <|channel>thought <channel|> <|think|>"


def fixture(tmp_path, *, experts=0, template=TEMPLATE, bos=True):
    path = tmp_path / "fixture.gguf"
    w = gguf.GGUFWriter(path, "gemma4")
    w.add_embedding_length(8)
    w.add_block_count(4)
    w.add_name("Gemma text fixture")
    w.add_bool("tokenizer.ggml.add_bos_token", bos)
    if template:
        w.add_string("tokenizer.chat_template", template)
    if experts:
        w.add_uint32("gemma4.expert_count", experts)
    for i in range(4):
        w.add_tensor(f"blk.{i}.ffn_down.weight", np.ones((8, 16), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


@pytest.mark.parametrize(
    "kwargs", [{"experts": 16}, {"template": ""}, {"bos": False}, {"template": "plain"}]
)
def test_gemma_incompatible_template(tmp_path, kwargs):
    assert "Gemma 4" in catalog.inspect(fixture(tmp_path, **kwargs)).reason


def test_gemma_catalog(tmp_path, monkeypatch):
    file = fixture(tmp_path)
    monkeypatch.setattr(paths, "BRIDGE", file)
    info = catalog.inspect(file)
    assert not info.reason and info.arch == "gemma4"


def example_engine(monkeypatch, *, broken=False, thinking=True):
    def open_model(_path, _gpu, _ffn, p):
        dims = (ctypes.c_int * 4).from_address(p)
        dims[:] = [4, 8, 262144, 2048]
        return 42

    closed = []
    monkeypatch.setattr(
        gg_engine,
        "_bridge",
        lambda: SimpleNamespace(
            ax_open=open_model,
            ax_close=closed.append,
            ax_threads=lambda h, n: 0 if 1 <= n <= 128 else -1,
            ax_end=lambda h, t: t == 106,
            ax_site=lambda h, s: 0,
        ),
    )
    template = TEMPLATE if thinking else TEMPLATE.replace("<|think|>", "")
    monkeypatch.setattr(
        gg_engine,
        "index",
        lambda p: ({"tokenizer.chat_template": template, "tokenizer.ggml.bos_token_id": 2}, {}),
    )
    codes = dict(
        zip(
            ("<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>"),
            (105, 106, 100, 101, 103),
            strict=True,
        )
    )
    monkeypatch.setattr(
        gg_engine.GGEngine, "encode", lambda self, t, s: np.array([2, 1 if broken else codes[t]])
    )
    model = SimpleNamespace(arch="gemma4", layers=4, width=8, file=b"example.gguf")
    return model, closed


@pytest.mark.parametrize("thinking", [True, False])
def test_gemma_text_turns(monkeypatch, thinking):
    model, closed = example_engine(monkeypatch, thinking=thinking)
    engine = gg_engine.GGEngine(model)
    prompt = "<|turn>user\nHello!\n你好<turn|>\n<|turn>model\n"
    direct = prompt
    assert engine.render(" Hello!\n你好 ") == direct
    engine.configure()
    assert engine.render("Hello!\n你好") == direct
    if thinking:
        engine.set_mode("thinking")
        assert engine.render("Hello!\n你好") == "<|turn>system\n<|think|>\n<turn|>\n" + prompt
    else:
        with pytest.raises(ValueError):
            engine.set_mode("thinking")
    engine.close()
    assert closed == [42]


def test_gemma_closes_on_aliased_control(monkeypatch):
    model, closed = example_engine(monkeypatch, broken=True)
    with pytest.raises(ValueError, match="tokenizer"):
        gg_engine.GGEngine(model)
    assert closed == [42]


def test_gemma_stops_at_a_generated_channel(monkeypatch):
    model, _ = example_engine(monkeypatch)
    engine = gg_engine.GGEngine(model)
    scores = np.zeros(200)
    scores[100] = 1
    monkeypatch.setattr(engine, "logits", lambda text: scores)
    assert engine.generate("Test", 16) == ""
    assert engine.last_ids == ()
    engine.close()


def test_thread_budget_validated_before_inference(monkeypatch):
    model, closed = example_engine(monkeypatch)
    monkeypatch.setenv("AXON_THREADS", "3")
    engine = gg_engine.GGEngine(model)
    assert "3 CPU threads" in engine.device
    engine.close()
    for setting in ("-1", "129", "1.5", "0", "nan"):
        monkeypatch.setenv("AXON_THREADS", setting)
        with pytest.raises(ValueError, match="AXON_THREADS"):
            gg_engine.GGEngine(model)
    assert closed == [42] * 6
