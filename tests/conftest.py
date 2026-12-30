import os
from pathlib import Path

import gguf
import numpy as np
import pytest

from axon import catalog, paths


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    home = tmp_path / "space"
    monkeypatch.setattr(paths, "HOME", home)
    monkeypatch.setattr(paths, "RUNS", home / "runs")
    monkeypatch.setattr(paths, "MODELS", home / "models")
    monkeypatch.setenv("AXON_HOME", str(home))
    paths.prepare()
    return home


@pytest.fixture
def sample(tmp_path):
    file = tmp_path / "test.gguf"
    writer = gguf.GGUFWriter(file, "llama")
    writer.add_name("Synthetic test fixture")
    writer.add_type("model")
    writer.add_embedding_length(8)
    writer.add_block_count(4)
    for i in range(4):
        writer.add_tensor(f"blk.{i}.ffn_down.weight", np.arange(128, dtype=np.float32).reshape(8, 16))
        writer.add_tensor(f"blk.{i}.attn_output.weight", np.eye(8, dtype=np.float16))
        writer.add_tensor(
            f"blk.{i}.ffn_down_exps.weight", np.arange(384, dtype=np.float16).reshape(3, 8, 16)
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return file


@pytest.fixture
def starter():
    file = os.environ.get("AXON_TEST_MODEL") or next(
        (paths.ROOT / ".axon/models").rglob("*0.5b-instruct-q4_k_m.gguf"), None
    )
    if not file or not paths.BRIDGE.is_file():
        pytest.skip("Optional integration test requires the GGUF engine and starter")
    return catalog.register(Path(file))
