"""Local device selection and isolated probes, including unsupported requests."""

import json
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from axon import api, cli, gg_engine, paths, runtimes


def test_runtime_choices_and_strict_requests(monkeypatch):
    gg = SimpleNamespace(format="GGUF", arch="llama")
    tr = SimpleNamespace(format="Transformers", arch="llama")
    monkeypatch.setattr(runtimes, "mlx_available", lambda: True)
    with pytest.raises(ValueError, match="dense"):
        runtimes.check(gg, "mlx")
    runtimes.check(tr, "mlx")
    monkeypatch.setattr(runtimes, "mlx_available", lambda: False)
    with pytest.raises(ValueError, match="Apple Silicon"):
        runtimes.check(tr, "mlx")
    monkeypatch.setattr(gg_engine, "_bridge", lambda: SimpleNamespace(ax_devices=3))
    with pytest.raises(ValueError, match="No visible CUDA"):
        gg_engine.GGEngine(gg, "cuda")
    monkeypatch.setattr(runtimes.platform, "system", lambda: "Darwin")
    with pytest.raises(ValueError, match="Linux"):
        runtimes.check(tr, "cuda")


def test_probe_requirements():
    checks = [
        dict(id="gguf-cpu", status="passed"),
        dict(id="torch-cuda", status="failed"),
        dict(id="mlx", status="unavailable"),
    ]
    assert runtimes.satisfies(checks, "cpu")
    assert not runtimes.satisfies(checks, "cuda")
    assert not runtimes.satisfies(checks, "metal")
    checks[1]["status"] = "passed"
    assert runtimes.satisfies(checks, "cuda")
    assert not runtimes.satisfies(checks, "gguf-cuda")
    with pytest.raises(ValueError, match="requirement"):
        runtimes.probe("invalid")


def test_probe_cli_and_http(monkeypatch, capsys):
    checks = [dict(id="gguf-cpu", status="passed", message="Matrix product verified")]

    def probe(require=None):
        return dict(checks=checks, satisfied=require in {None, "cpu"}, required=require)

    monkeypatch.setattr(runtimes, "probe", probe)
    for device, code in (("cuda", 3), ("cpu", 0)):
        monkeypatch.setattr(sys, "argv", ["axon", "doctor", "--require", device])
        assert cli.main() == code
        assert json.loads(capsys.readouterr().out)["probe"] == probe(device)
    with TestClient(api.create_app()) as client:
        endpoint = "/api/v1/runtimes/check"
        assert client.post(endpoint).status_code == 403
        assert client.post(endpoint, headers={"X-Axon": "1"}).json() == probe()


def test_dynamic_backend_disabled_when_invalid(monkeypatch, tmp_path):
    mock = tmp_path / "bridge.so"
    mock.write_bytes(b"not a library")
    monkeypatch.setattr(paths, "BRIDGE", mock)
    assert runtimes.native_flags() == 0
    checks = runtimes._check_engine("native", True, mock)
    assert checks[0]["status"] == "failed"
    assert str(mock) not in str(checks)


def test_native_backend_verifies_arithmetic():
    if not paths.BRIDGE.is_file():
        pytest.skip("Optional native installation")
    checks = runtimes._check_engine("native", True, paths.BRIDGE)
    assert runtimes.satisfies(checks, "gguf-cpu"), checks
    if runtimes.native_flags() & 4:
        assert runtimes.satisfies(checks, "gguf-cuda"), checks


def test_busy_runtime_has_a_bounded_wait(workspace):
    from axon import jobs

    with jobs.lock(workspace / "waiting.lock"):
        with pytest.raises(ValueError, match="Compute is busy"):
            runtimes.probe()
    with jobs.lock(workspace / "compute.lock"):
        with pytest.raises(BlockingIOError), jobs.compute(timeout=0):
            pytest.fail("Busy compute lock granted")
    with jobs.compute(timeout=0):
        assert not jobs.waiting()


def test_torch_cuda_discovery(monkeypatch):
    from importlib import metadata

    monkeypatch.setattr(runtimes.platform, "system", lambda: "Linux")
    monkeypatch.setattr(runtimes.importlib.util, "find_spec", lambda name: True)
    isolated = []

    def query(action):
        isolated.append(action)
        return True

    monkeypatch.setattr(runtimes, "_isolated", query)
    monkeypatch.setattr(metadata, "version", lambda package: "fixture+cpu")
    assert not runtimes.torch_cuda_available()
    assert not isolated
    monkeypatch.setattr(metadata, "version", lambda package: "fixture+cu")
    assert runtimes.torch_cuda_available()
    assert runtimes.torch_cuda_available()
    assert isolated == ["torch-cuda"]
    monkeypatch.setattr(runtimes.platform, "system", lambda: "Darwin")
    assert not runtimes.torch_cuda_available()
    runtimes._torch_cuda.cache_clear()


def test_device_choices_match_cli_and_helper_scripts(monkeypatch, capsys):
    import runpy

    from axon.recipes import Recipe

    model = "f" * 16
    assert Recipe.model_json_schema()["properties"]["device"]["enum"] == list(runtimes.DEVICES)
    parser = cli.parser()
    for device in runtimes.DEVICES:
        for arguments in (
            ["chat", "--model", model],
            ["trace", "--model", model],
            ["run", "--model", model],
            ["evaluate", "--source", model],
        ):
            assert parser.parse_args([*arguments, "--device", device]).device == device
    # The helper programs run from a source checkout, independently of axon.cli.
    for script, args in (
        ("bench_chat.py", []),
        ("check_network.py", []),
        ("validate.py", ["run"]),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", [script, *args, "--help"])
            patch.setattr(sys, "path", sys.path.copy())
            with pytest.raises(SystemExit) as stopped:
                runpy.run_path(str(paths.ROOT / "scripts" / script), run_name="__main__")
            assert stopped.value.code == 0
            help_text = capsys.readouterr().out
            assert "{" + ",".join(runtimes.DEVICES) + "}" in help_text
