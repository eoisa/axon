import io
import json
import sys

import pytest

from axon import cli, jobs, paths


@pytest.fixture
def call(monkeypatch, capsys):
    def invoke(*args, code=0, stdin=""):
        monkeypatch.setattr(sys, "argv", ["axon", *args])
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
        assert cli.main() == code
        output = capsys.readouterr()
        return json.loads(output.err if code == 2 else output.out)

    return invoke


def test_cli_input_precedence_and_stdin(call, monkeypatch, sample):
    monkeypatch.setattr(paths, "BRIDGE", sample)
    monkeypatch.setattr(jobs, "launch", lambda root: None)
    assert call("doctor")["native"]
    assert call("schema")["properties"]["trials"]["maximum"] == 32
    assert "preamble" in call("presets")
    assert call("models") == []
    mid = call("add", str(sample))["id"]
    assert call("models")[0]["id"] == mid
    extended = call("plan", "--model", mid, "--profile", "extended")["recipe"]
    assert extended["trials"] == 24 and extended["max_kl"] == 0.25
    guarded = call("plan", "--model", mid, "--profile", "balanced")
    assert guarded["recipe"]["balanced"] and guarded["work"]["choice_search_per_pass"] == 128
    assert len(guarded["recipe"]["dataset"]["holdout"]) == 48
    assert not extended["balanced"]
    custom = call("plan", "--model", mid, "--profile", "extended", "--max-kl", "0.12")["recipe"]
    assert custom["trials"] == 24 and custom["max_kl"] == 0.12
    assert "error" in call(
        "plan", "--model", mid, "--profile", "extended", "--preset", "refusal", code=2
    )
    plan = call("plan", "--model", str(sample), "--mode", "manual", "--layers", "1", "2")
    assert plan["range"] == [1, 2] and plan["recipe"]["trials"] == 1
    assert call("runs") == []
    args = [
        "run",
        "--key",
        "example",
        "--file",
        "-",
        "--preset",
        "preamble",
        "--wait",
        "--timeout",
        "0",
    ]
    data = json.dumps(plan["recipe"])
    run = call(*args, stdin=data)
    assert run["status"] == "queued"
    assert call(*args, stdin=data)["id"] == run["id"]
    assert call("status", run["id"])["preset"] == "preamble"
    assert call("recipe", run["id"])["dataset"]["name"] == "Less preamble"
    assert "requested" in call("cancel", run["id"])["message"]
    assert "error" in call("run", "--file", "-", stdin="[]", code=2)
    assert "error" in call("plan", "--model", mid, "--trials", "45", code=2)
    assert "error" in call("pull", "some/model", code=2)
    assert "error" in call("compare", run["id"], "hello", code=2)
    assert "error" in call("recipe", "missing", code=2)
