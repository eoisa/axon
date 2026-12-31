import asyncio
import json
import os
import subprocess
import sys
from contextlib import aclosing
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from axon import api, catalog, chat, jobs, paths
from axon.chat_engine import Chat, Conversation, Message, prepare

H = {"X-Axon": "1"}


def req(model, **kwargs):
    return Chat(
        **(
            {
                "model_id": model.id,
                "messages": [{"role": "user", "content": "Name a color."}],
                "tokens": 5,
            }
            | kwargs
        )
    )


def test_history_rules():
    m = dict(role="user", content="  a \n")
    v = dict(model_id="a" * 16, messages=[m])
    assert Chat(**v).messages[0].content == m["content"]
    for change in (
        dict(messages=[]),
        dict(messages=[m, m, m]),
        dict(messages=[m, m | {"role": "assistant"}]),
        dict(messages=[m | {"content": "\0"}]),
        dict(messages=[m | {"content": "  "}]),
        dict(sampling="none"),
        dict(context=5000),
        dict(tokens=1025),
        dict(tokens=False),
        dict(model_id="../bad"),
        dict(messages=[m | {"role": "system"}]),
        dict(extra=True),
    ):
        with pytest.raises(ValidationError):
            Chat(**(v | change))


def test_truncation_drops_whole_turns():
    s = Conversation.__new__(Conversation)
    s.engine = type("Engine", (), {"has_template": True})
    s.context = 12
    s.encode = lambda messages, raw: list(range(sum(len(m.content) for m in messages)))
    first = Message(role="user", content="12345")
    request = Chat(
        model_id="a" * 16, messages=[first, Message(role="assistant", content="2345"), first], tokens=5
    )
    assert s.inputs(request) == (list(range(5)), 1, False)
    with pytest.raises(ValueError, match="exceed"):
        s.inputs(request.model_copy(update={"tokens": 10}))
    s.engine.has_template = False
    with pytest.raises(ValueError, match="template"):
        s.inputs(request.model_copy(update={"input_format": "chat"}))


def test_revision_and_adapter(starter):
    with pytest.raises(ValueError, match="changed"):
        prepare(req(starter, revision="0" * 64))
    with pytest.raises(FileNotFoundError):
        prepare(req(starter, run_id="0" * 12))


def exercise(model, device="auto"):
    responses = []
    for sampling in ("off", "every", "overview"):
        q = req(
            model,
            sampling=sampling,
            device=device,
            tokens=18,
            context=8192 if device == "mlx" else 4096,
            messages=[
                dict(
                    role="user",
                    content=" red" * (7100 if device == "mlx" else 605) + " List 30 other colors.",
                )
            ],
        )
        engine = Conversation(q)
        try:
            audit = []
            rows = list(engine.turn(q, audit=audit))
            assert rows[0]["inputs"] > (7000 if device == "mlx" else 512)
            if device == "mlx":
                assert rows[0]["context"] == 8192
            assert rows[1] == dict(event="prefill", processed=512)
            tokens = [r for r in rows if r["event"] == "token"]
            assert rows[-1]["predictions"] == len(audit) == len(tokens)
            for i, step in enumerate(tokens):
                if sampling == "every" or sampling == "overview" and not i % 16:
                    assert len(step["cells"]) == model.layers and step["cells"][0][0] > 0
                else:
                    assert step["cells"] is None
            assert rows[-1]["samples"] == sum(s["cells"] is not None for s in tokens)
            assert rows[-1]["elapsed_ms"] >= rows[-1]["first_ms"] > 0
            second = []
            list(engine.turn(req(model, sampling=sampling, device=device, context=q.context), True))
            replay = list(engine.turn(q, True, audit=second))
            assert replay[0]["reused"] and audit == second
            responses.append(([t["id"] for t in tokens], audit, tokens[-1]["text"]))
        finally:
            engine.close()
    assert responses[0] == responses[1] == responses[2]


def test_batched_gguf_and_identical_decoding(starter):
    exercise(starter)


@pytest.mark.parametrize("device", ["auto", "mlx"])
def test_batched_transformers_and_identical_decoding(device):
    from axon import runtimes

    if device == "mlx" and not runtimes.mlx_available():
        pytest.skip("Optional MLX extra on Apple Silicon")
    hf = os.getenv("AXON_TEST_HF_MODEL")
    if not hf:
        pytest.skip("Set AXON_TEST_HF_MODEL to a small local instruct model")
    exercise(catalog.register(Path(hf)), device)


def test_worker_contention_and_disconnect(starter):
    async def verify():
        pool = chat.Pool()
        q = req(starter)
        try:
            async with aclosing(pool.stream(q)) as rows:
                assert json.loads(await anext(rows))["event"] == "status"
                assert pool.status()["busy"]
                with pytest.raises(ValueError, match="response"):
                    await pool.unload()
                assert [json.loads(e)["event"] async for e in pool.stream(q)] == ["error"]
                async for data in rows:
                    if json.loads(data)["event"] == "token":
                        break
            assert not pool.status()["busy"] and pool.proc is None
            with jobs.lock(paths.HOME / "compute.lock", False):
                pass
            a = await pool.reply(q)
            b = await pool.reply(q)
            assert not a["ready"]["reused"] and b["ready"]["reused"]
            assert a["text"] == b["text"]
            assert pool.status()["loaded"]

            def claim():
                with jobs.compute():
                    return True

            assert await asyncio.wait_for(asyncio.to_thread(claim), timeout=10)
            await pool.proc.wait()
            assert not pool.status()["loaded"]
            assert not (await pool.reply(q))["ready"]["reused"]
        finally:
            await pool.close()

    asyncio.run(verify())


def test_idle_timeout(monkeypatch):
    monkeypatch.setattr(chat, "IDLE_SECONDS", 0)
    assert not chat.next_request()


def test_api_multi_turn_and_unload(starter, workspace):
    async def verify():
        app = api.create_app()
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
            ) as session,
        ):
            url = "/api/v1/chat"

            async def send(q):
                response = await session.post(url, headers=H, json=q.model_dump())
                assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
                return [json.loads(t) for t in response.content.splitlines()]

            assert (await session.post(url, json={})).status_code == 403
            q = req(starter)
            a = await send(q)
            assert a[-1]["event"] == "end"
            assert a[-2]["text"].strip()
            b = await send(
                req(
                    starter,
                    messages=[
                        q.messages[0],
                        Message(role="assistant", content=a[-2]["text"]),
                        Message(role="user", content="Repeat it."),
                    ],
                )
            )
            assert b[0]["reused"] and b[0]["inputs"] > a[2]["inputs"]
            status = (await session.get(url)).json()
            assert status["loaded"] and "messages" not in status and "text" not in status
            assert not (await session.post(url + "/unload", headers=H)).json()["loaded"]
            assert not list((workspace / "runs").iterdir())
            assert (await send(q))[-1]["event"] == "end"
        with jobs.lock(workspace / "compute.lock", False):
            pass

    asyncio.run(verify())


def test_cli_interactive(starter):
    p = subprocess.run(
        [
            str(Path(sys.executable).parent / "axon"),
            "chat",
            "--interactive",
            "--model",
            starter.id,
            "--tokens",
            "4",
        ],
        input="Name a color.\nSpell it.\n/new\nName a color.\n/quit\n",
        text=True,
        capture_output=True,
        timeout=75,
        check=True,
    )
    rows = [json.loads(line) for line in p.stdout.splitlines()]
    assert len(rows) == 3
    assert [r["ready"]["reused"] for r in rows] == [False, True, True]
    assert rows[0]["text"] == rows[2]["text"]
    assert rows[0]["ready"]["inputs"] == rows[2]["ready"]["inputs"] < rows[1]["ready"]["inputs"]
