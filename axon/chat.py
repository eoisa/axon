"""A single, bounded local chat worker per client. Client supplies the entire history."""

import asyncio
import json
import os
import select
import sys
import time
from contextlib import aclosing, suppress

import anyio

from . import jobs, paths
from .chat_engine import Chat, Conversation, prepare
from .tracing import _drain_and_wait, _safe_message, line

IDLE_SECONDS = 180
MAX_MESSAGE = 512 * 1024
MAX_REPLY = 1024 * 1024


def next_request():
    deadline = time.monotonic() + IDLE_SECONDS
    while time.monotonic() < deadline and not jobs.waiting():
        if select.select([sys.stdin.buffer], [], [], 0.2)[0]:
            return sys.stdin.buffer.readline(MAX_MESSAGE + 2)
    return b""


def worker():
    paths.prepare()
    with os.fdopen(os.dup(1), "wb", buffering=0) as pipe:
        os.dup2(2, 1)
        try:
            raw = sys.stdin.buffer.readline(MAX_MESSAGE + 2)
            if not raw:
                return
            req = Chat.model_validate_json(raw)
            pipe.write(line({"event": "status", "stage": "queued"}))
            with jobs.compute():
                pipe.write(line({"event": "status", "stage": "loading"}))
                session = Conversation(req)
                try:
                    reused = False
                    while True:
                        for item in session.turn(req, reused):
                            data = line(item)
                            if len(data) > MAX_REPLY:
                                raise ValueError(
                                    "This reply is too large to stream. Choose fewer tokens"
                                )
                            pipe.write(data)
                        del req, raw, data, item
                        reused = True
                        raw = next_request()
                        if not raw:
                            break
                        req = Chat.model_validate_json(raw)
                finally:
                    session.close()
        except BrokenPipeError:
            pass
        except Exception as exc:
            with suppress(BrokenPipeError):
                pipe.write(line({"event": "error", "message": _safe_message(exc)}))


class Pool:
    def __init__(self):
        self.proc = None
        self.key = None
        self.busy = False
        self.last = None

    def status(self):
        loaded = self.proc is not None and self.proc.returncode is None and self.last is not None
        return dict(
            loaded=loaded,
            busy=self.busy,
            model_id=self.key[0] if loaded else None,
            run_id=self.key[2] if loaded else None,
            device=self.key[3] if loaded else None,
            context=self.key[4] if loaded else None,
            text_only=self.key[5] if loaded else None,
            idle_seconds=IDLE_SECONDS,
            remaining=max(0, round(IDLE_SECONDS - (time.monotonic() - self.last)))
            if loaded and not self.busy
            else None,
        )

    async def close(self):
        proc, self.proc = self.proc, None
        self.key = self.last = None
        with anyio.CancelScope(shield=True):
            if proc is not None:
                with suppress(BrokenPipeError, ConnectionResetError):
                    proc.stdin.close()
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.terminate()
                    try:
                        await asyncio.wait_for(_drain_and_wait(proc), timeout=2)
                    except TimeoutError:
                        with suppress(ProcessLookupError):
                            proc.kill()
                        await _drain_and_wait(proc)

    async def unload(self):
        if self.busy:
            raise ValueError("Wait for the current response or stop it first")
        self.busy = True
        try:
            await self.close()
        finally:
            self.busy = False
        return self.status()

    async def _open(self, key):
        await self.close()
        with anyio.CancelScope(shield=True):
            self.proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "axon.chat",
                cwd=paths.ROOT,
                limit=MAX_REPLY,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env={
                    **os.environ,
                    "AXON_HOME": str(paths.HOME),
                    "AXON_RUNTIME": str(paths.RUNTIME),
                    "HF_HUB_OFFLINE": "1",
                    "TOKENIZERS_PARALLELISM": "false",
                },
            )
            self.key = key

    async def stream(self, request):
        if self.busy:
            yield line(
                {
                    "event": "error",
                    "message": "Another response is in progress. Stop it or wait for it to finish",
                }
            )
            return
        self.busy = True
        complete = False
        try:
            payload = request.model_dump_json().encode() + b"\n"
            if len(payload) > MAX_MESSAGE + 1:
                raise ValueError("Shorten the history before continuing")
            key = request.key()
            if key != self.key or not self.status()["loaded"]:
                await self._open(key)
            # If an idle worker yielded its lease just as we sent a new turn,
            # retry once in a new process. Never replay a partially streamed reply.
            for attempt in range(2):
                received = False
                warm = self.last is not None
                try:
                    self.proc.stdin.write(payload)
                    await self.proc.stdin.drain()
                    while data := await self.proc.stdout.readline():
                        received = True
                        if data.startswith(b'{"event":"end",'):
                            self.last = time.monotonic()
                            complete = True
                            yield data
                            return
                        if data.startswith(b'{"event":"error",'):
                            yield data
                            return
                        yield data
                except (BrokenPipeError, ConnectionResetError):
                    pass
                if attempt or not warm or received:
                    raise ValueError("The chat process stopped. Check memory or try CPU")
                await self._open(key)
        except Exception as exc:
            yield line({"event": "error", "message": _safe_message(exc)})
        finally:
            try:
                if not complete:
                    await self.close()
            finally:
                self.busy = False

    async def reply(self, request, *, stream=False):
        """Read a whole response for CLI and MCP clients with explicit history."""
        _, view = await asyncio.to_thread(prepare, request)
        request = request.model_copy(update={"revision": view["revision"]})
        result = {"text": ""}
        async with aclosing(self.stream(request)) as rows:
            async for data in rows:
                event = json.loads(data)
                if event["event"] == "error":
                    raise ValueError(event["message"])
                if stream:
                    sys.stdout.buffer.write(data)
                    sys.stdout.buffer.flush()
                if event["event"] in {"ready", "end"}:
                    result[event["event"]] = {k: v for k, v in event.items() if k != "event"}
                if event["event"] == "token":
                    result["text"] = event["text"]
        return result


if __name__ == "__main__":
    worker()
