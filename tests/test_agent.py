"""Use the published entry point and stdio transport, not direct function calls."""

import asyncio
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from axon import paths


def test_mcp_contract(starter, workspace):
    async def verify():
        params = StdioServerParameters(
            command=str(Path(sys.executable).parent / "axon"),
            args=["mcp"],
            env={**os.environ, "AXON_HOME": str(workspace), "AXON_RUNTIME": str(paths.RUNTIME)},
        )
        async with stdio_client(params) as (r, w), ClientSession(r, w) as client:
            await client.initialize()
            assert {t.name for t in (await client.list_tools()).tools} == {
                "register_model",
                "runtime_check",
                "structure",
                "weight_window",
                "weight_diff",
                "evaluate",
                "evaluation_plan",
                "evaluation_report",
                "trace",
                "chat",
                "unload_chat",
                "search_hub",
                "hub_files",
                "pull",
                "models",
                "presets",
                "plan",
                "start",
                "runs",
                "status",
                "recipe_for",
                "replay",
                "compare",
                "cancel",
                "resume",
                "artifacts",
                "standalone",
            }

            async def call(tool, **fields):
                res = await client.call_tool(tool, fields)
                assert not res.isError, res.content
                out = res.structuredContent
                assert isinstance(out, dict), res.content
                return out.get("result", out)

            model = (await call("models"))[0]
            assert model["id"] == starter.id
            assert (await call("register_model", path=str(starter.file)))["id"] == starter.id
            spec = {"sources": [{"model_id": starter.id}]}
            plan = await call("evaluation_plan", request=spec)
            assert plan["total"] == len(plan["cases"]) == 8
            view = await call("structure", model_id=starter.id, layer=0)
            tensor = view["tensors"][0]["name"]
            assert (await call("weight_window", model_id=starter.id, tensor=tensor))["values"]
            if (paths.RUNTIME / "observe.so").exists():
                observation = await call(
                    "trace", model_id=starter.id, prompt="Name a color.", tokens=2, layer=3
                )
                assert observation["steps"][0]["streams"][0]["rms"] > 0
                assert observation["layer"] == 3
                repeat = await call(
                    "trace",
                    model_id=starter.id,
                    prompt="Name a color.",
                    control=observation["reference_path"],
                    layer=3,
                )
                assert all(x["agreed"] for x in repeat["steps"])
                assert (
                    await call(
                        "weight_diff",
                        a={"model_id": starter.id},
                        b={"model_id": starter.id},
                        layer=3,
                    )
                )["max_abs"] == 0
                args = {
                    "model_id": starter.id,
                    "messages": [{"role": "user", "content": "Name a color."}],
                    "tokens": 3,
                }
                assert not (await call("chat", **args))["ready"]["reused"]
                assert (await call("chat", **args))["ready"]["reused"]
                assert not (await call("unload_chat"))["loaded"]
            spec = {"model_id": starter.id, "preset": "refusal", "trials": 2, "sample_tokens": 12}
            assert (await call("plan", recipe=spec))["calibration_pairs"] == 12
            assert await call("runs") == []
            args = {"recipe": spec, "idempotency_key": "test-run"}
            # Hold the compute lock to make cancellation independent of inference speed.
            from axon import jobs

            with jobs.lock(workspace / "compute.lock"):
                run = (await call("start", **args))["id"]
                assert (await call("start", **args))["id"] == run
                await call("cancel", run_id=run)
                stopped = await asyncio.to_thread(jobs.wait, run, 20)
                assert stopped["status"] == "cancelled"

            await call("resume", run_id=run)
            # Real inference on a CPU-only host can take minutes. Keep the
            # cancellation deadline above independent of model throughput.
            done = await asyncio.to_thread(jobs.wait, run, 900)
            assert done["status"] == "completed", done.get("error") or done.get("message")
            assert (await call("status", run_id=run))["decision"] == done["decision"]
            assert (await call("recipe_for", run_id=run))["trials"] == 2
            exported = await call("artifacts", run_id=run)
            assert exported["manifest"]["sha256"]["adapter.gguf"] == done["artifact"]["sha256"]
            assert (await call("standalone", run_id=run))["bytes"] > starter.size
            assert len(await call("runs")) == 1
            q = {
                "sources": [{"model_id": starter.id}, {"model_id": starter.id, "run_id": run}],
                "cases": [
                    {"family": "Math", "prompt": "Return only the sum of 4 and 5.", "expected": "9"}
                ],
            }
            evaluation = await call("evaluate", request=q)
            jid = evaluation["id"]
            assert (await asyncio.to_thread(jobs.wait, jid, 90))["status"] == "completed"
            report = await call("evaluation_report", run_id=jid, source=1)
            assert report["results"][1]["items"][0]["expected"] == "9"
            assert "items" not in report["results"][0]

    asyncio.run(verify())
