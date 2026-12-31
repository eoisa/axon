"""Axon CLI. Commands return JSON, with optional NDJSON for live inference."""

import argparse
import json
import shutil
import sys
import threading
import webbrowser
from pathlib import Path

from . import catalog, jobs, paths
from .recipes import PRESETS, PROFILES, Recipe


def parser():
    main = argparse.ArgumentParser(
        prog="axon", description="Inspect, edit and compare local language models"
    )
    sub = main.add_subparsers(dest="command", required=True)
    s = sub.add_parser("studio", help="Serve the local browser UI and HTTP API")
    s.add_argument("--port", type=int, default=8790)
    s.add_argument("--open", action="store_true")
    sub.add_parser("mcp", help="Start the stdio agent server")
    from .runtimes import DEVICES, REQUIREMENTS

    doctor = sub.add_parser("doctor", help="Show local compute capabilities and workspace paths")
    doctor.add_argument(
        "--probe", action="store_true", help="Verify a matrix product on local runtimes"
    )
    doctor.add_argument("--require", choices=REQUIREMENTS, help="Probe and exit 3 if this device fails")
    sub.add_parser("schema", help="Print the experiment JSON schema")
    sub.add_parser("presets", help="Print all editable prompt sets")
    sub.add_parser("models", help="List local models and readiness")
    register = sub.add_parser("add", help="Register a GGUF file or local Transformers path")
    register.add_argument("path", type=Path)
    sub.add_parser("runs", help="Summarize job history")
    diff = sub.add_parser(
        "diff", help="Compare effective weights of compatible local checkpoints or adapters"
    )
    diff.add_argument("--a", required=True, help="Reference model ID")
    diff.add_argument("--b", required=True, help="Comparison model ID")
    diff.add_argument("--run-a", help="Verified adapter for the reference")
    diff.add_argument("--run-b", help="Verified adapter for the comparison")
    diff.add_argument("--layer", type=int, help="Decoder block, or -1 for global weights")
    diff.add_argument(
        "--tensor", help="Shared tensor name. Defaults to an affected matrix when available"
    )
    diff.add_argument(
        "--survey",
        action="store_true",
        help="Summarize exact same-source adapter norms or sampled windows across checkpoints",
    )
    for key, default in (("row", 0), ("column", 0), ("plane", 0), ("rows", 8), ("columns", 16)):
        diff.add_argument("--" + key, type=int, default=default)
    for action, help_text in (
        ("structure", "Index the stored tensors and decoder blocks without inference"),
        ("window", "Read a small rectangle of actual checkpoint weights"),
        ("chat", "Generate a reply or keep a model loaded for a multi-turn conversation"),
        ("trace", "Observe a local model and optionally stream or save the recording"),
    ):
        p = sub.add_parser(action, help=help_text)
        p.add_argument("--model", required=True, help="Local model ID or checkpoint path")
        if action == "window":
            p.add_argument("--tensor", required=True)
            for name, default in (
                ("row", 0),
                ("column", 0),
                ("plane", 0),
                ("rows", 8),
                ("columns", 16),
            ):
                p.add_argument("--" + name, type=int, default=default)
        if action == "structure":
            p.add_argument("--layer", type=int, help="Show one zero-based layer or auxiliary block")
        if action == "chat":
            s = p.add_mutually_exclusive_group()
            s.add_argument("--prompt", help="Prompt text. Defaults to stdin")
            s.add_argument(
                "--messages",
                type=Path,
                help="JSON array of user and assistant messages ending with user, or - for stdin",
            )
            s.add_argument(
                "--interactive",
                action="store_true",
                help="Read prompts one per line. /new clears history, /quit exits",
            )
            p.add_argument("--tokens", type=int, default=384)
            p.add_argument("--context", type=int, choices=(2048, 4096, 8192), default=4096)
            p.add_argument("--sampling", choices=("overview", "every", "off"), default="overview")
            p.add_argument("--input-format", choices=("auto", "chat", "raw"), default="auto")
            p.add_argument("--device", choices=DEVICES, default="auto")
            p.add_argument("--run", help="Apply a verified adapter from this experiment")
            p.add_argument(
                "--stream", action="store_true", help="Emit NDJSON including layer measurements"
            )
        if action == "trace":
            p.add_argument("--prompt", default="-", help="Prompt text. Defaults to stdin")
            p.add_argument("--tokens", type=int, default=48)
            p.add_argument(
                "--follow",
                type=Path,
                help="Teacher-force the path from an unredacted Axon JSON replay using the same prompt",
            )
            p.add_argument(
                "--input-format",
                choices=("auto", "chat", "raw"),
                default="auto",
                help="Auto uses a chat template when available. Raw passes the prompt directly to the tokenizer",
            )
            p.add_argument("--coordinate", type=int, default=0, help="Zero-based residual coordinate")
            p.add_argument(
                "--focus-layer",
                type=int,
                help="Record every residual coordinate of this zero-based block",
            )
            p.add_argument("--run", help="Apply a verified adapter from this experiment")
            p.add_argument("--device", choices=DEVICES, default="auto")
            p.add_argument("--profile", choices=("auto", "retained", "synchronous"), default="auto")
            p.add_argument(
                "--verify",
                action="store_true",
                help="Repeat with the ordinary engine and compare every next-token score",
            )
            p.add_argument(
                "--heads",
                action="store_true",
                help="Measure per-head RMS at available attention blocks",
            )
            p.add_argument(
                "--attention-layer",
                type=int,
                help="Replay the observed prefix to inspect all head weights at one zero-based block",
            )
            p.add_argument(
                "--attribute",
                type=int,
                default=0,
                help="Omit up to 32 individual input tokens and rescore a prediction",
            )
            p.add_argument(
                "--attribute-from",
                type=int,
                help="Zero-based first input for omission. Defaults to the last N inputs",
            )
            p.add_argument(
                "--target-step", type=int, default=0, help="Zero-based prediction for token attribution"
            )
            p.add_argument("--no-graph", action="store_true", help="Skip runtime schedule capture")
            p.add_argument("--stream", action="store_true", help="Write ordered NDJSON to stdout")
            p.add_argument("--save", type=Path, help="New .html or .json offline recording")
            p.add_argument(
                "--redact",
                action="store_true",
                help="Omit token IDs, text, full residuals and score hashes from the saved copy",
            )
    p = sub.add_parser("evaluate", help="Run reproducible capability or compatibility checks")
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--source",
        action="append",
        metavar="MODEL[:RUN]",
        help="Repeat for checkpoint or adapter IDs. The first is the baseline",
    )
    inputs.add_argument(
        "--all", action="store_true", help="Include every registered checkpoint, up to 32"
    )
    inputs.add_argument("--file", type=Path, help="Complete evaluation request as JSON")
    p.add_argument("--suite", choices=["capability", "compatibility"])
    p.add_argument(
        "--cases",
        type=Path,
        help="Optional JSON array of custom capability questions and expected answers",
    )
    p.add_argument("--rounds", type=int, help="Number of eight-task rounds, from 1 to 16")
    p.add_argument("--seed", type=int)
    p.add_argument("--tokens", type=int)
    p.add_argument("--device", choices=DEVICES)
    p.add_argument(
        "--max-losses",
        type=int,
        help="Allowed drops from correct to incorrect against the first source",
    )
    p.add_argument("--min-pass", type=float, help="Minimum required fraction correct, from zero to one")
    p.add_argument(
        "--keep-outputs",
        action="store_true",
        default=None,
        help="Save generated answers in this local report",
    )
    p.add_argument("--key", help="Optional idempotency key")
    p.add_argument("--plan", action="store_true", help="Preview exact questions without inference")
    p.add_argument(
        "--check",
        action="store_true",
        help="Wait, then exit 3 for regression or 4 for incomplete coverage",
    )
    waiting = [p]
    p = sub.add_parser("evaluation-report", help="Read a saved or in-progress evaluation report")
    p.add_argument("id")
    p.add_argument(
        "--check", action="store_true", help="Enforce the report gate and require a completed job"
    )
    for name in ("plan", "run"):
        p = sub.add_parser(
            name, help="Validate an experiment" if name == "plan" else "Queue an experiment"
        )
        p.add_argument("--file", type=Path, help="Recipe JSON file, or - for stdin")
        p.add_argument("--model", dest="model_id", help="ID from axon models, or local model path")
        p.add_argument("--preset", choices=list(PRESETS))
        p.add_argument(
            "--profile",
            choices=list(PROFILES),
            help="Adaptive Auto budget. Standard 12 trials at 0.10 KL, Extended and Balanced 24 at 0.25. Balanced adds a generated reasoning check. Explicit flags override these values.",
        )
        p.add_argument("--mode", choices=["auto", "manual"])
        p.add_argument("--layers", type=int, nargs=2, metavar=("LOW", "HIGH"))
        p.add_argument("--strength", type=float)
        p.add_argument(
            "--thinking-strength", type=float, help="Manual second axis. Zero selects direct only"
        )
        p.add_argument("--placement", choices=["input", "output"], help="Manual multi-stream capture")
        p.add_argument(
            "--balanced",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable generated checks and selective gain search with Adaptive",
        )
        p.add_argument(
            "--protection", choices=["local", "anchored", "selective"], help="Manual neutral projection"
        )
        p.add_argument("--trials", type=int)
        p.add_argument("--max-kl", type=float)
        p.add_argument("--scope", choices=["both", "ffn"])
        p.add_argument("--device", choices=DEVICES)
        p.add_argument("--name")
        p.add_argument("--sample-tokens", type=int)
        if name == "run":
            p.add_argument("--key", help="Optional idempotency key")
            waiting.append(p)
    for name in ("status", "cancel", "resume", "recipe", "export", "compare", "replay", "merge"):
        p = sub.add_parser(name)
        p.add_argument("id")
        if name == "merge":
            p.add_argument("--estimate", action="store_true")
        if name == "replay":
            p.add_argument("trial", type=int)
        if name == "compare":
            p.add_argument("prompt")
            p.add_argument("--tokens", type=int, default=80)
        if name == "export":
            p.add_argument("--out", type=Path, help="Also copy the verified zip to a new file")
        if name in {"status", "resume", "compare", "replay", "merge"}:
            waiting.append(p)
    p = sub.add_parser("find", help="Search public models on Hugging Face by name")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=8)
    p = sub.add_parser("hub", help="List complete variants in a public Hugging Face model repo")
    p.add_argument("repo")
    p = sub.add_parser("pull", help="Fetch and verify a chosen variant")
    p.add_argument("repo", nargs="?", help="Defaults to the small starter model")
    p.add_argument("variant", nargs="?")
    p.add_argument("--revision")
    waiting.append(p)
    for p in waiting:
        p.add_argument("--wait", action="store_true", help="Wait for a terminal state")
        p.add_argument(
            "--timeout",
            type=float,
            help="Stop waiting after this many seconds, leaving the worker running",
        )
    return main


async def trace_command(args, model):
    from . import recording, tracing

    if args.save:
        if args.save.suffix.lower() not in {".json", ".html"}:
            raise ValueError("Save the trace as a new .html or .json file")
        if args.save.exists():
            raise ValueError("Choose a new recording filename")
    elif args.redact:
        raise ValueError("--redact applies to --save only")
    prompt = sys.stdin.read(1501) if args.prompt == "-" else args.prompt
    control = None
    if args.follow:
        from .control import from_recording

        if args.follow.stat().st_size > 100 * 1024**2:
            raise ValueError("Reference file too large")
        try:
            control = from_recording(json.loads(args.follow.read_text()))
        except (KeyError, AttributeError, TypeError, IndexError) as exc:
            raise ValueError("Use a complete Axon JSON replay") from exc
    spec = tracing.Trace(
        model_id=model.id,
        control=control,
        prompt=prompt,
        input_format=args.input_format,
        run_id=args.run,
        tokens=len(control.targets) if control else args.tokens,
        coordinate=args.coordinate,
        focus_layer=args.focus_layer,
        device=args.device,
        profile=args.profile,
        graph=not args.no_graph,
        verify=args.verify,
        heads=args.heads,
        attention_layer=args.attention_layer,
        attribute=args.attribute,
        attribute_from=args.attribute_from,
        target_step=args.target_step,
    )
    _, view = tracing.validate(spec)
    events = []
    summary = None
    async for data in tracing.stream(spec.model_copy(update={"revision": view["revision"]})):
        if args.stream:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        event = json.loads(data)
        if event["event"] == "error":
            raise ValueError(event["message"])
        if args.save:
            events.append(event)
        if event["event"] == "prompt":
            summary = {k: v for k, v in event.items() if k not in ("event", "tokens")}
        if event["event"] == "step" and "forced" in event:
            summary["matched_choices"] = summary.get("matched_choices", 0) + int(event["agreed"])
        if event["event"] in {"attention", "attribution"}:
            summary[event["event"]] = {k: v for k, v in event.items() if k not in ("event", "weights")}
        if event["event"] == "step" and "heads" in event:
            summary["measured_heads"] = sum(len(h) for h in event["heads"][-1] if h)
        if event["event"] == "end":
            summary.update({k: v for k, v in event.items() if k != "event"})
    if not summary or "reason" not in summary:
        raise ValueError("Incomplete recording")
    if args.save:
        doc = recording.recording(view, events, redact=args.redact)
        text = (
            recording.html(doc)
            if args.save.suffix.lower() == ".html"
            else json.dumps(doc, ensure_ascii=False, allow_nan=False)
        )
        with args.save.open("x", encoding="utf-8") as f:
            f.write(text)
        summary["saved"] = str(args.save.resolve())
    return None if args.stream else summary


async def chat_command(args, model):
    import asyncio

    from .chat import Chat, Pool

    pool = Pool()
    history = []
    try:
        while True:
            if args.interactive:
                if sys.stdin.isatty():
                    print("You › ", file=sys.stderr, end="", flush=True)
                text = await asyncio.to_thread(sys.stdin.readline)
                if not text or text.strip() == "/quit":
                    break
                if text.strip() == "/new":
                    history = []
                    continue
                if not text.strip():
                    continue
                history.append({"role": "user", "content": text.rstrip("\n")})
            elif args.messages:
                history = json.loads(
                    sys.stdin.read() if str(args.messages) == "-" else args.messages.read_text()
                )
            else:
                history = [
                    {
                        "role": "user",
                        "content": args.prompt if args.prompt not in (None, "-") else sys.stdin.read(),
                    }
                ]
            request = Chat(
                model_id=model.id,
                run_id=args.run,
                messages=history,
                tokens=args.tokens,
                context=args.context,
                sampling=args.sampling,
                device=args.device,
                input_format=args.input_format,
            )
            reply = await pool.reply(request, stream=args.stream)
            if not args.interactive:
                return None if args.stream else reply
            if not args.stream:
                print(
                    reply["text"] if sys.stdin.isatty() else json.dumps(reply, ensure_ascii=False),
                    flush=True,
                )
            if reply["text"].strip():
                history = history[reply["ready"]["dropped"] * 2 :] + [
                    {"role": "assistant", "content": reply["text"]}
                ]
                history = history[-128:]
            else:
                history.pop()
    finally:
        await pool.close()


def dispatch(args):
    cmd = args.command
    if cmd == "studio":
        import uvicorn

        from .api import create_app

        if not 1 <= args.port <= 65535:
            raise ValueError("Choose a port between 1 and 65535")
        if args.open:
            threading.Timer(1, webbrowser.open, args=[f"http://127.0.0.1:{args.port}"]).start()
        uvicorn.run(create_app(), host="127.0.0.1", port=args.port, access_log=False)
        return
    if cmd == "mcp":
        from .agent import serve

        serve()
        return
    if cmd == "doctor":
        from .runtimes import probe

        return {
            **({"probe": probe(args.require)} if args.probe or args.require else {}),
            **catalog.system_info(),
            "home": str(paths.HOME),
            "runtime": str(paths.RUNTIME),
            "cli": str(Path(sys.executable).parent / "axon"),
            "python": sys.version.split()[0],
        }
    if cmd == "schema":
        return Recipe.model_json_schema()
    if cmd == "presets":
        return {k: v.model_dump() for k, v in PRESETS.items()}
    if cmd == "models":
        return [model.public() for model in catalog.catalog()]
    if cmd == "add":
        return catalog.register(args.path).public()
    if cmd == "runs":
        return jobs.history()
    if cmd == "evaluation-report":
        from .evaluation import report

        return report(args.id)
    if cmd == "evaluate":
        from .evaluation import Evaluation, plan, start

        if args.plan and (args.wait or args.check):
            raise ValueError("Use --plan alone to preview, or --wait or --check to run")

        def read_file(file):
            if file.stat().st_size > 2 * 1024**2:
                raise ValueError("Evaluation files must be smaller than 2 MiB")
            return json.loads(file.read_text())

        extra = {
            name: getattr(args, name)
            for name in (
                "suite",
                "seed",
                "rounds",
                "tokens",
                "device",
                "max_losses",
                "min_pass",
                "keep_outputs",
            )
            if getattr(args, name) is not None
        }
        if args.file:
            if extra or args.cases:
                raise ValueError("Use a complete --file, or specify sources and options")
            spec = Evaluation.model_validate(read_file(args.file))
        else:
            if args.cases:
                extra["cases"] = read_file(args.cases)
            sources = [{"model_id": m.id} for m in catalog.catalog()] if args.all else []
            for item in args.source or []:
                model, sep, run = item.partition(":")
                sources.append({"model_id": model, "run_id": run if sep else None})
            spec = Evaluation(sources=sources, **extra)
        return plan(spec) if args.plan else start(spec, args.key)
    if cmd == "diff":
        from .contrasts import Delta, compare

        return compare(
            Delta(
                a=dict(model_id=args.a, run_id=args.run_a),
                b=dict(model_id=args.b, run_id=args.run_b),
                layer=args.layer,
                name=args.tensor,
                row=args.row,
                column=args.column,
                plane=args.plane,
                rows=args.rows,
                columns=args.columns,
                survey=args.survey,
            )
        )
    if cmd in {"structure", "window", "trace", "chat"}:
        import asyncio

        from .structure import structure, window

        file = Path(args.model).expanduser()
        model = (
            (catalog.register(file) if cmd in {"trace", "chat"} else catalog.inspect(file))
            if file.exists()
            else catalog.lookup(args.model)
        )
        if cmd == "chat":
            return asyncio.run(chat_command(args, model))
        if cmd == "trace":
            return asyncio.run(trace_command(args, model))
        if cmd == "window":
            return window(
                model,
                args.tensor,
                row=args.row,
                column=args.column,
                plane=args.plane,
                rows=args.rows,
                columns=args.columns,
            )
        view = structure(model)
        if args.layer is None:
            return view
        layer = next((b for b in view["layers"] + view["extra"] if b["index"] == args.layer), None)
        if layer is None:
            raise ValueError("Layer is outside the checkpoint")
        return {
            "layout": view["layout"],
            "order": view["order"],
            "block": layer,
            "tensors": [t for t in view["tensors"] if t["layer"] == args.layer],
        }
    if cmd in {"run", "plan"}:
        data = {}
        if args.file:
            data = json.loads(sys.stdin.read() if str(args.file) == "-" else args.file.read_text())
            if not isinstance(data, dict):
                raise ValueError("Supply a recipe JSON object")
        if args.model_id and Path(args.model_id).expanduser().exists():
            args.model_id = catalog.register(Path(args.model_id)).id
        if args.preset:
            data.pop("dataset", None)
            if args.preset != "adaptive":
                data.pop("balanced", None)
                if data.get("protection") == "selective":
                    data.pop("protection")
        if args.profile:
            data.update(PROFILES[args.profile])
        data.update({k: v for k, v in vars(args).items() if k in Recipe.model_fields and v is not None})
        recipe = Recipe.model_validate(data)
        if args.profile and (recipe.preset != "adaptive" or recipe.mode != "auto"):
            raise ValueError("Profiles require the adaptive preset in automatic mode")
        return jobs.plan(recipe) if cmd == "plan" else jobs.start(recipe, args.key)
    if cmd == "recipe":
        return json.loads((jobs.directory(args.id) / "recipe.json").read_text())
    if cmd == "status":
        return jobs.read(args.id)
    if cmd == "cancel":
        return jobs.cancel(args.id)
    if cmd == "resume":
        return jobs.resume(args.id)
    if cmd == "merge":
        from . import merge

        return merge.estimate(args.id) if args.estimate else merge.start(args.id)
    if cmd == "replay":
        return jobs.replay(args.id, args.trial)
    if cmd == "compare":
        return jobs.compare(args.id, args.prompt, args.tokens)
    if cmd == "export":
        from .agent import artifacts

        result = artifacts(args.id)
        if args.out:
            with Path(result["bundle"]).open("rb") as src, args.out.open("xb") as dest:
                shutil.copyfileobj(src, dest)
            result["copied"] = str(args.out.resolve())
        return result
    if cmd in {"find", "hub", "pull"}:
        from . import hub

        if cmd == "find":
            return hub.search(args.query, args.limit)
        if cmd == "hub":
            return hub.options(args.repo)
        if bool(args.repo) != bool(args.variant):
            raise ValueError("Specify both the repo and its variant, or omit both for the starter")
        return hub.start_download(
            args.repo or hub.STARTER,
            args.variant or hub.STARTER_FILE,
            args.revision if args.repo else hub.STARTER_REV,
        )


def main():
    args = parser().parse_args()
    paths.prepare()
    try:
        result = dispatch(args)
        if args.command == "evaluate" and (args.wait or args.check):
            from .evaluation import report

            result = jobs.wait(result["id"], args.timeout)
            if result["status"] == "completed":
                result = report(result["id"])
        elif getattr(args, "wait", False) and not getattr(args, "estimate", False):
            result = jobs.wait(result["id"], args.timeout)
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2 if sys.stdout.isatty() else None))
            if isinstance(result, dict) and result.get("status") in {
                "failed",
                "cancelled",
                "interrupted",
            }:
                return 1
            if (
                args.command == "doctor"
                and (args.require or args.probe)
                and not result["probe"]["satisfied"]
            ):
                return 3
            if getattr(args, "check", False):
                if (
                    jobs.read(result["id"])["status"] != "completed"
                    or result.get("gate") == "incomplete"
                ):
                    return 4
                if result.get("gate") != "passed":
                    return 3
        return 0
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc), "type": type(exc).__name__}), file=sys.stderr)
        return 2
