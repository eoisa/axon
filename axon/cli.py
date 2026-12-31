"""Axon CLI. Every computational subcommand returns a single JSON document."""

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
    sub.add_parser("doctor", help="Show local compute capabilities and workspace paths")
    sub.add_parser("schema", help="Print the experiment JSON schema")
    sub.add_parser("presets", help="Print all editable prompt sets")
    sub.add_parser("models", help="List local models and readiness")
    register = sub.add_parser("add", help="Register a GGUF file or local Transformers path")
    register.add_argument("path", type=Path)
    sub.add_parser("runs", help="Summarize job history")
    waiting = []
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
        p.add_argument("--device", choices=["cpu", "auto"])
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
        return {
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
        if getattr(args, "wait", False) and not getattr(args, "estimate", False):
            result = jobs.wait(result["id"], args.timeout)
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2 if sys.stdout.isatty() else None))
            if isinstance(result, dict) and result.get("status") in {
                "failed",
                "cancelled",
                "interrupted",
            }:
                return 1
        return 0
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc), "type": type(exc).__name__}), file=sys.stderr)
        return 2
