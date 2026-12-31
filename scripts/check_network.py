"""Verify live trace coverage against ordinary inference in the current Axon workspace."""

import argparse
import asyncio
import base64
import hashlib
import json
import re
import sys
import time
from collections import Counter
from contextlib import aclosing

import numpy as np

from axon import catalog, jobs, paths, runtimes, tracing
from axon.structure import structure

QUESTION = "In two short sentences, what makes an aurora green or violet? ✨"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_graph(event, count):
    nodes = event["nodes"]
    schedule = event["scheduled"]
    require(event["id"] == count and 0 < schedule <= len(nodes), "Unexpected graph ID or size")
    require(
        sorted(n[6] for n in nodes if n[6] >= 0) == list(range(schedule)),
        "Incomplete scheduling order",
    )
    for i, node in enumerate(nodes):
        require(
            all(-1 <= v < len(nodes) and v != i for v in [node[5], *node[4]]),
            "Invalid graph dependency",
        )


def check_vector(encoded, cell, width, streams, coordinate):
    if cell is None:
        require(encoded is None, "A missing reading has a vector")
        return 0
    require(encoded is not None, "A measured position is missing the selected vector")
    raw = base64.b64decode(encoded, validate=True)
    data = np.frombuffer(raw, dtype="<f4").reshape(streams, width)
    summaries = np.asarray(cell[: 4 * streams]).reshape(streams, 4)
    require(np.isfinite(data).all(), "Nonfinite residual vector")
    require(np.array_equal(data[:, coordinate], summaries[:, 1]), "Channel mismatch")
    peaks = np.abs(data).argmax(axis=1)
    require(
        np.array_equal(peaks, summaries[:, 3])
        and np.array_equal(data[np.arange(streams), peaks], summaries[:, 2]),
        "Peak mismatch",
    )
    rms = np.sqrt(np.mean(data.astype(np.float64) ** 2, axis=1))
    require(np.allclose(rms, summaries[:, 0], rtol=3e-6, atol=1e-10), "RMS mismatch")
    return data.size


async def observe(request, view):
    """Check each event in order. Discard input text, scores and vectors after each pass."""
    start = time.monotonic()
    width, depth = view["width"], view["depth"]
    streams = view["config"]["streams"]
    counts = Counter()
    coverage = [0] * depth
    routes = [0] * depth
    graphs = []
    fingerprint = hashlib.sha256()
    profile = end = None
    async with aclosing(tracing.stream(request)) as events:
        async for line in events:
            event = json.loads(line)
            kind = event["event"]
            if kind == "error":
                raise ValueError(event["message"])
            if kind == "status":
                continue
            if kind == "prompt":
                require(
                    profile is None
                    and event["revision"] == view["revision"]
                    and event["model_id"] == request.model_id
                    and event["run_id"] == request.run_id,
                    "Unexpected model or adapter",
                )
                profile = event["profile"]
                counts["inputs"] = len(event["tokens"])
                fingerprint.update(tracing.line([event["tokens"], event["adapter"]]))
                continue
            require(profile and not end, "Events out of order")
            if kind == "graph":
                check_graph(event, len(graphs))
                graphs.append(len(event["nodes"]))
            elif kind == "step":
                rows = event["rows"]
                require(
                    event["step"] == counts["predictions"]
                    and event["start"] == counts["positions"]
                    and len(rows) == (1 if event["step"] else counts["inputs"]),
                    "Misaligned input or prediction",
                )
                if event["graph"] is not None:
                    require(0 <= event["graph"] < len(graphs), "Undefined graph")
                    counts["graph_passes"] += 1
                for row, vector in zip(rows, event["vectors"], strict=True):
                    require(len(row) == depth, "Unexpected decoder depth")
                    for i, cell in enumerate(row):
                        if cell is not None:
                            coverage[i] += 1
                            routes[i] += int(len(cell) > 4 * streams)
                    size = check_vector(
                        vector, row[request.focus_layer], width, streams, request.coordinate
                    )
                    if size:
                        counts["vectors"] += 1
                        counts["values"] += size
                counts["positions"] += len(rows)
                counts["predictions"] += 1
                fingerprint.update(
                    tracing.line([event["next"][0][0], event["scores_sha256"], rows, event["vectors"]])
                )
            elif kind == "end":
                end = event
            else:
                raise ValueError("Unexpected event type")
    require(end and counts["predictions"] > 0, "Incomplete trace")
    total = sum(coverage)
    require(
        end["predictions"] == counts["predictions"]
        and end["positions"] == counts["positions"]
        and end["measured"] == total
        and end["routed"] == sum(routes)
        and end["missing"] == depth * counts["positions"] - total
        and end["graphs"] == len(graphs),
        "Inconsistent coverage",
    )
    proof = end["verification"]
    if proof["status"] == "match":
        require(
            proof["compared"] == counts["predictions"]
            and all(proof[k] for k in ("scores", "tokens", "text")),
            "Incomplete output verification",
        )
    result = {
        "profile": profile,
        "verification": proof["status"],
        "first_difference": proof.get("first_difference"),
        "inputs": counts["inputs"],
        "predictions": counts["predictions"],
        "positions": counts["positions"],
        "measured": total,
        "missing": end["missing"],
        "routed": sum(routes),
        "by_layer": coverage,
        "routed_by_layer": routes,
        "graph_nodes": graphs,
        "graph_passes": counts["graph_passes"],
        "vectors": counts["vectors"],
        "values": counts["values"],
        "capture_ms": round(end["elapsed_ms"]),
        "wall_ms": round((time.monotonic() - start) * 1000),
    }
    return result, fingerprint.digest()


async def check(model_id, run_id, args):
    item = {"model_id": model_id, "run_id": run_id, "profiles": []}
    try:
        model = catalog.lookup(model_id)
        view = structure(model)
        item.update(
            arch=model.arch,
            format=model.format,
            layers=model.layers,
            width=model.width,
            tensors=len(view["tensors"]),
        )
        if not model.traceable and not run_id:
            return {**item, "status": "inspection_only", "message": model.trace_reason}
        layer = model.layers // 2 if args.layer is None else args.layer
        require(0 <= layer < model.layers, "Selected layer outside this decoder")
        item["layer"] = layer
        profiles = ["auto"]
        if args.paired and model.format == "GGUF":
            require(
                all((paths.RUNTIME / f).is_file() for f in ("observer-fast.so", "observe.so")),
                "Paired observation needs both GGUF observers. Run setup.sh --fast on Apple Silicon",
            )
            profiles = ["retained", "synchronous"]
        signatures = []
        for profile in profiles:
            spec = tracing.Trace(
                model_id=model.id,
                run_id=run_id,
                prompt=QUESTION,
                tokens=args.tokens,
                revision=view["revision"],
                device=args.device,
                focus_layer=layer,
                coordinate=model.width // 2,
                profile=profile,
                verify=True,
            )
            observation, signature = await observe(spec, view)
            item["profiles"].append(observation)
            signatures.append(signature)
        item["paired_match"] = signatures[0] == signatures[1] if len(signatures) == 2 else None
        status = {p["verification"] for p in item["profiles"]}
        if "different" in status or item["paired_match"] is False:
            item["status"] = "different"
        elif status != {"match"}:
            item["status"] = "unavailable"
        elif any(
            p["vectors"] < p["predictions"]
            or p["graph_passes"] != p["predictions"]
            or min(p["by_layer"]) < p["predictions"]
            for p in item["profiles"]
        ):
            item["status"] = "partial"
        else:
            item["status"] = "match"
    except (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError) as exc:
        item.update(status="error", message=tracing._safe_message(exc))
    return item


def options(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    targets = cli.add_mutually_exclusive_group()
    targets.add_argument("--model", action="append", default=[], help="Registered model ID, repeatable")
    targets.add_argument(
        "--all", action="store_true", help="Check all registered base models in sequence"
    )
    cli.add_argument("--run", action="append", default=[], help="Completed adapter run ID, repeatable")
    cli.add_argument(
        "--paired", action="store_true", help="Check both GGUF observers and compare readings"
    )
    cli.add_argument("--tokens", type=int, default=12, help="Prediction limit per configuration, 1–192")
    cli.add_argument(
        "--layer", type=int, help="Full vector layer, defaults to the middle decoder block"
    )
    cli.add_argument("--device", choices=runtimes.DEVICES, default="auto")
    args = cli.parse_args(argv)
    if not (args.model or args.all or args.run):
        cli.error("Choose --model ID, --run ID or --all")
    if any(not re.fullmatch(r"[a-f0-9]{16}", item) for item in args.model):
        cli.error("Use a registered model ID from axon models")
    if any(not re.fullmatch(r"[a-f0-9]{12}", item) for item in args.run):
        cli.error("Use a completed experiment ID from axon runs")
    if not 1 <= args.tokens <= 192:
        cli.error("Choose a prediction limit from 1 to 192")
    return args


async def run(args):
    targets = [(m.id, None) for m in catalog.catalog()] if args.all else [(i, None) for i in args.model]
    for run_id in args.run:
        d = jobs.read(run_id)
        require(
            d["kind"] == "experiment" and d["status"] == "completed",
            "Choose a completed experiment",
        )
        targets.append((d["model"]["id"], run_id))
    require(targets, "No local models found")
    cases = []
    for model_id, run_id in dict.fromkeys(targets):
        print(f"Checking {model_id} · {run_id or 'base'}", file=sys.stderr, flush=True)
        result = await check(model_id, run_id, args)
        print(f"  {result['status']}", file=sys.stderr, flush=True)
        cases.append(result)
    totals = Counter(item["status"] for item in cases)
    profiles = [p for item in cases for p in item["profiles"]]
    return {
        "schema": 1,
        "device": args.device,
        "limit": args.tokens,
        "paired": args.paired,
        "statuses": dict(totals),
        "traces": len(profiles),
        "counts": {
            k: sum(p[k] for p in profiles)
            for k in ("predictions", "measured", "missing", "routed", "vectors", "values")
        },
        "cases": cases,
    }


def main():
    args = options()
    try:
        report = asyncio.run(run(args))
    except (ValueError, OSError, KeyError) as exc:
        print(tracing._safe_message(exc), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    statuses = set(report["statuses"])
    if args.all:
        statuses.discard("inspection_only")
    return 0 if statuses == {"match"} else 1


if __name__ == "__main__":
    sys.exit(main())
