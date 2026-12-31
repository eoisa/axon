"""Compare ordinary decoding with the same warm, greedy request in Overview."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from axon import catalog, jobs, paths, runtimes
from axon.chat_engine import Chat, Conversation
from axon.tracing import line


def trial(engine, request, *, check=False):
    audit = [] if check else None
    ids = []
    start = time.perf_counter()
    first = None
    for row in engine.turn(request, True, audit=audit):
        line(row)
        if row["event"] == "token":
            ids.append(row["id"])
            if first is None:
                first = time.perf_counter()
    end = time.perf_counter()
    if len(ids) < 2 or first is None:
        raise ValueError("This prompt finished too early. Choose a different prompt")
    return (
        ids,
        audit,
        dict(
            decode=(len(ids) - 1) / (end - first),
            total_ms=(end - start) * 1000,
            first_ms=(first - start) * 1000,
            samples=row["samples"],
        ),
    )


def measure(request, repeats, rounds=1):
    baseline = None
    results = {}
    modes = ("off", "overview")
    sequence = [mode for i in range(rounds) for mode in (modes if i % 2 == 0 else modes[::-1])]
    for mode in sequence:
        req = request.model_copy(update={"sampling": mode})
        engine = Conversation(req)
        try:
            # Warm the model. Hashing all logits is deliberately outside timed runs.
            ids, scores, _ = trial(engine, req, check=True)
            if baseline is None:
                baseline = (ids, scores)
            prior = results.get(mode, {})
            stats = prior.get("runs", [])
            stable = prior.get("stable", True)
            for _ in range(repeats):
                got, _, row = trial(engine, req)
                stable &= got == ids
                stats.append(row)
            results[mode] = dict(
                device=engine.engine.device,
                context=engine.context,
                observer=engine.observer.profile if engine.observer else "off",
                identical_ids=ids == baseline[0] and prior.get("identical_ids", True),
                identical_scores=scores == baseline[1] and prior.get("identical_scores", True),
                stable=stable,
                predictions=len(ids),
                runs=stats,
                median={k: statistics.median(s[k] for s in stats) for k in stats[0]},
            )
        finally:
            engine.close()
    plain, watched = (v["median"] for v in results.values())
    return dict(
        model_id=request.model_id,
        run_id=request.run_id,
        device=request.device,
        context=request.context,
        repeats=repeats,
        rounds=rounds,
        decode_loss_pct=100 * (1 - watched["decode"] / plain["decode"]),
        time_overhead_pct=100 * (watched["total_ms"] / plain["total_ms"] - 1),
        results=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model ID")
    parser.add_argument("--run", help="Optional completed adapter run for this checkpoint")
    parser.add_argument("--device", choices=runtimes.DEVICES, default="auto")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--rounds",
        type=int,
        choices=range(1, 11),
        default=2,
        help="Reverse the order between rounds to reduce warm-up bias",
    )
    parser.add_argument(
        "--prompt",
        default="List the first 60 chemical elements in order with their symbols and atomic numbers.",
    )
    a = parser.parse_args()
    if not 1 <= a.repeats <= 100:
        parser.error("--repeats must be between 1 and 100")
    paths.prepare()
    model = catalog.lookup(a.model)
    req = Chat(
        model_id=model.id,
        run_id=a.run,
        device=a.device,
        context=a.context,
        tokens=a.tokens,
        messages=[{"role": "user", "content": a.prompt}],
    )
    with jobs.compute():
        report = measure(req, a.repeats, a.rounds)
    print(json.dumps(report, indent=2))
    if not all(
        r["stable"] and r["identical_ids"] and r["identical_scores"] for r in report["results"].values()
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
