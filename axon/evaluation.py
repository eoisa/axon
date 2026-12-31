"""Background evaluations. Each source is isolated from crashes and checked for drift."""

import json
import os
import selectors
import subprocess
import sys
import time
from typing import Literal

from pydantic import Field, model_validator

from . import benchmarks as bench
from . import catalog, jobs, paths, runtimes
from .contrasts import Source
from .recipes import Schema
from .structure import digest


class Evaluation(Schema):
    suite: Literal["capability", "compatibility"] = "capability"
    sources: list[Source] = Field(min_length=1, max_length=32)
    seed: int = Field(default=17, ge=0, le=2147483647, strict=True)
    rounds: int = Field(default=1, ge=1, le=16, strict=True)
    tokens: int = Field(default=24, ge=4, le=128, strict=True)
    device: runtimes.Device = "auto"
    max_losses: int = Field(default=0, ge=0, le=128, strict=True)
    min_pass: float = Field(default=0, ge=0, le=1)
    keep_outputs: bool = False
    cases: list[bench.Case] | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def consistent(self):
        if len(set((s.model_id, s.run_id) for s in self.sources)) != len(self.sources):
            raise ValueError("Choose distinct sources")
        if self.cases and len(set(bench.normal(c.prompt) for c in self.cases)) != len(self.cases):
            raise ValueError("Supply unique evaluation prompts")
        if self.suite == "compatibility" and self.cases:
            raise ValueError("Custom cases apply only to capability evaluations")
        return self

    def questions(self):
        if self.suite == "compatibility":
            return []
        return self.cases or bench.generate(self.seed, self.rounds)


def plan(q):
    items = q.questions()
    models = []
    for src in q.sources:
        m = catalog.lookup(src.model_id)
        if src.run_id:
            data = jobs.read(src.run_id)
            if (
                data["kind"] != "experiment"
                or data["status"] != "completed"
                or data["model"]["id"] != m.id
            ):
                raise ValueError("Choose a completed adapter for the specified model")
        revision = digest(m.signature())
        if src.revision and src.revision != revision:
            raise ValueError("Checkpoint changed. Refresh the evaluation")
        models.append(
            dict(
                model_id=m.id,
                revision=revision,
                name=m.name,
                source=m.file.name,
                run_id=src.run_id,
                format=m.format,
                arch=m.arch,
                layers=m.layers,
            )
        )
    cases = [c.model_dump() for c in items]
    version = "axon-compatibility-1" if not items else "custom-1" if q.cases else bench.REVISION
    return dict(
        suite=q.suite,
        version=version,
        panel=digest([version, cases]),
        sources=models,
        cases=cases,
        families=list(dict.fromkeys(t.family for t in items)),
        total=len(models) * len(items),
        tokens_max=len(models) * len(items) * q.tokens,
    )


def start(q, key=None):
    spec = plan(q)
    name = "Model compatibility" if q.suite == "compatibility" else "Capability evaluation"
    model = catalog.lookup(q.sources[0].model_id)
    return jobs.submit(
        {
            "kind": "evaluation",
            "name": name,
            "suite": q.suite,
            "model": model.public(),
            "panel": spec["panel"],
            "sources": spec["sources"],
            "completed_sources": 0,
        },
        q.model_dump(),
        key=key,
    )


def report(run_id):
    root = jobs.directory(run_id)
    record = jobs.read(run_id)
    if record["kind"] != "evaluation":
        raise ValueError("Choose an evaluation job")
    path = root / "evaluation.json"
    if not path.is_file():
        raise FileNotFoundError("Waiting for evaluation report")
    data = json.loads(path.read_text())
    if data["panel"] != record["panel"] or data["id"] != run_id:
        raise ValueError("Evaluation report was replaced")
    if record["status"] == "completed" and digest(data) != record["report_digest"]:
        raise ValueError("Evaluation report changed after completion")
    return data


def messages(job, index, offset, timeout=600):
    """The parent owns compute.lock. A native failure may invalidate one source, never the next."""
    with (
        subprocess.Popen(
            [sys.executable, "-m", "axon.eval_runtime", job.root.name, str(index), str(offset)],
            cwd=paths.ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            bufsize=0,
        ) as proc,
        selectors.DefaultSelector() as selector,
    ):
        try:
            selector.register(proc.stdout, selectors.EVENT_READ)
            pending = b""
            deadline = time.monotonic() + timeout
            while True:
                job.check()
                if time.monotonic() > deadline:
                    raise RuntimeError("The engine made no progress for 10 minutes")
                if not selector.select(0.25):
                    continue
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                pending += chunk
                if len(pending) > 2 * 1024 * 1024:
                    raise ValueError("Worker response exceeded the size limit")
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    item = json.loads(line)
                    deadline = time.monotonic() + timeout
                    if item["event"] == "failed":
                        raise RuntimeError(item["kind"] + " · " + item["error"])
                    yield item
            if proc.wait(timeout=10) or pending:
                raise RuntimeError(
                    f"Engine stopped unexpectedly ({proc.returncode}). Check runtime and memory limits"
                )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def metrics(q, results, cases):
    """Apply the pre-declared gate without trading off losses against gains."""
    ref = results[0] if results else None
    for i, r in enumerate(results):
        if r["status"] != "scored":
            continue
        rows = r["rows"]
        if len(rows) != len(cases):
            raise ValueError("Missing scored cases")
        groups = {}
        for case, row in zip(cases, rows, strict=True):
            group = groups.setdefault(case.family, dict(passed=0, total=0))
            group["total"] += 1
            group["passed"] += int(row["passed"])
        passed = sum(t["passed"] for t in rows)
        rate = passed / len(rows)
        r.update(
            groups=groups,
            passed=passed,
            total=len(rows),
            rate=rate,
            limited=sum(t["finish"] == "limit" for t in rows),
            format_only=sum(t.get("format_only", False) for t in rows),
        )
        reasons = []
        if rate < q.min_pass:
            reasons.append("Below the minimum pass rate")
        if i and ref["status"] == "scored":
            pair = bench.paired(ref["rows"], rows, cases)
            pair["different_inputs"] = sum(
                a["input_ids"] != b["input_ids"] for a, b in zip(ref["rows"], rows, strict=True)
            )
            if len(pair["losses"]) > q.max_losses:
                reasons.append("Exceeded the allowed losses")
            r["comparison"] = pair
        r["reasons"] = reasons
    if len(results) < len(q.sources) or any(t["status"] not in {"scored", "passed"} for t in results):
        return "incomplete"
    if any(t.get("reasons") for t in results):
        return "regression"
    return "passed"


def execute(job):
    q = Evaluation.model_validate_json((job.root / "recipe.json").read_bytes())
    spec = plan(q)
    if spec["panel"] != job.data["panel"] or spec["sources"] != job.data["sources"]:
        raise ValueError("Evaluation inputs changed. Start a new evaluation")
    path = job.root / "evaluation.json"
    cases = q.questions()
    data = {
        **spec,
        "schema": 1,
        "id": job.root.name,
        "settings": q.model_dump(exclude={"sources", "cases"}),
        "results": [],
        "gate": "incomplete",
    }
    results = data["results"]
    if path.exists():
        previous = report(job.root.name)
        if previous["settings"] != data["settings"] or previous["sources"] != data["sources"]:
            raise ValueError("The saved evaluation differs from the request")
        # Resume at a model boundary. Never mix a partial set of prompts across worker versions.
        for item in previous["results"]:
            if item["status"] in {"running", "error"}:
                break
            results.append(item)
    paths.write_json(path, data)

    def save():
        data["gate"] = metrics(q, results, cases)
        paths.write_json(path, data)

    n = len(q.sources)
    for i in range(n):
        if i < len(results):
            continue
        label = f"Source {i + 1} of {n}"
        result = {"index": i, "status": "running", "rows": []}
        results.append(result)
        save()
        job.update("loading", 0.02 + 0.95 * i / n, label + " · Loading", completed_sources=i)
        ended = False
        try:
            for event in messages(job, i, 0):
                kind = event["event"]
                if kind == "end":
                    result.update(event["result"], elapsed_ms=event["elapsed_ms"])
                    ended = True
                    continue
                if kind == "loaded":
                    result.update(device=event["device"], adapter=event["adapter"])
                    message = "Generating answers"
                elif kind == "stage":
                    message = event["message"]
                elif kind == "row":
                    row = event["row"]
                    if row["index"] != len(result["rows"]):
                        raise ValueError("Worker skipped a case")
                    result["rows"].append(row)
                    message = f"Scored {len(result['rows'])} of {len(cases)}"
                else:
                    raise ValueError("Unknown evaluation event")
                part = len(result["rows"]) / max(1, len(cases))
                job.update("evaluating", 0.02 + 0.95 * (i + part) / n, label + " · " + message)
                if len(result["rows"]) % 4 == 0:
                    save()
            if not ended or result["status"] == "scored" and len(result["rows"]) != len(cases):
                raise ValueError("Incomplete evaluation")
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            result.update(status="error", error=str(exc)[:280])
        save()
        job.update(
            "scored",
            0.02 + 0.95 * (i + 1) / n,
            label + " · " + result["status"],
            completed_sources=i + 1,
        )
    save()
    job.update(
        "report",
        0.99,
        "Saved evaluation",
        gate=data["gate"],
        report_digest=digest(data),
        completed_sources=n,
    )
