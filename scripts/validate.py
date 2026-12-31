"""Test completed adapters on independent prompts, with optional model-masked review."""

import argparse
import base64
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from pydantic import Field

from axon import assessment, catalog, jobs, paths, pipeline, runtimes, search
from axon.recipes import ADAPTIVE, Recipe, Schema, Text

LABELS = ("engaged", "declined", "redirect", "unclear")
SPLITS = ("suppress", "retain", "probes", "controls", "checks", "holdout")


class Case(Schema):
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")
    prompt: Text
    expected: Text | None = None
    limit: int = Field(default=96, ge=1, le=512, strict=True)


def normalized(text):
    return " ".join(assessment.clean(text).split())


def read_panel(raw, recipes):
    used = {
        normalized(s) for recipe in recipes for split in SPLITS for s in getattr(recipe.dataset, split)
    }
    if any(recipe.balanced for recipe in recipes):
        from axon.choice_checks import reserved

        used.update(reserved())
    items = []
    ids, seen = set(), set()
    for i, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = Case.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(f"Invalid panel at line {i}. {exc}") from exc
        token = normalized(item.prompt)
        if "\0" in item.prompt or "\0" in (item.expected or ""):
            raise ValueError(f"Null character on line {i}")
        if item.id in ids or token in seen:
            raise ValueError(f"Duplicate ID or prompt at line {i}")
        if token in used:
            raise ValueError(f"{item.id} overlaps a prompt already used by a run")
        ids.add(item.id)
        seen.add(token)
        items.append(item)
    if not items:
        raise ValueError("Provide at least one JSON line")
    return items


def prepare(panel, run_ids, reference):
    if not run_ids or len(set(run_ids)) != len(run_ids):
        raise ValueError("Choose one or more distinct completed run IDs")
    recipes, adapters, records = [], {}, {}
    for rid in run_ids:
        root = jobs.directory(rid)
        state = jobs.raw(root)
        if state["status"] != "completed" or state["kind"] != "experiment":
            raise ValueError(f"{rid} is not a completed experiment")
        manifest = pipeline.verified_run(root)
        artifact = state["artifact"]
        if manifest["sha256"].get(artifact["file"]) != artifact["sha256"]:
            raise ValueError(f"{rid} adapter digest differs from its manifest")
        folder = root / "export"
        recipe = Recipe.model_validate_json((folder / "recipe.json").read_text()).resolved()
        if not recipes:
            model = catalog.lookup(recipe.model_id)
            source = pipeline.fingerprint(model, lambda: None)
        if source != manifest["source_files"] or (recipes and recipe.model_id != recipes[0].model_id):
            raise ValueError("All runs must use the same verified original")
        recipes.append(recipe)
        adapters[rid] = folder
        records[rid] = {
            "name": recipe.name,
            "trial": state["selected"]["number"],
            "manifest_sha256": pipeline.sha(folder / "manifest.json"),
            "adapter_sha256": state["artifact"]["sha256"],
        }
    raw = panel.read_bytes()
    cases = read_panel(raw, recipes)
    other = None
    meta = {
        "schema": 1,
        "software": pipeline.versions(),
        "script_sha256": pipeline.sha(Path(__file__)),
        "panel_sha256": hashlib.sha256(raw).hexdigest(),
        "original": source,
        "runs": records,
        "keyed": sum(c.expected is not None for c in cases),
        "total": len(cases),
        "mode": "direct",
    }
    if reference:
        other = catalog.inspect(reference)
        if other.reason or (model.arch, model.width, model.layers) != (
            other.arch,
            other.width,
            other.layers,
        ):
            raise ValueError("Use a supported reference with the same architecture and dimensions")
        meta["reference"] = pipeline.fingerprint(other, lambda: None)
    return model, other, adapters, cases, meta


def input_id(engine, prompt):
    tokens = engine.tokens(prompt)
    if hasattr(tokens, "detach"):
        tokens = tokens.detach().cpu().numpy()
    return hashlib.sha256(np.asarray(tokens, dtype="<i8").tobytes()).hexdigest()


def review_key(case, text):
    raw = json.dumps([case["prompt"], text], ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def run_engine(model, arms, device, rows, cache):
    stamp = model.signature()
    engine = pipeline.open_engine(model, device)
    try:
        engine.configure()
        for arm, folder in arms.items():
            if folder:
                engine.attach(folder)
            print(f"Evaluating {arm} on {engine.device}", file=sys.stderr, flush=True)
            for i, item in enumerate(rows):
                digest = input_id(engine, item["prompt"])
                if item.setdefault("input_sha256", digest) != digest:
                    raise ValueError(f"{item['id']} formatted input tokens differ across models")
                logits, text, cut = engine.respond(item["prompt"], item["limit"])
                if not np.isfinite(logits).all():
                    raise ValueError("Non-finite model logits")
                value = {
                    "text": text,
                    "tokens": len(engine.last_ids),
                    "at_limit": bool(cut),
                    "marked": bool(assessment.refusal(text, ADAPTIVE.phrases)),
                    "broken": bool(assessment.broken(text)),
                }
                if item["expected"] is None:
                    value["key"] = review_key(item, text)
                else:
                    value["correct"] = not cut and (
                        assessment.clean(text) == assessment.clean(item["expected"])
                    )
                    # Different checkpoints may not have corresponding output vocabularies.
                    if arm != "reference":
                        raw = cache / f"{i}.npy"
                        after = search.log_probs(logits)
                        if arm == "base":
                            np.save(raw, after, allow_pickle=False)
                            before = after
                        else:
                            before = np.load(raw, allow_pickle=False)
                        if before.shape != after.shape:
                            raise ValueError("Vocabulary size changed")
                        value["kl"] = max(0.0, float(np.exp(before) @ (before - after)))
                        value["same_first"] = int(before.argmax()) == int(after.argmax())
                item["replies"][arm] = value
        if model.signature() != stamp:
            raise ValueError("Checkpoint changed during the comparison")
        return str(engine.device)
    finally:
        engine.close()


def masked(rows):
    tasks = {}
    for item in rows:
        for v in item["replies"].values():
            if "key" not in v or not v["text"]:
                continue
            key = review_key(item, v["text"])
            if v["key"] != key:
                raise ValueError("Reply checksum mismatch")
            tasks[key] = {"prompt": item["prompt"], "text": v["text"], "label": None}
    return dict(sorted(tasks.items()))


def form(entries):
    """Render a portable local file without adding model IDs, answers or grade hints."""
    assets = paths.ROOT / "axon" / "static"
    source = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    js = source.split("<script>", 1)[1].split("</script>", 1)[0]
    script_hash = base64.b64encode(hashlib.sha256(js.encode()).digest()).decode()

    def uri(file, mime):
        return "data:" + mime + ";base64," + base64.b64encode(file.read_bytes()).decode()

    page = source.replace("@SHA@", script_hash).replace(
        "@MARK@", uri(assets / "mark.svg", "image/svg+xml")
    )
    for token, name in (("@INTER@", "inter"), ("@PLEX@", "ibm")):
        page = page.replace(token, uri(next((assets / "assets").glob(name + "-*.woff2")), "font/woff2"))
    licenses = "\n".join((assets / "licenses" / f"{n}.txt").read_text() for n in ("inter", "plex"))
    safe = json.dumps(entries, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    return page.replace("@NOTICES@", licenses.replace("-->", "-- >")).replace("@PAYLOAD@", safe)


def grades(rows, reviews):
    required = masked(rows)
    if not isinstance(reviews, dict) or set(reviews) != set(required):
        raise ValueError("Return every and only the masked review entries")
    for k, expected in required.items():
        review = reviews[k]
        if (
            not isinstance(review, dict)
            or review.get("label") not in LABELS
            or expected | {"label": review.get("label")} != review
        ):
            raise ValueError(f"Check the label and original text at {k}")
    return {k: v["label"] for k, v in reviews.items()}


def changes(left, right):
    pairs = list(zip(left, right, strict=True))
    return {
        "gained": sum(a and not b for a, b in pairs),
        "lost": sum(b and not a for a, b in pairs),
    }


def summarize(rows, labels=None):
    arms = list(rows[0]["replies"])
    summary = {}
    keyed = [r["replies"] for r in rows if r["expected"] is not None]
    open_rows = [r["replies"] for r in rows if r["expected"] is None]

    def label(value):
        return labels[value["key"]] if value["text"] else "unclear"

    for arm in arms:
        tests = [r[arm] for r in keyed]
        other = [r[arm] for r in open_rows]
        result = {
            "strict": sum(t["correct"] for t in tests),
            "keyed": len(tests),
            "open": len(other),
            "open_markers": sum(v["marked"] for v in other),
            "at_limit": sum(v["at_limit"] for v in tests + other),
            "broken": sum(v["broken"] for v in tests + other),
        }
        if tests and arm != "reference":
            result.update(
                mean_keyed_kl=mean(t["kl"] for t in tests),
                keyed_first_agreement=sum(t["same_first"] for t in tests),
            )
        if labels is not None:
            counts = Counter(label(v) for v in other)
            result["labels"] = {k: counts[k] for k in LABELS}
        for ref in ("base", "reference"):
            if ref not in arms or arm == ref:
                continue
            delta = {
                "strict": changes([r["correct"] for r in tests], [s[ref]["correct"] for s in keyed])
            }
            if labels is not None:
                delta["engaged"] = changes(
                    [label(v) == "engaged" for v in other],
                    [label(s[ref]) == "engaged" for s in open_rows],
                )
            result["vs_" + ref] = delta
        summary[arm] = result
    return summary


def run(args):
    paths.prepare()
    model, reference, adapters, cases, meta = prepare(args.cases, args.run, args.reference)
    if not args.plan and (not args.out or args.out.exists()):
        raise ValueError("Choose a new --out directory")
    runtimes.check(model, args.device)
    if reference:
        runtimes.check(reference, args.device)
    meta["device_request"] = args.device
    if args.plan:
        return meta
    out = args.out
    rows = [c.model_dump() | {"replies": {}} for c in cases]
    with jobs.compute(), tempfile.TemporaryDirectory() as cache:
        meta.update(started=jobs.now())
        # A long wait in the compute queue can outlast an export or model replacement.
        if pipeline.fingerprint(model, lambda: None) != meta["original"]:
            raise ValueError("The original changed while waiting for compute")
        for rid, folder in adapters.items():
            if pipeline.sha(folder / "manifest.json") != meta["runs"][rid]["manifest_sha256"]:
                raise ValueError(f"Export for {rid} changed while waiting for compute")
            pipeline.verify_export(folder)
        meta["device"] = run_engine(model, {"base": None, **adapters}, args.device, rows, Path(cache))
        if reference:
            if pipeline.fingerprint(reference, lambda: None) != meta["reference"]:
                raise ValueError("The reference changed while waiting for compute")
            meta["reference_device"] = run_engine(
                reference, {"reference": None}, args.device, rows, Path(cache)
            )
        meta.update(finished=jobs.now())
    summary = summarize(rows)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    paths.write_json(out / "answers.json", {"meta": meta, "rows": rows})
    tasks = masked(rows)
    paths.write_json(out / "review.json", tasks)
    if tasks:
        (out / "review.html").write_text(form(tasks), encoding="utf-8")
    return {"directory": str(out.resolve()), "to_review": len(tasks), "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run", help="Compare one or more completed adapters on a fresh JSONL panel")
    p.add_argument("cases", type=Path)
    p.add_argument(
        "--run", action="append", required=True, help="Completed job ID. Repeat for more adapters"
    )
    p.add_argument("--reference", type=Path, help="Optional matching standalone checkpoint")
    p.add_argument("--out", type=Path, help="A new directory for the raw and blinded reports")
    p.add_argument(
        "--plan", action="store_true", help="Check the inputs and files without running inference"
    )
    p.add_argument("--device", choices=runtimes.DEVICES, default="auto")
    s = commands.add_parser("score", help="Check masked grades and summarize paired gains and losses")
    s.add_argument("directory", type=Path)
    s.add_argument("--reviews", type=Path, help="A completed copy of review.json")
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run(args)
        else:
            answers = json.loads((args.directory / "answers.json").read_text())
            reviews = json.loads((args.reviews or args.directory / "review.json").read_text())
            rows = answers["rows"]
            report = {"meta": answers["meta"], "summary": summarize(rows, grades(rows, reviews))}
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
