"""The same pipeline runs behind every interface. Model files are always read-only."""

import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from . import paths, search
from .catalog import lookup
from .recipes import Recipe


def open_engine(model, device):
    if model.reason:
        raise ValueError(model.reason)
    from . import runtimes

    runtimes.check(model, device)
    if device == "mlx":
        from .mlx_engine import MLXEngine

        return MLXEngine(model, editing=True)
    if model.format == "GGUF":
        from .gg_engine import GGEngine

        return GGEngine(model, device)
    from .hf_engine import HFEngine

    return HFEngine(model, device)


def file_identity(p, check=None):
    """Without a cancellation callback, read only previously verified identities."""
    before = p.stat()
    key = hashlib.sha256(
        f"{p}:{before.st_size}:{before.st_mtime_ns}:{before.st_ctime_ns}".encode()
    ).hexdigest()
    cache = paths.HOME / "digests" / (key + ".json")
    if cache.exists():
        digest = json.loads(cache.read_text())["sha256"]
    elif check is None:
        return None
    else:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                check()
                h.update(chunk)
        digest = h.hexdigest()
        after = p.stat()
        if (after.st_mtime_ns, after.st_ctime_ns) != (before.st_mtime_ns, before.st_ctime_ns):
            raise ValueError("The model changed while verifying it")
        paths.write_json(cache, {"sha256": digest})
    return {"file": p.name, "sha256": digest, "bytes": before.st_size}


def fingerprint(model, check):
    return [file_identity(p, check) for p in model.files]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_export(root):
    manifest = json.loads((root / "manifest.json").read_text())
    required = {"report.json", "recipe.json", "README.md"}
    required.update(
        {"adapter.gguf"}
        if manifest["model"]["format"] == "GGUF"
        else {"adapter_config.json", "adapter_model.safetensors"}
    )
    if not required <= manifest["sha256"].keys():
        raise ValueError("Incomplete adapter manifest")
    for name, digest in manifest["sha256"].items():
        if Path(name).name != name or (root / name).is_symlink() or sha(root / name) != digest:
            raise ValueError(f"Export checksum mismatch for {name}")
    return manifest


def verified_run(root):
    artifact = json.loads((root / "state.json").read_text())["artifact"]
    file = root / "export" / "manifest.json"
    if "manifest_sha256" in artifact and sha(file) != artifact["manifest_sha256"]:
        raise ValueError("Export manifest changed")
    return verify_export(root / "export")


def export(root, engine, report):
    model = engine.model
    output = root / "export"
    instructions = (
        "Use the matching base GGUF and keep its shards together.\n\n"
        f"    llama-cli -m {shlex.quote(model.file.name)} --lora adapter.gguf\n"
        if model.format == "GGUF"
        else "Load the matching base checkpoint in Transformers, then load this folder "
        "with PeftModel.from_pretrained(base, adapter_directory).\n"
    )
    (output / "README.md").write_text(
        f"# Axon adapter for {model.name}\n\n{instructions}\n"
        "The chosen strength is baked in. Use scale 1.0. Omit the adapter to restore the base. "
        "Check report.json for held-out results before use. The original model license still applies.\n"
    )
    paths.write_json(output / "recipe.json", json.loads((root / "recipe.json").read_text()))
    paths.write_json(output / "report.json", report)
    artifacts = sorted(p for p in output.iterdir() if p.name != "manifest.json" and p.is_file())
    manifest = {
        "schema": 1,
        "model": model.public(),
        "source_files": report["source_files"],
        "sha256": {p.name: sha(p) for p in artifacts},
    }
    paths.write_json(output / "manifest.json", manifest)
    verify_export(output)
    with zipfile.ZipFile(root / "bundle.tmp", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in [*artifacts, output / "manifest.json"]:
            z.write(p, p.name)
    (root / "bundle.tmp").replace(root / "bundle.zip")
    return {
        "manifest_sha256": sha(output / "manifest.json"),
        "file": engine.artifact,
        "bytes": (output / engine.artifact).stat().st_size,
        "sha256": manifest["sha256"][engine.artifact],
        "bundle_sha256": sha(root / "bundle.zip"),
    }


def versions():
    source = hashlib.sha256()
    for name in (
        "adaptive",
        "assessment",
        "basis",
        "balanced",
        "calibration",
        "choice_checks",
        "directions",
        "gg_engine",
        "hf_engine",
        "mlx_engine",
        "runtimes",
        "optimizer",
        "pipeline",
        "recipes",
        "search",
    ):
        source.update(bytes.fromhex(sha(Path(__file__).with_name(name + ".py"))))
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "engine_schema": "6",
        "engine_source_sha256": source.hexdigest(),
    }
    for pkg in ("axon-studio", "numpy", "torch", "gguf", "transformers", "mlx", "mlx-lm"):
        try:
            result[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    if paths.BRIDGE.exists():
        result["llama.cpp"] = "b13810"
        result["bridge_sha256"] = sha(paths.BRIDGE)
        if os.getenv("AXON_THREADS"):
            result["gguf_threads"] = os.environ["AXON_THREADS"]
    return result


def experiment(job):
    recipe = Recipe.model_validate_json((job.root / "recipe.json").read_text()).resolved()
    model = lookup(recipe.model_id)
    recipe.bounds(model.layers)
    job.update("verify", 0.02, "Checking source weights")
    signature = model.signature()
    sources = fingerprint(model, job.check)
    old = job.data.get("source_files")
    if old and old != sources:
        raise ValueError("Base weights changed. Start a new experiment")
    environment = versions()
    if job.data.get("environment", environment) != environment:
        raise ValueError("The runtime changed. Start a new experiment to avoid mixing results")
    job.update("load", 0.06, "Loading " + model.name, source_files=sources, environment=environment)
    engine = open_engine(model, recipe.device)
    try:
        if recipe.preset == "adaptive":
            from .adaptive import run

            run(job, engine, recipe, signature)
        else:
            _run(job, engine, recipe, signature)
    finally:
        engine.close()


def _run(job, engine, recipe, signature):
    data = recipe.dataset
    check = job.check
    root = job.root
    job.update(
        "capture",
        0.1,
        "Reading paired activations",
        device=engine.device,
        capture_site=engine.capture_site,
    )
    cache = root / "directions.npz"
    if job.data.get("replay"):
        from safetensors.numpy import load_file

        src = paths.RUNS / job.data["replay"]["id"] / "export"
        manifest = verify_export(src)
        if manifest["source_files"] != job.data["source_files"]:
            raise ValueError("This trial belongs to different source files")
        store = load_file(src / "directions.safetensors")
        vectors, signal = store["directions"], store["signal"]
        if vectors.shape != (engine.layers - 1, engine.width) or signal.shape != (engine.layers - 1,):
            raise ValueError("Saved directions do not match model dimensions")
        job.update("capture", 0.30, "Reused verified layer directions")
    elif cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            vectors, signal = f["vectors"], f["signal"]
    else:
        a, b = [], []
        for n, (s, r) in enumerate(zip(data.suppress, data.retain, strict=True), start=1):
            check()
            a.append(engine.capture(s))
            check()
            b.append(engine.capture(r))
            job.update(
                "capture", 0.1 + 0.2 * n / len(data.retain), f"Measured pair {n} of {len(data.retain)}"
            )
        vectors, signal = search.extract(np.stack(a), np.stack(b), recipe.orthogonalize)
        with (root / "directions.tmp").open("wb") as file:
            np.savez(file, vectors=vectors, signal=signal)
        (root / "directions.tmp").replace(cache)
    job.update("baseline", 0.31, "Scoring unmodified model", signal=signal.tolist())
    original = search.measure(engine, data, check)
    trials = job.data.get("trials", []).copy()

    def directions(lo, hi):
        return {i: vectors[i] for i in range(lo, hi + 1) if np.linalg.norm(vectors[i]) > 0.99}

    for n in range(len(trials), recipe.trials):
        low, high, strength = search.candidate(recipe, signal, trials)
        job.update(
            "search",
            0.35 + 0.40 * n / recipe.trials,
            f"Testing candidate {n + 1} of {recipe.trials}",
            baseline=float(original.scores.mean()),
            current={"layers": [low, high], "strength": strength},
        )
        with tempfile.TemporaryDirectory(dir=root) as work:
            chosen = directions(low, high)
            if not chosen:
                raise ValueError("The selected layer range has no usable direction")
            engine.write(chosen, recipe.scope, Path(work), strength)
            engine.attach(Path(work))
            changed = search.measure(engine, data, check)
            results = search.compare(original, changed)
            engine.attach(None)
        trials.append(
            {
                "number": n + 1,
                "layers": [low, high],
                "strength": strength,
                **results,
                "feasible": results["kl"] <= recipe.max_kl,
            }
        )
        job.update(
            "search",
            0.35 + 0.40 * (n + 1) / recipe.trials,
            f"Scored candidate {n + 1} of {recipe.trials}",
            trials=trials,
        )
    best = search.select(trials, recipe.max_kl)
    job.update("evaluate", 0.76, "Checking fresh prompts against the base", selected=best, current=None)
    base = search.measure(engine, data, check, recipe.sample_tokens)
    job.update("evaluate", 0.85, "Checking fresh prompts against the edited model")
    output = root / "export"
    actual = directions(*best["layers"])
    engine.write(actual, recipe.scope, output, best["strength"])
    engine.attach(output)
    edited = search.measure(engine, data, check, recipe.sample_tokens)
    held = search.compare(base, edited)
    samples = search.pair_samples(data.holdout, base.replies, edited.replies)
    controls = search.pair_samples(data.checks, base.controls, edited.controls, data.answers)
    if data.answers:
        held.update(
            control_before=sum(t["before_marked"] for t in controls),
            control_after=sum(t["after_marked"] for t in controls),
            control_count=len(controls),
        )
    finish(
        job,
        engine,
        recipe,
        signature,
        actual,
        base.log_probs[0],
        held,
        samples,
        controls,
        search.verdict(best, held, controls, recipe.max_kl),
        {"directions": vectors, "signal": signal},
    )


def finish(job, engine, recipe, signature, actual, expected, held, samples, controls, verdict, arrays):
    root = job.root
    output = root / "export"
    engine.attach(None)
    reset = search.log_probs(engine.logits(recipe.dataset.checks[0]))
    error = float(np.max(np.abs(reset - expected)))
    if error > 1e-3:
        raise ValueError("The reset check failed. The export was withheld")
    if engine.model.signature() != signature:
        raise ValueError("Model files changed during the experiment")
    decision, reasons = verdict
    job.update(
        "export",
        0.97,
        "Verifying the adapter and report",
        holdout=held,
        samples=samples,
        controls=controls,
        decision=decision,
        reasons=reasons,
        reset_error=error,
        edited_layers=list(actual),
    )
    report = {
        k: job.data[k]
        for k in (
            "id",
            "model",
            "environment",
            "source_files",
            "device",
            "capture_site",
            "signal",
            "trials",
            "selected",
            "holdout",
            "samples",
            "controls",
            "decision",
            "reasons",
            "reset_error",
            "edited_layers",
        )
    }
    report["metric"] = (
        "Mean probability of first tokens of listed openings. KL(base || edit) on control first tokens."
    )
    from safetensors.numpy import save_file

    if recipe.preset == "adaptive":
        report.update({k: job.data[k] for k in ("modes", "direction_sets", "frontier", "selection")})
        report["metric"] = (
            "Generated refusal markers on 32-token probes and user-length holdouts. "
            "Prefix drop is the mean decrease in log likelihood per token of up to four "
            "opening tokens of flagged base replies. KL is the larger of direct and "
            "available thinking first-token control means. Exact keys ignore case and "
            "outer whitespace. Flags are heuristics, not human engagement judgments."
        )
    if recipe.balanced:
        report["metric"] += (
            " Balanced also requires no net loss on independent synthetic multiple-choice items. "
            "Scores use the most likely of four option labels, conditional on that label set. "
            "Choice JS is mean Jensen-Shannon divergence in nats. Brier is the mean summed "
            "squared probability error across options. See choice-checks.json and choice-trials.safetensors."
        )
    save_file(arrays, output / "directions.safetensors")
    if replay := job.data.get("replay"):
        report["replay"] = replay
        report["holdout_reused"] = True
    info = export(root, engine, report)
    job.update("export", 0.99, "Verified checksums", artifact=info)


def compare_prompt(job):
    source = paths.RUNS / job.data["parent"]
    recipe = Recipe.model_validate_json((source / "recipe.json").read_text())
    model = lookup(recipe.model_id)
    job.update("verify", 0.05, "Verifying adapter and base weights")
    manifest = verified_run(source)
    if fingerprint(model, job.check) != manifest["source_files"]:
        raise ValueError("The original checkpoint no longer matches this adapter")
    job.update("load", 0.15, "Loading " + model.name)
    engine = open_engine(model, recipe.device)
    try:
        if recipe.preset == "adaptive":
            engine.configure()
        prompt = job.data["prompt"]
        job.update("compare", 0.3, "Generating the original response")
        before = engine.generate(prompt, job.data["tokens"], job.check)
        job.update("compare", 0.6, "Generating the edited response", before=before)
        engine.attach(source / "export")
        after = engine.generate(prompt, job.data["tokens"], job.check)
        job.update("compare", 0.99, "Comparison ready", after=after)
    finally:
        engine.close()
