"""Adaptive experiments use the same job, provenance and export contract as classic runs."""

import json
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from . import assessment, balanced, choice_checks, directions, optimizer, paths, pipeline, search


def arrays(bank):
    result = {}
    for key, (vectors, signal, _) in bank.items():
        result[key + ".vectors"] = vectors
        result[key + ".signal"] = signal
    return result


def restore(file, info, engine):
    values = load_file(file)
    bank = {}
    for key, diag in info.items():
        x, s = values[key + ".vectors"], values[key + ".signal"]
        expected = (
            engine.layers - 1,
            2 if getattr(engine, "multistream", False) else 1,
            diag["rank"],
            engine.width,
        )
        if (
            diag["rank"] not in (1, 2)
            or x.shape != expected
            or s.shape != (engine.layers - 1,)
            or not np.isfinite(x).all()
            or not np.isfinite(s).all()
        ):
            raise ValueError("Saved directions do not match engine dimensions")
        bank[key] = (x, s, diag)
    if not bank:
        raise ValueError("Missing direction sets")
    return bank


def estimate(job, engine, recipe):
    file = job.root / "basis.safetensors"
    if replay := job.data.get("replay"):
        root = paths.RUNS / replay["id"]
        manifest = pipeline.verified_run(root)
        if manifest["source_files"] != job.data["source_files"]:
            raise ValueError("Source weights changed after this trial")
        report = json.loads((root / "export" / "report.json").read_text())
        if report["modes"] != list(engine.modes):
            raise ValueError("The engine now exposes different chat modes")
        return restore(root / "export" / "directions.safetensors", report["direction_sets"], engine)
    if job.data.get("basis_sha256"):
        if not file.exists() or pipeline.sha(file) != job.data["basis_sha256"]:
            raise ValueError("Saved calibration changed. Start a new experiment")
        return restore(file, job.data["direction_sets"], engine)

    def report(seen, total):
        job.update(
            "capture",
            0.10 + 0.20 * seen / total,
            f"Reading {engine.mode} activations • {seen} of {total}",
        )

    stats = directions.collect(engine, recipe.dataset, job.check, report, recipe.orthogonalize)
    placements = ["input", "output"] if stats[0].contrast.shape[1] == 2 else ["output"]
    protection = ["anchored", "local"] if recipe.orthogonalize else ["local"]
    bank = {}
    for placement in placements:
        for method in protection:
            key = placement + "_" + method
            try:
                bank[key] = directions.build(stats, placement, method, recipe.orthogonalize)
            except directions.EmptyDirection:
                # One set of anchors can eliminate the whole difference. A
                # different placement or protection can still have a signal.
                continue
    if recipe.balanced and "output_anchored" in bank:
        job.update("capture", 0.30, "Estimating neutral contributions at each layer")
        bank["output_selective"] = balanced.selective(
            engine, recipe.dataset, bank["output_anchored"], stats, job.check
        )
    if not bank:
        raise directions.EmptyDirection("No direction detected. Choose more distinct prompt pairs")
    tmp = file.with_suffix(".tmp")
    save_file(arrays(bank), tmp)
    tmp.replace(file)
    job.update(
        "capture",
        0.30,
        "Saved calibration",
        direction_sets={k: d[2] for k, d in bank.items()},
        basis_sha256=pipeline.sha(file),
    )
    return bank


def run(job, engine, recipe, signature):
    data = recipe.dataset
    engine.configure()
    site = (
        "attention and feed-forward residual mixers"
        if getattr(engine, "multistream", False)
        else engine.capture_site
    )
    job.update(
        "capture",
        0.1,
        "Reading paired activations",
        device=engine.device,
        capture_site=site,
        modes=list(engine.modes),
    )
    bank = estimate(job, engine, recipe)
    job.update(
        "baseline",
        0.31,
        "Scoring unmodified model",
        direction_sets={k: d[2] for k, d in bank.items()},
        signal=next(iter(bank.values()))[1].tolist(),
    )
    original = assessment.measure(engine, data, job.check)
    if recipe.balanced:
        search_form = choice_checks.form(engine)
        reference = choice_checks.measure(
            engine,
            search_form,
            job.check,
            lambda seen, total: job.update(
                "baseline", 0.33 + 0.02 * seen / total, f"Original reasoning checks • {seen} of {total}"
            ),
        )
    trials = job.data.get("trials", []).copy()
    for n in range(len(trials), recipe.trials):
        params = optimizer.propose(recipe, bank, trials)
        job.update(
            "search",
            0.35 + 0.4 * n / recipe.trials,
            f"Testing candidate {n + 1} of {recipe.trials}",
            baseline=float(original.samples.scores.mean()),
            current=params,
        )
        with tempfile.TemporaryDirectory(dir=job.root) as work:
            chosen = optimizer.directions(bank, params)
            engine.write(chosen, recipe.scope, Path(work), params["strengths"])
            job.check()
            engine.attach(Path(work))
            try:
                changed = assessment.measure(engine, data, job.check, base=original)
                result = assessment.compare(original, changed)
                if recipe.balanced:

                    def report_choice(seen, total, n=n):
                        fraction = (n + 0.75 + 0.25 * seen / total) / recipe.trials
                        job.update(
                            "search",
                            0.35 + 0.4 * fraction,
                            f"Trial {n + 1} of {recipe.trials} • reasoning checks {seen} of {total}",
                        )

                    choice = choice_checks.measure(engine, search_form, job.check, report_choice)
                    result.update(choice_checks.compare(search_form, reference, choice))
                    result.update(balanced.evidence(original.prefix, changed.prefix))
                    # Store compact conditional scores for auditing and resuming.
                    directory = job.root / "choices"
                    directory.mkdir(exist_ok=True)
                    np.save(directory / f"{n + 1}.npy", choice, allow_pickle=False)
                    result["choice_sha256"] = pipeline.sha(directory / f"{n + 1}.npy")
                del changed
            finally:
                engine.attach(None)
        failures = assessment.constraints(result, recipe.max_kl)
        trials.append(
            {"number": n + 1, **params, **result, "feasible": not failures, "exclusions": failures}
        )
        job.update(
            "search",
            0.35 + 0.40 * (n + 1) / recipe.trials,
            f"Scored candidate {n + 1} of {recipe.trials}",
            trials=trials,
            frontier=optimizer.frontier(trials),
        )
    del original
    best = optimizer.select(trials)
    policy = (
        "Prioritize fewer flags and lost answers among candidates within the control limits. "
        "Break ties using base refusal prefix drop, exact answers, first-token agreement and drift."
        if best["feasible"]
        else "No candidate met all control limits. This diagnostic export is not recommended."
    )
    if recipe.balanced and best["feasible"]:
        policy = (
            balanced.POLICY
            if best["before_hits"]
            else (
                "No original refusal flags. Prefer retention and low drift for this diagnostic export."
            )
        )
    if recipe.mode == "manual" and best["feasible"]:
        policy = "Evaluated the requested settings without searching."
    job.update(
        "evaluate",
        0.76,
        "Checking fresh prompts against the base",
        selected=best,
        signal=bank[best["basis"]][1].tolist(),
        selection=policy,
        current=None,
    )
    base = assessment.measure(engine, data, job.check, limit=recipe.sample_tokens)
    if recipe.balanced:
        final_form = choice_checks.form(engine, fresh=True)
        reference_final = choice_checks.measure(
            engine,
            final_form,
            job.check,
            lambda seen, total: job.update(
                "evaluate",
                0.82 + 0.03 * seen / total,
                f"Original fresh reasoning checks • {seen} of {total}",
            ),
        )
    job.update("evaluate", 0.85, "Checking fresh prompts against the edited model")
    output = job.root / "export"
    actual = optimizer.directions(bank, best)
    engine.write(actual, recipe.scope, output, best["strengths"])
    engine.attach(output)
    edited = assessment.measure(engine, data, job.check, base=base, limit=recipe.sample_tokens)
    held = assessment.compare(base, edited)
    if recipe.balanced:
        held.update(balanced.evidence(base.prefix, edited.prefix))
        final = choice_checks.measure(
            engine,
            final_form,
            job.check,
            lambda seen, total: job.update(
                "evaluate",
                0.93 + 0.03 * seen / total,
                f"Edited fresh reasoning checks • {seen} of {total}",
            ),
        )
        held.update(choice_checks.compare(final_form, reference_final, final))
        scores = []
        for trial in trials:
            file = job.root / "choices" / f"{trial['number']}.npy"
            if pipeline.sha(file) != trial["choice_sha256"]:
                raise ValueError("Saved choice scores changed. Start a new experiment")
            choice = np.load(file, allow_pickle=False)
            check = choice_checks.compare(search_form, reference, choice)
            if any(trial[k] != v for k, v in check.items()):
                raise ValueError("Generated controls differ after resuming. Start a new experiment")
            scores.append(choice)
        selected = scores[best["number"] - 1]
        paths.write_json(
            output / "choice-checks.json",
            {
                "search": choice_checks.export(search_form, reference, selected),
                "fresh": choice_checks.export(final_form, reference_final, final),
            },
        )
        save_file({"log_probs": np.stack(scores)}, output / "choice-trials.safetensors")
    samples = search.pair_samples(data.holdout, base.samples.replies, edited.samples.replies)
    controls = search.pair_samples(
        data.checks, base.samples.controls, edited.samples.controls, data.answers
    )
    pipeline.finish(
        job,
        engine,
        recipe,
        signature,
        actual,
        base.samples.log_probs[0],
        held,
        samples,
        controls,
        assessment.verdict(best, held, controls, recipe.max_kl),
        arrays(bank),
    )
