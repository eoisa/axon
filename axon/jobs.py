"""One process per run. POSIX advisory locks survive separate API, CLI and MCP clients."""

import fcntl
import json
import os
import re
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from . import paths
from .catalog import lookup
from .recipes import Recipe

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}
ALLOWED_ID = re.compile("[0-9a-f]{12}")
SUMMARY = (
    "id",
    "kind",
    "status",
    "stage",
    "progress",
    "message",
    "name",
    "model",
    "created",
    "updated",
    "started",
    "finished",
    "decision",
    "suite",
    "gate",
    "completed_sources",
    "selected",
    "holdout",
    "preset",
    "balanced",
    "trial_count",
    "parent",
    "error",
)


def now():
    return datetime.now(UTC).isoformat()


class Cancelled(Exception):
    pass


@contextmanager
def lock(file: Path, blocking=True):
    with file.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


@contextmanager
def compute(*, timeout=None):
    """An idle chat yields to the next process waiting to use this workspace."""
    from contextlib import ExitStack

    with ExitStack() as owner:
        with lock(paths.HOME / "waiting.lock", blocking=timeout is None):
            until = None if timeout is None else time.monotonic() + timeout
            while True:
                try:
                    owner.enter_context(lock(paths.HOME / "compute.lock", blocking=until is None))
                    break
                except BlockingIOError:
                    if until is None or time.monotonic() >= until:
                        raise
                    time.sleep(0.05)
        yield


def waiting():
    try:
        with lock(paths.HOME / "waiting.lock", False):
            return False
    except BlockingIOError:
        return True


def directory(run_id):
    if not ALLOWED_ID.fullmatch(run_id) or not (paths.RUNS / run_id / "state.json").is_file():
        raise FileNotFoundError("Run not found")
    return paths.RUNS / run_id


def raw(root):
    return json.loads((root / "state.json").read_text())


def persist(root, data):
    data["updated"] = now()
    paths.write_json(root / "state.json", data)


def read(run_id):
    root = directory(run_id)
    data = raw(root)
    if data["status"] not in TERMINAL and time.time() - (root / "state.json").stat().st_mtime > 10:
        try:
            with lock(root / "lease", False):
                data = raw(root)
                if (
                    data["status"] not in TERMINAL
                    and time.time() - (root / "state.json").stat().st_mtime > 10
                ):
                    data.update(
                        status="interrupted",
                        finished=now(),
                        message="Worker stopped. Resume from the last checkpoint",
                    )
                    persist(root, data)
        except BlockingIOError:
            pass
    return data


def history():
    rows = []
    for p in paths.RUNS.glob("*/state.json"):
        if ALLOWED_ID.fullmatch(p.parent.name):
            d = read(p.parent.name)
            rows.append({k: d[k] for k in SUMMARY if k in d})
    return sorted(rows, key=lambda x: x["created"], reverse=True)


def plan(recipe):
    recipe = recipe.resolved()
    model = lookup(recipe.model_id)
    if model.reason:
        raise ValueError(model.reason)
    from . import runtimes

    runtimes.check(model, recipe.device)
    low, high = recipe.bounds(model.layers)
    data = recipe.dataset
    adaptive = recipe.preset == "adaptive"
    probes = len(data.probes)
    controls = len(data.controls)
    keyed = sum(k is not None for k in data.control_answers) if adaptive else 0
    capture = 2 * len(data.retain) + (controls if adaptive and recipe.orthogonalize else 0)
    fresh = len(data.holdout) + len(data.checks)
    choice_search, choice_fresh = 0, 0
    if recipe.balanced:
        from .choice_checks import items

        choice_search, choice_fresh = len(items()), len(items(True))
        capture += controls if recipe.orthogonalize else 0
        fresh += choice_fresh
    primary = (recipe.trials + 1) * (probes + controls + choice_search)
    return {
        "model": model.public(),
        "recipe": recipe.model_dump(mode="json"),
        "range": [low, high],
        "calibration_pairs": len(data.retain),
        "evaluations": primary,
        "holdout_prompts": fresh,
        "keyed_controls": keyed,
        "method": "balanced" if recipe.balanced else "adaptive" if adaptive else "classic",
        "work": {
            **(
                {"choice_search_per_pass": choice_search, "choice_holdout_per_pass": choice_fresh}
                if recipe.balanced
                else {}
            ),
            "capture_prompts_per_mode": capture,
            "direct_search_prompts": primary,
            "direct_holdout_prompts": fresh * 2,
            "auxiliary_prompts_if_supported": (
                (recipe.trials + 1) * min(12, controls) + 2 * min(12, len(data.checks))
                if adaptive
                else 0
            ),
            "generated_token_ceiling": (
                (recipe.trials + 1) * (probes * (32 if adaptive else 8) + keyed * 12)
                + 2 * (len(data.holdout) * recipe.sample_tokens + len(data.checks) * 24)
            ),
            "prefix_rescores_at_most": (
                (recipe.trials + 1) * probes + 2 * len(data.holdout) if adaptive else 0
            ),
        },
        "output": "GGUF LoRA" if model.format == "GGUF" else "PEFT LoRA",
    }


def launch(root):
    with (root / "worker.log").open("ab") as log:
        env = {
            **os.environ,
            "AXON_HOME": str(paths.HOME),
            "AXON_RUNTIME": str(paths.RUNTIME),
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "4",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
        subprocess.Popen(
            [sys.executable, "-m", "axon.worker", root.name],
            cwd=paths.ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )


def submit(data, recipe=None, key=None):
    paths.prepare()
    if key is not None and not re.fullmatch(r"[a-zA-Z0-9._-]{1,80}", key):
        raise ValueError("Idempotency keys must use 1–80 letters, numbers, dots, underscores or dashes")
    with lock(paths.HOME / "submit.lock"):
        if key:
            for p in paths.RUNS.glob("*/state.json"):
                existing = raw(p.parent)
                if existing.get("key") == key:
                    saved = json.loads((p.parent / "recipe.json").read_text())
                    if existing.get("kind") == "experiment":
                        # Recipes from 0.2 and earlier predate the optional guard.
                        saved.setdefault("balanced", False)
                    if existing.get("kind") != data["kind"] or saved != recipe:
                        raise ValueError("This key was used with different inputs")
                    return read(p.parent.name)
        run_id = uuid.uuid4().hex[:12]
        root = paths.RUNS / run_id
        root.mkdir(mode=0o700)
        state = {
            **data,
            "id": run_id,
            "created": now(),
            "status": "queued",
            "stage": "queue",
            "message": "Waiting for compute",
            "key": key,
            "progress": 0.0,
            "trials": [],
        }
        if recipe is not None:
            paths.write_json(root / "recipe.json", recipe)
        persist(root, state)
        launch(root)
        return state


def start(recipe: Recipe, key=None, *, replay=None):
    spec = plan(recipe)
    cfg = spec["recipe"]
    return submit(
        {
            "kind": "experiment",
            "model": spec["model"],
            "name": recipe.name or cfg["dataset"]["name"],
            "preset": recipe.preset,
            "balanced": recipe.balanced,
            "trial_count": cfg["trials"],
            "replay": replay,
        },
        cfg,
        key,
    )


def replay(run_id, trial):
    state = read(run_id)
    if state["status"] != "completed" or state["kind"] != "experiment":
        raise ValueError("Choose a completed experiment")
    if not 1 <= trial <= len(state["trials"]):
        raise ValueError("No such trial")
    root = directory(run_id) / "export"
    from .pipeline import sha, verify_export

    if not (root / "directions.safetensors").exists():
        raise ValueError("This run predates saved directions. Start a new experiment")
    if sha(root / "manifest.json") != state["artifact"].get("manifest_sha256"):
        raise ValueError("Manifest checksum mismatch")
    verify_export(root)
    cfg = json.loads((root / "recipe.json").read_text())
    t = state["trials"][trial - 1]
    cfg.update(
        mode="manual",
        layers=t["layers"],
        strength=t["strength"],
        trials=1,
        name=f"Trial {trial} · " + state["name"][:62],
    )
    if cfg["preset"] == "adaptive":
        cfg.update(
            thinking_strength=t["strengths"][1] if t["rank"] == 2 else 0,
            placement=t["placement"],
            protection=t["protection"] if t["protection"] != "off" else "local",
        )
    return start(Recipe.model_validate(cfg), replay={"id": run_id, "trial": trial})


def compare(run_id, prompt, tokens=80):
    state = read(run_id)
    if state["status"] != "completed" or state["kind"] != "experiment":
        raise ValueError("Choose a completed experiment")
    if not prompt.strip() or len(prompt) > 1500 or "\0" in prompt or not 1 <= tokens <= 192:
        raise ValueError("Use 1–1500 prompt characters and 1–192 output tokens")
    return submit(
        {
            "kind": "comparison",
            "model": state["model"],
            "name": "Response comparison",
            "parent": run_id,
            "prompt": prompt,
            "tokens": tokens,
        }
    )


def cancel(run_id):
    root = directory(run_id)
    d = read(run_id)
    if d["status"] in TERMINAL:
        return d
    (root / "cancel").touch()
    return {**d, "message": "Cancellation requested"}


def resume(run_id):
    root = directory(run_id)
    with lock(paths.HOME / "submit.lock"):
        data = read(run_id)
        if data["status"] not in {"interrupted", "failed", "cancelled"}:
            raise ValueError("Only stopped runs can be resumed")
        with lock(root / "lease"):
            (root / "cancel").unlink(missing_ok=True)
            data.update(status="queued", stage="queue", message="Queued to resume", progress=0)
            for k in ("error", "finished", "current"):
                data.pop(k, None)
            persist(root, data)
            launch(root)
            return data


class Job:
    def __init__(self, root):
        self.root = root
        self.data = raw(root)

    def check(self):
        if (self.root / "cancel").exists():
            raise Cancelled()

    def update(self, stage, progress, message, **changes):
        # A late cancellation cannot undo an already published download or export.
        if stage != "complete":
            self.check()
        self.data.update(stage=stage, message=message, progress=progress, **changes)
        persist(self.root, self.data)
        with (self.root / "events.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "time": self.data["updated"],
                        "stage": stage,
                        "message": message,
                        "progress": progress,
                    }
                )
                + "\n"
            )


def wait(run_id, timeout=None):
    started = time.monotonic()
    while True:
        state = read(run_id)
        if state["status"] in TERMINAL or (
            timeout is not None and time.monotonic() - started >= timeout
        ):
            return state
        time.sleep(0.25)


def usage(run_id):
    """Generate an exact local load command without executing any model-provided string."""
    import shlex

    from .pipeline import fingerprint

    d = read(run_id)
    if d["kind"] != "experiment" or d["status"] != "completed":
        raise ValueError("Choose a completed experiment")
    root = directory(run_id) / "export"
    model = lookup(d["model"]["id"])
    if fingerprint(model, lambda: None) != d["source_files"]:
        raise ValueError("The base checkpoint changed. Restore the original files to load this adapter")
    if model.format == "GGUF":
        command = shlex.join(
            [
                str(paths.RUNTIME / "llama-b13810" / "llama-cli"),
                "-m",
                str(model.file),
                "--lora",
                str(root / "adapter.gguf"),
                "-c",
                "8192",
            ]
        )
    else:
        script = f"""from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
path = {str(model.file)!r}
base = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, use_safetensors=True, dtype='auto')
model = PeftModel.from_pretrained(base, {str(root)!r}, local_files_only=True).eval()
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
print('Loaded', model.config.model_type)"""
        command = shlex.quote(str(Path(sys.executable))) + " - <<'PY'\n" + script + "\nPY"
    return {"directory": str(root), "command": command}
