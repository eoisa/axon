"""Filesystem layout. AXON_HOME also isolates test and agent workspaces."""

import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("AXON_HOME", ROOT / ".axon")).expanduser().resolve()
RUNTIME = Path(os.environ.get("AXON_RUNTIME", ROOT / ".runtime")).expanduser().resolve()
BRIDGE = RUNTIME / "bridge.so"
RUNS = HOME / "runs"
MODELS = HOME / "models"


def prepare():
    for path in (HOME, RUNS, MODELS):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        try:
            json.dump(data, tmp, indent=2, allow_nan=False, ensure_ascii=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
