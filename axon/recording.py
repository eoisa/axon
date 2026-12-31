"""Export a standalone, inert JSON payload inside the bundled offline viewer."""

import json
from pathlib import Path


def recording(view, events, *, redact=False):
    """Do not include local paths, file names, run IDs, or the user's unsent text."""
    if not events or events[-1]["event"] != "end":
        raise ValueError("A complete trace is required to export a replay")
    clean = []
    for e in events:
        item = {**e}
        if item["event"] == "prompt":
            if item["layout"] != view["layout"] or item["revision"] != view["revision"]:
                raise ValueError("Recording and checkpoint do not match")
            item.update(model_id="offline", run_id=None)
            if redact:
                item["focus_layer"] = None
                item["tokens"] = [[None, ""] for _ in item["tokens"]]
        if redact and item["event"] == "attention":
            item = {k: item[k] for k in ("event", "layer")} | {
                "available": False,
                "message": "Attention matrix omitted from redacted replay",
            }
        if redact and item["event"] in ("step", "end"):
            item["output"] = ""
            item.pop("scores_sha256", None)
            if item["event"] == "step":
                item.pop("vectors", None)
                if "forced" in item:
                    item["forced"] = [None, "", item["forced"][2]]
                item["next"] = [[None, "", p] for _, _, p in item["next"]]
        clean.append(item)
    return {"schema": 1, "redacted": redact, "view": {**view, "id": "offline"}, "events": clean}


def html(data):
    template = Path(__file__).parent / "static" / "trace.html"
    if not template.is_file():
        raise ValueError("Build the Studio assets before saving an HTML recording")
    source = template.read_text()
    marker = "<!--AXON_TRACE-->"
    if source.count(marker) != 1:
        raise ValueError("Invalid offline trace viewer")
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return source.replace(
        marker, payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    )
