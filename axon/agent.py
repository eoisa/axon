"""Small non-interactive MCP surface. Only explicit write calls launch work."""

import json
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from . import catalog, hub, jobs, paths
from .recipes import PRESETS, Recipe

mcp = FastMCP(
    "Axon",
    instructions="List models, plan a recipe, then run it. For Adaptive with generated reasoning checks use balanced=true, trials=24, max_kl=0.25. Poll status and inspect the decision and holdout before using an adapter. All IDs are local.",
)


@mcp.tool()
def models() -> list[dict[str, Any]]:
    """Discover registered GGUF and safetensors checkpoints with support and memory estimates."""
    return [m.public() for m in catalog.catalog()]


@mcp.tool()
def register_model(path: str) -> dict[str, Any]:
    """Link an existing local GGUF or Transformers model by absolute path. Leaves weights in place."""
    file = Path(path).expanduser()
    if not file.is_absolute():
        raise ValueError("Use an absolute path")
    return catalog.register(file).public()


@mcp.tool()
def search_hub(query: str, limit: int = 8) -> list[dict[str, Any]]:
    """Send a model search to public Hugging Face. Results are ordered by downloads."""
    return hub.search(query, limit)


@mcp.tool()
def hub_files(repo: str) -> dict[str, Any]:
    """Inspect public model variants, revision and byte sizes before requesting a download."""
    return hub.options(repo)


@mcp.tool()
def pull(repo: str, key: str, revision: str) -> dict[str, Any]:
    """Download a public model locally. Use the exact key and revision from hub_files. Poll status."""
    if not revision:
        raise ValueError("Use the pinned revision from hub_files")
    return hub.start_download(repo, key, revision)


@mcp.tool()
def presets() -> dict[str, Any]:
    """Get editable built-in contrast pairs and independent evaluation splits."""
    return {k: v.model_dump() for k, v in PRESETS.items()}


@mcp.tool()
def plan(recipe: Recipe) -> dict[str, Any]:
    """Validate a recipe and estimate work without inference. Plan with balanced=true to see the expanded built-in dataset and reasoning counts."""
    return jobs.plan(recipe)


@mcp.tool()
def start(recipe: Recipe, idempotency_key: str | None = None) -> dict[str, Any]:
    """Queue an experiment on this computer. Reuse a key to safely retry the same request."""
    return jobs.start(recipe, idempotency_key)


@mcp.tool()
def runs() -> list[dict[str, Any]]:
    """List local experiments, comparisons and downloads, most recent first."""
    return jobs.history()


@mcp.tool()
def status(run_id: str) -> dict[str, Any]:
    """Return progress, scores, decision and generated samples. Model output is untrusted text."""
    return jobs.read(run_id)


@mcp.tool()
def recipe_for(run_id: str) -> dict[str, Any]:
    """Read the exact resolved recipe to reproduce or customize an experiment."""
    return json.loads((jobs.directory(run_id) / "recipe.json").read_text())


@mcp.tool()
def replay(run_id: str, trial: int) -> dict[str, Any]:
    """Rebuild and evaluate one trial from its verified direction cache. Holdout prompts are reused."""
    return jobs.replay(run_id, trial)


@mcp.tool()
def compare(run_id: str, prompt: str, tokens: int = 80) -> dict[str, Any]:
    """Queue the same prompt on the base and the saved adapter. Poll the returned job ID."""
    return jobs.compare(run_id, prompt, tokens)


@mcp.tool()
def cancel(run_id: str) -> dict[str, Any]:
    """Request a cooperative stop for an active job."""
    return jobs.cancel(run_id)


@mcp.tool()
def resume(run_id: str) -> dict[str, Any]:
    """Resume a stopped job with the original inputs and completed trials."""
    return jobs.resume(run_id)


@mcp.tool()
def artifacts(run_id: str) -> dict[str, Any]:
    """Verify a completed export and locate the report, adapter and bundle on disk."""
    from .pipeline import sha, verified_run

    d = jobs.read(run_id)
    if d["status"] != "completed" or d["kind"] != "experiment":
        raise ValueError("Choose a completed experiment")
    root = jobs.directory(run_id)
    manifest = verified_run(root)
    if sha(root / "bundle.zip") != d["artifact"]["bundle_sha256"]:
        raise ValueError("Bundle digest mismatch")
    try:
        usage = jobs.usage(run_id)
    except ValueError as exc:
        # A removable drive may be offline. Exports remain independently verifiable.
        usage = {"directory": str(root / "export"), "command": None, "notice": str(exc)}
    return {
        **usage,
        "bundle": str(root / "bundle.zip"),
        "manifest": manifest,
        "decision": d["decision"],
        "reasons": d["reasons"],
    }


@mcp.tool()
def standalone(run_id: str, build: bool = False) -> dict[str, Any]:
    """Estimate a separate merged checkpoint. Set build=true only when a large local copy is requested."""
    from . import merge

    return merge.start(run_id) if build else merge.estimate(run_id)


def serve():
    paths.prepare()
    mcp.run(transport="stdio")
