"""A loopback-only browser UI plus a versioned API for local clients."""

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import catalog, chat, contrasts, evaluation, hub, jobs, paths, tracing
from .recipes import BALANCED, PRESETS, Recipe, Schema, Text
from .structure import structure, window


class Local(Schema):
    path: Text


class Hub(Schema):
    repo: Text
    revision: str | None = None


class Pull(Hub):
    key: Text


class Search(Schema):
    query: Text
    limit: int = Field(default=8, ge=1, le=30)


class Comparison(Schema):
    prompt: Text
    tokens: int = Field(default=80, ge=1, le=192)


def result_file(run_id, filename):
    root = jobs.directory(run_id)
    d = jobs.read(run_id)
    if d["kind"] != "experiment" or d["status"] != "completed":
        raise ValueError("The export is not ready")
    from .pipeline import sha, verified_run

    if filename == "bundle.zip":
        if sha(root / "bundle.zip") != d["artifact"]["bundle_sha256"]:
            raise ValueError("Bundle digest mismatch")
        return root / "bundle.zip"
    verified_run(root)
    if filename not in {
        "recipe.json",
        "report.json",
        "directions.safetensors",
        "choice-checks.json",
        "choice-trials.safetensors",
        "manifest.json",
        "adapter.gguf",
        "adapter_model.safetensors",
        "adapter_config.json",
    }:
        raise FileNotFoundError("Unknown artifact")
    file = root / "export" / filename
    if not file.is_file():
        raise FileNotFoundError("No such artifact for this format")
    return file


def create_app():
    paths.prepare()
    pool = chat.Pool()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await pool.close()

    app = FastAPI(
        lifespan=lifespan,
        title="Axon local API",
        docs_url=None,
        redoc_url=None,
        version="1.0",
        description="Local language-model experiments. Send X-Axon: 1 on writes.",
    )
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"]
    )

    @app.middleware("http")
    async def local_only(req: Request, call_next):
        origin = req.headers.get("origin")
        if origin and origin != f"{req.url.scheme}://{req.headers.get('host')}":
            return JSONResponse({"detail": "Cross-origin access disabled"}, 403)
        if req.method not in {"GET", "HEAD"} and req.headers.get("x-axon") != "1":
            return JSONResponse({"detail": "Set the X-Axon header to 1"}, 403)
        response = await call_next(req)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if req.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        elif not req.url.path.startswith(("/docs", "/redoc")):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"
            )
        return response

    @app.exception_handler(ValueError)
    def invalid(req, exc):
        return JSONResponse({"detail": str(exc)}, 422)

    @app.exception_handler(FileNotFoundError)
    def missing(req, exc):
        return JSONResponse({"detail": str(exc)}, 404)

    @app.exception_handler(PermissionError)
    def denied(req, exc):
        return JSONResponse(
            {"detail": "Cannot read or write this location. Choose an accessible model folder."}, 403
        )

    @app.get("/api/v1/info")
    def info():
        return {
            "version": "0.9.0",
            "system": catalog.system_info(),
            "presets": PRESETS,
            "balanced": BALANCED,
            "cli": str(paths.ROOT / ".venv" / "bin" / "axon"),
            "starter": {"repo": hub.STARTER, "key": hub.STARTER_FILE, "revision": hub.STARTER_REV},
        }

    @app.post("/api/v1/runtimes/check")
    def runtime_check():
        from .runtimes import probe

        return probe()

    @app.get("/api/v1/models")
    def models():
        return [model.public() for model in catalog.catalog()]

    @app.get("/api/v1/models/{model_id}/structure")
    def architecture(model_id: str):
        return structure(catalog.lookup(model_id))

    @app.get("/api/v1/models/{model_id}/window")
    def weights(
        model_id: str,
        name: str,
        row: int = 0,
        column: int = 0,
        plane: int = 0,
        rows: int = 8,
        columns: int = 16,
        revision: str | None = None,
    ):
        return window(
            catalog.lookup(model_id),
            name,
            row=row,
            column=column,
            plane=plane,
            rows=rows,
            columns=columns,
            revision=revision,
        )

    @app.post(
        "/api/v1/trace",
        response_class=StreamingResponse,
        responses={200: {"content": {"application/x-ndjson": {}}}},
    )
    def trace(data: tracing.Trace):
        """Read ordered local inference events. Disconnect to stop the worker."""
        _, view = tracing.validate(data)
        checked = data.model_copy(update={"revision": view["revision"]})
        return StreamingResponse(
            tracing.stream(checked),
            media_type="application/x-ndjson",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.post("/api/v1/weights/compare")
    def weight_differences(request: contrasts.Delta):
        """Compare aligned decoder weights at scale one. Delta is B minus A."""
        return contrasts.compare(request)

    @app.get("/api/v1/chat")
    async def chat_status():
        """Return residency and lease status. No prompt or reply is returned."""
        return pool.status()

    @app.post("/api/v1/chat/unload")
    async def unload_chat():
        return await pool.unload()

    @app.post(
        "/api/v1/chat",
        response_class=StreamingResponse,
        responses={200: {"content": {"application/x-ndjson": {}}}},
    )
    def conversation(data: chat.Chat):
        """Generate one greedy reply from explicit messages. Disconnect to stop generation."""
        _, view = chat.prepare(data)
        checked = data.model_copy(update={"revision": view["revision"]})
        return StreamingResponse(
            pool.stream(checked), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"}
        )

    @app.post("/api/v1/models")
    def register(local: Local):
        return catalog.register(Path(local.path)).public()

    @app.post("/api/v1/hub")
    def list_hub(data: Hub):
        return hub.options(data.repo, data.revision)

    @app.post("/api/v1/hub/search")
    def search_hub(data: Search):
        return hub.search(data.query, data.limit)

    @app.post("/api/v1/downloads", status_code=202)
    def download(data: Pull):
        return hub.start_download(data.repo, data.key, data.revision)

    @app.post("/api/v1/evaluations/plan")
    def evaluation_plan(request: evaluation.Evaluation):
        """Preview the exact case set and work before starting inference."""
        return evaluation.plan(request)

    @app.post("/api/v1/evaluations", status_code=202)
    def evaluate(request: evaluation.Evaluation, idempotency_key: str | None = Header(default=None)):
        """Run local performance and compatibility checks in the job queue."""
        return evaluation.start(request, idempotency_key)

    @app.get("/api/v1/evaluations/{run_id}")
    def evaluation_report(run_id: str):
        """Read a partial or final evaluation report. Check the job status for completion."""
        return evaluation.report(run_id)

    @app.post("/api/v1/plan")
    def plan(recipe: Recipe):
        return jobs.plan(recipe)

    @app.post("/api/v1/runs", status_code=202)
    def launch(recipe: Recipe, idempotency_key: str | None = Header(default=None)):
        return jobs.start(recipe, idempotency_key)

    @app.get("/api/v1/runs")
    def history():
        return jobs.history()

    @app.get("/api/v1/runs/{run_id}")
    def details(run_id: str):
        return jobs.read(run_id)

    @app.get("/api/v1/runs/{run_id}/recipe")
    def config(run_id: str):
        return json.loads((jobs.directory(run_id) / "recipe.json").read_text())

    @app.get("/api/v1/runs/{run_id}/events")
    def events(run_id: str):
        file = jobs.directory(run_id) / "events.jsonl"
        return (
            [
                json.loads(line)
                for line in file.read_text().splitlines(keepends=True)
                if line.endswith("\n")
            ]
            if file.exists()
            else []
        )

    @app.post("/api/v1/runs/{run_id}/cancel")
    def cancel(run_id: str):
        return jobs.cancel(run_id)

    @app.post("/api/v1/runs/{run_id}/resume", status_code=202)
    def resume(run_id: str):
        return jobs.resume(run_id)

    @app.post("/api/v1/runs/{run_id}/replay/{trial}", status_code=202)
    def replay(run_id: str, trial: int):
        return jobs.replay(run_id, trial)

    @app.get("/api/v1/runs/{run_id}/usage")
    def usage(run_id: str):
        from .pipeline import verified_run

        if jobs.read(run_id).get("artifact"):
            verified_run(jobs.directory(run_id))
        return jobs.usage(run_id)

    @app.get("/api/v1/runs/{run_id}/merge")
    def merge_plan(run_id: str):
        from .merge import estimate

        return estimate(run_id)

    @app.post("/api/v1/runs/{run_id}/merge", status_code=202)
    def materialize(run_id: str):
        from .merge import start

        return start(run_id)

    @app.post("/api/v1/runs/{run_id}/compare", status_code=202)
    def compare(run_id: str, params: Comparison):
        return jobs.compare(run_id, params.prompt, params.tokens)

    @app.get("/api/v1/runs/{run_id}/files/{filename}")
    def artifact(run_id: str, filename: str):
        path = result_file(run_id, filename)
        return FileResponse(
            path, filename="axon-" + run_id + ".zip" if filename == "bundle.zip" else filename
        )

    static = Path(__file__).parent / "static"
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="studio")
    return app
