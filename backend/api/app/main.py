"""RadarSense API: health check, the model registry and the metrics the app sends.

Entry point: `uvicorn app.main:app`. Settings come from environment variables:

- RADARSENSE_UPLOAD_TOKEN: the token a model upload must send. With no token, uploads are refused. Metrics need none.
- RADARSENSE_MODELS_DIR: folder of the registered model files (default data/models/registry).
- RADARSENSE_DB_PATH: the SQLite file (default data/db/api.db).
"""
import hmac
import json
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from app.metrics import MAX_ROWS, SUMMARY_BATCHES, Metrics, MetricsStore
from app.registry import VERSION_PATTERN, DuplicateVersion, Registry

MAX_MODEL_BYTES = 20 * 1024 * 1024
MAX_CARD_BYTES = 256 * 1024
# Room for the multipart boundaries and headers around the two files.
MULTIPART_OVERHEAD_BYTES = 16 * 1024
METRICS_PATH = "/api/metrics"
MAX_METRICS_BYTES = 2048
# Bytes 4 to 7 of every TensorFlow Lite file.
TFLITE_MAGIC = b"TFL3"
STATIC_DIR = Path(__file__).parent / "static"
# The only files of the dashboard. Looked up by name, so no part of a request becomes a path.
DASHBOARD_FILES = {"chart.umd.js": "text/javascript", "dashboard.js": "text/javascript", "dashboard.css": "text/css"}
DASHBOARD_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def parse_card(raw: bytes) -> dict:
    try:
        card = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise HTTPException(422, "the model card is not valid JSON") from e
    if not isinstance(card, dict):
        raise HTTPException(422, "the model card is not a JSON object")
    version = card.get("version")
    if not isinstance(version, str) or not VERSION_PATTERN.fullmatch(version):
        raise HTTPException(422, "the card needs a version of 1 to 64 letters, digits, dots, dashes or underscores")
    return card


def create_app(
    models_dir: Path | None = None,
    db_path: Path | None = None,
    token: str | None = None,
    max_model_bytes: int = MAX_MODEL_BYTES,
    max_metric_rows: int = MAX_ROWS,
    summary_limit: int = SUMMARY_BATCHES,
) -> FastAPI:
    if models_dir is None:
        models_dir = Path(os.environ.get("RADARSENSE_MODELS_DIR", "data/models/registry"))
    if db_path is None:
        db_path = Path(os.environ.get("RADARSENSE_DB_PATH", "data/db/api.db"))
    if token is None:
        token = os.environ.get("RADARSENSE_UPLOAD_TOKEN", "")
    registry = Registry(models_dir, db_path)
    metrics_store = MetricsStore(db_path, max_metric_rows)
    max_request_bytes = max_model_bytes + MAX_CARD_BYTES + MULTIPART_OVERHEAD_BYTES
    app = FastAPI(title="RadarSense API")

    async def guard_metrics(request: Request, call_next):
        """No token, so only a small JSON body gets through. Requiring this type also stops a web page's form post."""
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return JSONResponse({"detail": "send application/json"}, 415)
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "the request must declare its length"}, 411)
        if int(length) > MAX_METRICS_BYTES:
            return JSONResponse({"detail": "the request is too large"}, 413)
        return await call_next(request)

    @app.middleware("http")
    async def guard_uploads(request: Request, call_next):
        """Check the token and the size before the body is read. FastAPI reads the files before the endpoint runs."""
        if request.method != "POST":
            return await call_next(request)
        if request.scope["path"] == METRICS_PATH:  # The only POST without a token. The routed path, compared exactly.
            return await guard_metrics(request, call_next)
        if not token:
            return JSONResponse({"detail": "uploads are off: no upload token is set"}, 503)
        sent = request.headers.get("authorization", "")
        if not hmac.compare_digest(sent.encode(), f"Bearer {token}".encode()):
            return JSONResponse({"detail": "missing or wrong token"}, 401)
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "the upload must declare its length"}, 411)
        if int(length) > max_request_bytes:
            return JSONResponse({"detail": "the upload is too large"}, 413)
        return await call_next(request)

    def describe(row) -> dict:
        return {
            "version": row["version"],
            "sha256": row["sha256"],
            "size_bytes": row["size_bytes"],
            "test_macro_f1": row["test_macro_f1"],
            "created_at": row["created_at"],
            "card": json.loads(row["card_json"]),
        }

    @app.get("/dashboard")
    def dashboard_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "dashboard.html", media_type="text/html", headers=DASHBOARD_HEADERS)

    @app.get("/dashboard/{name}")
    def dashboard_file(name: str) -> FileResponse:
        media_type = DASHBOARD_FILES.get(name)
        if media_type is None:
            raise HTTPException(404, "no such file")
        return FileResponse(STATIC_DIR / name, media_type=media_type, headers=DASHBOARD_HEADERS)

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "service": "api"}

    @app.get("/api/metrics/summary")
    def metrics_summary() -> dict:
        return metrics_store.summary(summary_limit)

    @app.post(METRICS_PATH, status_code=201)
    async def add_metrics(request: Request) -> dict:
        # Parsed here and not by FastAPI, whose error reply repeats the input and cannot write NaN as JSON.
        body = bytearray()
        async for chunk in request.stream():  # Counted as it arrives: the declared length may be wrong.
            body += chunk
            if len(body) > MAX_METRICS_BYTES:
                raise HTTPException(413, "the request is too large")
        try:
            metrics = Metrics.model_validate_json(bytes(body))
        except ValidationError as e:
            raise HTTPException(422, "not a valid metrics batch") from e
        await run_in_threadpool(metrics_store.add, metrics)
        return {"status": "stored"}

    @app.post("/api/models", status_code=201)
    def register_model(model: Annotated[UploadFile, File()], card: Annotated[UploadFile, File()]) -> dict:
        data = model.file.read(max_model_bytes + 1)
        if len(data) > max_model_bytes:
            raise HTTPException(413, "the model is too large")
        if data[4:8] != TFLITE_MAGIC:
            raise HTTPException(422, "the file is not a TensorFlow Lite model")
        raw_card = card.file.read(MAX_CARD_BYTES + 1)
        if len(raw_card) > MAX_CARD_BYTES:
            raise HTTPException(413, "the model card is too large")
        parsed = parse_card(raw_card)
        try:
            row = registry.add(data, parsed)
        except DuplicateVersion as e:
            raise HTTPException(409, f"version {parsed['version']} is already registered") from e
        return describe(row)

    @app.get("/api/models")
    def list_models() -> list[dict]:
        return [describe(row) for row in registry.all()]

    @app.get("/api/models/latest")
    def latest_model() -> dict:
        row = registry.latest()
        if row is None:
            raise HTTPException(404, "no model is registered")
        return describe(row)

    @app.get("/api/models/{version}/file")
    def model_file(version: str) -> FileResponse:
        row = registry.find(version)
        if row is None or not registry.file_of(row).is_file():
            raise HTTPException(404, "no such model")
        return FileResponse(
            registry.file_of(row), media_type="application/octet-stream", filename=f"{row['version']}.tflite"
        )

    return app


app = create_app()
