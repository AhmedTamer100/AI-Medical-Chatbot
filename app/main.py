"""FastAPI application factory: the API under /api/v1 and the chat page at /."""

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.v1 import chat, health, hospital, sessions, voice
from app.core.config import get_settings
from app.core.dependencies import get_embedder, get_engine
from app.core.exceptions import AppError
from app.core.logging import get_logger, setup_logging
from app.infrastructure.db.engine import init_db

logger = get_logger(__name__)
STATIC_DIR = Path(__file__).resolve().parents[1] / "static"


def _error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code, content={"error": {"code": code, "message": message}}
    )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        logger.warning("%s: %s", exc.code, exc.message)
        return _error(exc.status_code, exc.code, exc.message)

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "not_found" if exc.status_code == 404 else f"http_{exc.status_code}"
        return _error(exc.status_code, code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []))
        return _error(422, "invalid_request", f"{where}: {first.get('msg', 'invalid request')}")

    @app.exception_handler(Exception)
    async def handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return _error(500, "internal_error", "An unexpected error occurred.")


def _warmup_embedder() -> None:
    try:
        _ = get_embedder().model
        logger.info("Embedding model warmed up.")
    except Exception as exc:
        logger.warning("Embedding warmup skipped: %s", exc)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    init_db(get_engine())  # create missing tables; hospital data comes from scripts/build_db.py
    warmup: asyncio.Task[None] | None = None
    settings = get_settings()
    if settings.PRELOAD_EMBEDDINGS and not os.environ.get("PYTEST_CURRENT_TEST"):
        warmup = asyncio.create_task(asyncio.to_thread(_warmup_embedder))
    try:
        yield
    finally:
        if warmup is not None and not warmup.done():
            warmup.cancel()


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.LOG_LEVEL)

    app = FastAPI(
        title="DMS Medical Assistant",
        version="0.1.0",
        description="AI medical assistant for DMS Medical Group (Arabic + English).",
        lifespan=lifespan,
    )
    register_exception_handlers(app)

    api_v1 = APIRouter(prefix="/api/v1")
    for module in (chat, hospital, sessions, voice):
        api_v1.include_router(module.router)
    app.include_router(api_v1)
    app.include_router(health.router)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
