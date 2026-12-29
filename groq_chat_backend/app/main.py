from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import chat, conversations, files, images, memory, tools
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.database import initialize_database

configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    await initialize_database()
    yield


app = FastAPI(
    title="Groq Chat Backend API",
    description=(
        "A modular ChatGPT-like backend powered by Groq. "
        "Includes chat, SSE, conversation persistence, "
        "tools, file upload, OCR and image generation."
    ),
    version="1.0.0",
    lifespan=lifespan,
    contact={"name": "Backend API"},
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    import logging

    logging.getLogger(__name__).exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/", tags=["System"], summary="API service information")
async def root():
    """Return service name, version and OpenAPI document path."""
    return {"service": get_settings().app_name, "version": "1.0.0", "openapi": "/openapi.json"}


@app.get("/health", tags=["System"], summary="Health check")
async def health():
    """Return process health. Does not validate external Groq credentials."""
    return {"status": "ok"}


app.include_router(chat.router)
app.include_router(conversations.router)
app.include_router(tools.router)
app.include_router(files.router)
app.include_router(images.router)
app.include_router(memory.router)
