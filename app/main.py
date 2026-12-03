"""FastAPI application factory.

Startup: init DB engine, create tables, ensure /data directories.
A global exception handler guarantees error responses never leak internals
(and therefore never leak PII) - details go to the PII-redacting log only.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import __version__
from app.api.v1.router import router
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db import Base, init_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level, strict=settings.log_strict)
    settings.ensure_dirs()
    session_factory = init_engine()
    Base.metadata.create_all(bind=session_factory.kw["bind"])
    logging.getLogger("anonimai").info("AnonimAI %s started", __version__)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="AnonimAI",
        version=__version__,
        description="On-premise pseudonymization gateway for Romanian documents.",
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        # Log full detail (PII filter active); return a bare, safe response.
        logging.getLogger("anonimai.api").exception(
            "unhandled error on %s %s", request.method, request.url.path
        )
        return JSONResponse(status_code=500, content={"detail": "internal_error"})

    return app


app = create_app()
