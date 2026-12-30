import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import text

from app.api.routers import document_router, rag_router
from app.core.config import get_settings
from app.core.exception_handlers import register_exception_handlers
from app.core.logging import configure_logging
from app.db.session import engine
from app.schemas.health import HealthResponse


settings = get_settings()
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    logger.info("Starting %s", settings.app.name)
    try:
        settings.ingestion.storage_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))

        logger.info("Database connection established")
        logger.info("Application startup completed")

        yield

    finally:
        await engine.dispose()
        logger.info("Application shutdown completed")


app = FastAPI(
    title=settings.app.name,
    version=settings.app.version,
    debug=settings.app.debug,
    lifespan=lifespan,
)


register_exception_handlers(app)

app.include_router(document_router.router)
app.include_router(rag_router.router)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
)
async def health_check() -> HealthResponse:
    return HealthResponse(
        application=settings.app.name,
        version=settings.app.version,
    )
