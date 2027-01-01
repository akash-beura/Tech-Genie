import logging
import asyncio

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from ollama import AsyncClient
from sqlalchemy import text
from sentence_transformers import CrossEncoder
from app.providers.reranking_provider import (
    RerankerProvider,
)
from app.api.routers import document_router, rag_router, upload_router
from app.core.config import get_settings
from app.core.exception_handlers import register_exception_handlers
from app.core.logging import configure_logging
from app.db.session import engine
from app.providers.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)
from app.schemas.health import HealthResponse
from app.providers.ollama_llm_provider import OllamaLLMProvider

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
        app.state.reranker_provider = None
        if settings.retrieval.reranking_enabled:
            logger.info(
                "Loading reranker model: %s",
                settings.retrieval.reranker_model,
            )
            reranker_model = await asyncio.to_thread(
                CrossEncoder,
                settings.retrieval.reranker_model,
            )
            app.state.reranker_provider = (
                RerankerProvider(reranker_model)
            )
            logger.info("Reranker model loaded")
        async with AsyncClient(
            host=str(settings.ollama.base_url),
            timeout=settings.ollama.timeout_seconds,
        ) as ollama_client:
            app.state.embedding_provider = (
                OllamaEmbeddingProvider(ollama_client)
            )
            app.state.llm_provider = (
                OllamaLLMProvider(ollama_client)
            )
            logger.info("Application startup completed")
            yield
    finally:
        app.state.reranker_provider = None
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
app.include_router(upload_router.router)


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
