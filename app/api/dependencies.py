from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import AsyncSessionFactory
from app.providers.ollama_embedding_provider import OllamaEmbeddingProvider
from app.services.ingestion.ingestion_service import DocumentIngestionService


async def get_db_session() -> AsyncIterator[AsyncSession]:

    async with AsyncSessionFactory() as session:
        yield session


DbSession = Annotated[
    AsyncSession,
    Depends(get_db_session),
]


def get_embedding_provider(request: Request) -> OllamaEmbeddingProvider:
    return request.app.state.embedding_provider


EmbeddingProvider = Annotated[OllamaEmbeddingProvider,Depends(get_embedding_provider)]


def get_ingestion_service(session: DbSession,
                          embedding_provider: EmbeddingProvider,) -> DocumentIngestionService:
    return DocumentIngestionService(
        session=session,
        embedding_provider=embedding_provider,
    )


IngestionService = Annotated[
    DocumentIngestionService,
    Depends(get_ingestion_service),
]
