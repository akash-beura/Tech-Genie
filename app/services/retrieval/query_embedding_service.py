import logging

from app.providers.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)
from app.schemas.retrieval import (
    RetrievalRequest,
    EmbeddedQuery,
)

logger = logging.getLogger(__name__)

class QueryEmbeddingService:
    def __init__(self, provider: OllamaEmbeddingProvider):
        self.provider = provider

    async def embed(self, request: RetrievalRequest) -> EmbeddedQuery:
        embeddings = await self.provider.embed([request.query])
        embedding = embeddings[0]
        logger.debug("Generated query embedding with dimensation %d", len(embedding))

        return EmbeddedQuery(
            **request.model_dump(),
            embedding=embedding
        )