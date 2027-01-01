import logging

from app.core.config import get_settings
from app.repositories.document_chunk_repository import (
    DocumentChunkRepository,
)
from app.schemas.retrieval import (
    EmbeddedQuery,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

class VectorSearchService:
    def __init__(self, repository: DocumentChunkRepository):
        self.repository = repository
        self.settings = get_settings().retrieval

    async def search(self, query: EmbeddedQuery) -> list[RetrievedChunk]:
        chunks = await self.repository.vector_search(
            embedding=query.embedding,
            top_k=self.settings.dense_top_k,
            document_ids=query.document_ids,
        )

        filtered_chunks = [
            chunk 
            for chunk in chunks
            if chunk.similarity_score is not None
            and chunk.similarity_score >= self.settings.similarity_threshold
        ]
        logger.debug(
                    "Vector search returned %d candidates, "
                    "%d retained after similarity filtering",
                    len(chunks),
                    len(filtered_chunks),
                )
        return filtered_chunks
        