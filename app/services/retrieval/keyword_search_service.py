import logging

from app.core.config import get_settings
from app.repositories.document_chunk_repository import (
    DocumentChunkRepository,
)
from app.schemas.retrieval import (
    RetrievalRequest,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

class KeywordSearchService:
    
    def __init__(self, repository: DocumentChunkRepository):
        self.repository = repository
        self.settings = get_settings().retrieval

    async def search(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        chunks = await self.repository.keyword_search(
            query=request.query,
            top_k = self.settings.sparse_top_k,
            document_ids=request.document_ids
        )
        logger.debug(
            "Keyword search returned %d candidates",
            len(chunks),
        )
        return chunks
