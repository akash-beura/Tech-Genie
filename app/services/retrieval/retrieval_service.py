import logging

from app.schemas.retrieval import (
    RetrievalRequest,
    RetrievalResult,
)
from app.services.retrieval.query_embedding_service import (
    QueryEmbeddingService,
)
from app.services.retrieval.vector_search_service import (
    VectorSearchService,
)
from app.services.retrieval.keyword_search_service import (
    KeywordSearchService,
)
from app.services.retrieval.hybrid_search_service import (
    HybridSearchService,
)
from app.services.retrieval.reranking_service import (
    RerankingService,
)

logger = logging.getLogger(__name__)

class RetrievalService:
    def __init__(
        self,
        query_embedding_service: QueryEmbeddingService,
        vector_search_service: VectorSearchService,
        keyword_search_service: KeywordSearchService,
        hybrid_search_service: HybridSearchService,
        reranking_service: RerankingService,
    ):
        self.query_embedding_service = query_embedding_service
        self.vector_search_service = vector_search_service
        self.keyword_search_service = keyword_search_service
        self.hybrid_search_service = hybrid_search_service
        self.reranking_service = reranking_service
    
    async def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        if request.document_ids == []:
            return RetrievalResult(query=request.query, chunks=[])
        
        embedded_query = await self.query_embedding_service.embed(request)

        dense_chunks = await self.vector_search_service.search(embedded_query)
        sparse_chunks = await self.keyword_search_service.search(embedded_query)

        hybrid_chunks = self.hybrid_search_service.fuse(dense_chunks=dense_chunks,
                                                         sparse_chunks=sparse_chunks)
        
        final_chunks = await self.reranking_service.rerank(
            query=request.query,
            chunks=hybrid_chunks
        )
        return RetrievalResult(query=request.query, chunks=final_chunks)
