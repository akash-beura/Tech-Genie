import logging

from app.core.config import get_settings
from app.providers.reranking_provider import RerankerProvider
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


class RerankingService:
    def __init__(self, provider: RerankerProvider | None):
        self.provider = provider
        self.settings = get_settings().retrieval

    async def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not chunks:
            return []

        if not self.settings.reranking_enabled:
            return chunks

        if self.provider is None:
            raise RuntimeError("Reranker provider is not initialized")

        pairs = [(query, chunk.content) for chunk in chunks]

        scores = await self.provider.predict(pairs)

        reranked_chunks = [
            chunk.model_copy(update={"rerank_score": score})
            for chunk, score in zip(
                chunks,
                scores,
                strict=True,
            )
        ]

        ranked_chunks = sorted(
            reranked_chunks,
            key=lambda chunk: (
                chunk.rerank_score if chunk.rerank_score is not None else float("-inf")
            ),
            reverse=True,
        )

        results = ranked_chunks[: self.settings.rerank_top_k]

        logger.debug(
            "Reranking: candidates=%d, returned=%d",
            len(chunks),
            len(results),
        )

        return results
