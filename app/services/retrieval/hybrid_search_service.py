import logging
from uuid import UUID

from app.core.config import get_settings
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


class HybridSearchService:
    def __init__(self):
        self.settings = get_settings().retrieval

    def fuse(
        self, dense_chunks: list[RetrievedChunk], sparse_chunks: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Fuse ranked vector and keyword results using reciprocal rank fusion."""
        merged_chunks: dict[UUID, RetrievedChunk] = {}
        rrf_scores: dict[UUID, float] = {}

        # Each input is already ranked best-first. RRF uses positions because
        # cosine similarity and keyword relevance are on different scales.
        for chunks in (dense_chunks, sparse_chunks):
            for rank, chunk in enumerate(chunks, start=1):
                chunk_id = chunk.chunk_id
                contribution = 1 / (self.settings.rrf_k + rank)

                # A chunk found by both searches earns one contribution per list.
                rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + contribution

                # Keep one result per chunk and preserve both original scores.
                if chunk_id not in merged_chunks:
                    merged_chunks[chunk_id] = chunk.model_copy()
                else:
                    existing = merged_chunks[chunk_id]

                    if chunk.similarity_score is not None:
                        existing.similarity_score = chunk.similarity_score

                    if chunk.keyword_score is not None:
                        existing.keyword_score = chunk.keyword_score

        for chunk_id, chunk in merged_chunks.items():
            chunk.rrf_score = rrf_scores[chunk_id]

        # Sort by fused score and break ties by chunk ID before applying the limit.
        ranked_chunks = sorted(
            merged_chunks.values(),
            key=lambda chunk: (
                -rrf_scores[chunk.chunk_id],
                chunk.chunk_id,
            ),
        )

        results = ranked_chunks[: self.settings.hybrid_top_k]

        logger.debug(
            "Hybrid fusion: dense=%d, sparse=%d, unique=%d, returned=%d",
            len(dense_chunks),
            len(sparse_chunks),
            len(merged_chunks),
            len(results),
        )

        return results
