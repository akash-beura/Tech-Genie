import logging
from uuid import UUID

import numpy as np

from app.core.config import get_settings
from app.repositories.document_chunk_repository import DocumentChunkRepository
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


class DeduplicationService:
    def __init__(self, repository: DocumentChunkRepository):
        self.repository = repository
        self.settings = get_settings().rag

    async def deduplicate(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if len(chunks) <= 1:
            return chunks

        embeddings = await self._fetch_embeddings(chunks)

        normalized_embeddings = self._normalize_embeddings(embeddings)

        retained_chunks = self._remove_duplicates(chunks, normalized_embeddings)

        logger.debug(
            "Deduplication: input=%d, retained=%d, removed=%d",
            len(chunks),
            len(retained_chunks),
            len(chunks) - len(retained_chunks),
        )

        return retained_chunks

    async def _fetch_embeddings(self,
                                 chunks: list[RetrievedChunk]) -> dict[UUID, list[float]]:
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        return await self.repository.get_embeddings_by_chunk_ids(chunk_ids)

    def _normalize_embeddings(self,
                               embeddings: dict[UUID, list[float]]) -> dict[UUID, np.ndarray]:
        normalized_embeddings: dict[UUID, np.ndarray] = {}

        for chunk_id, embedding in embeddings.items():
            vector = np.asarray(embedding, dtype=np.float32)
            norm = np.linalg.norm(vector)
            if norm == 0 or not np.isfinite(norm):
                continue
            normalized_embeddings[chunk_id] = vector / norm
        return normalized_embeddings

    def _remove_duplicates(
        self,
        chunks: list[RetrievedChunk],
        embeddings: dict[UUID, np.ndarray],
    ) -> list[RetrievedChunk]:
        retained_chunks: list[RetrievedChunk] = []
        retained_embeddings: list[np.ndarray] = []
        for chunk in chunks:
            embedding = embeddings.get(chunk.chunk_id)
            if embedding is None:
                retained_chunks.append(chunk)
                continue

            if self._is_duplicate(embedding, retained_embeddings):
                continue

            retained_chunks.append(chunk)
            retained_embeddings.append(embedding)

        return retained_chunks

    def _is_duplicate(
        self, embedding: np.ndarray, retained_embeddings: list[np.ndarray]
    ) -> bool:
        for retained_embedding in retained_embeddings:
            similarity = float(np.dot(embedding, retained_embedding))

            if similarity >= self.settings.deduplication_threshold:
                return True
        return False
