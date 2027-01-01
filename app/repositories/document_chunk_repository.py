from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document_chunk import DocumentChunk
from app.schemas.retrieval import RetrievedChunk


class DocumentChunkRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_all(self, chunks: list[DocumentChunk]) -> None:
        self.session.add_all(chunks)
        await self.session.flush()

    async def get_embeddings_by_chunk_ids(self,
                                          chunk_ids: list[UUID]) -> dict[UUID, list[float]]:
        if not chunk_ids:
            return {}
        
        stmt = select(
            DocumentChunk.id,
            DocumentChunk.embedding
        ).where(
            DocumentChunk.id.in_(chunk_ids)
        )
        result = await self.session.execute(stmt)
        return {
            chunk_id: embedding.tolist()
            for chunk_id, embedding in result.all()
        }

    async def keyword_search(
        self, query: str, top_k: int, document_ids: list[UUID] | None = None
    ) -> list[RetrievedChunk]:
        # Sparse retrieval matches normalized query terms against the chunk text.
        ts_query = func.plainto_tsquery("english", query)
        keyword_score = func.ts_rank_cd(DocumentChunk.search_vector, ts_query).label(
            "keyword_score"
        )
        stmt = select(
            DocumentChunk.id.label("chunk_id"),
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
            DocumentChunk.page_number,
            DocumentChunk.content,
            keyword_score,
        ).where(DocumentChunk.search_vector.op("@@")(ts_query))

        if document_ids is not None:
            stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
        # Higher keyword scores rank first. Use the chunk ID to break ties.
        stmt = stmt.order_by(
            keyword_score.desc(),
            DocumentChunk.id.asc(),
        ).limit(top_k)
        result = await self.session.execute(stmt)

        return [RetrievedChunk.model_validate(row) for row in result.mappings().all()]

    async def vector_search(
        self, embedding: list[float], top_k: int, document_ids: list[UUID] | None = None
    ) -> list[RetrievedChunk]:
        # Dense retrieval compares the query embedding to each chunk embedding.
        distance = DocumentChunk.embedding.cosine_distance(embedding)
        similarity = (1 - distance).label("similarity_score")
        stmt = select(
            DocumentChunk.id.label("chunk_id"),
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
            DocumentChunk.page_number,
            DocumentChunk.content,
            similarity,
        )

        if document_ids is not None:
            stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))

        # Smaller distances rank first. Sorting by distance also lets PostgreSQL
        # consider the cosine HNSW index.
        stmt = stmt.order_by(distance.asc()).limit(top_k)
        result = await self.session.execute(stmt)
        return [RetrievedChunk.model_validate(row) for row in result.mappings().all()]


"""
The above code runs in pg as

SELECT
    id AS chunk_id,
    document_id,
    chunk_index,
    page_number,
    content,
    1 - (embedding <=> :query_embedding)
        AS similarity_score
FROM document_chunks
ORDER BY embedding <=> :query_embedding ASC
LIMIT 20;

"""
