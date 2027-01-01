from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document_chunk import DocumentChunk
from app.schemas.retrieval import RetrievedChunk

class DocumentChunkRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_all(self, chunks: list[DocumentChunk]) -> None:
        self.session.add_all(chunks)
        await self.session.flush()

    async def vector_search(self,
                             embedding: list[float],
                             top_k: int,
                               document_ids: list[UUID] | None = None) -> list[RetrievedChunk]:
        distance = DocumentChunk.embedding.cosine_distance(
            embedding
        )
        similarity = (1-distance).label("similarity_score")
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
        
        stmt = stmt.order_by(distance.asc()).limit(top_k)
        result = await self.session.execute(stmt)
        return [RetrievedChunk.model_validate(row) 
                for row in result.mappings().all()]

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