from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document


class DocumentRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def find_by_id(self, document_id: UUID) -> Document | None:
        return await self.session.get(Document, document_id)

    async def find_by_checksum(self, checksum: str) -> Document | None:
        statement = select(Document).where(Document.content_hash == checksum)

        result = await self.session.execute(statement)

        return result.scalar_one_or_none()

    async def create(self, document: Document) -> Document | None:
        statement = (
            insert(Document)
            .values(
                title=document.title,
                filename=document.filename,
                content_type=document.content_type,
                content_hash=document.content_hash,
                file_size_bytes=document.file_size_bytes,
            )
            .on_conflict_do_nothing(index_elements=[Document.content_hash])
            .returning(Document)
        )

        result = await self.session.execute(statement)

        return result.scalar_one_or_none()
