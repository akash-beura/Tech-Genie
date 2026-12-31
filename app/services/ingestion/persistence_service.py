import logging
from pathlib import Path
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import DuplicateDocumentError, InvalidDocumentError
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.repositories.document_repository import DocumentRepository
from app.repositories.document_chunk_repository import DocumentChunkRepository
from app.schemas.document import ValidatedDocument, EmbeddedDocument, PersistedDocument


logger = logging.getLogger(__name__)


class DocumentPersistenceService:
    def __init__(self, session: AsyncSession):
        self.session = session

        self.document_repository = DocumentRepository(session)

        self.chunk_repository = DocumentChunkRepository(session)

    async def persist(
        self,
        validated_document: ValidatedDocument,
        embedded_document: EmbeddedDocument,
    ) -> PersistedDocument:
        if validated_document.filename != embedded_document.filename:
            raise InvalidDocumentError("Document filename mismatch")

        async with self.session.begin():
            document = self._build_document(validated_document)
            persisted_document = await self.document_repository.create(document)

            if persisted_document is None:
                raise DuplicateDocumentError("Document already exists")

            chunks = self._build_chunks(
                persisted_document.id,
                embedded_document,
            )

            await self.chunk_repository.create_all(chunks)

            result = PersistedDocument(
                document_id=persisted_document.id,
                title=persisted_document.title,
                filename=persisted_document.filename,
                content_type=persisted_document.content_type,
                checksum=persisted_document.content_hash,
                file_size_bytes=persisted_document.file_size_bytes,
                chunk_count=len(chunks),
                page_count=embedded_document.page_count,
                embedding_model=embedded_document.embedding_model,
                created_at=persisted_document.created_at,
            )

        logger.info(
            "Persisted document %s with %d chunks",
            result.document_id,
            result.chunk_count,
        )

        return result

    def _build_document(self, validated_document: ValidatedDocument) -> Document:
        filename = validated_document.filename

        if len(filename) > 255:
            raise InvalidDocumentError("Filename exceeds 255 characters")

        return Document(
            title=Path(filename).stem or filename,
            filename=filename,
            content_type=validated_document.content_type,
            content_hash=validated_document.checksum,
            file_size_bytes=validated_document.size_bytes,
        )

    def _build_chunks(
        self,
        document_id: UUID,
        embedded_document: EmbeddedDocument,
    ) -> list[DocumentChunk]:
        return [
            DocumentChunk(
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                content=chunk.content,
                embedding=chunk.embedding,
                chunk_metadata={
                    "embedding_model": embedded_document.embedding_model,
                    "page_count": embedded_document.page_count,
                },
            )
            for chunk in embedded_document.chunks
        ]
