import logging

from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core.exceptions import DuplicateDocumentError
from app.providers.ollama_embedding_provider import OllamaEmbeddingProvider
from app.repositories.document_repository import DocumentRepository
from app.schemas.document import PersistedDocument
from app.services.ingestion.chunking_service import ChunkingService
from app.services.ingestion.embedding_service import EmbeddingService
from app.services.ingestion.file_storage_service import FileStorageService
from app.services.ingestion.file_validation_service import FileService
from app.services.ingestion.persistence_service import DocumentPersistenceService
from app.services.ingestion.text_cleaning_service import TextCleaningService
from app.services.ingestion.text_extraction_service import TextExtractionService

logger = logging.getLogger(__name__)


class DocumentIngestionService:
    def __init__(
        self, session: AsyncSession, embedding_provider: OllamaEmbeddingProvider
    ):
        self.session = session
        self.document_repository = DocumentRepository(session)
        self.file_validation_service = FileService()
        self.file_storage_service = FileStorageService()
        self.extraction_service = TextExtractionService()
        self.cleaning_service = TextCleaningService()
        self.chunking_service = ChunkingService()
        self.embedding_service = EmbeddingService(embedding_provider)
        self.persistence_service = DocumentPersistenceService(session)

    async def _check_duplicate(self, checksum: str) -> None:
        async with self.session.begin():
            existing_document = await self.document_repository.find_by_checksum(
                checksum
            )
            if existing_document is not None:
                raise DuplicateDocumentError("Document already exists")

    async def ingest(
        self,
        file: UploadFile,
    ) -> PersistedDocument:

        #1. validate document
        validated_document = await self.file_validation_service.validate(file)

        #2. check if it already exists in the DB
        await self._check_duplicate(validated_document.metadata.checksum)

        #3. Extract text
        extracted_document = await self.extraction_service.extract(validated_document)

        #4. Clean text
        cleaned_document = await run_in_threadpool(
            self.cleaning_service.clean,
            extracted_document,
        )

        #5. Convert to chunks..
        chunked_document = await run_in_threadpool(
            self.chunking_service.chunk,
            cleaned_document,
        )

        #. Get embeddings..
        embedded_document = await self.embedding_service.embed(chunked_document)

        #7. Store it in the local temp storage..
        await self.file_storage_service.save(validated_document)

        #8. Persist the document data in the postgres
        persisted_document = await self.persistence_service.persist(embedded_document)

        logger.info(
            "Document ingestion completed: %s",
            persisted_document.document_id,
        )
        return persisted_document
