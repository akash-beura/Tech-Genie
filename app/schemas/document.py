from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)
    filename: str
    extension: str
    content_type: str
    size_bytes: int = Field(gt=0)
    checksum: str


# 1. File is validated frst
class ValidatedDocument(BaseModel):
    metadata: DocumentMetadata
    content: bytes = Field(repr=False, exclude=True)


# 2. We do text extractn and out put is extractd document..
class TextBlock(BaseModel):
    text: str
    page_number: int | None = Field(default=None, ge=1)


class ExtractedDocument(BaseModel):
    metadata: DocumentMetadata
    blocks: list[TextBlock]
    page_count: int | None = Field(default=None, ge=1)


# 3. 3RD DTO is for text cleaniing.
class CleanedDocument(ExtractedDocument):
    pass


# 4. We need to make chunks next
class DocumentChunkData(BaseModel):
    chunk_index: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)
    content: str = Field(min_length=1)


class ChunkedDocument(BaseModel):
    metadata: DocumentMetadata
    chunks: list[DocumentChunkData] = Field(min_length=1)
    page_count: int | None = Field(default=None, ge=1)


# 5. After embedding we need a DTO from embedding service
class EmbeddedChunkData(DocumentChunkData):
    embedding: list[float] = Field(min_length=1)


class EmbeddedDocument(ChunkedDocument):
    chunks: list[EmbeddedChunkData] = Field(min_length=1)
    embedding_model: str


# 6. Db persistence
class PersistedDocument(BaseModel):
    document_id: UUID
    title: str
    filename: str
    content_type: str
    checksum: str
    file_size_bytes: int = Field(gt=0)
    chunk_count: int = Field(gt=0)
    page_count: int | None = Field(default=None, ge=1)
    embedding_model: str
    created_at: datetime
