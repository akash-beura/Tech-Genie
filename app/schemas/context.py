from uuid import UUID
from pydantic import BaseModel, Field

class ContextSource(BaseModel):
    source_id: str = Field(min_length=1)
    chunk_id: UUID
    document_id: UUID
    chunk_index: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)


class ContextResult(BaseModel):
    query: str = Field(min_length=1)
    context: str = ""
    sources: list[ContextSource] = Field(default_factory=list)
    total_tokens: int = Field(default=0, ge=0)