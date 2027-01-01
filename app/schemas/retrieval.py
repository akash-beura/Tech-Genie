from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field

class RetrievalRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=2000)
    document_ids: list[UUID] | None = None

class EmbeddedQuery(RetrievalRequest):
    embedding: list[float] = Field(min_length=1, repr=False)

class RetrievedChunk(BaseModel):
    chunk_id: UUID
    document_id: UUID

    chunk_index: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)
    content: str = Field(min_length=1)
    similarity_score: float | None = None #Vector Search Score
    keyword_score: float | None = None #Keyword Search Score
    rrf_score: float | None = None #RRF Score after merging..
    rerank_score: float | None = None #Reranking score after RRF

class RetrievalResult(BaseModel):
    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)