from pydantic import BaseModel, ConfigDict, Field
from app.schemas.context import ContextSource

class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )
    answer: str = Field(min_length=1)
    source_ids: list[str]

class RagAnswerResponse(BaseModel):
    answer: str = Field(min_length=1)
    sources: list[ContextSource]