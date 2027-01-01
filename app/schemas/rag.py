from pydantic import BaseModel, ConfigDict, Field

class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )
    answer: str = Field(min_length=1)
    source_ids: list[str]