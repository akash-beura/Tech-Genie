from pydantic import Field, BaseModel

class ValidatedDocument(BaseModel):
    filename: str
    extension: str
    content_type: str
    size_bytes: int = Field(gt=0)
    checksum: str
    content: bytes = Field(repr=False, exclude=True)


class TextBlock(BaseModel):
    text: str
    page_number: int | None = Field(default=None, ge=1)

class ExtractedDocument(BaseModel):
    filename: str
    blocks: list[TextBlock]
    page_count: int | None = Field(default=None, ge=1)