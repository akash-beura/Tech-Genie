from pydantic import Field, BaseModel

class ValidatedDocument(BaseModel):
    filename: str
    extension: str
    content_type: str
    size_bytes: int = Field(gt=0)
    checksum: str
    content: bytes = Field(repr=False, exclude=True)