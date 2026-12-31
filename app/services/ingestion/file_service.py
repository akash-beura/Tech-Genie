import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from fastapi import UploadFile

from app.core.config import get_settings
from app.core.exceptions import InvalidDocumentError
from app.schemas.document import ValidatedDocument


"""
This would be thge flow for this servie

UploadFile
    │
    ▼
FileService.validate()
    │
    ├── Extension validation
    ├── Size validation
    ├── MIME type validation
    ├── Signature validation
    └── SHA-256 generation
    │
    ▼
ValidatedDocument
"""

class FileService:
    MIME_TYPES = {
        ".pdf": "application/pdf",
        ".docx": (
            "application/vnd.openxmlformats-"
            "officedocument.wordprocessingml.document"
        ),
        ".txt": "text/plain",
    }

    def __init__(self):
        self.settings = get_settings().ingestion

    async def validate(self,file: UploadFile) -> ValidatedDocument:

        filename = Path(file.filename or "").name
        extension = Path(filename).suffix.lower()

        self._validate_extension(extension)

        max_size = (
            self.settings.max_file_size_mb * 1024 * 1024
        )

        content = await file.read(max_size + 1)

        self._validate_size(content, max_size)
        self._validate_content_type(
            extension,
            file.content_type,
        )
        self._validate_signature(extension, content)

        return ValidatedDocument(
            filename=filename,
            extension=extension,
            content_type=self.MIME_TYPES[extension],
            size_bytes=len(content),
            checksum=hashlib.sha256(content).hexdigest(),
            content=content,
        )
    
    def _validate_extension(
        self,
        extension: str,
    ) -> None:
        if (
            extension not in self.settings.allowed_extensions
            or extension not in self.MIME_TYPES
        ):
            raise InvalidDocumentError(
                f"Unsupported file extension: {extension}"
            )

    def _validate_size(
        self,
        content: bytes,
        max_size: int,
    ) -> None:

        if not content:
            raise InvalidDocumentError(
                "Uploaded document is empty"
            )

        if len(content) > max_size:
            raise InvalidDocumentError(
                "Document exceeds the maximum allowed size"
            )
        
    def _validate_content_type(
        self,
        extension: str,
        content_type: str | None,
    ) -> None:

        expected = self.MIME_TYPES[extension]

        if content_type not in (
            expected,
            "application/octet-stream",
        ):
            raise InvalidDocumentError(
                "File content type does not match its extension"
            )
        
    def _validate_signature(
        self,
        extension: str,
        content: bytes,
    ) -> None:

        if extension == ".pdf":
            if not content.startswith(b"%PDF-"):
                raise InvalidDocumentError(
                    "Invalid PDF document"
                )

        elif extension == ".docx":
            try:
                with ZipFile(BytesIO(content)) as archive:
                    if "word/document.xml" not in archive.namelist():
                        raise InvalidDocumentError(
                            "Invalid DOCX document"
                        )

            except BadZipFile as exc:
                raise InvalidDocumentError(
                    "Invalid DOCX archive"
                ) from exc

        elif extension == ".txt":
            try:
                content.decode("utf-8-sig")

                if b"\x00" in content:
                    raise InvalidDocumentError(
                        "Invalid text document"
                    )

            except UnicodeDecodeError as exc:
                raise InvalidDocumentError(
                    "Text document must use UTF-8 encoding"
                ) from exc