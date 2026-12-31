import logging
from io import BytesIO
from threading import Lock

import pymupdf
from docx import Document
from starlette.concurrency import run_in_threadpool

from app.core.exceptions import InvalidDocumentError
from app.schemas.document import ExtractedDocument, TextBlock, ValidatedDocument

_pdf_lock = Lock()
logger = logging.getLogger(__name__)


class TextExtractionService:
    async def extract(self, document: ValidatedDocument) -> ExtractedDocument:
        return await run_in_threadpool(self._extract, document)

    def _extract(self, document: ValidatedDocument) -> ExtractedDocument:
        match document.metadata.extension:
            case ".pdf":
                extracted = self._extract_pdf(document)
            case ".docx":
                extracted = self._extract_docx(document)
            case ".txt":
                extracted = self._extract_txt(document)
            case _:
                raise InvalidDocumentError("Unsupported document format")

        if not any(block.text.strip() for block in extracted.blocks):
            raise InvalidDocumentError("Document contains no extractable text")

        logger.info(
            "Extracted %d text blocks from %s",
            len(extracted.blocks),
            document.metadata.filename,
        )
        return extracted

    def _extract_pdf(self, document: ValidatedDocument) -> ExtractedDocument:
        blocks: list[TextBlock] = []
        try:
            with _pdf_lock:
                with pymupdf.open(
                    stream=document.content,
                    filetype="pdf",
                ) as pdf:
                    if pdf.needs_pass:
                        raise InvalidDocumentError(
                            "Password-protected PDFs are not supported"
                        )
                    page_count = pdf.page_count
                    for page_number, page in enumerate(pdf, start=1):
                        text = page.get_text("text", sort=True)
                        if text.strip():
                            blocks.append(TextBlock(text=text, page_number=page_number))
        except InvalidDocumentError:
            raise
        except Exception as exc:
            raise InvalidDocumentError("Failed to extract text from PDF") from exc

        return ExtractedDocument(
            metadata=document.metadata,
            blocks=blocks,
            page_count=page_count or None,
        )

    def _extract_docx(self, document: ValidatedDocument) -> ExtractedDocument:
        try:
            docx = Document(BytesIO(document.content))
            paragraphs = [
                paragraph.text
                for paragraph in docx.paragraphs
                if paragraph.text.strip()
            ]
            text = "\n\n".join(paragraphs)
        except Exception as exc:
            raise InvalidDocumentError("Failed to extract text from DOCX") from exc

        return ExtractedDocument(
            metadata=document.metadata,
            blocks=[TextBlock(text=text)],
        )

    def _extract_txt(self, document: ValidatedDocument) -> ExtractedDocument:
        try:
            text = document.content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InvalidDocumentError("Failed to decode text document") from exc

        return ExtractedDocument(
            metadata=document.metadata,
            blocks=[TextBlock(text=text)],
        )
