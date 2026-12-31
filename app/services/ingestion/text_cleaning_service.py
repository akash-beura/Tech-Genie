import logging
import re
import unicodedata

from app.core.exceptions import InvalidDocumentError
from app.schemas.document import ExtractedDocument, CleanedDocument, TextBlock

logger = logging.getLogger(__name__)


class TextCleaningService:
    def clean(self, document: ExtractedDocument) -> CleanedDocument:
        cleaned_blocks: list[TextBlock] = []
        for block in document.blocks:
            cleaned_text = self._clean_text(block.text)
            if not cleaned_text.strip():
                continue

            cleaned_blocks.append(
                TextBlock(text=cleaned_text, page_number=block.page_number)
            )

        if not cleaned_blocks:
            raise InvalidDocumentError(
                "Document contains no usable text after cleaning"
            )

        logger.info(
            "Cleaned %d text blocks into %d blocks for %s",
            len(document.blocks),
            len(cleaned_blocks),
            document.metadata.filename,
        )

        return CleanedDocument(
            metadata=document.metadata,
            blocks=cleaned_blocks,
            page_count=document.page_count,
        )

    def _clean_text(self, text: str) -> str:
        text = self._normalize_unicode(text)
        text = self._normalize_line_endings(text)
        text = self._remove_control_characters(text)
        text = self._normalize_whitespace(text)
        text = self._normalize_blank_lines(text)

        return text.strip("\n")

    def _normalize_unicode(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        return text.replace("\u00a0", " ")

    def _normalize_line_endings(self, text: str) -> str:
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def _remove_control_characters(self, text: str) -> str:
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

        return text.replace("\u200b", "").replace("\ufeff", "")

    def _normalize_whitespace(self, text: str) -> str:
        return "\n".join(line.rstrip(" \t") for line in text.split("\n"))

    def _normalize_blank_lines(self, text: str) -> str:
        return re.sub(r"\n{3,}", "\n\n", text)
