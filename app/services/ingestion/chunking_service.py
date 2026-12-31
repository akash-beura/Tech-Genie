import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.core.exceptions import InvalidDocumentError
from app.schemas.document import CleanedDocument, ChunkedDocument, DocumentChunkData

logger = logging.getLogger(__name__)


class ChunkingService:
    def __init__(self):
        self.settings = get_settings().ingestion
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
            keep_separator=True,
            strip_whitespace=False,
        )

    def chunk(self, document: CleanedDocument) -> ChunkedDocument:
        chunks: list[DocumentChunkData] = []

        for block in document.blocks:
            split_texts = self.splitter.split_text(block.text)

            for text in split_texts:
                if not text.strip():
                    continue

                chunks.append(
                    DocumentChunkData(
                        chunk_index=len(chunks),
                        page_number=block.page_number,
                        content=text,
                    )
                )

        if not chunks:
            raise InvalidDocumentError("Document contains no usable chunks")

        logger.info(
            "Generated %d chunks from %d text blocks for %s",
            len(chunks),
            len(document.blocks),
            document.metadata.filename,
        )

        return ChunkedDocument(
            metadata=document.metadata,
            chunks=chunks,
            page_count=document.page_count,
        )
