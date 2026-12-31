import logging

from app.core.config import get_settings
from app.providers.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)
from app.schemas.document import (
    ChunkedDocument,
    EmbeddedChunkData,
    EmbeddedDocument,
)

logger = logging.getLogger(__name__)

class EmbeddingService:
    def __init__(
        self,
        provider: OllamaEmbeddingProvider,
    ):
        self.provider = provider
        self.settings = get_settings().ollama

    
    async def embed(self, document: ChunkedDocument) -> EmbeddedDocument:
        embedded_chunks: list[EmbeddedChunkData] = []
        batch_size = self.settings.embedding_batch_size

        for start in range(0, len(document.chunks), batch_size):
            batch = document.chunks[start:start+batch_size]
            texts = [chunk.content for chunk in batch]
            embeddings = await self.provider.embed(texts)

            for chunk, embedding in zip(batch, embeddings, strict=True):
                embedded_chunks.append(
                    EmbeddedChunkData(
                        **chunk.model_dump(),
                        embedding=embedding
                    )
                )
        
        logger.info(
            "Generated %d embeddings for %s using %s",
            len(embedded_chunks),
            document.filename,
            self.settings.embedding_model,
        )

        return EmbeddedDocument(
            filename=document.filename,
            chunks=embedded_chunks,
            page_count=document.page_count,
            embedding_model=self.settings.embedding_model
        )