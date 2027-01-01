import tiktoken
import logging

from app.core.config import get_settings
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

class TokenBudgetService:

    def __init__(self):
        self.settings = get_settings().rag
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode_ordinary(text))

    def select_chunks(self,chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        selected_chunks: list[RetrievedChunk] = []
        used_tokens = 0
        for chunk in chunks:
            chunk_tokens = self._estimate_chunk_tokens(chunk)
            if not self._fits_budget(used_tokens, chunk_tokens):
                continue
            selected_chunks.append(chunk)
            used_tokens += chunk_tokens
        return selected_chunks
    
    def _estimate_chunk_tokens(self, chunk: RetrievedChunk) -> int:
        content_tokens = self.count_tokens(chunk.content)
        formatting_overhead = 32
        return content_tokens + formatting_overhead
    
    def _fits_budget(self, used_tokens: int, chunk_tokens: int) -> bool:
        return (used_tokens + chunk_tokens) <= self.settings.context_max_tokens