from app.core.config import get_settings
from app.schemas.context import ContextResult, ContextSource
from app.schemas.retrieval import RetrievedChunk
from app.services.context.token_budget_service import TokenBudgetService


class ContextFormattingService:
    def __init__(self, token_budget_service: TokenBudgetService):
        self.token_budget_service = token_budget_service
        self.settings = get_settings().rag

    def format_context(self, query: str, chunks: list[RetrievedChunk]) -> ContextResult:
        context_blocks: list[str] = []
        sources: list[ContextSource] = []
        total_tokens = 0

        for chunk in chunks:
            source_id = self._generate_source_id(len(sources) + 1)
            context_block = self._format_chunk(chunk, source_id)
            candidate_context = self._combine_blocks(context_blocks + [context_block])
            candidate_tokens = self.token_budget_service.count_tokens(candidate_context)

            if candidate_tokens > self.settings.context_max_tokens:
                continue

            context_blocks.append(context_block)

            sources.append(self._create_source(chunk, source_id))

            total_tokens = candidate_tokens

        return ContextResult(
            query=query,
            context=self._combine_blocks(context_blocks),
            sources=sources,
            total_tokens=total_tokens,
        )

    def _generate_source_id(self, index: int) -> str:
        return f"S{index}"

    def _format_chunk(self, chunk: RetrievedChunk, source_id: str) -> str:
        page = chunk.page_number if chunk.page_number is not None else "N/A"

        return (
            f"[{source_id}]\n"
            f"Page: {page}\n"
            f"Chunk: {chunk.chunk_index}\n\n"
            f"{chunk.content}"
        )

    def _create_source(self, chunk: RetrievedChunk, source_id: str) -> ContextSource:
        return ContextSource(
            source_id=source_id,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
        )

    def _combine_blocks(self, blocks: list[str]) -> str:
        return "\n\n---\n\n".join(blocks)
