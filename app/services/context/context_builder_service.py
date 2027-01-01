import logging

from app.schemas.context import ContextResult
from app.schemas.retrieval import RetrievalResult
from app.services.context.deduplication_service import (
    DeduplicationService,
)
from app.services.context.token_budget_service import (
    TokenBudgetService,
)
from app.services.context.context_formatting_service import (
    ContextFormattingService,
)

logger = logging.getLogger(__name__)


class ContextBuilderService:

    def __init__(
        self,
        deduplication_service: DeduplicationService,
        token_budget_service: TokenBudgetService,
        context_formatting_service: ContextFormattingService,
    ):
        self.deduplication_service = deduplication_service
        self.token_budget_service = token_budget_service
        self.context_formatting_service = context_formatting_service

    async def build(self,retrieval_result: RetrievalResult) -> ContextResult:
        #1. Deduplicate results semantically.
        deduplicated_chunks = await self.deduplication_service.deduplicate(
                retrieval_result.chunks
        )
        
        #2. Exclude token overflowed tokens
        selected_chunks = self.token_budget_service.select_chunks(deduplicated_chunks)

        #3. Build Context
        context_result = (
            self.context_formatting_service.format_context(
                query=retrieval_result.query,
                chunks=selected_chunks,
            )
        )
        return context_result