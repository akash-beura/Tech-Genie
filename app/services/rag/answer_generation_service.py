import logging

from app.core.config import get_settings
from app.core.exceptions import ProviderError
from app.prompts.rag_prompt import SYSTEM_PROMPT, build_user_prompt
from app.providers.ollama_llm_provider import OllamaLLMProvider
from app.schemas.context import ContextResult, ContextSource
from app.schemas.rag import GeneratedAnswer, RagAnswerResponse

logger = logging.getLogger(__name__)


class AnswerGenerationService:
    def __init__(self, llm_provider: OllamaLLMProvider):
        self.llm_provider = llm_provider
        self.settings = get_settings().rag

    async def generate(
        self,
        context_result: ContextResult,
    ) -> RagAnswerResponse:

        if not context_result.sources or not context_result.context.strip():
            return self._insufficient_context_response()

        base_prompt = build_user_prompt(context_result)
        user_prompt = base_prompt
        max_attempts = self.settings.max_generation_retries + 1

        for attempt in range(1, max_attempts + 1):
            raw_response = await self.llm_provider.generate(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=GeneratedAnswer,
            )
            try:
                generated_answer = GeneratedAnswer.model_validate_json(raw_response)
                return self._build_response(generated_answer,context_result)
            except ValueError:
                logger.warning(
                    "Invalid answer or citations (attempt %d/%d)",
                    attempt,
                    max_attempts,
                )

                user_prompt = (
                    f"{base_prompt}\n\n"
                    "Return valid JSON using only the available source IDs."
                )
        raise ProviderError("LLM failed to generate a valid answer with citations")

    def _build_response(
        self,
        generated_answer: GeneratedAnswer,
        context_result: ContextResult) -> RagAnswerResponse:

        if not generated_answer.source_ids:
            return self._insufficient_context_response()

        sources = self._resolve_citations(
            source_ids=generated_answer.source_ids,
            context_sources=context_result.sources,
        )

        return RagAnswerResponse(
            answer=generated_answer.answer,
            sources=sources,
        )

    def _resolve_citations(
        self,
        source_ids: list[str],
        context_sources: list[ContextSource],
    ) -> list[ContextSource]:

        source_map = {source.source_id: source for source in context_sources}

        resolved_sources: list[ContextSource] = []

        for source_id in dict.fromkeys(source_ids):
            if source_id not in source_map:
                raise ValueError("Unknown citation source ID")

            resolved_sources.append(source_map[source_id])

        return resolved_sources

    def _insufficient_context_response(self) -> RagAnswerResponse:
        return RagAnswerResponse(
            answer="I don't have enough information to answer this question.",
            sources=[],
        )
