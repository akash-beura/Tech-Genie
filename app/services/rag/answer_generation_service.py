import logging

from pydantic import ValidationError

from app.core.config import get_settings
from app.core.exceptions import ProviderError
from app.prompts.rag_prompt import SYSTEM_PROMPT, build_user_prompt
from app.providers.ollama_llm_provider import OllamaLLMProvider
from app.schemas.context import ContextResult
from app.schemas.rag import GeneratedAnswer


logger = logging.getLogger(__name__)


class AnswerGenerationService:
    def __init__(self, llm_provider: OllamaLLMProvider):
        self.llm_provider = llm_provider
        self.settings = get_settings().rag

    async def generate(self, context_result: ContextResult) -> GeneratedAnswer:
        
        if not context_result.sources or not context_result.context.strip():
            return GeneratedAnswer(
                answer="I don't have enough information to answer this question.",
                source_ids=[],
            )
        base_prompt = build_user_prompt(context_result=context_result)
        user_prompt = base_prompt
        max_attempts = self.settings.max_generation_retries + 1
        for attempt in range(1, max_attempts + 1):
            raw_response = await self.llm_provider.generate(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=GeneratedAnswer
            )

            try:
                return GeneratedAnswer.model_validate_json(raw_response)
            except ValidationError:
                logger.warning(
                    "Invalid structured LLM output (attempt %d/%d)",
                    attempt,
                    max_attempts,
                )

                user_prompt = (
                    f"{base_prompt}\n\n"
                    "Return only valid JSON matching the required schema."
                )
            
        raise ProviderError(
            "LLM Failed t o generate a valid structured answer.."
        )