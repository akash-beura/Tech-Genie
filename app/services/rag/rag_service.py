from app.schemas.rag import RagAnswerResponse
from app.schemas.retrieval import RetrievalRequest
from app.services.context.context_builder_service import ContextBuilderService
from app.services.rag.answer_generation_service import AnswerGenerationService
from app.services.retrieval.retrieval_service import RetrievalService


class RagService:
    def __init__(
        self,
        retrieval_service: RetrievalService,
        context_builder_service: ContextBuilderService,
        answer_generation_service: AnswerGenerationService,
    ):
        self.retrieval_service = retrieval_service
        self.context_builder_service = context_builder_service
        self.answer_generation_service = answer_generation_service

    async def answer(
        self,
        request: RetrievalRequest,
    ) -> RagAnswerResponse:

        retrieval_result = await self.retrieval_service.retrieve(request)

        context_result = await self.context_builder_service.build(
            retrieval_result
        )

        return await self.answer_generation_service.generate(
            context_result
        )