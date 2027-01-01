from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import AsyncSessionFactory
from app.providers.ollama_embedding_provider import OllamaEmbeddingProvider
from app.providers.reranking_provider import RerankerProvider
from app.repositories.document_chunk_repository import DocumentChunkRepository
from app.services.context.context_builder_service import ContextBuilderService
from app.services.context.context_formatting_service import ContextFormattingService
from app.services.context.deduplication_service import DeduplicationService
from app.services.context.token_budget_service import TokenBudgetService
from app.services.ingestion.ingestion_service import DocumentIngestionService
from app.services.retrieval.hybrid_search_service import HybridSearchService
from app.services.retrieval.keyword_search_service import KeywordSearchService
from app.services.retrieval.query_embedding_service import QueryEmbeddingService
from app.services.retrieval.reranking_service import RerankingService
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.vector_search_service import VectorSearchService
from app.providers.ollama_llm_provider import OllamaLLMProvider
from app.services.rag.answer_generation_service import AnswerGenerationService
from app.services.rag.rag_service import RagService

async def get_db_session() -> AsyncIterator[AsyncSession]:
    async with AsyncSessionFactory() as session:
        yield session


DbSession = Annotated[AsyncSession, Depends(get_db_session)]


def get_embedding_provider(request: Request) -> OllamaEmbeddingProvider:
    return request.app.state.embedding_provider


EmbeddingProvider = Annotated[OllamaEmbeddingProvider, Depends(get_embedding_provider)]


def get_ingestion_service(
    session: DbSession, embedding_provider: EmbeddingProvider
) -> DocumentIngestionService:
    return DocumentIngestionService(
        session=session,
        embedding_provider=embedding_provider,
    )


IngestionService = Annotated[DocumentIngestionService, Depends(get_ingestion_service)]


def get_reranker_provider(request: Request) -> RerankerProvider | None:
    return request.app.state.reranker_provider


RerankingProvider = Annotated[RerankerProvider | None, Depends(get_reranker_provider)]


def get_retrieval_service(
    session: DbSession,
    embedding_provider: EmbeddingProvider,
    reranker_provider: RerankingProvider,
) -> RetrievalService:
    repository = DocumentChunkRepository(session)

    return RetrievalService(
        query_embedding_service=QueryEmbeddingService(embedding_provider),
        vector_search_service=VectorSearchService(repository),
        keyword_search_service=KeywordSearchService(repository),
        hybrid_search_service=HybridSearchService(),
        reranking_service=RerankingService(reranker_provider),
    )


RetrievalServiceDep = Annotated[RetrievalService, Depends(get_retrieval_service)]


def get_context_builder_service(session: DbSession) -> ContextBuilderService:
    repository = DocumentChunkRepository(session)

    token_budget_service = TokenBudgetService()

    return ContextBuilderService(
        deduplication_service=DeduplicationService(repository),
        token_budget_service=token_budget_service,
        context_formatting_service=ContextFormattingService(token_budget_service),
    )


ContextBuilderServiceDep = Annotated[
    ContextBuilderService, Depends(get_context_builder_service)
]

def get_llm_provider(request: Request) -> OllamaLLMProvider:
    return request.app.state.llm_provider


LLMProvider = Annotated[
    OllamaLLMProvider,
    Depends(get_llm_provider),
]

def get_answer_generation_service(
    llm_provider: LLMProvider,
) -> AnswerGenerationService:
    return AnswerGenerationService(llm_provider)


AnswerGenerationServiceDep = Annotated[
    AnswerGenerationService,
    Depends(get_answer_generation_service),
]

def get_rag_service(
    retrieval_service: RetrievalServiceDep,
    context_builder_service: ContextBuilderServiceDep,
    answer_generation_service: AnswerGenerationServiceDep,
) -> RagService:

    return RagService(
        retrieval_service=retrieval_service,
        context_builder_service=context_builder_service,
        answer_generation_service=answer_generation_service,
    )

RagServiceDep = Annotated[
    RagService,
    Depends(get_rag_service),
]