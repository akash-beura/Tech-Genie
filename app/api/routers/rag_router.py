from fastapi import APIRouter

from app.api.dependencies import RagServiceDep
from app.schemas.rag import RagAnswerResponse
from app.schemas.retrieval import RetrievalRequest


router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)

@router.post("/answer", response_model=RagAnswerResponse)
async def answer(
    request: RetrievalRequest,
    rag_service: RagServiceDep,
) -> RagAnswerResponse:
    return await rag_service.answer(request)