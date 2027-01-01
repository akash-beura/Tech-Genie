from html import escape
from pathlib import Path
from string import Template

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app.api.dependencies import RagServiceDep
from app.schemas.rag import RagAnswerResponse
from app.schemas.retrieval import RetrievalRequest

router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)

template_path = Path(__file__).resolve().parents[2] / "templates" / "rag.html"
rag_template = Template(template_path.read_text(encoding="utf-8"))


@router.get("", response_class=HTMLResponse, include_in_schema=False)
async def rag_page(request: Request) -> HTMLResponse:
    return HTMLResponse(
        rag_template.substitute(
            answer_action=escape(request.url_for("answer").path),
            upload_url=escape(request.url_for("upload_page").path),
        )
    )


@router.post("/answer", response_model=RagAnswerResponse)
async def answer(
    request: RetrievalRequest,
    rag_service: RagServiceDep,
) -> RagAnswerResponse:
    return await rag_service.answer(request)
