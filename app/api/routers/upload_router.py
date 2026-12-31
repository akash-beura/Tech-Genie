from html import escape
from pathlib import Path
from string import Template

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app.core.config import get_settings
from app.services.ingestion.file_validation_service import FileService

router = APIRouter()
template_path = Path(__file__).resolve().parents[2] / "templates" / "upload.html"
upload_template = Template(template_path.read_text(encoding="utf-8"))


@router.get("/upload", response_class=HTMLResponse, include_in_schema=False)
async def upload_page(request: Request) -> HTMLResponse:
    settings = get_settings().ingestion
    extensions = [
        extension
        for extension in settings.allowed_extensions
        if extension in FileService.MIME_TYPES
    ]
    return HTMLResponse(
        upload_template.substitute(
            upload_action=escape(request.url_for("ingest_document").path),
            extensions=escape(",".join(extensions)),
            formats=escape(
                " / ".join(extension[1:].upper() for extension in extensions)
            ),
            max_mb=settings.max_file_size_mb,
        )
    )
