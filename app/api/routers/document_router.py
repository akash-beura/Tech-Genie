from typing import Annotated

from fastapi import APIRouter, File, UploadFile, status

from app.api.dependencies import IngestionService
from app.schemas.document import PersistedDocument


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

@router.post("", response_model=PersistedDocument, status_code=status.HTTP_201_CREATED)
async def ingest_document(file: Annotated[UploadFile, File()],
                          ingestion_service: IngestionService) -> PersistedDocument:
    return await ingestion_service.ingest(file)