from pathlib import Path
from uuid import uuid4

from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings
from app.schemas.document import ValidatedDocument


class FileStorageService:

    def __init__(self):
        self.settings = get_settings().ingestion

    async def save(self, document: ValidatedDocument) -> Path:
        return await run_in_threadpool(self._save, document)

    def _save(self, document: ValidatedDocument) -> Path:

        storage_dir = self.settings.storage_dir

        file_path = storage_dir / document.metadata.checksum
        temp_path = storage_dir / f"{uuid4()}.tmp"

        try:
            temp_path.write_bytes(document.content)
            temp_path.replace(file_path)
        finally:
            temp_path.unlink(missing_ok=True)

        return file_path