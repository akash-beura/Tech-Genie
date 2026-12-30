from typing import Literal
from pydantic import BaseModel

class HealthResponse(BaseModel):
    status: Literal["UP"] = "UP"
    application: str
    version: str
