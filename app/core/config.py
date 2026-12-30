from functools import lru_cache
from pathlib import Path
from typing import Literal, Self
from sqlalchemy.engine import URL

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    HttpUrl,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]

class ConfigModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_default=True
    )

class AppSettings(ConfigModel):
    name: str = "Tech-Genie"
    version: str = "0.1.0"

    environment: Literal[
        "local", "dev", "test", "prod"
    ] = "local"

    debug: bool = False

    log_level: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    ] = "INFO"

    
class DatabaseSettings(ConfigModel):
    host: str = "localhost"
    port: int = Field(default=5432, ge=1, le=65535)

    name: str = "tech_genie"
    username: str = "postgres"
    password: SecretStr

    pool_size: int = Field(default=5, gt=0)
    max_overflow: int = Field(default=10, ge=0)
    pool_timeout: int = Field(default=30, gt=0)

    echo: bool = False

    @property
    def url(self) -> URL:
        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.username,
            password=self.password.get_secret_value(),
            host=self.host,
            port=self.port,
            database=self.name,
        )

class OllamaSettings(ConfigModel):
    base_url: HttpUrl = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b"
    embedding_model: str = "nomic-embed-text"

    embedding_dimension: int = Field(
        default=768,
        gt=0,
    )
    timeout_seconds: float = Field(
        default=120.0,
        gt=0,
    )
    embedding_batch_size: int = Field(
        default=32,
        gt=0,
    )


class IngestionSettings(ConfigModel):
    storage_dir: Path = BASE_DIR / "storage"

    max_file_size_mb: int = Field(
        default=20,
        gt=0,
    )

    allowed_extensions: tuple[str, ...] = (
        ".pdf",
        ".docx",
        ".txt",
    )

    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    @model_validator(mode="after")
    def validate_chunking(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size"
            )

        return self
    
class RetrievalSettings(ConfigModel):
    dense_top_k: int = Field(default=20, gt=0)
    sparse_top_k: int = Field(default=20, gt=0)

    similarity_threshold: float = Field(
        default=0.3,
        ge=-1.0,
        le=1.0,
    )

    rrf_k: int = Field(default=60, gt=0)
    hybrid_top_k: int = Field(default=20, gt=0)

    reranking_enabled: bool = True

    reranker_model: str = (
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    reranker_batch_size: int = Field(default=16, gt=0)
    rerank_top_k: int = Field(default=5, gt=0)

    @model_validator(mode="after")
    def validate_retrieval(self) -> Self:
        if self.rerank_top_k > self.hybrid_top_k:
            raise ValueError(
                "rerank_top_k cannot exceed hybrid_top_k"
            )

        return self
    
class RagSettings(ConfigModel):
    context_max_tokens: int = Field(
        default=4096,
        gt=0,
    )

    model_context_window: int = Field(
        default=8192,
        gt=0,
    )

    max_output_tokens: int = Field(
        default=1024,
        gt=0,
    )

    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
    )

    deduplication_threshold: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
    )

    max_generation_retries: int = Field(
        default=2,
        ge=0,
    )

    @model_validator(mode="after")
    def validate_token_budget(self) -> Self:
        if (
            self.context_max_tokens + self.max_output_tokens
            >= self.model_context_window
        ):
            raise ValueError(
                "Insufficient token budget for prompt and question"
            )

        return self
    
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    app: AppSettings = Field(
        default_factory=AppSettings
    )

    database: DatabaseSettings

    ollama: OllamaSettings = Field(
        default_factory=OllamaSettings
    )

    ingestion: IngestionSettings = Field(
        default_factory=IngestionSettings
    )

    retrieval: RetrievalSettings = Field(
        default_factory=RetrievalSettings
    )

    rag: RagSettings = Field(
        default_factory=RagSettings
    )

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()