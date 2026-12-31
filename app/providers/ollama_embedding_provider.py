import math

import httpx
from ollama import AsyncClient, ResponseError

from app.core.config import get_settings
from app.core.exceptions import ProviderError, ProviderTimeoutError


class OllamaEmbeddingProvider:
    def __init__(self, client: AsyncClient):
        self.client = client
        self.settings = get_settings().ollama

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        try:
            response = await self.client.embed(
                model=self.settings.embedding_model,
                input=texts,
                truncate=False,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("Ollama embedding request timed out") from exc
        except ResponseError as exc:
            raise ProviderError(f"Ollama embedding failed: {exc.status_code}") from exc
        except (ConnectionError, httpx.RequestError) as exc:
            raise ProviderError("Unable to communicate with Ollama") from exc
        except ValueError as exc:
            raise ProviderError("Invalid embedding response from Ollama") from exc

        embeddings = response.embeddings

        self._validate_embeddings(texts, embeddings)

        return embeddings

    def _validate_embeddings(self, texts: list[str], embeddings: list[list[float]]) -> None:
        if len(texts) != len(embeddings):
            raise ProviderError("Embedding count does not match input count")

        for index, embedding in enumerate(embeddings):
            if len(embedding) != self.settings.embedding_dimension:
                raise ProviderError(f"Invalid embedding dimension at index {index}")

            if not all(math.isfinite(v) for v in embedding):
                raise ProviderError(f"Non-finite embedding at index {index}")

            if not any(embedding):
                raise ProviderError(f"Zero embedding vector at index {index}")
