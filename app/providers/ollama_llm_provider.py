import httpx
from ollama import AsyncClient, ResponseError
from pydantic import BaseModel

from app.core.config import get_settings
from app.core.exceptions import ProviderError, ProviderTimeoutError


class OllamaLLMProvider:
    def __init__(self, client: AsyncClient):
        self.client = client
        self.settings = get_settings()

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
    ) -> str:
        try:
            response = await self.client.chat(
                model=self.settings.ollama.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                format=response_model.model_json_schema(),
                stream=False,
                options={
                    "temperature": self.settings.rag.temperature,
                    "num_ctx": self.settings.rag.model_context_window,
                    "num_predict": self.settings.rag.max_output_tokens,
                },
            )

        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                "Ollama generation request timed out"
            ) from exc

        except ResponseError as exc:
            raise ProviderError(
                f"Ollama generation failed: {exc.status_code}"
            ) from exc

        except (ConnectionError, httpx.RequestError) as exc:
            raise ProviderError(
                "Unable to communicate with Ollama"
            ) from exc

        except ValueError as exc:
            raise ProviderError(
                "Invalid generation response from Ollama"
            ) from exc

        return response.message.content or ""