import asyncio
import math
import logging

from sentence_transformers import CrossEncoder

from app.core.config import get_settings
from app.core.exceptions import ProviderError
logger = logging.getLogger(__name__)


class RerankerProvider:

    def __init__(self, model: CrossEncoder):
        self.model = model
        self.settings = get_settings().retrieval
        self._lock = asyncio.Lock()

    async def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        
        try:
            async with self._lock:
                predictions = await asyncio.to_thread(
                    self.model.predict,
                    pairs,
                    batch_size=self.settings.reranker_batch_size,
                    show_progress_bar=False,
                )

                scores = [float(score) for score in predictions]
        except Exception as exc:
            raise ProviderError("Cross encoder failed..") from exc
        self._validate_scores(pairs, scores)
        return scores
        
    def _validate_scores(self, pairs: list[tuple[str, str]], scores: list[float]) -> None:
        if len(pairs) != len(scores):
            raise ProviderError(
                "Reranking score count does not "
                "match input count"
            )

        if not all(math.isfinite(score) for score in scores):
            raise ProviderError(
                "Non-finite reranking score received"
            )
