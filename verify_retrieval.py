import asyncio

from fastapi import Request

from app.main import app
from app.db.session import AsyncSessionFactory
from app.api.dependencies import (
    get_retrieval_service,
    get_embedding_provider,
    get_reranker_provider,
)
from app.schemas.retrieval import RetrievalRequest


async def main():

    async with app.router.lifespan_context(app):

        async with AsyncSessionFactory() as session:

            request = Request({
                "type": "http",
                "app": app,
                "headers": [],
            })

            retrieval_service = get_retrieval_service(
                session=session,
                embedding_provider=get_embedding_provider(
                    request
                ),
                reranker_provider=get_reranker_provider(
                    request
                ),
            )

            result = await retrieval_service.retrieve(
                RetrievalRequest(
                    query="How does Kafka consumer rebalancing work?"
                )
            )

            print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())