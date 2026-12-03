import asyncio

from redis.exceptions import RedisError

from src.cache import ResponseCache
from src.rag import RAGPipeline


class RAGService:

    def __init__(self):

        self.pipeline = RAGPipeline()
        self.cache = ResponseCache()

        self.semaphore = asyncio.Semaphore(1)

    async def ask(self, question, source=None):

        key = self.cache.make_key(
            question=question,
            scope="local-single-user",
            source=source,
            index_version="v1",
            pipeline_version="v1"
        )

        try:
            cached = await asyncio.to_thread(
                self.cache.get, key
            )

            if cached is not None:

                return {
                    **cached,
                    "cache_hit":True
                }

        except RedisError:
            pass

        async with self.semaphore:

            result = await asyncio.to_thread(
                self.pipeline.ask,
                question,
                source
            )

        if result.get("status") == "ok":

            try:
                await asyncio.to_thread(
                    self.cache.set,
                    key,
                    result
                )

            except RedisError:
                pass

        return {
            **result,
            "cache_hit": False
        }