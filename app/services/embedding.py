"""调用向量模型（Embedding）把文本变成数字向量。"""
import asyncio
import threading
from functools import lru_cache

from openai import AsyncOpenAI, OpenAI

from app.config import settings
from app.services.timing import measure

# 每个 worker 进程最多同时发 16 个 embedding 请求，保护上游 API 不被瞬间打爆
_EMBED_SEM = threading.BoundedSemaphore(max(1, settings.max_concurrent_embedding))
# 异步客户端/信号量按事件循环缓存（uvicorn 一个 worker 一个 loop；测试里每个 TestClient 可能有自己的 loop）
_async_state: dict[int, tuple[AsyncOpenAI, asyncio.Semaphore]] = {}


def _check_key() -> None:
    if not settings.embedding_api_key:
        raise RuntimeError("EMBEDDING_API_KEY 未配置，请在 .env 中填写")


@lru_cache
def _get_client() -> OpenAI:
    _check_key()
    return OpenAI(
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        timeout=30,
        max_retries=2,
    )


def _get_async_state() -> tuple[AsyncOpenAI, asyncio.Semaphore]:
    loop = asyncio.get_running_loop()
    key = id(loop)
    state = _async_state.get(key)
    if state is None:
        _check_key()
        client = AsyncOpenAI(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            timeout=30,
            max_retries=2,
        )
        state = (client, asyncio.Semaphore(max(1, settings.max_concurrent_embedding)))
        _async_state[key] = state
    return state


def embed_texts(texts: list[str], batch_size: int = 10) -> list[list[float]]:
    """同步版：多段文本一起向量化，按批调用（避免一次请求太多）。"""
    if not texts:
        return []
    with measure("embed_ms"):
        client = _get_client()
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            with _EMBED_SEM:
                resp = client.embeddings.create(model=settings.embedding_model, input=batch)
            data = sorted(resp.data, key=lambda d: d.index)
            vectors.extend(d.embedding for d in data)
    return vectors


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


async def embed_texts_async(texts: list[str], batch_size: int = 10) -> list[list[float]]:
    """异步版：await 时不阻塞事件循环，适合 async 路由里高并发调用。"""
    if not texts:
        return []
    with measure("embed_ms"):
        client, sem = _get_async_state()
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            async with sem:
                resp = await client.embeddings.create(model=settings.embedding_model, input=batch)
            data = sorted(resp.data, key=lambda d: d.index)
            vectors.extend(d.embedding for d in data)
    return vectors


async def embed_query_async(text: str) -> list[float]:
    return (await embed_texts_async([text]))[0]
