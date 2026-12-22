"""调用向量模型（Embedding）把文本变成数字向量。"""
from functools import lru_cache

from openai import OpenAI

from app.config import settings


@lru_cache
def _get_client() -> OpenAI:
    if not settings.embedding_api_key:
        raise RuntimeError("EMBEDDING_API_KEY 未配置，请在 .env 中填写")
    return OpenAI(
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        timeout=30,
        max_retries=2,
    )


def embed_texts(texts: list[str], batch_size: int = 10) -> list[list[float]]:
    """多段文本一起向量化，按批调用（避免一次请求太多）。"""
    if not texts:
        return []
    client = _get_client()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=settings.embedding_model, input=batch)
        data = sorted(resp.data, key=lambda d: d.index)
        vectors.extend(d.embedding for d in data)
    return vectors


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
