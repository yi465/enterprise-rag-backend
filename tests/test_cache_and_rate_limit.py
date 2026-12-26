"""缓存与限流的单元测试（缓存/Redis 用 fake，不依赖真实 Redis）。"""
import json
import uuid

from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from app.api import qa as qa_api
from app.config import settings
from app.main import app
from app.services import cache
from app.services import rate_limit as rl

client = TestClient(app)
USER_HEADERS = {"X-API-Key": settings.api_key}


def test_cache_key_stable_and_varies():
    k1 = cache.make_cache_key("retrieve", {"question": "a", "top_k": 5})
    k2 = cache.make_cache_key("retrieve", {"top_k": 5, "question": "a"})
    k3 = cache.make_cache_key("retrieve", {"question": "a", "top_k": 6})
    assert k1 == k2  # 参数顺序不影响 key
    assert k1 != k3  # 参数变了 key 就变
    assert k1.startswith("rag:cache:retrieve:")


def test_retrieve_uses_cache(monkeypatch):
    # 用内存 dict 冒充 Redis，验证“第二次直接走缓存、不再 embedding/检索”
    store: dict = {}
    monkeypatch.setattr(qa_api, "get_docs_version", lambda: 1)
    monkeypatch.setattr(qa_api, "get_json", lambda key: store.get(key))
    monkeypatch.setattr(
        qa_api,
        "set_json",
        lambda key, value: store.__setitem__(key, json.loads(json.dumps(value))),
    )
    calls = {"embed": 0}

    async def fake_embed(q):
        calls["embed"] += 1
        return [0.0] * 1024

    hit = {
        "chunk_id": 1,
        "document_id": "doc-1",
        "filename": "travel_policy.md",
        "chunk_index": 0,
        "content": "一线城市住宿标准 500 元。",
        "score": 0.88,
    }
    monkeypatch.setattr(qa_api, "embed_query_async", fake_embed)
    monkeypatch.setattr(qa_api, "search_chunks", lambda db, qvec, top_k, min_score: [hit])

    question = f"缓存测试-{uuid.uuid4().hex}"
    r1 = client.post("/api/v1/retrieve", json={"question": question}, headers=USER_HEADERS)
    assert r1.status_code == 200
    assert r1.json()["cached"] is False
    assert r1.json()["hits"] == [hit]

    r2 = client.post("/api/v1/retrieve", json={"question": question}, headers=USER_HEADERS)
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert r2.json()["hits"] == [hit]
    assert calls["embed"] == 1  # 第二次没有重新 embedding


def test_qa_degraded_not_cached(monkeypatch):
    # degraded 降级回答不缓存：第二次仍会重新调用问答函数
    store: dict = {}
    monkeypatch.setattr(qa_api, "get_docs_version", lambda: 1)
    monkeypatch.setattr(qa_api, "get_json", lambda key: store.get(key))
    monkeypatch.setattr(
        qa_api,
        "set_json",
        lambda key, value: store.__setitem__(key, json.loads(json.dumps(value))),
    )
    calls = {"n": 0}

    async def fake_answer(db, q, top_k=None, min_score=None):
        calls["n"] += 1
        return {
            "answer": "模型服务暂时不可用",
            "citations": [],
            "degraded": True,
            "reason": "llm_unavailable",
        }

    monkeypatch.setattr(qa_api, "answer_question_async", fake_answer)
    question = f"降级缓存测试-{uuid.uuid4().hex}"
    for _ in range(2):
        r = client.post("/api/v1/qa/ask", json={"question": question}, headers=USER_HEADERS)
        assert r.status_code == 200
        assert r.json()["cached"] is False
    assert calls["n"] == 2


class FakeRedis:
    def __init__(self):
        self.counts: dict[str, int] = {}
        self.data: dict[str, str] = {}

    def incr(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    def expire(self, key, seconds):
        return True

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, ex=None):
        self.data[key] = value
        return True


def test_rate_limit_429(monkeypatch):
    fake_redis = FakeRedis()
    monkeypatch.setattr(rl.cache, "get_client", lambda: fake_redis)
    temp_key = f"rate-test-{uuid.uuid4().hex}"
    monkeypatch.setattr(settings, "api_key", temp_key)
    monkeypatch.setattr(settings, "rate_limit_qa_per_minute", 2)
    async def fake_answer(db, q, top_k=None, min_score=None):
        return {
            "answer": "ok [1]",
            "citations": [],
            "degraded": False,
            "reason": "ok",
        }

    monkeypatch.setattr(qa_api, "answer_question_async", fake_answer)
    headers = {"X-API-Key": temp_key}
    question = f"限流测试-{uuid.uuid4().hex}"

    r1 = client.post("/api/v1/qa/ask", json={"question": question}, headers=headers)
    r2 = client.post("/api/v1/qa/ask", json={"question": question}, headers=headers)
    r3 = client.post("/api/v1/qa/ask", json={"question": question}, headers=headers)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers
    assert r1.headers.get("X-RateLimit-Limit") == "2"
    assert r2.headers.get("X-RateLimit-Remaining") == "0"
    assert r3.headers.get("X-RateLimit-Remaining") == "0"


def test_retrieve_no_cache_header_skips_cache(monkeypatch):
    # X-No-Cache: 1 → 不读缓存、不写缓存（用于冷路径压测/调试）
    monkeypatch.setattr(qa_api, "get_docs_version", lambda: 1)
    monkeypatch.setattr(qa_api, "get_json", lambda key: {"should_not_be_returned": True})
    monkeypatch.setattr(qa_api, "set_json", lambda key, value: None)

    async def fake_embed(q):
        return [0.0] * 1024

    hit = {
        "chunk_id": 1,
        "document_id": "doc-1",
        "filename": "travel_policy.md",
        "chunk_index": 0,
        "content": "500 元",
        "score": 0.9,
    }
    monkeypatch.setattr(qa_api, "embed_query_async", fake_embed)
    monkeypatch.setattr(qa_api, "search_chunks", lambda db, qvec, top_k, min_score: [hit])

    r = client.post(
        "/api/v1/retrieve",
        json={"question": f"no-cache-{uuid.uuid4().hex}"},
        headers={**USER_HEADERS, "X-No-Cache": "1"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["cached"] is False
    assert body["hits"] == [hit]
    assert "should_not_be_returned" not in body


def test_redis_circuit_breaker(monkeypatch):
    # Redis 第一次失败后进入 5 秒熔断期，后续调用不再尝试连 Redis（避免每个请求都等 DNS 超时）
    monkeypatch.setattr(cache, "_down_until", 0.0)
    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise RedisError("redis down")

    monkeypatch.setattr(cache, "get_client", boom)
    assert cache.get_json("x") is None
    assert cache.get_json("x") is None
    assert cache.get_docs_version() == 0
    assert calls["n"] == 1  # 第二次起被熔断跳过
