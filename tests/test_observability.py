"""可观测性测试：请求 ID、阶段耗时收集、/retrieve 返回 Server-Timing。"""
import asyncio
import time
import uuid

from fastapi.testclient import TestClient

from app.api import qa as qa_api
from app.config import settings
from app.main import app
from app.services import timing

client = TestClient(app)
HEADERS = {"X-API-Key": settings.api_key}


def test_request_id_header():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.headers.get("X-Request-ID")


def test_measure_collects_stage():
    d = timing.start_timings()
    with timing.measure("embed_ms"):
        time.sleep(0.01)
    with timing.measure("search_ms"):
        time.sleep(0.01)
    assert d["embed_ms"] >= 5
    assert d["search_ms"] >= 5
    assert d["llm_ms"] == 0


def test_retrieve_has_server_timing(monkeypatch):
    # 验证 sync 路由在线程池里累加的耗时也能回到 middleware 的响应头中
    monkeypatch.setattr(qa_api, "get_docs_version", lambda: 1)
    monkeypatch.setattr(qa_api, "get_json", lambda key: None)
    monkeypatch.setattr(qa_api, "set_json", lambda key, value: None)

    async def fake_embed(q):
        with timing.measure("embed_ms"):
            await asyncio.sleep(0.01)
        return [0.0] * 1024

    def fake_search(db, qvec, top_k, min_score):
        with timing.measure("search_ms"):
            time.sleep(0.01)
        return []

    monkeypatch.setattr(qa_api, "embed_query_async", fake_embed)
    monkeypatch.setattr(qa_api, "search_chunks", fake_search)

    r = client.post(
        "/api/v1/retrieve",
        json={"question": f"timing-{uuid.uuid4().hex}"},
        headers=HEADERS,
    )
    assert r.status_code == 200
    server_timing = r.headers.get("Server-Timing", "")
    assert "embed;dur=" in server_timing
    assert "search;dur=" in server_timing
