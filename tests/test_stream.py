"""SSE 流式问答单测（假 embedding/假检索/假流式模型）。"""
import uuid

from fastapi.testclient import TestClient

from app.api import qa as qa_api
from app.config import settings
from app.main import app

client = TestClient(app)
HEADERS = {"X-API-Key": settings.api_key}


def _hit():
    return {
        "chunk_id": 1,
        "document_id": "doc-1",
        "filename": "travel_policy.md",
        "chunk_index": 0,
        "content": "一线城市住宿标准为每人每晚不超过 500 元。",
        "score": 0.88,
    }


def test_qa_stream(monkeypatch):
    monkeypatch.setattr(qa_api, "get_docs_version", lambda: 1)
    monkeypatch.setattr(qa_api, "get_json", lambda key: None)
    monkeypatch.setattr(qa_api, "set_json", lambda key, value: None)

    async def fake_embed(q):
        return [0.0] * 1024

    async def fake_stream(messages):
        yield "一线城市"
        yield "不超过 500 元 [1]。"

    monkeypatch.setattr(qa_api, "embed_query_async", fake_embed)
    monkeypatch.setattr(qa_api, "search_chunks", lambda db, qvec, top_k, min_score, *args: [_hit()])
    monkeypatch.setattr(qa_api, "astream_chat", fake_stream)

    with client.stream(
        "POST",
        "/api/v1/qa/ask/stream",
        json={"question": f"stream-{uuid.uuid4().hex}"},
        headers=HEADERS,
    ) as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers.get("content-type", "")
        text = "".join(r.iter_text())

    assert "event: token" in text
    assert "event: done" in text
    assert "500" in text
    assert "citations" in text
