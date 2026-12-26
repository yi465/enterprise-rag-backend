"""异步问答链路测试（假 embedding/假模型，不调真实 API）。"""
import asyncio

from app.services import rag


def _hit():
    return {
        "chunk_id": 1,
        "document_id": "doc-1",
        "filename": "travel_policy.md",
        "chunk_index": 0,
        "content": "一线城市住宿标准为每人每晚不超过 500 元。",
        "score": 0.88,
    }


def test_async_answer_no_hit(monkeypatch):
    async def fake_embed(q):
        return [0.0] * 1024

    monkeypatch.setattr(rag, "embed_query_async", fake_embed)
    monkeypatch.setattr(rag, "search_chunks", lambda db, qvec, top_k, min_score: [])
    res = asyncio.run(rag.answer_question_async(None, "火星基地年假怎么算"))
    assert res["reason"] == "no_hit"
    assert "无法回答" in res["answer"]


def test_async_answer_ok(monkeypatch):
    async def fake_embed(q):
        return [0.0] * 1024

    async def fake_chat(messages, max_retries=2):
        return "一线城市不超过 500 元 [1]。"

    monkeypatch.setattr(rag, "embed_query_async", fake_embed)
    monkeypatch.setattr(rag, "achat", fake_chat)
    monkeypatch.setattr(rag, "search_chunks", lambda db, qvec, top_k, min_score: [_hit()])
    res = asyncio.run(rag.answer_question_async(None, "一线城市住宿标准是多少"))
    assert res["reason"] == "ok"
    assert "[1]" in res["answer"]
    assert res["citations"][0]["filename"] == "travel_policy.md"
