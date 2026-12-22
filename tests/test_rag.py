"""RAG 逻辑单元测试：mock 掉 embedding / 检索 / 大模型，不花 API 钱。"""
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


def test_no_hit_returns_refusal(monkeypatch):
    monkeypatch.setattr(rag, "embed_query", lambda q: [0.0] * 1024)
    monkeypatch.setattr(rag, "search_chunks", lambda db, qvec, top_k, min_score: [])
    res = rag.answer_question(None, "火星基地年假怎么算")
    assert res["reason"] == "no_hit"
    assert "无法回答" in res["answer"]
    assert res["citations"] == []


def test_answer_with_citations(monkeypatch):
    monkeypatch.setattr(rag, "embed_query", lambda q: [0.0] * 1024)
    monkeypatch.setattr(rag, "search_chunks", lambda db, qvec, top_k, min_score: [_hit()])
    monkeypatch.setattr(rag, "chat", lambda messages, **kw: "一线城市每人每晚不超过 500 元 [1]。")
    res = rag.answer_question(None, "一线城市住宿标准是多少")
    assert res["reason"] == "ok"
    assert res["degraded"] is False
    assert res["citations"][0]["filename"] == "travel_policy.md"
    assert "[1]" in res["answer"]


def test_llm_failure_degrades(monkeypatch):
    monkeypatch.setattr(rag, "embed_query", lambda q: [0.0] * 1024)
    monkeypatch.setattr(rag, "search_chunks", lambda db, qvec, top_k, min_score: [_hit()])
    monkeypatch.setattr(rag, "chat", lambda messages, **kw: None)
    res = rag.answer_question(None, "一线城市住宿标准是多少")
    assert res["degraded"] is True
    assert res["reason"] == "llm_unavailable"
    assert res["citations"]  # 降级仍返回检索到的片段


def test_build_messages_contains_citations():
    msgs = rag.build_messages("问题", [_hit()], "v2")
    assert "【参考资料】" in msgs[1]["content"]
    assert "[1]" in msgs[1]["content"]
    assert "结论" in msgs[0]["content"]  # v2 的要求
