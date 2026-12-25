"""LangChain 问答链的单元测试（用假模型，不花 API 钱）。"""
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.services import langchain_rag as lc


def _hit():
    return {
        "chunk_id": 1,
        "document_id": "doc-1",
        "filename": "travel_policy.md",
        "chunk_index": 0,
        "content": "一线城市住宿标准为每人每晚不超过 500 元。",
        "score": 0.88,
    }


def test_lc_no_hit(monkeypatch):
    monkeypatch.setattr(lc, "embed_query", lambda q: [0.0] * 1024)
    monkeypatch.setattr(lc, "search_chunks", lambda db, qvec, top_k, min_score: [])
    res = lc.answer_question_langchain(None, "火星基地年假怎么算")
    assert res["reason"] == "no_hit"
    assert res["engine"] == "langchain"
    assert "无法回答" in res["answer"]
    assert res["citations"] == []


def test_lc_answer_with_fake_llm(monkeypatch):
    monkeypatch.setattr(lc, "embed_query", lambda q: [0.0] * 1024)
    monkeypatch.setattr(lc, "search_chunks", lambda db, qvec, top_k, min_score: [_hit()])
    # 用 RunnableLambda 冒充 ChatOpenAI：收到 prompt 后直接返回一条 AIMessage
    fake_llm = RunnableLambda(lambda messages: AIMessage(content="一线城市不超过 500 元 [1]。"))
    monkeypatch.setattr(lc, "_get_llm", lambda: fake_llm)
    res = lc.answer_question_langchain(None, "一线城市住宿标准是多少")
    assert res["reason"] == "ok"
    assert res["engine"] == "langchain"
    assert "[1]" in res["answer"]
    assert res["citations"][0]["filename"] == "travel_policy.md"


def test_lc_llm_failure_degrades(monkeypatch):
    monkeypatch.setattr(lc, "embed_query", lambda q: [0.0] * 1024)
    monkeypatch.setattr(lc, "search_chunks", lambda db, qvec, top_k, min_score: [_hit()])

    def boom(_messages):
        raise RuntimeError("timeout")  # 模拟模型超时/失败

    monkeypatch.setattr(lc, "_get_llm", lambda: RunnableLambda(boom))
    res = lc.answer_question_langchain(None, "一线城市住宿标准是多少")
    assert res["degraded"] is True
    assert res["reason"] == "llm_unavailable"
    assert res["engine"] == "langchain"
    assert res["citations"]  # 降级仍返回检索片段
