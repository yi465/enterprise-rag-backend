"""接口测试：健康检查、鉴权（401/403）、参数校验 400、问答、上传/去重/删除。

上传测试使用真实的 pgvector 数据库，但 embedding 用 mock，不会调用真实 API。
"""
import uuid

from fastapi.testclient import TestClient

from app.api import documents as doc_api
from app.api import qa as qa_api
from app.config import settings
from app.main import app

client = TestClient(app)
USER_HEADERS = {"X-API-Key": settings.api_key}
ADMIN_HEADERS = {"X-API-Key": settings.admin_api_key}


def test_healthz_no_auth():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ask_requires_api_key():
    r = client.post("/api/v1/qa/ask", json={"question": "测试问题"})
    assert r.status_code == 401


def test_ask_empty_question_400():
    r = client.post("/api/v1/qa/ask", json={"question": "   "}, headers=USER_HEADERS)
    assert r.status_code == 400


def test_ask_answer(monkeypatch):
    async def fake_answer(db, q, top_k=None, min_score=None):
        return {
            "answer": "答案 [1]",
            "citations": [
                {
                    "chunk_id": 1,
                    "document_id": "d",
                    "filename": "a.md",
                    "chunk_index": 0,
                    "content": "x",
                    "score": 0.9,
                }
            ],
            "degraded": False,
            "reason": "ok",
        }

    monkeypatch.setattr(qa_api, "answer_question_async", fake_answer)
    r = client.post("/api/v1/qa/ask", json={"question": "测试问题"}, headers=USER_HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["reason"] == "ok"
    assert body["answer"] == "答案 [1]"


def test_upload_dedupe_and_delete_permissions(monkeypatch):
    # mock 掉 embedding，避免单测调真实 API、花余额；同时记录调用次数
    calls: list[int] = []

    def fake_embed(pieces):
        calls.append(len(pieces))
        return [[0.1] * 1024 for _ in pieces]

    monkeypatch.setattr(doc_api, "embed_texts", fake_embed)
    content = ("# 测试文档\n\n去重测试唯一内容 " + uuid.uuid4().hex + "。\n").encode("utf-8")

    r1 = client.post(
        "/api/v1/documents",
        files={"file": ("test_doc.md", content, "text/markdown")},
        headers=USER_HEADERS,
    )
    assert r1.status_code == 200, r1.text
    doc_id = r1.json()["id"]

    # 同一内容再上传 → 返回同一个文档，且不再调用 embedding（幂等）
    r2 = client.post(
        "/api/v1/documents",
        files={"file": ("test_doc.md", content, "text/markdown")},
        headers=USER_HEADERS,
    )
    assert r2.status_code == 200
    assert r2.json()["id"] == doc_id
    assert len(calls) == 1

    g = client.get(f"/api/v1/documents/{doc_id}", headers=USER_HEADERS)
    assert g.status_code == 200
    assert g.json()["filename"] == "test_doc.md"

    # 普通 key 删除 → 403（已认证但无权限）
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=USER_HEADERS).status_code == 403

    # 管理员 key 删除 → 200
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=ADMIN_HEADERS).status_code == 200
    assert client.get(f"/api/v1/documents/{doc_id}", headers=USER_HEADERS).status_code == 404


def test_ask_langchain_engine(monkeypatch):
    # 把 LangChain 版问答函数换成假的，只验证路由是否把请求交给它
    monkeypatch.setattr(
        qa_api,
        "answer_question_langchain",
        lambda db, q, top_k=None, min_score=None: {
            "answer": "LC 答案 [1]",
            "citations": [],
            "degraded": False,
            "reason": "ok",
            "engine": "langchain",
        },
    )
    r = client.post(
        "/api/v1/qa/ask",
        json={"question": "测试问题", "engine": "langchain"},
        headers=USER_HEADERS,
    )
    assert r.status_code == 200
    assert r.json()["engine"] == "langchain"
    assert r.json()["answer"] == "LC 答案 [1]"


def test_ask_invalid_engine_422():
    r = client.post(
        "/api/v1/qa/ask",
        json={"question": "测试问题", "engine": "xxx"},
        headers=USER_HEADERS,
    )
    assert r.status_code == 422


def test_ask_agent_engine(monkeypatch):
    # 把 Agent 版问答函数换成假的，只验证路由是否把请求交给它
    monkeypatch.setattr(
        qa_api,
        "answer_question_agent",
        lambda db, q, top_k=None, min_score=None: {
            "answer": "Agent 答案 [1]",
            "citations": [],
            "degraded": False,
            "reason": "ok",
            "engine": "agent",
            "steps": 2,
            "tool_calls": [{"step": 1, "name": "search_docs", "args": {"query": "x"}}],
        },
    )
    r = client.post(
        "/api/v1/qa/ask",
        json={"question": "测试问题", "engine": "agent"},
        headers=USER_HEADERS,
    )
    assert r.status_code == 200
    body = r.json()
    assert body["engine"] == "agent"
    assert body["steps"] == 2
