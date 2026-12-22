"""接口测试：健康检查、问答拒答/降级、上传（上传测试使用真实的 pgvector 数据库）。"""
from fastapi.testclient import TestClient

from app.api import documents as doc_api
from app.api import qa as qa_api
from app.main import app

client = TestClient(app)


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ask_empty_question_400():
    r = client.post("/api/v1/qa/ask", json={"question": "   "})
    assert r.status_code == 400


def test_ask_answer(monkeypatch):
    monkeypatch.setattr(
        qa_api,
        "answer_question",
        lambda db, q, top_k=None, min_score=None: {
            "answer": "答案 [1]",
            "citations": [
                {"chunk_id": 1, "document_id": "d", "filename": "a.md", "chunk_index": 0, "content": "x", "score": 0.9}
            ],
            "degraded": False,
            "reason": "ok",
        },
    )
    r = client.post("/api/v1/qa/ask", json={"question": "测试问题"})
    assert r.status_code == 200
    body = r.json()
    assert body["reason"] == "ok"
    assert body["answer"] == "答案 [1]"


def test_upload_and_delete_markdown(monkeypatch):
    # mock 掉 embedding，避免单测调真实 API、花余额
    monkeypatch.setattr(
        doc_api,
        "embed_texts",
        lambda pieces: [[0.1] * 1024 for _ in pieces],
    )
    content = "# 测试文档\n\n第一段内容。第二段内容。".encode("utf-8")
    r = client.post(
        "/api/v1/documents",
        files={"file": ("test_doc.md", content, "text/markdown")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["chunk_count"] >= 1
    doc_id = body["id"]

    g = client.get(f"/api/v1/documents/{doc_id}")
    assert g.status_code == 200
    assert g.json()["filename"] == "test_doc.md"

    d = client.delete(f"/api/v1/documents/{doc_id}")
    assert d.status_code == 200
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404
