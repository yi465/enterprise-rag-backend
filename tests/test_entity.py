"""实体抽取与实体过滤的单测。"""
from app.services import rag
from app.services.entity import extract_entity


def test_extract_entity():
    assert extract_entity("在福州分公司，新员工试用期一般为几个月？") == "福州分公司"
    assert extract_entity("在华东研发中心，出差住宿标准是多少？") == "华东研发中心"
    assert extract_entity("在乌鲁木齐分公司，密码多久换一次？") == "乌鲁木齐分公司"
    # Agent 改写后的 query 可能不带“在”字，也要能抽出来
    assert extract_entity("福州分公司 密码多久更换一次") == "福州分公司"
    assert extract_entity("香港分公司 出差住宿标准") == "香港分公司"
    assert extract_entity("一线城市出差住宿标准是多少？") is None
    assert extract_entity("") is None
    assert extract_entity("我们在福州分公司开会") == "福州分公司"


def test_answer_question_passes_entity_filter(monkeypatch):
    captured = {}

    def fake_search(db, qvec, top_k, min_score, entity=None):
        captured["entity"] = entity
        return []

    monkeypatch.setattr(rag, "embed_query", lambda q: [0.0] * 1024)
    monkeypatch.setattr(rag, "search_chunks", fake_search)
    res = rag.answer_question(None, "在福州分公司，新员工试用期一般为几个月？")
    assert captured["entity"] == "福州分公司"
    assert res["reason"] == "no_hit"
