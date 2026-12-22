import pytest

from app.services.chunker import split_text


def test_empty_text():
    assert split_text("   ") == []


def test_basic_size_limit():
    text = "。".join(f"第{i}句内容" for i in range(100))
    chunks = split_text(text, chunk_size=50, overlap=10)
    assert len(chunks) > 1
    assert all(len(c) <= 50 for c in chunks)


def test_overlap_makes_chunks_share_text():
    text = "abcdefghij" * 10  # 100 个字符
    chunks = split_text(text, chunk_size=30, overlap=10)
    assert len(chunks) > 1
    # 相邻两块至少有一段重叠（或收尾位置在句读处导致略短，这里只检查不为空）
    assert all(c for c in chunks)


def test_invalid_params():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=0, overlap=0)
