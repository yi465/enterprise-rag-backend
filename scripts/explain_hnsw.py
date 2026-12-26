"""用 EXPLAIN ANALYZE 对比向量检索计划（建 HNSW 索引前后用）。

用法（容器里）：
    python scripts/explain_hnsw.py                 # 默认（数据量小可能仍走 Seq Scan）
    python scripts/explain_hnsw.py --disable-seqscan  # 让规划器优先考虑索引，观察 HNSW Index Scan
"""
import argparse

from sqlalchemy import text

from app.db import engine

SQL = text(
    """
    EXPLAIN (ANALYZE, BUFFERS)
    SELECT c.id, d.filename, (1 - (c.embedding <=> CAST(:q AS vector))) AS score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    ORDER BY c.embedding <=> CAST(:q AS vector)
    LIMIT 5
    """
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disable-seqscan", action="store_true", help="SET enable_seqscan=off，观察索引是否可用")
    args = ap.parse_args()

    with engine.connect() as conn:
        row = conn.execute(text("SELECT embedding::text FROM chunks LIMIT 1")).first()
        if not row:
            print("no chunks")
            return
        qvec = row[0]
        if args.disable_seqscan:
            conn.execute(text("SET enable_seqscan = off"))
        rows = conn.execute(SQL, {"q": qvec}).all()
        print("\n".join(r[0] for r in rows))
        if args.disable_seqscan:
            conn.execute(text("SET enable_seqscan = on"))


if __name__ == "__main__":
    main()
