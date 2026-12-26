"""pgvector 向量检索：按余弦相似度返回 TopK 片段（可选相似度阈值）。"""
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Chunk, Document
from app.services.timing import measure


def search_chunks(
    db: Session,
    qvec: list[float],
    top_k: int = 5,
    min_score: float = 0.35,
    document_ids: list[str] | None = None,
    entity: str | None = None,
) -> list[dict]:
    with measure("search_ms"):
        dist = Chunk.embedding.cosine_distance(qvec)  # 余弦距离，越小越像
        stmt = (
            select(Chunk, Document.filename, (1 - dist).label("score"))
            .join(Document, Chunk.document_id == Document.id)
            .order_by(dist)
            .limit(top_k)
        )
        if document_ids:
            stmt = stmt.where(Chunk.document_id.in_(document_ids))
        if entity:
            # chunk 内容入库时已加【文档标题】前缀（标题以实体名开头），这里按实体过滤
            stmt = stmt.where(Chunk.content.like(f"【{entity}%"))

        rows = db.execute(stmt).all()
        results: list[dict] = []
        for chunk, filename, score in rows:
            score = float(score)
            if score < min_score:
                continue
            results.append(
                {
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "filename": filename,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "score": round(score, 4),
                }
            )
        return results
