import hashlib
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db
from app.models import Chunk, Document
from app.schemas import DocumentOut
from app.security import require_admin_key, require_api_key
from app.services.cache import bump_docs_version
from app.services.chunker import add_chunk_headers, extract_title, split_text
from app.services.embedding import embed_texts
from app.services.parser import parse_file

router = APIRouter(tags=["documents"], dependencies=[Depends(require_api_key)])


@router.post("/documents", response_model=DocumentOut)
def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=settings.chunk_size),
    chunk_overlap: int = Form(default=settings.chunk_overlap),
    db: Session = Depends(get_db),
):
    # 同步路由：整个上传（解析/切块/embedding/DB）放到线程池执行，不会阻塞事件循环
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="空文件")

    # 幂等：同一文件（SHA-256 相同）已经入库过 → 直接返回已有文档，不再解析/向量化
    digest = hashlib.sha256(data).hexdigest()
    existing = db.execute(select(Document).where(Document.sha256 == digest)).scalars().first()
    if existing is not None:
        return existing

    try:
        text = parse_file(file.filename or "", data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="解析后没有文本（可能是扫描版 PDF，需要 OCR）",
        )

    try:
        pieces = split_text(text, chunk_size, chunk_overlap)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 给每个 chunk 加上【文档标题】再去做 embedding 和入库：
    # 同一制度有多个分公司/版本、正文只差数字时，标题是区分版本的关键信号
    title = extract_title(text, file.filename or "")
    pieces = add_chunk_headers(pieces, title)

    try:
        vectors = embed_texts(pieces)
    except Exception as e:  # 网络/Key/额度等问题，统一回 502，不把内部细节抛给前端
        raise HTTPException(status_code=502, detail=f"向量化失败: {type(e).__name__}")

    if vectors and len(vectors[0]) != settings.embedding_dim:
        raise HTTPException(
            status_code=500,
            detail=f"向量维度不匹配：期望 {settings.embedding_dim}，实际 {len(vectors[0])}",
        )

    doc = Document(
        id=str(uuid.uuid4()),
        filename=file.filename or "unknown",
        sha256=digest,
        size=len(data),
        chunk_count=len(pieces),
    )
    db.add(doc)
    try:
        # 注意：并发上传时唯一约束可能在 flush（而不是 commit）时就触发，所以两步都包进 try
        db.flush()
        db.add_all(
            Chunk(
                document_id=doc.id,
                chunk_index=i,
                content=content,
                embedding=vector,
            )
            for i, (content, vector) in enumerate(zip(pieces, vectors))
        )
        db.commit()
    except IntegrityError:
        # 并发上传同一文件时，唯一索引兜底：回滚并返回先入库的那份文档
        db.rollback()
        existing = db.execute(select(Document).where(Document.sha256 == digest)).scalars().first()
        if existing is not None:
            return existing
        raise HTTPException(status_code=500, detail="文档保存冲突，请重试")
    db.refresh(doc)
    # 文档库变了 → 版本号 +1，让检索/问答的旧缓存失效
    bump_docs_version()
    return doc


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, db: Session = Depends(get_db)):
    doc = db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    return doc


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return db.execute(select(Document).order_by(Document.created_at.desc())).scalars().all()


@router.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
    _: str = Depends(require_admin_key),
):
    doc = db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    db.delete(doc)
    db.commit()
    # 删除文档后同样让旧缓存失效
    bump_docs_version()
    return {"deleted": document_id}
