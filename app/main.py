import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from sqlalchemy import text

from app import models  # noqa: F401  # 确保模型被导入，create_all 才能建表
from app.api import documents, qa
from app.db import Base, engine
from app.services.timing import start_timings

logger = logging.getLogger("app.request")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启用 pgvector 扩展并建表（幂等，可重复执行）
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
    # 幂等建索引：HNSW（向量检索加速）+ documents.sha256 唯一索引（并发去重兜底）。
    # 多个 worker 同时启动可能竞争，失败就让另一个 worker 建（正常启动顺序下会成功）。
    for stmt in (
        "CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw "
        "ON chunks USING hnsw (embedding vector_cosine_ops)",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_sha256 ON documents (sha256)",
    ):
        try:
            with engine.begin() as conn:
                conn.execute(text(stmt))
        except Exception:
            pass
    yield


app = FastAPI(title="企业文档 RAG 后端", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def request_timing(request: Request, call_next):
    """每个请求分配 X-Request-ID，并把阶段耗时写进响应头 Server-Timing 与 JSON 日志。"""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    timings = start_timings()  # 新建本次请求的计时字典（contextvar 指向它）
    response = await call_next(request)
    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    response.headers["X-Request-ID"] = request_id
    # Server-Timing 格式：embed;dur=12.3, search;dur=4.5, llm;dur=800
    stage_parts = [f"{key[:-3]};dur={value}" for key, value in timings.items() if value]
    if stage_parts:
        response.headers["Server-Timing"] = ", ".join(stage_parts)
    logger.info(
        json.dumps(
            {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "total_ms": total_ms,
                **timings,
            },
            ensure_ascii=False,
        )
    )
    return response


app.include_router(documents.router, prefix="/api/v1")
app.include_router(qa.router, prefix="/api/v1")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}
