from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import text

from app import models  # noqa: F401  # 确保模型被导入，create_all 才能建表
from app.api import documents, qa
from app.db import Base, engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启用 pgvector 扩展并建表（幂等，可重复执行）
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(title="企业文档 RAG 后端", version="0.1.0", lifespan=lifespan)
app.include_router(documents.router, prefix="/api/v1")
app.include_router(qa.router, prefix="/api/v1")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}
