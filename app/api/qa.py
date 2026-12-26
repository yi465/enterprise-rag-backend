import json

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db
from app.schemas import AskRequest
from app.security import require_api_key
from app.services.cache import get_docs_version, get_json, make_cache_key, set_json
from app.services.embedding import embed_query_async
from app.services.entity import extract_entity
from app.services.langchain_agent import answer_question_agent
from app.services.langchain_rag import answer_question_langchain
from app.services.llm import astream_chat
from app.services.rag import _to_citations, answer_question_async, build_messages
from app.services.rate_limit import ask_rate_limit, retrieve_rate_limit
from app.services.vector_store import search_chunks

router = APIRouter(tags=["qa"], dependencies=[Depends(require_api_key)])


def _no_cache(x_no_cache: str | None) -> bool:
    return (x_no_cache or "").strip().lower() in ("1", "true", "yes")


@router.post("/retrieve", dependencies=[Depends(retrieve_rate_limit)])
async def retrieve(
    body: AskRequest,
    db: Session = Depends(get_db),
    x_no_cache: str | None = Header(default=None, alias="X-No-Cache"),
):
    """调试用：只做检索，不调大模型；async 路由，embedding 用 AsyncOpenAI 不阻塞事件循环。"""
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    top_k = settings.top_k if body.top_k is None else body.top_k
    min_score = settings.min_score if body.min_score is None else body.min_score
    no_cache = _no_cache(x_no_cache)

    # 缓存：key 含问题、参数和“文档版本号”（上传/删除文档会让版本号 +1，旧缓存自动失效）
    cache_key = make_cache_key(
        "retrieve",
        {
            "question": question,
            "top_k": top_k,
            "min_score": min_score,
            "docs_version": await run_in_threadpool(get_docs_version),
        },
    )
    if not no_cache:
        cached = await run_in_threadpool(get_json, cache_key)
        if cached is not None:
            cached["cached"] = True
            return cached

    try:
        qvec = await embed_query_async(question)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"向量化失败: {type(e).__name__}")

    entity = extract_entity(question)
    if entity:
        hits = await run_in_threadpool(search_chunks, db, qvec, top_k, min_score, None, entity)
    else:
        hits = await run_in_threadpool(search_chunks, db, qvec, top_k, min_score)
    result = {
        "question": question,
        "top_k": top_k,
        "min_score": min_score,
        "hits": hits,
        "cached": False,
    }
    if not no_cache:
        await run_in_threadpool(set_json, cache_key, result)
    return result


@router.post("/qa/ask", dependencies=[Depends(ask_rate_limit)])
async def qa_ask(
    body: AskRequest,
    db: Session = Depends(get_db),
    x_no_cache: str | None = Header(default=None, alias="X-No-Cache"),
):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    top_k = settings.top_k if body.top_k is None else body.top_k
    min_score = settings.min_score if body.min_score is None else body.min_score
    no_cache = _no_cache(x_no_cache)

    # 缓存：两个完全相同的问答（同问题/参数/引擎/Prompt/文档版本）第二次直接返回
    cache_key = make_cache_key(
        "ask",
        {
            "question": question,
            "top_k": top_k,
            "min_score": min_score,
            "engine": body.engine,
            "prompt_version": settings.prompt_version,
            "docs_version": await run_in_threadpool(get_docs_version),
        },
    )
    if not no_cache:
        cached = await run_in_threadpool(get_json, cache_key)
        if cached is not None:
            cached["cached"] = True
            return cached

    try:
        if body.engine == "langchain":
            # LangChain 链目前是同步的：放线程池执行，避免阻塞事件循环
            result = await run_in_threadpool(
                answer_question_langchain, db, question, body.top_k, body.min_score
            )
        elif body.engine == "agent":
            result = await run_in_threadpool(
                answer_question_agent, db, question, body.top_k, body.min_score
            )
        else:
            result = await answer_question_async(db, question, body.top_k, body.min_score)
            result.setdefault("engine", "native")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"问答处理失败: {type(e).__name__}")

    # 降级回答（模型超时/不可用）不缓存，下一次还可以重试恢复
    if not no_cache and not result.get("degraded"):
        await run_in_threadpool(set_json, cache_key, result)
    result["cached"] = False
    return result


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/qa/ask/stream", dependencies=[Depends(ask_rate_limit)])
async def qa_ask_stream(
    body: AskRequest,
    db: Session = Depends(get_db),
    x_no_cache: str | None = Header(default=None, alias="X-No-Cache"),
):
    """SSE 流式问答（native 引擎）：先发 event: token 增量，最后发 event: done（含 citations）。"""
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")
    if body.engine != "native":
        raise HTTPException(status_code=400, detail="流式接口目前只支持 native 引擎")

    top_k = settings.top_k if body.top_k is None else body.top_k
    min_score = settings.min_score if body.min_score is None else body.min_score
    no_cache = _no_cache(x_no_cache)
    sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

    cache_key = make_cache_key(
        "ask_stream",
        {
            "question": question,
            "top_k": top_k,
            "min_score": min_score,
            "engine": "native",
            "prompt_version": settings.prompt_version,
            "docs_version": await run_in_threadpool(get_docs_version),
        },
    )
    if not no_cache:
        cached = await run_in_threadpool(get_json, cache_key)
        if cached is not None:
            # 缓存命中：仍然按 SSE 协议一次性把答案发出去
            async def cached_gen():
                yield _sse("token", {"text": cached.get("answer", "")})
                yield _sse("done", {**cached, "cached": True})

            return StreamingResponse(cached_gen(), media_type="text/event-stream", headers=sse_headers)

    try:
        qvec = await embed_query_async(question)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"向量化失败: {type(e).__name__}")

    entity = extract_entity(question)
    if entity:
        hits = await run_in_threadpool(search_chunks, db, qvec, top_k, min_score, None, entity)
    else:
        hits = await run_in_threadpool(search_chunks, db, qvec, top_k, min_score)
    citations = _to_citations(hits)

    if not hits:
        result = {
            "answer": "根据现有资料无法回答该问题。",
            "citations": [],
            "degraded": False,
            "reason": "no_hit",
            "engine": "native",
        }
        if not no_cache:
            await run_in_threadpool(set_json, cache_key, result)

        async def nohit_gen():
            yield _sse("token", {"text": result["answer"]})
            yield _sse("done", {**result, "cached": False})

        return StreamingResponse(nohit_gen(), media_type="text/event-stream", headers=sse_headers)

    messages = build_messages(question, hits, settings.prompt_version)

    async def gen():
        parts: list[str] = []
        try:
            async for delta in astream_chat(messages):
                parts.append(delta)
                yield _sse("token", {"text": delta})
            result = {
                "answer": "".join(parts).strip(),
                "citations": citations,
                "degraded": False,
                "reason": "ok",
                "engine": "native",
            }
            if not no_cache:
                await run_in_threadpool(set_json, cache_key, result)
            yield _sse("done", {**result, "cached": False})
        except Exception:
            # 流式响应头已经发出，不能再改 HTTP 状态码 → 用 error 事件降级并带上引用
            yield _sse(
                "error",
                {
                    "degraded": True,
                    "reason": "llm_unavailable",
                    "message": "模型服务暂时不可用，请稍后再试。",
                    "partial": "".join(parts),
                    "citations": citations,
                    "engine": "native",
                },
            )

    return StreamingResponse(gen(), media_type="text/event-stream", headers=sse_headers)
