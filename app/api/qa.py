from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db
from app.schemas import AskRequest
from app.security import require_api_key
from app.services.embedding import embed_query
from app.services.langchain_agent import answer_question_agent
from app.services.langchain_rag import answer_question_langchain
from app.services.rag import answer_question
from app.services.vector_store import search_chunks

router = APIRouter(tags=["qa"], dependencies=[Depends(require_api_key)])


@router.post("/retrieve")
def retrieve(body: AskRequest, db: Session = Depends(get_db)):
    """调试用：只做检索，不调大模型，方便看片段和分数。"""
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    top_k = settings.top_k if body.top_k is None else body.top_k
    min_score = settings.min_score if body.min_score is None else body.min_score
    try:
        qvec = embed_query(question)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"向量化失败: {type(e).__name__}")

    hits = search_chunks(db, qvec, top_k, min_score)
    return {
        "question": question,
        "top_k": top_k,
        "min_score": min_score,
        "hits": hits,
    }


@router.post("/qa/ask")
def qa_ask(body: AskRequest, db: Session = Depends(get_db)):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")
    try:
        if body.engine == "langchain":
            return answer_question_langchain(db, question, body.top_k, body.min_score)
        if body.engine == "agent":
            return answer_question_agent(db, question, body.top_k, body.min_score)
        result = answer_question(db, question, body.top_k, body.min_score)
        result.setdefault("engine", "native")
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"问答处理失败: {type(e).__name__}")
