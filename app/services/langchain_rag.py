"""LangChain 版 RAG 问答链（用 LCEL 流程），与原生 SDK 的 rag.answer_question 并存。

流程：
    问题 → embedding → pgvector 检索（复用 vector_store.search_chunks）
        → 拼参考资料 context → ChatPromptTemplate → ChatOpenAI → StrOutputParser → 答案

接口里通过请求体 "engine": "langchain" 选择（默认 "native"）。
"""
from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from sqlalchemy.orm import Session

from app.config import settings
from app.services.embedding import embed_query
from app.services.entity import extract_entity
from app.services.rag import SYSTEM_PROMPTS, _to_citations
from app.services.timing import measure
from app.services.vector_store import search_chunks


@lru_cache
def _get_llm() -> ChatOpenAI:
    """LangChain 的 ChatOpenAI 封装；base_url 指向 DeepSeek（OpenAI 兼容协议）。"""
    return ChatOpenAI(
        model=settings.deepseek_model,          # 模型名
        api_key=settings.deepseek_api_key,      # key 只从服务端 .env 读
        base_url=settings.deepseek_base_url,    # https://api.deepseek.com
        temperature=0.2,                        # 低温度：稳定、少发挥
        max_tokens=1024,                        # 输出上限
        timeout=settings.llm_timeout_seconds,   # 超时 20 秒
        max_retries=2,                          # 失败重试 2 次
    )


def build_prompt(prompt_version: str) -> ChatPromptTemplate:
    """返回提示词模板（复用 rag.py 里的 v1/v2 系统提示）。"""
    system_prompt = SYSTEM_PROMPTS.get(prompt_version, SYSTEM_PROMPTS["v2"])
    return ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("user", "【参考资料】\n{context}\n\n【问题】\n{question}"),
        ]
    )


def build_chain(prompt_version: str = "v2"):
    """LCEL 管道：prompt → llm → parser。"""
    return build_prompt(prompt_version) | _get_llm() | StrOutputParser()


def answer_question_langchain(
    db: Session,
    question: str,
    top_k: int | None = None,
    min_score: float | None = None,
    prompt_version: str | None = None,
) -> dict:
    """LangChain 流程版问答：返回结构与原生版一致，并带 "engine": "langchain"。"""
    top_k = settings.top_k if top_k is None else top_k
    min_score = settings.min_score if min_score is None else min_score
    version = prompt_version or settings.prompt_version

    # 1) 检索：复用项目原有的 embedding + pgvector 检索（有实体名时做实体过滤）
    entity = extract_entity(question)
    if entity:
        hits = search_chunks(db, embed_query(question), top_k, min_score, entity=entity)
    else:
        hits = search_chunks(db, embed_query(question), top_k, min_score)
    citations = _to_citations(hits)

    # 2) 没命中 → 直接拒答，不调模型
    if not hits:
        return {
            "answer": "根据现有资料无法回答该问题。",
            "citations": [],
            "degraded": False,
            "reason": "no_hit",
            "engine": "langchain",
        }

    # 3) 把片段编号拼成参考资料（和原生版 build_messages 一致）
    context = "\n\n".join(
        f"[{i + 1}] ({c['filename']} 第{c['chunk_index'] + 1}段)\n{c['content']}"
        for i, c in enumerate(hits)
    )

    # 4) 跑 LangChain 链；失败/超时 → 降级返回检索片段
    try:
        with measure("llm_ms"):
            answer = build_chain(version).invoke({"context": context, "question": question})
    except Exception:
        return {
            "answer": "模型服务暂时不可用，以下为检索到的相关资料，请参考。",
            "citations": citations,
            "degraded": True,
            "reason": "llm_unavailable",
            "engine": "langchain",
        }

    return {
        "answer": (answer or "").strip(),
        "citations": citations,
        "degraded": False,
        "reason": "ok",
        "engine": "langchain",
    }
