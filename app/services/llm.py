"""调用 DeepSeek 对话模型：超时 + 重试，失败返回 None（由上层决定降级）。"""
import asyncio
import threading
import time
from functools import lru_cache

from openai import AsyncOpenAI, OpenAI

from app.config import settings
from app.services.timing import measure

# 每个 worker 进程最多同时发 8 个对话请求，避免高并发时上游 429/排队雪崩
_LLM_SEM = threading.BoundedSemaphore(max(1, settings.max_concurrent_llm))
# 异步客户端/信号量按事件循环缓存
_async_state: dict[int, tuple[AsyncOpenAI, asyncio.Semaphore]] = {}


def _check_key() -> None:
    if not settings.deepseek_api_key:
        raise RuntimeError("DEEPSEEK_API_KEY 未配置，请在 .env 中填写")


@lru_cache
def _get_client() -> OpenAI:
    _check_key()
    return OpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,  # 重试自己控制，方便记录次数
    )


def _get_async_state() -> tuple[AsyncOpenAI, asyncio.Semaphore]:
    loop = asyncio.get_running_loop()
    key = id(loop)
    state = _async_state.get(key)
    if state is None:
        _check_key()
        client = AsyncOpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )
        state = (client, asyncio.Semaphore(max(1, settings.max_concurrent_llm)))
        _async_state[key] = state
    return state


def chat(messages: list[dict], max_retries: int = 2) -> str | None:
    """同步版：成功返回文本；超时/网络/接口错误重试后仍失败，返回 None。"""
    try:
        client = _get_client()
    except Exception:
        return None

    with measure("llm_ms"):
        for attempt in range(max_retries + 1):
            try:
                with _LLM_SEM:
                    resp = client.chat.completions.create(
                        model=settings.deepseek_model,
                        messages=messages,
                        temperature=0.2,
                        max_tokens=1024,
                    )
                content = resp.choices[0].message.content
                return content if content else None
            except Exception:
                if attempt == max_retries:
                    return None
                time.sleep(0.5 * (2**attempt))  # 退避：0.5s、1s
    return None


async def astream_chat(messages: list[dict]):
    """流式版：逐段 yield 文本增量（SSE 用）；异常交给上层处理/降级。"""
    client, sem = _get_async_state()
    async with sem:
        stream = await client.chat.completions.create(
            model=settings.deepseek_model,
            messages=messages,
            temperature=0.2,
            max_tokens=1024,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


async def achat(messages: list[dict], max_retries: int = 2) -> str | None:
    """异步版：成功返回文本；超时/网络/接口错误重试后仍失败，返回 None。"""
    try:
        client, sem = _get_async_state()
    except Exception:
        return None

    with measure("llm_ms"):
        for attempt in range(max_retries + 1):
            try:
                async with sem:
                    resp = await client.chat.completions.create(
                        model=settings.deepseek_model,
                        messages=messages,
                        temperature=0.2,
                        max_tokens=1024,
                    )
                content = resp.choices[0].message.content
                return content if content else None
            except Exception:
                if attempt == max_retries:
                    return None
                await asyncio.sleep(0.5 * (2**attempt))  # 退避：0.5s、1s
    return None
