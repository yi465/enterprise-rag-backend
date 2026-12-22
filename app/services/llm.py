"""调用 DeepSeek 对话模型：超时 + 重试，失败返回 None（由上层决定降级）。"""
import time
from functools import lru_cache

from openai import OpenAI

from app.config import settings


@lru_cache
def _get_client() -> OpenAI:
    if not settings.deepseek_api_key:
        raise RuntimeError("DEEPSEEK_API_KEY 未配置，请在 .env 中填写")
    return OpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,  # 重试自己控制，方便记录次数
    )


def chat(messages: list[dict], max_retries: int = 2) -> str | None:
    """成功返回文本；超时/网络/接口错误重试后仍失败，返回 None。"""
    try:
        client = _get_client()
    except Exception:
        return None

    for attempt in range(max_retries + 1):
        try:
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
