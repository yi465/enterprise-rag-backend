"""固定窗口限流（Fixed Window）：按 API Key + 接口分别计数，超限返回 429 + Retry-After。

思路：
- 每个 60 秒窗口一个 key：rag:ratelimit:{scope}:{api_key}:{window_id}；
- INCR 计数，第一次计数时 EXPIRE 过期；
- 超过限额 → 429，并返回 Retry-After（本窗口还剩几秒）；
- Redis 不可用 → 放行（fail-open），保证缓存/限流故障不拖垮正常请求。
"""
import time

from fastapi import Depends, HTTPException, Response

from app.config import settings
from app.security import require_api_key
from app.services import cache


def _apply(scope: str, api_key: str, response: Response) -> None:
    if not settings.rate_limit_enabled:
        return
    # 管理员 key 默认不参与限流（方便内部压测/运维；普通用户 key 仍受限）
    if settings.rate_limit_admin_exempt and api_key == settings.admin_api_key:
        return
    limit = (
        settings.rate_limit_retrieve_per_minute
        if scope == "retrieve"
        else settings.rate_limit_qa_per_minute
    )
    if limit <= 0:
        return
    # Redis 正在熔断冷却期：直接放行，不再尝试连 Redis
    if not cache.redis_available():
        return

    window = max(1, settings.rate_limit_window_seconds)
    now = time.time()
    window_id = int(now // window)
    reset_at = int((window_id + 1) * window)
    key = f"rag:ratelimit:{scope}:{api_key}:{window_id}"

    try:
        client = cache.get_client()
        count = int(client.incr(key))
        if count == 1:
            client.expire(key, window)
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(max(0, limit - count))
        response.headers["X-RateLimit-Reset"] = str(reset_at)
        if count > limit:
            raise HTTPException(
                status_code=429,
                detail="请求过于频繁，请稍后再试",
                headers={
                    "Retry-After": str(max(1, reset_at - int(now))),
                    "X-RateLimit-Limit": str(limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_at),
                },
            )
    except HTTPException:
        raise
    except Exception:
        # Redis 不可用：标记熔断（接下来 5 秒直接放行），不让限流故障影响正常业务
        cache.mark_redis_down()
        return


def retrieve_rate_limit(
    response: Response,
    api_key: str = Depends(require_api_key),
) -> None:
    _apply("retrieve", api_key, response)


def ask_rate_limit(
    response: Response,
    api_key: str = Depends(require_api_key),
) -> None:
    _apply("ask", api_key, response)
