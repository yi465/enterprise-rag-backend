"""请求内的阶段耗时收集（embed_ms / search_ms / llm_ms）。

做法：ContextVar 里放一个可变 dict；
- middleware 每个请求调用 start_timings() 新建 dict；
- sync 路由在线程池执行时 anyio 会复制 context，但复制的是“同一个 dict 的引用”，
  所以在线程里 with measure(...) 的累加，middleware 也能读到；
- middleware 把结果写进响应头 Server-Timing，并打一行 JSON 日志（含 request_id / total_ms）。
"""
import time
from contextlib import contextmanager
from contextvars import ContextVar

_ctx: ContextVar[dict | None] = ContextVar("rag_timings", default=None)


def start_timings() -> dict:
    d = {"embed_ms": 0.0, "search_ms": 0.0, "llm_ms": 0.0}
    _ctx.set(d)
    return d


def get_timings() -> dict | None:
    return _ctx.get()


@contextmanager
def measure(stage: str):
    """在 with 块结束时把耗时（毫秒）累加到当前请求的 timings[stage]。"""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        d = _ctx.get()
        if d is not None:
            d[stage] = round(d.get(stage, 0.0) + (time.perf_counter() - t0) * 1000, 1)
