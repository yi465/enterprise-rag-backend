"""LangChain Tool Calling Agent 的单元测试（假模型，不花 API 钱）。"""
from langchain_core.messages import AIMessage

from app.services import langchain_agent as ag


def _hit():
    return {
        "chunk_id": 1,
        "document_id": "doc-1",
        "filename": "travel_policy.md",
        "chunk_index": 0,
        "content": "一线城市住宿标准为每人每晚不超过 500 元。",
        "score": 0.88,
    }


class FakeLLM:
    """假的 ChatOpenAI：bind_tools 返回自己，invoke 按顺序返回预设的 AIMessage。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.tools = None
        self.calls = []

    def bind_tools(self, tools):
        self.tools = tools      # 记下交给模型的工具清单
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        return self.replies.pop(0)


def test_agent_calls_tool_then_answers(monkeypatch):
    monkeypatch.setattr(ag, "embed_query", lambda q: [0.0] * 1024)
    monkeypatch.setattr(ag, "search_chunks", lambda db, qvec, top_k, min_score: [_hit()])
    fake = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_docs",
                        "args": {"query": "一线城市住宿标准"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="一线城市每人每晚不超过 500 元 [1]。"),
        ]
    )
    monkeypatch.setattr(ag, "_get_base_llm", lambda: fake)

    res = ag.answer_question_agent(None, "一线城市住宿标准是多少？")
    assert res["engine"] == "agent"
    assert res["reason"] == "ok"
    assert res["steps"] == 2
    assert res["tool_calls"][0]["name"] == "search_docs"
    assert "500" in res["answer"]
    assert len(res["citations"]) == 1
    assert fake.tools and fake.tools[0].name == "search_docs"


def test_agent_without_tool_is_refused(monkeypatch):
    # 模型没调工具直接回答：我们没拿到检索片段，按拒答处理（防止无依据回答）
    fake = FakeLLM([AIMessage(content="一线城市 500 元")])
    monkeypatch.setattr(ag, "_get_base_llm", lambda: fake)
    res = ag.answer_question_agent(None, "一线城市住宿标准是多少？")
    assert res["reason"] == "no_hit"
    assert "无法回答" in res["answer"]
    assert res["citations"] == []


def test_agent_max_steps(monkeypatch):
    monkeypatch.setattr(ag, "embed_query", lambda q: [0.0] * 1024)
    monkeypatch.setattr(ag, "search_chunks", lambda db, qvec, top_k, min_score: [_hit()])
    replies = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_docs",
                    "args": {"query": "住宿"},
                    "id": f"c{i}",
                    "type": "tool_call",
                }
            ],
        )
        for i in range(ag.MAX_STEPS)
    ]
    fake = FakeLLM(replies)
    monkeypatch.setattr(ag, "_get_base_llm", lambda: fake)
    res = ag.answer_question_agent(None, "一直检索")
    assert res["reason"] == "max_steps"
    assert res["degraded"] is True
    assert res["steps"] == ag.MAX_STEPS
    assert res["citations"]  # 超步数时仍返回已检索的片段


def test_agent_llm_failure_degrades(monkeypatch):
    class BoomLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            raise RuntimeError("timeout")

    monkeypatch.setattr(ag, "_get_base_llm", lambda: BoomLLM())
    res = ag.answer_question_agent(None, "问题")
    assert res["degraded"] is True
    assert res["reason"] == "llm_unavailable"
    assert res["engine"] == "agent"
