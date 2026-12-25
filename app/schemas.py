from datetime import datetime

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    filename: str
    size: int
    chunk_count: int
    created_at: datetime | None = None
    model_config = {"from_attributes": True}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    min_score: float | None = Field(default=None, ge=0, le=1)
    # 选择问答链：native = 原生 SDK（默认）；langchain = LangChain LCEL 链；agent = 工具调用 Agent
    engine: str = Field(default="native", pattern="^(native|langchain|agent)$")
