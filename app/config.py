from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 对话模型（DeepSeek）
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"

    # 向量模型（百炼）
    embedding_api_key: str = ""
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_model: str = "qwen3.7-text-embedding"
    embedding_dim: int = 1024

    # 数据库 / Redis
    database_url: str = "postgresql+psycopg://rag:rag@postgres:5432/rag"
    redis_url: str = "redis://redis:6379/0"

    # 连接池 / 上游并发（每个 uvicorn worker 各有一份信号量）
    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_pool_timeout: int = 30
    max_concurrent_embedding: int = 16
    max_concurrent_llm: int = 8

    # 接口访问鉴权（演示用静态 key，生产应换成随机强 key）
    api_key: str = "local-dev-key"
    admin_api_key: str = "local-admin-key"

    # RAG 参数
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 5
    min_score: float = 0.35
    llm_timeout_seconds: float = 20
    agent_min_score: float = 0.45
    cache_ttl_seconds: int = 300
    cache_enabled: bool = True
    prompt_version: str = "v2"

    # 限流（固定窗口，按 API Key + 接口分别计数；admin key 默认不限制）
    rate_limit_enabled: bool = True
    rate_limit_window_seconds: int = 60
    rate_limit_retrieve_per_minute: int = 300
    rate_limit_qa_per_minute: int = 60
    rate_limit_admin_exempt: bool = True


settings = Settings()
