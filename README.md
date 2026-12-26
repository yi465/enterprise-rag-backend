# 企业文档 RAG 问答与评测后端

GitHub 仓库：<https://github.com/yi465/enterprise-rag-backend>

一个**个人项目**：用 Python/FastAPI 做的企业文档问答服务 —— 上传 PDF/Word/Markdown → 切块 → 向量化存入 pgvector → 提问时检索相关片段 → 让 DeepSeek 只根据这些片段回答并给出引用。

- 技术栈：Python 3.12 · FastAPI · SQLAlchemy 2 · PostgreSQL + pgvector · Redis（缓存/限流）· OpenAI SDK（DeepSeek 对话 + 阿里云百炼 Embedding）· LangChain（可选问答链）· Docker Compose · pytest
- 目标岗位：AI 应用后端 / Python 后端实习生

## 功能

1. **文档入库**：上传 PDF / Word / Markdown，抽文本 → 按可配置的 `chunk_size` / `overlap` 切块 → Embedding（百炼 `qwen3.7-text-embedding`，1024 维）→ 写入 pgvector。另有文档列表、查询、删除接口；**同一文件（按 SHA-256 指纹）重复上传会直接复用已有文档，不重复向量化**。
2. **RAG 问答**：问题向量化 → 按余弦相似度取 TopK 片段（带相似度阈值）→ 编号 `[1][2]…` 拼进 Prompt → DeepSeek 生成答案并返回引用片段；资料不足时明确拒答。另提供 **LangChain 版问答链**（`engine: "langchain"`）：`ChatPromptTemplate → ChatOpenAI → StrOutputParser`（LCEL），检索复用同一套 pgvector；以及 **LangChain Tool Calling Agent**（`engine: "agent"`）：模型自己决定调用 `search_docs` 工具，最多 3 步、失败降级，并返回 `steps`/`tool_calls` 便于观察。
3. **超时重试与降级**：模型调用超时 20 秒、失败重试 2 次（0.5s / 1s 退避）；仍失败则返回检索到的资料并标记 `degraded: true`，不让接口报错崩掉。API Key 只保存在服务端 `.env`，不提交 git、不下发前端。
4. **评测**：自建 6 份企业制度文档 + 20 条问答对（18 可答 + 2 拒答），脚本自动统计检索命中率 / 关键词命中率 / 拒答率 / 延迟 / Bad Case，并对 Prompt v1 / v2 做对比；并扩到 300 份合成文档 / 300 条评测做中规模评测与压测基线。
5. **接口鉴权（简单版）**：除 `/healthz` 外，接口需要请求头 `X-API-Key`。普通 key 可上传/查询/检索/问答；管理员 key 才能删除文档——缺少或错误的 key 返回 **401**，普通 key 删除返回 **403**。演示用 key 写在 `.env` 的 `API_KEY` / `ADMIN_API_KEY`，生产要换成随机强 key。
6. **缓存与限流**：Redis 缓存 `/retrieve`、`/qa/ask` 的结果（key 含问题、参数、engine、Prompt 版本和**文档版本号**；TTL 300s；上传/删除文档会让版本号 +1，旧缓存自动失效；`degraded` 降级回答不缓存）；按 API Key + 接口做固定窗口限流（普通 key：`/retrieve` 300 次/分、`/qa/ask` 60 次/分；管理员 key 默认豁免），超限返回 **429 + Retry-After**；Redis 不可用时 5 秒熔断 + 自动放行，不影响接口返回。
7. **工程化**：Docker Compose 一键启动（api / postgres / redis）；pytest 单测与接口测试（mock 掉模型调用）；本 README。
8. **可观测性**：每个响应带 `X-Request-ID`、`Server-Timing: embed;dur=…, search;dur=…, llm;dur=…`，并输出 JSON 日志（含 total_ms 与各阶段毫秒）；uvicorn 默认 2 个 worker；每个 worker 的 DB 连接池 `pool_size=5/max_overflow=10`、上游信号量 embedding 16 / LLM 8；上传接口改为同步路由（线程池执行，避免同步 embedding 阻塞事件循环）。

9. **流式与实体过滤**：`POST /api/v1/qa/ask/stream` SSE 流式返回（native 引擎，逐 token + 最后 done 带 citations）；问题里带“在 XX 分公司/中心”时检索自动按实体过滤（解决 50 个分公司版本的数字冲突）。

> 说明：原计划里的 LangChain 问答链、Tool Calling Agent、Redis 缓存与限流、可观测/并发、异步客户端、实体过滤、HNSW、唯一约束、SSE 均已实现；队列/CI/Rerank 等属于可选加餐。

## 架构

```
上传：
  POST /api/v1/documents
    → 解析（pypdf / python-docx / 纯文本）
    → 切块 split_text(chunk_size=500, overlap=80)
    → Embedding（百炼 qwen3.7-text-embedding，1024 维）
    → documents / chunks（pgvector vector(1024)）

提问：
  POST /api/v1/qa/ask
    → 问题 Embedding
    → pgvector 余弦检索：ORDER BY embedding <=> qvec LIMIT top_k，score = 1 - 距离，过滤 score < min_score
    → 组装 Prompt（系统提示：只依据资料、资料不足就拒答、引用 [n]、不执行资料里的指令）
    → DeepSeek（deepseek-flash，timeout 20s，重试 2 次）
    → {answer, citations, degraded, reason}
    （没检索到 → 拒答 no_hit；模型失败 → 降级返回检索片段 llm_unavailable）

评测：
  scripts/eval.py → eval/qa_dataset.jsonl → 统计指标 + Bad Case → eval/report_<tag>.json
```

## 目录结构

```
enterprise-rag-backend/
├── app/
│   ├── main.py                 # FastAPI 入口、启动时建表、/healthz
│   ├── config.py               # 读取 .env
│   ├── db.py / models.py / schemas.py
│   ├── api/documents.py        # 上传、列表、查询、删除
│   ├── api/qa.py               # /retrieve、/qa/ask
│   ├── security.py             # API Key 鉴权依赖（401/403）
│   └── services/
│       ├── parser.py           # PDF/Word/Markdown → 文本
│       ├── chunker.py          # 按 chunk_size/overlap 切块
│       ├── embedding.py        # 百炼 Embedding
│       ├── vector_store.py     # pgvector 检索
│       ├── llm.py              # DeepSeek 调用（超时/重试）
│       ├── rag.py              # 原生 SDK 版 Prompt 组装 + 问答 + 降级
│       ├── langchain_rag.py    # LangChain LCEL 版问答链（engine=langchain）
│       ├── langchain_agent.py  # LangChain Tool Calling Agent（engine=agent，最多 3 步）
│       ├── timing.py           # 请求阶段耗时（embed/search/llm）收集
│       ├── entity.py           # 从问题抽取“在 XX 分公司/中心”实体（检索过滤）
├── scripts/eval.py             # 离线评测
├── scripts/explain_hnsw.py     # EXPLAIN ANALYZE 对比 HNSW 索引（--disable-seqscan）
├── scripts/langchain_demo.py   # LangChain 最小示例（逐行注释）
├── scripts/load_test.py        # 轻量压测（asyncio + httpx）
├── scripts/gen_synthetic_docs.py / gen_eval_ext.py / synth_spec.py  # 合成文档/评测生成（300 文档/300 题）
├── scripts/upload_docs.py      # 批量上传（--wipe 先清旧文档）
├── eval/docs/                  # 6 份自编企业制度文档
├── eval/qa_dataset.jsonl       # 20 条评测问答
├── tests/                      # pytest
├── docker/init.sql             # CREATE EXTENSION vector
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
└── README.md
```

## 快速开始

1. 复制 `.env.example` 为 `.env`，填入两个 Key（只放服务端，不要提交）：

```bash
DEEPSEEK_API_KEY=sk-...
EMBEDDING_API_KEY=sk-...
API_KEY=local-dev-key        # 普通请求 key（演示用）
ADMIN_API_KEY=local-admin-key  # 管理员 key（删除文档用）
```

2. 启动（API + PostgreSQL/pgvector）：

```powershell
docker compose up -d --build
curl.exe http://localhost:8000/healthz          # {"status":"ok"}
```

> 宿主机端口：API `8000`，数据库 `5433`（映射到容器内 5432，避免与本机其他 PostgreSQL 冲突）。
> 注意：`docker compose up -d` 返回不代表 API 已就绪，发业务请求前先调 `/healthz` 确认。

3. 上传评测文档（在项目目录下执行）：

```powershell
foreach ($f in "travel_policy.md","leave_policy.md","info_security_policy.md","it_support_policy.md","employee_handbook.md","onboarding_guide.md") { curl.exe -s -X POST "http://localhost:8000/api/v1/documents" -H "X-API-Key: local-dev-key" -F "file=@eval/docs/$f" }
```

4. 提问：

```powershell
curl.exe -X POST "http://localhost:8000/api/v1/retrieve" -H "Content-Type: application/json" -H "X-API-Key: local-dev-key" --data-binary "@eval/ask_travel.json"
curl.exe -X POST "http://localhost:8000/api/v1/qa/ask" -H "Content-Type: application/json" -H "X-API-Key: local-dev-key" --data-binary "@eval/ask_travel.json"
```

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/healthz` | 健康检查 |
| POST | `/api/v1/documents` | 上传文档（multipart：`file`，可选 `chunk_size`、`chunk_overlap`）→ 解析、切块、向量化、入库 |
| GET | `/api/v1/documents` | 文档列表 |
| GET | `/api/v1/documents/{id}` | 单个文档信息 |
| DELETE | `/api/v1/documents/{id}` | 删除文档（级联删除 chunks） |
| POST | `/api/v1/retrieve` | 只检索不生成：`{question, top_k?, min_score?}` → `{hits: [...]}`（调试/评测用） |
| POST | `/api/v1/qa/ask` | 问答：`{question, top_k?, min_score?, engine?}` → `{answer, citations, degraded, reason, engine}`；`engine` 默认 `native`（原生 SDK），可传 `langchain`（LCEL 链）或 `agent`（工具调用 Agent，多返回 `steps`、`tool_calls`） |

> 除 `/healthz` 外，以上接口都需要请求头 `X-API-Key`（`API_KEY` 或 `ADMIN_API_KEY`）；`DELETE /documents/{id}` 只接受 `ADMIN_API_KEY`：缺/错 key → **401**，普通 key 删除 → **403**。

```powershell
# 不带 key → 401
curl.exe -X POST "http://localhost:8000/api/v1/retrieve" -H "Content-Type: application/json" --data-binary "@eval/ask_travel.json"
# 普通 key 删除 → 403；管理员 key 删除 → 200
curl.exe -X DELETE "http://localhost:8000/api/v1/documents/<id>" -H "X-API-Key: local-dev-key"
curl.exe -X DELETE "http://localhost:8000/api/v1/documents/<id>" -H "X-API-Key: local-admin-key"
```

`/api/v1/qa/ask` 返回示例：

```json
{
  "answer": "一线城市（北京、上海、广州、深圳）出差住宿标准为每人每晚不超过 500 元 [1]。",
  "citations": [
    {"chunk_id": 1, "document_id": "...", "filename": "travel_policy.md", "chunk_index": 0, "content": "...", "score": 0.7622}
  ],
  "degraded": false,
  "reason": "ok"
}
```

`reason` 取值：`ok` / `no_hit`（检索为空，拒答）/ `llm_unavailable`（模型失败，降级返回片段）。

**缓存与限流（2026-12-26 新增）**：
- `/retrieve`、`/qa/ask` 响应多一个 `"cached": true/false`；缓存 TTL 300s；上传/删除文档后旧缓存自动失效；degraded 回答不缓存；Redis 故障时 5 秒熔断 + 自动绕过；
- 限流固定窗口 60s：普通 key `/retrieve` 300 次/分、`/qa/ask` 60 次/分；管理员 key 默认豁免；超限 **429**，带 `Retry-After` 和 `X-RateLimit-Limit / Remaining / Reset`（正常响应也带这三个头）。

## 评测

**数据**：`eval/docs/` 6 份自编企业制度文档（差旅报销、请假、信息安全、IT 支持、员工手册、入职指南）；`eval/qa_dataset.jsonl` 20 条（18 条可答，2 条文档里没有的必须拒答）。每条可答题带 `expected_doc`（答案应出自哪篇文档）和 `required_keywords`（答案里必须出现的关键词）。

**指标**（`scripts/eval.py`）：

- `hit_rate` 检索命中率：预期文档出现在引用片段里的比例；
- `keyword_hit_rate` 关键词命中率：答案里包含要求关键词的比例；
- `refusal_rate` 拒答率：拒答题的答案里出现“无法回答”的比例；
- `avg_latency_ms` 平均延迟；`bad_cases` 列出未命中的题、期望/实际引用、答案摘要。

**运行**：

```powershell
docker compose exec api python scripts/eval.py --tag v1 --prompt-version v1
docker compose exec api python scripts/eval.py --tag v2 --prompt-version v2
docker compose cp api:/app/eval/report_v1.json eval/report_v1.json
docker compose cp api:/app/eval/report_v2.json eval/report_v2.json
```

**结果**（本机实测，2026-12-22）：

| 指标 | v1 | v2 |
|---|---|---|
| 检索命中率（18 条） | 1.0（18/18） | 1.0（18/18） |
| 关键词命中率（18 条） | 1.0 | 1.0 |
| 拒答率（2 条） | 1.0（2/2） | 1.0（2/2） |
| Bad Case 数 | 0 | 0 |
| 平均延迟 | 1007.5 ms | 1002.2 ms |
| 平均答案长度 | 60.0 字 | 76.7 字 |
| 分点/换行回答数 | 1 / 20 | 9 / 20 |

**结论与说明**：

- 这份 20 条评测集比较基础，两版的命中率 / 关键词 / 拒答都已到 100%（小样本“天花板效应”），**不能据此说指标提升了**；
- v2 的 Prompt 加了“先用一句话给结论、再补关键细节、引用紧跟句子”，从 `report_v2.json` 的 `answers` 看，答案结构更清晰（如“一线城市…500 元 [1]。\n\n补充说明：…”），**但答案更长（平均 60→77 字，约 +28%）**，延迟基本不变；
- 发现的隐患：相似度阈值 0.35 偏松——两条拒答题仍然召回了 3~4 个片段（是 Prompt 的拒答约束兜住的）。后续可提高阈值 / 加相关性判断 / Rerank；
- 默认 Prompt 已切到 v2（`.env` 的 `PROMPT_VERSION=v2`），v1 保留用于对比。

**排错记录（真实发生）**：第一次评测 20 条全部 `no_hit`（0 命中），先怀疑向量/阈值，随后查库发现 `documents` 是空的——删旧数据后上传步骤没成功。重新上传 6 份文档后恢复 18/18 命中。经验：**看指标异常时先确认数据在不在，再调参数/模型**。

### 中规模扩容与压测基线（2026-12-25）

**数据**：`scripts/gen_synthetic_docs.py --entities 50` 从 6 份基础制度派生 **50 个分公司/中心版本 × 6 制度 = 300 份文档**（每份 4 个不同数字事实、平均 889 字、末尾附通用附则/FAQ）；切块后 **900 chunks / 900 个 1024 维向量**。`scripts/gen_eval_ext.py` 生成 **300 条评测题**：simple 150 / complex 60 / multihop 30 / long_context 20 / no_answer 40（260 可答 + 40 拒答），带 expected_doc、required_keywords 并自动校验 ground truth。合成数据本地生成、不入 git。

**评测**（native + Prompt v2，报告 `eval/report_medium_v2.json`）：

| 指标 | 结果 |
|---|---|
| 检索命中率（260 条可答） | **96.9%**（252/260） |
| 关键词命中率 | **89.2%** |
| 拒答率（40 条无答案） | **100%**（40/40） |
| Bad Case | 35 条：hit 未命中 8 + 命中但关键词失败 27（其中 28 条回答是“无法回答”） |
| 平均延迟 | 1273.4 ms |

**Bad Case 分析**：50 个版本的制度正文几乎一样、只有数字不同，向量检索很难区分具体分公司；检索常召回“别的分公司版本”，模型看到多个冲突数字后要么按错版本作答、要么直接说资料不足。

**已做的修复 + 重评（2026-12-26，报告 `eval/report_medium_v2_fixed.json`）**：在入库时给每个 chunk 前加【文档标题】（`chunker.extract_title / add_chunk_headers`，再算 embedding 与存储），让不同分公司版本在向量和上下文里可区分；重传 300 份后同一套 300 题重评：

| 指标 | 修复前 | 修复后 |
|---|---|---|
| 检索命中率 | 96.9%（252/260） | **99.6%**（259/260） |
| 关键词命中率 | 89.2%（232/260） | **97.7%**（254/260） |
| Bad Case | 35 | **6** |
| 拒答率 | 100%（40/40） | 100%（40/40） |
| 平均延迟 | 1273.4 ms | 1268.6 ms |

剩余 6 条 Bad Case：1 条检索未命中、5 条命中但关键词失败（多为同实体多制度/多版本混入 Top5，模型看到冲突数字而拒答）；测试更新为 25 条通过（新增标题提取/注入单测）。

**压测基线**（`scripts/load_test.py`，未加缓存/限流，报告 `eval/load_baseline_*.json`）：

| 场景 | 请求/时长 | QPS | P50 | P95 | P99 | 状态 |
|---|---|---|---|---|---|---|
| `/retrieve` 20 用户，60s，爬坡 15s | 2168 / 60.4s | 35.9 | 474.5ms | 746.1ms | 985.6ms | 全部 200，0 错误 |
| `/qa/ask` 3 用户，30s，爬坡 10s | 40 / 32.5s | 1.23 | 2012ms | 3099ms | 5172ms | 全部 200，0 错误 |

压测时容器资源：api CPU ≤15%、内存约 166MB；postgres CPU 峰值约 25%、内存约 68MB。**本地 CPU/DB 远未打满，延迟主要来自外部 embedding / DeepSeek 调用** → 高并发优化优先做查询缓存、限流 429、并发控制，而不是先加机器。

### Redis 缓存与限流实测（2026-12-26）

**实测结果**（报告 `eval/load_cache_*.json`、`eval/load_rate_limit.json`；热点问句集 `eval/load_queries_hot.jsonl` = 20 个高频问题占 60% 权重）：

| 场景 | 请求/时长 | QPS | P50 | P95 | P99 | 缓存命中率 | 说明 |
|---|---|---|---|---|---|---|---|
| `/retrieve` 无缓存基线（20 用户 60s） | 2168 / 60.4s | 35.9 | 474.5ms | 746.1ms | 985.6ms | — | 普通 key |
| `/retrieve` 有缓存（20 用户 60s，同 300 题） | **6973** / 60.1s | **116.1** | 117.6ms | **364.1ms** | 507.0ms | **95.5%** | admin key 免限流便于对比 |
| `/qa/ask` 无缓存基线（3 用户 30s，随机题） | 40 / 32.5s | 1.23 | 2012ms | 3099ms | 5172ms | — | 普通 key |
| `/qa/ask` 有缓存（3 用户 30s，随机 300 题） | 66 / 31.0s | 2.13 | 1204ms | 1895ms | 2428ms | **4.5%** | 命中低，提升主要来自上游波动，不能全算缓存功劳 |
| `/qa/ask` 有缓存（3 用户 30s，热点重复问 60%） | **3138** / 30.0s | **104.5** | 20.0ms | **33.4ms** | 52.8ms | **99.7%** | 缓存只对重复/热点问题有效 |

**限流验证**（普通 key、20 用户 20s、`/retrieve`）：2400 请求里 **300 次 200 + 2100 次 429**（300 次/分卡住）；429 实测响应头：`Retry-After: 26`、`X-RateLimit-Limit: 300`、`X-RateLimit-Remaining: 0`。

**自查记录**：
- 单元测试 **30 passed**（新增缓存 key/命中、degraded 不缓存、限流 429、Redis 熔断 5 条）；
- 实测缓存：`/retrieve` 0.93s→0.015s、`/qa/ask` 1.12s→0.014s；TTL 实测 271s；上传/删除临时文档后同一问题缓存 `cached` 由 true→false→true→false（版本号 2），文档/分块数恢复 300/900；
- 故障演练：停掉 Redis 时 `/retrieve` 仍返回 200（熔断+放行），首次 Redis 故障请求从 **14.5s 降到 4.2s**（原因是 Docker 内 DNS 解析失败每次约 3.3s，一次请求曾有 4 次 Redis 调用；加 5 秒熔断后只付一次）；Redis 无持久化卷，重启后缓存清零（可接受，缓存只是加速层）；
- 限流用固定窗口（窗口边界可能有 2 倍瞬时突发），生产可换滑动窗口/令牌桶；管理员 key 豁免只是为了内部压测，不代表安全策略完整。

### 可观测性与并发（2026-12-26，第 2 步）

- **请求 ID + 阶段耗时**：每个响应带 `X-Request-ID`、`Server-Timing`（embed/search/llm 毫秒），同时打一行 JSON 日志；实测 `/qa/ask`（langchain）`embed=188.7ms / search=49.2ms / llm=1114.5ms`（总 1362ms，**LLM 占 82%**），`/retrieve` `embed=556.7ms / search=53.4ms`；
- **并发配置**：uvicorn 默认 `--workers 2`（可用 `UVICORN_WORKERS` 覆盖）；每 worker 连接池 `pool_size=5 / max_overflow=10`、信号量 `embedding=16 / llm=8`；上传接口改为同步路由，整段（解析/切块/embedding/DB）在线程池跑，不再阻塞事件循环；
- **2 worker 缓存压测**（admin key、20 用户 60s、`/retrieve`，`eval/load_cache_retrieve_2w.json`）：6224 请求、QPS 103.5、P95 421.3ms、P99 618.7ms、缓存命中 95.0%；对比单 worker 缓存（6973/QPS 116.1/P95 364.1ms）**热点命中路径没有提升、反而略降约 10%** —— 说明缓存命中路径不是 worker 瓶颈（增加 worker 同时带来连接/调度/观测开销）；worker 与信号量的价值要在缓存未命中、上传、LLM 重活路径上验证；
- **未做**：LangChain/Agent 异步链（仍走线程池包装）、冷缓存 LLM 压测；下一步见下。

### 异步客户端与冷路径压测（2026-12-26，第 2 步后半）

- **异步改造**：`embedding.embed_texts_async / embed_query_async` 用 `AsyncOpenAI`，`llm.achat` 用异步调用；`/retrieve`、`/qa/ask`（native 引擎）改为 `async def` 路由；DB 查询与同步缓存调用放 `run_in_threadpool`；LangChain / Agent 引擎仍同步，但用 `run_in_threadpool` 包装，不阻塞事件循环；异步客户端/信号量按事件循环缓存；上传保持同步路由在线程池执行；
- **冷路径开关**：请求头 `X-No-Cache: 1` 跳过缓存读/写（`scripts/load_test.py --no-cache`），用于压“缓存不命中”的真实路径；
- **实测**（admin key 免限流、`/retrieve`、`--no-cache`、每次请求都调 embedding）：

| 场景 | 请求/时长 | QPS | P50 | P95 | P99 | 错误 |
|---|---|---|---|---|---|---|
| 20 用户 60s（信号量 16/worker×2） | 1848 / 60.9s | 30.3 | 505.3ms | 1017.5ms | 1318.2ms | 0 |
| 50 用户 30s（信号量 16×2） | 1021 / 31.2s | 32.8 | 1186.6ms | 2110.4ms | 3947.7ms | 0 |
| 50 用户 30s（临时把信号量调到 32×2） | 1086 / 30.7s | 35.3 | 1049.1ms | 2055.2ms | 3213.6ms | 1 × ReadError |

**结论（如实）**：20→50 并发 QPS 基本持平（30→33），因为信号量 16×2=32 个并发 × embedding 约 1s ≈ 32 QPS，**撞的是我们自己设的保护上限**；把信号量抬到 32×2 也只到 35 QPS 且出现 1 个客户端 ReadError —— 说明**冷路径真正瓶颈在百炼 embedding 的延迟/配额（约 30~35 QPS 上限）**，不是事件循环/线程池；异步化让代码具备更高并发结构，但上游不扩容/不换配额就不会凭空翻倍。今天 embedding 单次耗时在 0.26~1.07s 间波动（比之前的无缓存基线慢），所以两轮数字只能看趋势、不能严格对比；信号量 16 仍保留为默认保护；
- **要再提速的方向**：缓存（热点）、更高质量/更高配额的 embedding、批量 embedding、限流/排队、多实例与负载均衡；这一步先把结构和观测做对。

### 实体过滤重评（第 3 步，2026-12-26）

问题：剩余 6 条 Bad Case 全是“问题里明确提到某个分公司（福州/香港/杭州），但 Top5 混入了其他分公司的同名制度”，模型看到冲突数字就拒答或答错。

做法：`app/services/entity.py` 用正则抽取“在 XX 分公司/研发中心/交付中心/销售中心/运营中心/服务中心”；`search_chunks(..., entity=...)` 在有实体时追加 `content LIKE '【实体%'` 过滤（chunk 入库时带标题前缀）；native / LangChain / Agent / `/retrieve` / `/qa/ask/stream` 都接上；没有实体的问题不过滤，不影响原 6 份文档。

重评（`eval/report_medium_v2_entity.json`，native + v2，300 题）：

| 版本 | hit_rate | keyword_hit_rate | refusal_rate | Bad Case |
|---|---|---|---|---|
| 基线 | 96.9% | 89.2% | 100% | 35 |
| + chunk 标题注入 | 99.6% | 97.7% | 100% | 6 |
| + 实体过滤 | **99.6%** | **99.6%** | 100% | **1** |

剩余 1 条 `mu238`（杭州：转正申请提前几天 + 二线城市住宿标准，两个事实分属 `onboarding_guide_11.md` 与 `travel_policy_11.md`）：Top5 没覆盖到 `onboarding_guide_11.md`；后续可用实体过滤时加大 top_k（entity_top_k）或混合检索继续治。平均延迟 1706.6ms（受上游波动影响大，不单归因于实体过滤）。

### 索引、并发去重与 SSE（第 4 步，2026-12-26）

- **HNSW**：启动时 `CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)`；`scripts/explain_hnsw.py` 实测（900 chunks）：建索引前 **Seq Scan 23.665ms** → 建索引后 **Index Scan using ix_chunks_embedding_hnsw 2.139ms**（`enable_seqscan=off` 时 1.388ms）；数据量越大收益越明显；
- **上传去重唯一约束**：`CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_sha256 ON documents (sha256)`；并发上传同一文件时，`flush/commit` 触发的 IntegrityError 会回滚并返回先入库的那份文档；实测 2 轮并发上传均 **200 + 同一个 id**，docs/chunks 恢复 300/900；
- **SSE 流式**：`POST /api/v1/qa/ask/stream`（native 引擎）：`event: token` 逐段输出、`event: done` 带 answer/citations/cached、异常 `event: error` 降级；真实调用返回 **52 个 token 事件**，第二次命中缓存 0.009s（2 个事件）；流式响应头发出后失败无法改状态码，只能发 error 事件；
- 测试更新为 **39 passed**（新增实体抽取/过滤 2 条、SSE 1 条）。

## 测试

```powershell
docker compose exec api pytest -q    # 预期 39 passed
```

- `tests/test_chunker.py`：切块（空文本、长度上限、重叠、非法参数）、标题提取与 chunk 标题注入
- `tests/test_rag.py`：mock 掉 embedding / 检索 / 大模型，测拒答、引用、降级
- `tests/test_api.py`：健康检查（免鉴权）、无 key 401、空问题 400、问答接口、LangChain engine 路由、非法 engine 422、上传 → 同文件重复上传去重 → 普通 key 删除 403 → 管理员 key 删除 200（上传用 mock embedding，数据库用真实 pgvector）
- `tests/test_langchain_rag.py`：LangChain 链的拒答 / 正常回答（假模型）/ 模型失败降级
- `tests/test_langchain_agent.py`：Agent 调工具后回答 / 不调工具拒答 / 超步数降级 / 模型失败降级（假模型）
- `tests/test_cache_and_rate_limit.py`：缓存 key、`/retrieve` 缓存命中、`X-No-Cache` 绕过、degraded 不缓存、429 限流、Redis 熔断（都用假 Redis，不依赖真实 Redis）
- `tests/test_observability.py`：X-Request-ID、阶段耗时收集、`/retrieve` 返回 `Server-Timing`
- `tests/test_async_rag.py`：异步问答链路（假 embedding/假模型）拒答与正常回答
- `tests/test_entity.py`：实体抽取（分公司/中心）与问答传实体过滤
- `tests/test_stream.py`：SSE 流式问答（假流式模型）

## 主要设计取舍

- **切块 500 / 重叠 80**（约 16%）：太大混主题且 Prompt 长；太小不完整；优先在句号/换行处断开；
- **Embedding 用百炼**：DeepSeek 没有 embedding 接口；文档和问题用同一模型同一维度（1024），维度不一致直接报错；
- **检索**：余弦距离 `<=>` 排序，`score = 1 - 距离`，先取 TopK 再按阈值过滤；
- **引用**：把检索片段编号拼进 Prompt，要求 `[n]` 引用，返回的 `citations` 与编号顺序一一对应；
- **降级**：模型超时/失败不抛 500，返回检索片段 + `degraded: true`；无命中直接拒答不调模型（省 token、避免幻觉）；
- **缓存与限流**：缓存 key 带文档版本号（上传/删除自动失效）、TTL 300s、只缓存非 degraded 结果；Redis 挂着时 5 秒熔断 + fail-open 不拖垮接口；限流 Redis 固定窗口按 API Key+接口计数，超限 429 + Retry-After；
- **Key 安全**：`.env` + `.gitignore`；`/healthz`、文档管理、评测都在服务端；前端只拿到答案和引用；
- **幂等与鉴权**：上传前用文件 SHA-256 查重，同内容再传直接返回已有文档；接口用 `X-API-Key` 区分普通/管理员权限（401 未认证 vs 403 无权限）；
- **三引擎**：主链路仍用原生 SDK（透明、可控）；另加 LangChain LCEL 版（`engine=langchain`）与 LangChain Tool Calling Agent 版（`engine=agent`）用于对比和学习，检索都复用自研 `search_chunks`，没有迁移到 LangChain 的 PGVector collection；Agent 最多 3 步（`MAX_STEPS=3`），模型没调工具就按拒答处理，超步数降级。

## 局限与可改进

- 中规模 300 文档 / 300 题：chunk 注入标题后 hit 99.6%、keyword 97.7%、Bad Case 6；加实体过滤后 hit 99.6%、keyword 99.6%、Bad Case 1（剩 1 条多跳 Top5 未覆盖第二份文档）；未做混合检索/Rerank，可继续优化；
- 阈值 0.35 偏松（拒答题仍会召回片段，靠 Prompt 兜住）；未做 Rerank / 混合检索；
- 已做 Redis 缓存 + 固定窗口限流（普通 key `/retrieve` 300/分、`/qa/ask` 60/分，admin 豁免）；已做阶段耗时（Server-Timing + JSON 日志）、2 worker、DB 连接池、上游信号量、上传线程池修复、AsyncOpenAI 异步 embedding/LLM（async 路由）、`X-No-Cache` 冷路径压测、实体过滤、HNSW 索引、sha256 唯一约束、SSE 流式；**未做** LangChain/Agent 的异步链（仍线程池包装）、混合检索/Rerank、队列/CI（可选）；固定窗口窗口边界可能瞬时 2 倍突发；Redis 无持久化卷、故障时首个请求仍有 ~3–4s DNS 超时（已用 5s 熔断压低）；SSE 只支持 native 引擎、流式开始后失败只能发 error 事件不能改状态码；
- 鉴权是简单的静态 API Key（演示用），没有用户注册/登录/JWT；单进程同步调用；
- Agent 目前是单工具（`search_docs`）、无多轮会话状态、无 LangGraph 持久化，仅用于单问；实测一个问题可能触发 1~2 次工具调用（citations 变多、token 更贵）；
- 重复上传去重在极端并发下没有数据库唯一约束兜底（理论上可能并发重复入库）；
- 900 chunks 仍是顺序扫描；更大数据量可加 HNSW / IVFFlat；
- `/qa/ask` 随机问题缓存命中很低（4.5%）：缓存只对重复/热点问题有效，不重复的问题仍要走 embedding + LLM；
- 修改检索逻辑/模型/Prompt 时不会自动失效旧缓存（key 只带文档版本号），部署时需手动 bump 文档版本或清缓存；
