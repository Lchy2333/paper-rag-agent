# paper-rag-agent

学术论文检索 + RAG agent：**FastAPI + LangGraph** 服务。

由 paper-rag-agent-MVP 升级而来：自研 StateGraph 引擎替换为官方 `langgraph`，新增 FastAPI 服务层。
已落地**多用户隔离 + 对话持久化**（PostgreSQL checkpointer + JWT 认证 + 线程归属绑定）+ **BFF 文档管理转发**（前端经 agent 中转访问 RAG）。

> **生产部署**：已容器化（`Dockerfile`，单 worker）。完整编排（postgres + rag + agent + fronted）
> 在 [paper-rag-deploy](https://github.com/Lchy2333/paper-rag-deploy) 仓，`docker compose up -d --build` 一键拉起。

## 项目结构

```
app/                  # FastAPI 服务层
  main.py               # 应用入口：lifespan 构建 graph / PostgresSaver / 挂路由
  config.py             # pydantic-settings 读 .env（含 LLM_* / DATABASE_URL / JWT_SECRET，带启动校验）
  schemas.py            # Pydantic 请求/响应模型
  auth.py               # bcrypt 密码哈希 + JWT 签发/验签 + get_current_user 依赖
  db.py                 # users / threads / audit_logs / query_usage 仓储
  errors.py             # 异常分类（LLM 错误 → 502/429/500 语义化响应）
  api/chat.py           # POST /chat（认证 + 线程归属校验）
  api/approve.py        # POST /approve（HITL 审批，归属校验 + 审计）
  api/auth.py           # POST /auth/register / /auth/login / /auth/introspect
  api/threads.py        # GET/PATCH/DELETE /threads（列表 / 改名 / 置顶 / 删除）
  api/documents.py      # 文档管理转发（BFF：前端经 agent 中转 RAG，可信身份注入 + 删除审计）
  api/health.py         # GET /health（分层：status 存活 / checks 就绪）
  api/llm_check.py      # POST /api/llm/check（LLM 就绪验证，BYOK 复用）
agent/                # LangGraph 层
  state.py              # AgentState（messages / route 通道）
  nodes.py              # call_llm / call_tool / guard_node（审批；call_llm 记录 LLM 健康被动信号）
  graph.py              # 官方 StateGraph 组装 ReAct 图（含 HITL 护栏）
core/                 # 核心抽象层（与业务无关）
  tool.py / registry.py / dispatcher.py / retry.py
  rag_proxy.py          # BFF 转发器：注入可信 X-User-ID + X-API-Key，上传大超时
  llm_probe.py          # LLM 就绪探针（max_tokens=1）+ 被动信号 tracker
  usage.py              # token 用量统计（UsageCallbackHandler，callback 采集，节点零改动）
  model_limits.py       # 模型上下文窗口/输入预算（models.dev 目录 + TTL 缓存 + .env 覆盖）
tools/                # 具体工具
  RAGtools.json         # RAG 接口声明（一个接口 = 一段配置）
  http_tool.py          # 通用 HTTP 工具（自动注入 X-User-ID 头）
migrations/           # 数据库迁移脚本（001 建表 / 002 置顶列 / 003 用量表 / 004 上下文水位列）
tests/                # 测试
```

## 图结构

```
                          START
                            │
                            ▼
        ┌─────────────────► call_llm ──(无 tool_calls)──► END
        │                   │
        │                   │ (有 tool_calls)
        │                   ▼
        │                 guard ──(approve / noop)──► call_tool
        │                   │                             │
        │                   │ (reject)                    │
        └───────────────────┴─────────────────────────────┘
                回到 call_llm：reject 时跳过工具，下一轮仍可能再产 tool_calls

循环没有次数上限，唯一出口是 call_llm 的「无 tool_calls」分支；
兜底靠框架 recursion_limit——⚠️ langgraph 1.x 默认已改为 10007（可环境变量覆盖），
等于无保险丝；应在 invoke config 显式设置（如 25），超出抛 GraphRecursionError。
```

## 流式对话与随时停止（SSE，2026-10 上线）

前端对话走 **`POST /api/chat/stream`**（SSE 流式），后端把图执行过程实时推给浏览器，不再"憋一口气回答完"：

```
event: session  → 会话 ID（最先发；新会话前端据此才能调用取消）
event: usage    → token 用量快照（请求开始推基线，之后每轮 LLM 调用结束推一次）
event: stage    → 阶段进度（"正在理解问题…""检索中 · 向量化…""检索完成 · 命中 N 条"）
event: token    → 最终回答逐字输出（打字机效果）
event: approval → HITL 挂起，等待审批
event: cancel   → 用户主动停止（前端 POST /chat/cancel 触发）
event: done     → 正常跑完
event: error    → 执行失败
```

- **三种事件源**：`graph.stream(stream_mode=["values","custom","messages"])`——`custom`（节点/工具插桩的阶段进度）、`messages`（LLM 逐字 token）、`values`（检测审批挂起）。
- **节点插桩**：`call_llm` / `call_tool` 用 `get_stream_writer()` 发阶段事件；`HttpTool` 消费 RAG 的 `/search` SSE 进度（`search_rag` 标记 `"streaming": true`）。
- **用同步 `graph.stream` 而非 `astream`**：`PostgresSaver` 只实现了同步 checkpoint 方法，`astream` 会抛 `NotImplementedError`（已在 `/chat/stream` 注释说明）。
- **主动停止**：`/chat/cancel` 设置取消标记（`threading.Event`）；`call_llm` 的队列消费者每轮最多等待 0.5 秒并检查标记，收到 chunk 后也检查，无需等待下一个 chunk。取消时抛 `GenerationCancelled`，SSE 以 `event: cancel` 收尾。数据到达即返回，不会固定延迟 0.5 秒；首响应期限不重置，短轮询不触发重试。此机制不强杀上游读取线程；同步工具仍在调用前检查，执行中不能立即停止。
- **Token 用量统计（2026-10）**：`core/usage.py` 的 `UsageCallbackHandler` 挂 `config["callbacks"]`（节点零改动），`on_llm_end` 读 `usage_metadata` 累加（含子图内调用）；`event: usage` 载荷含 `query_total`（本次 query 增量）与 `session_total`（会话累计，基线 = SUM `query_usage` 表）。请求结束落库（`finally`，cancel/error 也落），前端消息下方 + 底部栏展示。
- **上下文占用（2026-10）**：`core/model_limits.py` 在 lifespan 解析一次模型限额，算成 **输入预算** `input_budget`（`min(输入上限, 窗口 − 输出预留) − 安全余量`），注入 `UsageCallbackHandler`。`event: usage` 追加四个字段：

  | 字段 | 含义 |
  |---|---|
  | `context_window` | 模型上下文窗口（tokens），写死/目录值 |
  | `context_budget` | 输入预算（分母），前端占用率的分母 |
  | `context_used` | **最近一轮** LLM 调用的 `input_tokens`（水位，覆盖不累加） |
  | `context_ratio` | `context_used / context_budget`，预算未知或未调用过模型时为 `null` |

  分母用输入预算而非窗口：input 是主动重发的、超限直接 400；output 有 `max_output` 硬上限且不计入下次 input（不会二次入场），故只用 `last_input` 当水位。前端底部提示栏渲染"环形进度 + 百分比"（<60% 常规 / 60–85% 提醒 / >85% 警示）。
- **上下文水位持久化（2026-10）**：`query_usage` 增列 `last_input_tokens`（迁移 004），每次 query 结束与用量一起落库；`GET /api/threads/{thread_id}/usage` 返回会话累计（SUM）与最近一次的水位，前端切换会话/刷新页面时据此恢复环形指示器，不必等下一次 LLM 调用。历史行默认 0 → `context_ratio = null` → 前端隐藏，不展示假数据。
  `LLM_CONTEXT_WINDOW > 0` 时直接用该值、**完全不访问网络**；为 `0` 才回退 `https://models.dev/api.json`，按 `LLM_PROVIDER_ID + LLM_MODEL` 查 `limit.context/input/output`（TTL 24h，拉取失败沿用旧缓存）。
- **踩坑：worker 线程丢回调（2026-10 已修）**：`iter_stream_with_guard` 把 LLM 流搬到工作线程消费，而 LangChain 回调上下文存于 contextvar（线程局部）→ `on_llm_end` 静默失效、用量恒为 0。已用 `contextvars.copy_context()` + `ctx.run()` 恢复主线程上下文（详见 architecture.md §14.6 / §15.5）。
- 原 `/api/chat`（一次性 JSON）保留做兼容/兜底。

## 架构总览

```
用户 ──► Agent 服务（多副本，无状态编排）
          ├─ /auth/register · /auth/login   → 签发 JWT
          ├─ get_current_user               → 验签得 user_id（可信）
          ├─ /chat · /approve · /threads    → threads 归属校验（越权 403）
          ├─ /api/documents/*               → BFF 转发 RAG（可信身份 + 服务端持有 API Key）
          ├─ /health                        → 分层健康检查（status 存活 / checks 就绪）
          ├─ /api/llm/check                 → LLM 就绪验证（BYOK 复用）
          ├─ PostgresSaver                  → 对话落盘（库 paper_rag_agent）
          └─ HttpTool → X-API-Key + X-User-ID
                │
                ▼
        RAG 服务（Go）：UserContext 读 X-User-ID → 文档级隔离
```

> **BFF 原则**：前端只连 Agent（唯一入口）。文档管理经 `/api/documents/*` 由 Agent 转发到 RAG，
> `X-User-ID` 从 JWT 验签得到（前端无法伪造）、`X-API-Key` 只在 Agent 进程持有（浏览器不可见）。
> 前端健康状态也读 Agent `/health` 的 `checks`，不直连 RAG（见 `app/api/health.py`）。

## 快速开始

### 1. 准备 PostgreSQL

- 建库：`paper_rag_agent`（与 RAG 的 `paper_rag` 分库，共用同一 PG 实例）
- 执行迁移（幂等，可重复跑）：
  - `migrations/001_init.sql`：users / threads / audit_logs
  - `migrations/002_threads_pinned.sql`：threads 加 pinned 列
  - `migrations/003_query_usage.sql`：query_usage 表（token 用量明细，会话累计的事实源）
  - `migrations/004_query_usage_last_input.sql`：query_usage 加 `last_input_tokens`（上下文水位）
- `checkpoints` 系列表由 `PostgresSaver.setup()` 启动时自动创建

### 2. 配置 .env

```bash
copy .env.example .env
# 必填：LLM_BASE_URL / LLM_API_KEY / LLM_MODEL、DATABASE_URL、JWT_SECRET
```

关键项：

```
# 环境标识：dev（仅告警缺失）/ prod（关键配置缺失拒绝启动）
APP_ENV=dev
# LLM 接入（OpenAI 兼容协议，可指向任意兼容服务：火山方舟 / DeepSeek / OpenAI…）
LLM_BASE_URL=https://ark.cn-beijing.volces.com/api/plan/v3/
LLM_API_KEY=your-llm-api-key
LLM_MODEL=deepseek-v4-flash
# 上下文窗口（tokens）：>0 直接用（火山 deepseek-v4-flash 标称 1049K，写死 1048576）；0 = 回退查 models.dev
LLM_CONTEXT_WINDOW=1048576
# models.dev 目录中的 provider 条目（火山 Agent Plan 为 volcengine-coding-plan）
LLM_PROVIDER_ID=volcengine-coding-plan
RAG_BASE_URL=http://localhost:8080
RAG_API_KEY=your-rag-api-key
DATABASE_URL=postgresql://postgres:密码@localhost:5432/paper_rag_agent
JWT_SECRET=<随机串，python -c "import secrets; print(secrets.token_urlsafe(48))">
JWT_EXPIRE_MINUTES=10080
```

> ⚠️ **启动校验**（`app/config.py` `ensure_runtime()`）：LLM 三要素（base_url/api_key/model）缺失 → 拒绝启动；
> `APP_ENV=prod` 时 JWT_SECRET / RAG_API_KEY / 生产库缺失也拒绝启动。密钥一律零默认值，不提供兜底 key。

### 3. 创建用户并启动

```bash
# 建库建表后，用注册接口或直接插库创建用户（如 admin）
uvicorn app.main:app --reload --port 8001
```

## 测试

```bash
.venv\Scripts\activate
pytest tests\ -v
```

测试用 FakeClient 模拟 LLM，不依赖真实网络与数据库。

## API

| 端点 | 方法 | 认证 | 说明 |
|---|---|---|---|
| `/health` | GET | 无 | 分层健康检查：`status`（存活=agent+db）供编排 / `checks`（db/rag/llm 就绪）供前端 |
| `/api/auth/register` | POST | 无 | 注册（201 / 400 / 403 / 409 / 422；`REGISTRATION_ENABLED=false` 时 403 关闭） |
| `/api/auth/login` | POST | 无 | 登录 → JWT（200 / 401 / 403） |
| `/api/auth/introspect` | POST | Bearer | 服务间身份校验：JWT → `{user_id, username, disabled, exp}`（供 MCP 等后端服务换取可信身份，部署时应限内网访问） |
| `/api/chat` | POST | Bearer | 对话（新会话 / 续聊 / 审批挂起）——一次性返回，兼容/兜底 |
| `/api/chat/stream` | POST | Bearer | **流式对话（SSE）**：阶段进度 + 逐字回答 + 审批挂起 + 随时停止 |
| `/api/chat/cancel` | POST | Bearer | **中断**指定会话正在进行的生成（幂等，归属校验） |
| `/api/approve` | POST | Bearer | HITL 审批（越权 403 / 不存在 404） |
| `GET /api/threads` | GET | Bearer | 列自己的会话（置顶优先） |
| `GET /api/threads/{id}/usage` | GET | Bearer | 会话累计用量 + 上下文占用（切换会话时恢复展示） |
| `PATCH /api/threads/{id}` | PATCH | Bearer | 改名 / 置顶 |
| `DELETE /api/threads/{id}` | DELETE | Bearer | 删除会话（连带对话快照） |
| `GET /api/documents` | GET | Bearer | 文档列表（BFF 转发 RAG） |
| `POST /api/documents` | POST | Bearer | 上传 PDF（BFF 转发，大超时；RAG 异步摄入） |
| `GET /api/documents/{id}` | GET | Bearer | 文档详情（BFF 转发） |
| `POST /api/documents/{id}/rechunk` | POST | Bearer | 重新分块（BFF 转发） |
| `DELETE /api/documents/{id}` | DELETE | Bearer | 删除文档（BFF 转发 + 审计留痕） |
| `POST /api/llm/check` | POST | Bearer | LLM 就绪验证（BYOK：用户自测 base_url/api_key/model） |

**认证方式**：所有业务接口需 `Authorization: Bearer <JWT>` 头；JWT 由 `/api/auth/login` 签发。

```bash
# 1. 登录拿 token
curl -s -X POST http://localhost:8001/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"..."}'

# 2. 带 token 对话（一次性返回，兼容）
curl -s -X POST http://localhost:8001/api/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{"query":"当前数据库中有哪些已向量化的文档？"}'

# 3. 流式对话（SSE：-N 关闭缓冲，看阶段进度 + 逐字回答）
curl -N -X POST http://localhost:8001/api/chat/stream \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{"query":"当前数据库中有哪些已向量化的文档？"}'
```

**多用户隔离**：会话按 `threads` 表绑定 `thread_id ↔ user_id`，跨用户访问返回 403；
`user_id` 经 LangGraph config → Dispatcher → HttpTool 注入 `X-User-ID` 头传给 RAG，
实现文档级隔离（admin 为全库超级用户，由 RAG 侧 `server.admin_users` 配置）。

## RAG 接口接入

在 `tools/RAGtools.json` 中新增一段配置即可，无需改代码。配置项：

- `description`：给 LLM 看的函数描述
- `path`：接口路径，`/api/v1/documents/:id` 形式的 `:param` 会替换为参数值
- `method`：HTTP 方法（GET / POST / DELETE / ...）
- `schema`：OpenAI 工具调用参数 schema（`type` / `properties` / `required`）

> 注意：`user_id` 不要写进 schema——它由 `HttpTool` 从认证上下文自动注入 `X-User-ID` 头，
> LLM 不应看到、也无法伪造。`ask_rag` 工具已移除（ask 是 RAG 侧全局检索接口，仅管理员直接调用）。
