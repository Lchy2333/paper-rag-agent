# PaperRAG Agent

[简体中文](README.md) · English

The FastAPI gateway and LangGraph orchestration service for PaperRAG. It authenticates users, runs multi-turn chats with citations, stores conversation state in PostgreSQL, and proxies document operations to the retrieval backend.

## Related repositories

| Repository | Responsibility |
| --- | --- |
| [paper-rag-backend](https://github.com/Lchy2333/paper-rag-backend) | PDF ingestion and hybrid evidence retrieval |
| [paper-rag-fronted](https://github.com/Lchy2333/paper-rag-fronted) | Vue web application |
| [paper-rag-deploy](https://github.com/Lchy2333/paper-rag-deploy) | Docker Compose orchestration and release scripts |
| [paper-rag-mcp](https://github.com/Lchy2333/paper-rag-mcp) | Model Context Protocol tools for the paper library |

## Local development

Use Python 3.12, PostgreSQL with the `psql` client, a running PaperRAG Backend, and credentials for an OpenAI-compatible chat model. Run the commands from this repository.

Create the Agent database and apply the application migrations in order.

```bash
createdb -U postgres paper_rag_agent
psql -U postgres -d paper_rag_agent -v ON_ERROR_STOP=1 -f migrations/001_init.sql
psql -U postgres -d paper_rag_agent -v ON_ERROR_STOP=1 -f migrations/002_threads_pinned.sql
psql -U postgres -d paper_rag_agent -v ON_ERROR_STOP=1 -f migrations/003_query_usage.sql
psql -U postgres -d paper_rag_agent -v ON_ERROR_STOP=1 -f migrations/004_query_usage_last_input.sql
```

Install dependencies and create your environment file.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows PowerShell, use `& .\.venv\Scripts\Activate.ps1` and `Copy-Item .env.example .env`.

| Variable | Purpose |
| --- | --- |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | OpenAI-compatible chat endpoint and credentials |
| `DATABASE_URL` | PostgreSQL connection string for `paper_rag_agent` |
| `JWT_SECRET` | Random signing secret. Generate one with `python -c "import secrets; print(secrets.token_urlsafe(48))"` |
| `RAG_BASE_URL` | Backend URL, defaults to `http://localhost:8080` |
| `RAG_API_KEY` | Service key matching `server.api_key` on the backend |
| `REGISTRATION_ENABLED` | Controls whether users can create accounts |

```bash
python -m uvicorn app.main:app --reload --port 8001
```

Check `http://localhost:8001/health` and open `http://localhost:8001/docs` for the local API schema. Register a user if registration is enabled, then sign in to obtain a token.

## API and architecture

Business requests carry `Authorization: Bearer <token>`. The gateway validates the token and supplies the backend with the trusted user ID and service key. PostgreSQL stores user and thread records, usage data, and LangGraph checkpoints.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/auth/register`, `POST /api/auth/login` | Create an account and obtain a JWT |
| `POST /api/auth/introspect` | Validate a token for another service, such as MCP |
| `POST /api/chat`, `POST /api/chat/stream` | Synchronous or SSE chat |
| `POST /api/chat/cancel`, `POST /api/approve` | Stop generation or respond to an approval request |
| `GET /api/threads`, `GET /api/threads/{id}/messages`, `GET /api/threads/{id}/usage` | List threads and load history or usage |
| `/api/documents` | List, upload, inspect, rechunk, and delete PDFs through the backend |

The graph routes tool calls through an approval guard. Eligible batches of read-only retrieval calls run concurrently. The graph restores results in call order and gives the model both successful results and per-call errors. See [architecture.md](architecture.md) for design details and [the Chinese README](README.md#图结构) for execution limits and SSE behavior.

| Path | Responsibility |
| --- | --- |
| `app/` | FastAPI endpoints, authentication, configuration, and persistence |
| `agent/` | LangGraph state, nodes, and graph assembly |
| `core/`, `tools/` | Tool dispatch, backend proxy, and tool definitions |
| `migrations/`, `tests/` | Database migrations and automated tests |

## Testing and deployment

```bash
python -m pytest tests -v
```

Unit and API tests use simulated model or tool calls and test fixtures. Use the Deploy repository for Compose deployment and set `APP_ENV=prod` with explicit database and credential settings.
