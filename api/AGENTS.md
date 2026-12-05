# AGENTS.md: api

Async LangChain tool-calling agent (`ClauseAgent`) served by FastAPI. Tools: `search_handbook` (Qdrant hybrid dense + BM25) and `get_order` (FastMCP server over PostgreSQL). Memory: async SQLite checkpointer keyed by `thread_id`.

## Commands

Run from `api/`. The MCP server starts as `python -m mcp_servers.orders_server` and does not resolve from any other directory.

```bash
uv sync                                   # install app + dev tools
uv run python -m app.services.ingestion   # (re)build the vector index
uv run fastapi dev app/main.py            # API on :8000 (POST /ask)
uv run python -m app.cli                  # terminal chat
uv run python -m evals.run                # golden-set evals
uv run ruff check . && uv run ruff format . && uv run mypy app && uv run pytest
```

Embedded Qdrant allows **one process at a time**. Stop the API before you run the CLI, ingestion or evals.

## Map

| Path                         | Owns                                                       |
|------------------------------|------------------------------------------------------------|
| `app/services/agent.py`      | `ClauseAgent`: `await create()`, `await ask()`, reply assembly |
| `app/tools/knowledge/`       | `search_handbook` returns content plus a `Source` artifact      |
| `app/tools/mcp/orders.py`    | MCP client adapter for the orders server                   |
| `mcp_servers/orders_server.py` | FastMCP server: `get_order` works, `cancel_order` is a stub |
| `app/middleware/stacks.py`   | Call limits, context editing, summarization, fallback      |
| `app/prompts/support/`       | Versioned prompts, `get_prompt(name, version)`             |
| `app/rag/`                   | Vector store, `Internal:` section stripping                |
| `app/core/config.py`         | Settings (`CLAUSE_` prefix, read from `.env`)              |
| `evals/`                     | Golden sets, runner, timestamped results                   |
| `mcp_scratch/`               | Reference experiments only. Do not import or extend.       |

## Conventions

- **Async end to end.** Use `ainvoke` and async I/O. Never block the event loop.
- **Config through settings.** Add a field to `Settings`, document it in `.env.example`, and never hard-code models, paths or URIs.
- **Prompts are immutable.** Add `vN+1.md` instead of editing a released version, then set `CLAUSE_SYSTEM_PROMPT_VERSION` and run the evals.
- **Tools.** Give each one a typed signature, a precise docstring (the model reads it), and bounded output. Database access uses parameterised SQL only.
- **Schemas.** Every API and agent payload is a Pydantic model in `app/schemas/`.
- **Style.** Ruff defaults, type hints on public functions, no dead code or commented-out blocks.

## Definition of done

1. Ruff, mypy and pytest pass.
2. Changes to retrieval, prompts, models, tools or middleware come with an eval run and no regression in hit rate, correctness or refusal rate. Leak rate stays at **0**.
3. A changed ingestion or embedding config means re-running ingestion. Embedding dimension must match `CLAUSE_EMBED_DIM`.
4. `README.md` reflects any change to behaviour, settings or commands.

## Boundaries

- Never commit `.env`, `memory.db`, `vector_store/` or real customer data.
- Never index or return `Internal:` content, and never let the agent guess an order number or policy.
- Ask before you change the public `/ask` contract (`AgentReply`), delete eval results or modify `uv.lock` by hand.
