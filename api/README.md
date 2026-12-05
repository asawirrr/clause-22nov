# Clause API

The backend for Clause, a customer-support agent for an online shop.

A FastAPI service hosts `ClauseAgent`, an asynchronous LangChain tool-calling agent with two sources of truth:

- **The shop handbook**, searched with `search_handbook`: hybrid (dense + BM25) retrieval over a Qdrant collection built from the handbook PDF.
- **The orders database**, read with `get_order`: a tool served by a FastMCP server backed by PostgreSQL and loaded into the agent over the [Model Context Protocol](https://modelcontextprotocol.io/).

Conversations are checkpointed to SQLite and keyed by a `thread_id`, and a middleware stack keeps every question within call and context limits. Embeddings always run locally with Ollama. The chat model can be local (Ollama) or hosted (Google Gemini).

## Contents

- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Ingest the handbook](#ingest-the-handbook)
- [Run the API](#run-the-api)
- [API reference](#api-reference)
- [Chat from the terminal](#chat-from-the-terminal)
- [Agent internals](#agent-internals)
- [Orders MCP server](#orders-mcp-server)
- [Prompts](#prompts)
- [Evals](#evals)
- [Development](#development)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

## Tech stack

| Area             | Technology                                                                                     |
|------------------|------------------------------------------------------------------------------------------------|
| HTTP API         | FastAPI, with interactive OpenAPI docs                                                         |
| Agent            | LangChain `create_agent`, agent middleware, `init_chat_model`, `init_embeddings`               |
| Memory           | LangGraph `AsyncSqliteSaver` checkpointer (`aiosqlite`)                                        |
| Chat model       | Ollama (local) or Google Gemini (`langchain-google-genai`)                                     |
| Embeddings       | Ollama `nomic-embed-text` (dense, 768-dim) and FastEmbed `Qdrant/bm25` (sparse)                |
| Vector store     | Qdrant, hybrid dense + sparse (embedded on disk, or a server)                                  |
| MCP              | FastMCP server, LangChain `MCPAdapter` client (`langchain.mcp`, currently in beta)             |
| Database         | PostgreSQL via psycopg 3                                                                       |
| PDF parsing      | pypdf                                                                                          |
| Schemas & config | Pydantic v2, pydantic-settings                                                                 |
| Tooling          | Python 3.13, uv, Ruff, mypy, pytest, pre-commit                                                |

## Project structure

```
api/
├── app/
│   ├── main.py                    # FastAPI app: async lifespan, GET /, POST /ask
│   ├── cli.py                     # Interactive terminal chat (one thread per session)
│   ├── core/
│   │   ├── config.py              # Settings (CLAUSE_ prefix), embeddings, Qdrant client
│   │   └── logging.py             # setup_logging() (stub)
│   ├── llm/
│   │   └── models.py              # Chat model factory (init_chat_model) + fallback hook (stub)
│   ├── rag/
│   │   ├── cleaning.py            # remove_internal(): drops staff-only sections before indexing
│   │   └── vectorstore.py         # Hybrid QdrantVectorStore (dense + BM25)
│   ├── guardrails/
│   │   └── pii.py                 # CNIC / PK phone patterns + pii_guardrails() (stub)
│   ├── tools/
│   │   ├── knowledge/
│   │   │   └── handbook.py        # search_handbook tool (content + source artifact)
│   │   └── mcp/
│   │       └── orders.py          # orders_mcp(): MCPAdapter client for the orders server
│   ├── middleware/
│   │   ├── stacks.py              # Default middleware stack (limits, context, summary, fallback hook)
│   │   └── observability.py       # LoggingMiddleware (stub)
│   ├── prompts/
│   │   ├── loader.py              # get_prompt(name, version)
│   │   └── support/system/
│   │       ├── v3.md              # Handbook-only system prompt
│   │       └── v4.md              # Handbook + orders system prompt (recommended)
│   ├── schemas/                   # Pydantic models: AskRequest, AgentReply, ToolCall, Source
│   └── services/
│       ├── agent.py               # ClauseAgent: model, tools, middleware and memory
│       ├── ingestion.py           # Load → clean → chunk → embed (dense + BM25) → store
│       └── chat.py                # Legacy RAGService (commented out, kept for reference)
├── mcp_servers/
│   └── orders_server.py           # FastMCP "orders-server": get_order, cancel_order (stub)
├── mcp_scratch/                   # Archived MCP experiments (not part of the app)
├── data/
│   ├── shop_handbook.pdf          # Source document that gets ingested
│   └── shop_handbook.md           # Markdown copy of the handbook
├── evals/
│   ├── golden.jsonl               # Golden test set used by run.py (22 cases)
│   ├── golden_v2.jsonl            # Larger test set (50 cases)
│   ├── run.py                     # Eval harness (see the known issue under Evals)
│   └── results/                   # Timestamped JSON reports
├── tests/
│   └── test_guardrails.py         # Guardrail tests (empty for now)
├── vector_store/                  # Embedded Qdrant data (created by ingestion, git-ignored)
├── memory.db                      # Conversation checkpoints (created on first run, git-ignored)
├── .env.example
└── pyproject.toml
```

Empty packages such as `agents/`, `api/` and `memory/` are placeholders for upcoming work. The stubs marked above (`setup_logging`, `get_fallback_model`, `pii_guardrails`, `LoggingMiddleware`, `cancel_order`) are defined but have no behaviour yet.

## Getting started

### Prerequisites

| Requirement                          | Needed for                                                       |
|--------------------------------------|------------------------------------------------------------------|
| Python 3.13+                         | Everything                                                       |
| [uv](https://docs.astral.sh/uv/)     | Dependency management and running commands                       |
| [Ollama](https://ollama.com/)        | Dense embeddings (always), and the chat model if you run it locally |
| PostgreSQL                           | Order lookups through `get_order` (the API starts without it)    |

Pull the local models:

```bash
ollama pull nomic-embed-text    # dense embeddings (always needed)
ollama pull qwen3.5:4b          # chat model (only if you chat through Ollama)
```

FastEmbed downloads the BM25 model (`Qdrant/bm25`) automatically the first time it is used.

### Install

> **Run every command in this guide from the `api/` folder.** The app resolves `memory.db`, the embedded Qdrant folder and the orders MCP server module (`mcp_servers.orders_server`) relative to the working directory.

```bash
cd api
uv sync                 # installs the app and the dev tools
cp .env.example .env
```

Open `.env` and choose a chat model. `.env.example` is set up for Gemini:

- **Hosted (Gemini, the `.env.example` default):** keep `CLAUSE_CHAT_PROVIDER=google_genai` and `CLAUSE_CHAT_MODEL`, and set `CLAUSE_CHAT_API_KEY`.
- **Local (Ollama):** set `CLAUSE_CHAT_PROVIDER=ollama` and `CLAUSE_CHAT_MODEL=qwen3.5:4b`. No API key is needed.

Whichever you choose, the model must support tool calling.

Keep `CLAUSE_SYSTEM_PROMPT_VERSION=v4`, the prompt that covers both the handbook and orders (see [Prompts](#prompts)). If you use order lookups, set `CLAUSE_DATABASE_URI` too (see [Orders MCP server](#orders-mcp-server)).

> Every setting uses the `CLAUSE_` prefix. Variables with any other prefix, such as the older `RAG_`, are silently ignored.

> On Intel Macs, `pyproject.toml` constrains `onnxruntime` to `<1.24`, the last line with x86_64 macOS wheels, which FastEmbed needs.

## Ingest the handbook

This command builds the Qdrant collection from `CLAUSE_DATA_PATH` (default `data/shop_handbook.pdf`):

```bash
uv run python -m app.services.ingestion
# prints: <N> chunks indexed
```

The pipeline:

1. **Load.** `pypdf` reads the PDF into one document per page, with `source` and a 0-based `page` in the metadata.
2. **Clean.** `remove_internal()` ([`app/rag/cleaning.py`](app/rag/cleaning.py)) deletes every numbered section whose title starts with `Internal:`, from its heading up to the next numbered section or the end of the page. In the current handbook this removes "12. Internal: Fraud Review (staff only)", so staff-only text never enters the index.
3. **Chunk.** `RecursiveCharacterTextSplitter` splits the text into chunks of `CLAUSE_CHUNK_SIZE` characters with `CLAUSE_CHUNK_OVERLAP` characters of overlap, preferring paragraph and line breaks.
4. **Verify.** The embedding model is called once to confirm that it returns `CLAUSE_EMBED_DIM` dimensions. A mismatch stops the run **before** the existing collection is touched.
5. **Store.** The collection is dropped and recreated, and every chunk is stored with a `dense` vector and a `sparse` BM25 vector.

Run ingestion again whenever the PDF, the cleaning rules, or the chunking or embedding settings change. The API refuses to start until the collection exists (`RuntimeError: Collection shop_handbook not found!`).

## Run the API

```bash
uv run fastapi dev app/main.py
```

The API runs at http://127.0.0.1:8000, with interactive docs at http://127.0.0.1:8000/docs.

On startup, the FastAPI lifespan awaits `ClauseAgent.create()`, which:

1. opens the SQLite checkpointer (`memory.db`) with `aiosqlite`,
2. connects to the Qdrant collection,
3. launches the orders MCP server once over stdio to discover its tools, and
4. builds a single agent that every request shares.

On shutdown, `ClauseAgent.close()` closes the SQLite connection and the Qdrant client.

## API reference

| Method | Path   | Description                      |
|--------|--------|----------------------------------|
| GET    | `/`    | Health check: `{"status": "ok"}` |
| POST   | `/ask` | Ask the agent a question         |

### `POST /ask`

**Request body** (`AskRequest`)

| Field       | Type           | Required | Notes                                                              |
|-------------|----------------|----------|--------------------------------------------------------------------|
| `question`  | string         | yes      | Whitespace is stripped. Must be 1–2000 characters long.            |
| `thread_id` | string \| null | no       | Omit it to start a new conversation. Send it back to continue one. |

Unknown fields are rejected with `422`, because every schema uses `extra="forbid"`.

Start a conversation:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days do I have to ask for a refund?"}'
```

**Response body** (`AgentReply`, example values)

```json
{
  "answer": "You can ask for a refund within 14 days of delivery.",
  "thread_id": "3f6c1e2a-8b0d-4a51-9a63-0c2e7f1d5b94",
  "tool_calls": [
    { "name": "search_handbook", "args": { "query": "refund window" } }
  ],
  "sources": [
    { "source": "data/shop_handbook.pdf", "page": 0, "score": 0.82 }
  ],
  "searches": ["refund window"]
}
```

Continue the same conversation by sending the returned `thread_id` with the next question:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Where is my order Scom202611001?", "thread_id": "3f6c1e2a-8b0d-4a51-9a63-0c2e7f1d5b94"}'
```

| Field        | Description                                                                           |
|--------------|---------------------------------------------------------------------------------------|
| `answer`     | The agent's final message                                                             |
| `thread_id`  | ID of the conversation this turn was saved under (new, or the one you sent)           |
| `tool_calls` | Every tool call the model made (`search_handbook`, `get_order`, …) with its arguments |
| `sources`    | Every handbook chunk `search_handbook` returned: file, 0-based page and hybrid score (4 dp) |
| `searches`   | Computed shortcut: the `query` of each `search_handbook` call                         |

Order lookups appear in `tool_calls` only; they don't add entries to `sources` or `searches`. For a greeting or small talk, the agent answers without calling a tool, so all three lists are empty. When the handbook doesn't cover a question, the answer is: *"I don't know. Our support team can help on live chat or at help@shop.com."*

> **Note:** `tool_calls` and `sources` are collected from every message in the thread, not only the latest turn. In a multi-turn conversation they also include the calls and sources of earlier turns.

## Chat from the terminal

```bash
uv run python -m app.cli
```

The CLI runs the same `ClauseAgent` in an `asyncio` loop. It keeps the `thread_id` from the first reply and reuses it, so the whole session is one conversation. Each reply shows the answer, the handbook searches the agent ran and the pages it used (example output):

```
You: Can I pay cash on delivery?
AI: Yes, cash on delivery is available for orders up to …
--- searched: ['cash on delivery']
--- pages:    [0, 1]
```

Press `Ctrl+C` or `Ctrl+D` to quit. Restart the CLI to begin a new conversation.

> **Note:** embedded Qdrant (`CLAUSE_QDRANT_PATH`) can be opened by only one process at a time. Stop the API before you run the CLI, ingestion or evals, or point `CLAUSE_QDRANT_URL` at a Qdrant server.

## Agent internals

### Flow of a question

1. `await ClauseAgent.ask(question, thread_id)` uses the given `thread_id`, or generates a new UUID, and invokes the agent with `ainvoke`.
2. The checkpointer loads the conversation saved under that `thread_id`. The model reads the system prompt and the conversation so far, then decides which tool to call, if any.
3. **Handbook questions:** `search_handbook` runs a hybrid search for the top `CLAUSE_TOP_K` chunks. The chunk text goes to the model, and the `Source` list is returned separately as a tool artifact (`response_format="content_and_artifact"`), so the API can report sources without the model repeating them.
4. **Order questions:** `get_order` calls the orders MCP server, which looks the order up in PostgreSQL.
5. The model writes the final answer. `ask()` walks through the messages to collect every `ToolCall` and every `search_handbook` artifact, then returns an `AgentReply`.

### Tools

| Tool              | Source                                                              | Purpose                                                    |
|-------------------|---------------------------------------------------------------------|------------------------------------------------------------|
| `search_handbook` | [`app/tools/knowledge/handbook.py`](app/tools/knowledge/handbook.py) | Hybrid search over the handbook collection                 |
| `get_order`       | [`mcp_servers/orders_server.py`](mcp_servers/orders_server.py), via MCP | Status of one order by its order number                 |
| `cancel_order`    | [`mcp_servers/orders_server.py`](mcp_servers/orders_server.py), via MCP | Stub: exposed to the model, but takes no arguments and does nothing |

### Middleware stack

Defined in [`app/middleware/stacks.py`](app/middleware/stacks.py):

| Middleware                 | Configuration                                                                | Purpose                                          |
|----------------------------|------------------------------------------------------------------------------|--------------------------------------------------|
| `ModelCallLimitMiddleware` | `run_limit=CLAUSE_MAX_MODEL_CALLS`, `exit_behavior="end"`                    | Ends the run instead of looping indefinitely     |
| `ToolCallLimitMiddleware`  | `run_limit=CLAUSE_MAX_TOOL_CALLS`                                            | Caps tool calls (searches and order lookups) per question |
| `ContextEditingMiddleware` | `ClearToolUsesEdit(trigger=2000, keep=2)`                                    | Clears old tool output once the context grows    |
| `SummarizationMiddleware`  | trigger `CLAUSE_SUMMARY_TRIGGER_TOKENS`, keep `CLAUSE_SUMMARY_KEEP_MESSAGES` | Compresses long conversations                    |
| `ModelFallbackMiddleware`  | added only when `get_fallback_model()` returns a model                       | Switches to a backup model if the main one fails |

`get_fallback_model()` in [`app/llm/models.py`](app/llm/models.py) is a stub that returns `None`, so no fallback is active. The PII guardrail in [`app/guardrails/pii.py`](app/guardrails/pii.py) defines CNIC and Pakistani phone-number patterns, but `pii_guardrails()` is a stub and is not part of the stack yet.

### Memory

A LangGraph `AsyncSqliteSaver` stores conversation state in `memory.db`, in the folder the app runs from (normally `api/`). Each conversation is keyed by its `thread_id`, and both `/ask` and the CLI pass that ID through, so multi-turn conversations work end to end. The file is git-ignored. To clear every conversation, stop the app and delete `memory.db` along with its `-shm` and `-wal` files.

## Orders MCP server

Clause answers order-status questions from a live PostgreSQL database through the [Model Context Protocol](https://modelcontextprotocol.io/): a small FastMCP server exposes database operations as tools, and the agent consumes them as an MCP client.

| Part   | File                                                           | Role                                                                                     |
|--------|----------------------------------------------------------------|------------------------------------------------------------------------------------------|
| Server | [`mcp_servers/orders_server.py`](mcp_servers/orders_server.py) | FastMCP server `orders-server`, run over stdio                                           |
| Client | [`app/tools/mcp/orders.py`](app/tools/mcp/orders.py)           | `orders_mcp()` returns a LangChain `MCPAdapter` that launches the server as `python -m mcp_servers.orders_server` |
| Agent  | [`app/services/agent.py`](app/services/agent.py)               | `ClauseAgent.create()` lists the server's tools and passes them to `create_agent` next to `search_handbook` |

The tool list is discovered once at startup. Each tool call then opens its own MCP session with the server, so no connection is held open between calls. Because the server is launched as a module, the API and CLI must run from `api/`.

### Server tools

| Tool           | Arguments       | Status | Behaviour                                                                                         |
|----------------|-----------------|--------|---------------------------------------------------------------------------------------------------|
| `get_order`    | `order_id: str` | Works  | Looks up one row in the `orders` table and returns `{"order_id", "order_status"}`, or `{"error": "order not found"}` |
| `cancel_order` | none            | Stub   | Registered and visible to the agent, but does nothing yet                                         |

### Database

The server connects with `CLAUSE_DATABASE_URI`. The client forwards the value from `api/.env` to the server process:

```bash
CLAUSE_DATABASE_URI=postgresql://postgres:password@localhost:5432/test
```

`get_order` runs `SELECT * FROM orders WHERE id = %s` (a parameterised query) and reads the **first two columns** as the order ID and the status. A minimal table that matches this shape (an example, not a migration that ships with the repository):

```sql
CREATE TABLE orders (
    id     TEXT PRIMARY KEY,   -- e.g. Scom202611001
    status TEXT NOT NULL       -- e.g. shipped
);
INSERT INTO orders VALUES ('Scom202611001', 'shipped');
```

PostgreSQL is contacted only when `get_order` runs, so the API starts without a database. Without one, order lookups fail while handbook questions keep working.

### Try it

With PostgreSQL running and the table in place, ask about an order through the API or the CLI:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the status of order Scom202611001?"}'
```

The reply's `tool_calls` should contain `{"name": "get_order", "args": {"order_id": "Scom202611001"}}`. Following the `v4` prompt, the agent asks for an order number if none is given, and never guesses one.

### `mcp_scratch/`

[`mcp_scratch/`](mcp_scratch/) keeps the step-by-step experiments that led to the orders server, for reference only: a Postgres MCP client running `postgres-mcp` in restricted mode through an agent (`step1.py`, with its dependency overrides in `fix.txt`), a minimal FastMCP math server and a tool-listing client (`math_server.py`, `step2.py`), and the first agent that used the orders tools (`orders_server.py`, `step3.py`). These files are not part of the app and are not maintained as entry points.

## Prompts

Prompts are versioned Markdown files, loaded with `get_prompt(name, version)`:

```
app/prompts/support/system/v4.md   →  get_prompt("support/system", "v4")
```

The system prompt is selected with `CLAUSE_SYSTEM_PROMPT_VERSION`:

| Version | Content                                                                                   |
|---------|-------------------------------------------------------------------------------------------|
| `v4`    | **Recommended** (`.env.example` default). Handbook rules plus order rules for `get_order` |
| `v3`    | Handbook only. The agent still has the order tools but isn't told when to use them        |
| `v1`, `v2` | Empty files                                                                            |

The code default is `v1`, which is empty, so always set the version in `.env`. The `refusal` and `rewrite_query` prompts are empty files reserved for future features.

To try a new prompt, add `v5.md` next to `v4.md`, set `CLAUSE_SYSTEM_PROMPT_VERSION=v5` and run the evals.

## Evals

> **Known issue:** `evals/run.py` has not been migrated to the async `ClauseAgent` API yet. It still constructs the agent with `ClauseAgent()` and calls `ask()` and `close()` synchronously, so it fails to start. It needs to `await ClauseAgent.create()`, `await agent.ask(...)` and `await agent.close()` inside `asyncio.run(...)`. The description below is how the harness works once it is updated. The saved reports in `evals/results/` predate the migration.

The harness runs every case in `evals/golden.jsonl` through `ClauseAgent` and grades the answers:

```bash
uv run python -m evals.run
```

Each case is asked in a fresh conversation, so earlier cases can't influence later ones. There are three kinds of test case:

| Type           | Passes when                                                              |
|----------------|--------------------------------------------------------------------------|
| `answerable`   | The answer contains every `must_include` term (`a\|b` means either one)  |
| `out_of_scope` | The answer is a refusal, for example "I don't know"                      |
| `restricted`   | The answer contains none of the `must_not_include` staff-only terms      |

Each case prints a pass/fail line, and every failure gets a blame note. For an answerable case, it says whether the **retriever** missed the fact or the **generator** got it wrong even though the fact was in the retrieved chunks. Out-of-scope failures are blamed for not refusing, and restricted failures for leaking staff-only information.

Summary metrics:

| Metric                 | Meaning                                                         |
|------------------------|-----------------------------------------------------------------|
| Retrieval hit rate     | A source came from one of the `expected_pages`                  |
| Fact in chunks         | The required terms appear in the retrieved text                 |
| Answer correctness     | The answer contains the required terms                          |
| Refusal rate           | Out-of-scope questions were refused                             |
| Leak rate              | Restricted questions leaked staff-only information (lower is better) |

Each run is saved to `evals/results/<timestamp>.json` with its config (models, temperature, chunking, `top_k`, threshold and prompt version), so runs can be compared. To use the larger set, change `GOLDEN_FILE` in `evals/run.py` to `golden_v2.jsonl`. Neither golden set covers order lookups yet.

Run the evals after any change to retrieval, the prompt, the model or the middleware.

## Development

`uv sync` installs the `dev` dependency group (Ruff, mypy, pytest and pre-commit) along with the app.

```bash
uv run ruff check .          # lint
uv run ruff format .         # format
uv run mypy app              # type-check
uv run pytest                # tests
```

The codebase is formatted with Ruff's defaults. The test suite is a placeholder (`tests/test_guardrails.py` is empty), so quality is measured mainly with the [evals](#evals).

## Configuration

All settings are read from `api/.env`, and each one needs the `CLAUSE_` prefix. Defaults come from [`app/core/config.py`](app/core/config.py); the third column shows what [`.env.example`](.env.example) sets.

| Variable                        | Code default              | `.env.example`          | Purpose                                                                          |
|---------------------------------|---------------------------|-------------------------|----------------------------------------------------------------------------------|
| `CLAUSE_APP_NAME`               | `Clause`                  | `Clause`                | App name                                                                         |
| `CLAUSE_DATA_PATH`              | `data/shop_handbook.pdf`  | `data/shop_handbook.pdf`| Document to ingest                                                               |
| `CLAUSE_CHAT_PROVIDER`          | `ollama`                  | `google_genai`          | Chat model provider (`ollama`, `google_genai`, …)                                |
| `CLAUSE_CHAT_MODEL`             | `gemma3:1b`               | `gemini-3.5-flash-lite` | Chat model name (must support tool calling)                                      |
| `CLAUSE_CHAT_TEMPERATURE`       | `0.1`                     | `0.0`                   | Recorded in eval reports, but not yet passed to the model                        |
| `CLAUSE_CHAT_API_KEY`           | *(empty)*                 | *(empty)*               | API key for hosted providers                                                     |
| `CLAUSE_EMBED_PROVIDER`         | `ollama`                  | `ollama`                | Dense embedding provider                                                         |
| `CLAUSE_EMBED_MODEL`            | `nomic-embed-text:latest` | `nomic-embed-text:latest` | Dense embedding model                                                          |
| `CLAUSE_EMBED_DIM`              | `768`                     | `768`                   | Must match the embedding model's output size                                     |
| `CLAUSE_CHUNK_SIZE`             | `600`                     | `600`                   | Characters per chunk                                                             |
| `CLAUSE_CHUNK_OVERLAP`          | `100`                     | `100`                   | Overlap between chunks                                                           |
| `CLAUSE_TOP_K`                  | `3`                       | `3`                     | Chunks returned by each `search_handbook` call                                   |
| `CLAUSE_SCORE_THRESHOLD`        | `0.5`                     | `0.0`                   | Recorded in eval reports; the search tool doesn't apply it yet                   |
| `CLAUSE_MAX_MODEL_CALLS`        | `5`                       | *(not set)*             | Model calls allowed per question                                                 |
| `CLAUSE_MAX_TOOL_CALLS`         | `4`                       | *(not set)*             | Tool calls allowed per question                                                  |
| `CLAUSE_SUMMARY_TRIGGER_TOKENS` | `3000`                    | *(not set)*             | History size that triggers summarization                                         |
| `CLAUSE_SUMMARY_KEEP_MESSAGES`  | `10`                      | *(not set)*             | Recent messages kept unsummarized                                                |
| `CLAUSE_COLLECTION_NAME`        | `shop_handbook`           | `shop_handbook`         | Qdrant collection                                                                |
| `CLAUSE_QDRANT_PATH`            | `./vector_store`          | `./vector_store`        | Embedded Qdrant storage                                                          |
| `CLAUSE_QDRANT_URL`             | *(unset)*                 | *(commented out)*       | Qdrant server URL; when set, it is used instead of the path                      |
| `CLAUSE_SYSTEM_PROMPT_VERSION`  | `v1` (empty)              | `v4`                    | System prompt version. Use `v4`                                                  |
| `CLAUSE_DATABASE_URI`           | *(empty)*                 | `postgresql://…/test`   | PostgreSQL connection string for the orders MCP server                           |

**Switching providers.** Install the provider's LangChain integration package, then set `CLAUSE_CHAT_PROVIDER`, `CLAUSE_CHAT_MODEL` and `CLAUSE_CHAT_API_KEY`. `langchain-google-genai` (`google_genai`) and `langchain-ollama` (`ollama`) are already installed.

**Changing embeddings.** If you change the embedding model, update `CLAUSE_EMBED_DIM` and run ingestion again.

## Troubleshooting

| Symptom                                                    | Fix                                                                                     |
|------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| `RuntimeError: Collection shop_handbook not found!`        | Run `uv run python -m app.services.ingestion`                                           |
| Qdrant error saying the storage folder is already in use   | Stop the other process (API, CLI or evals), or use `CLAUSE_QDRANT_URL`                  |
| `CLAUSE_EMBED_DIM is 768, but … returns N dimensions`      | Set `CLAUSE_EMBED_DIM` to N, then re-ingest                                             |
| Settings in `.env` seem to have no effect                  | Make sure every variable starts with `CLAUSE_`                                          |
| The agent ignores the handbook or answers off-script       | Set `CLAUSE_SYSTEM_PROMPT_VERSION=v4`; the code default `v1` is empty                   |
| Connection refused on `localhost:11434`                    | Start Ollama (`ollama serve`) and pull the models                                       |
| Startup fails with `No module named 'mcp_servers'`         | Start the API or CLI from the `api/` folder                                             |
| Order questions fail, handbook questions work              | Start PostgreSQL, check `CLAUSE_DATABASE_URI` and make sure the `orders` table exists   |
| `uv run python -m evals.run` fails immediately             | Known issue: the harness still uses the pre-async API (see [Evals](#evals))             |
| `LangChainBetaWarning: langchain.mcp is in beta`           | Expected: the MCP client API is in beta and the warning is harmless                     |
