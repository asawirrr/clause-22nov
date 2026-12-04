# Clause API

The backend for Clause, a customer-support agent that answers questions from the shop handbook.

A FastAPI app serves `ClauseAgent`, a LangChain tool-calling agent. The agent has one tool, `search_handbook`, which runs hybrid (dense + BM25) search over a Qdrant collection built from the handbook PDF. Conversations are checkpointed to SQLite and keyed by a `thread_id`, and a middleware stack keeps every question within call and context limits. By default everything except the chat model runs locally with Ollama.

An **orders MCP server** backed by PostgreSQL is also in progress. It exposes order lookups as MCP tools and can already be started and queried on its own, but it is **not yet connected to `ClauseAgent`** (see [Orders MCP server](#orders-mcp-server-in-progress)).

## Contents

- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Ingest the handbook](#ingest-the-handbook)
- [Run the API](#run-the-api)
- [API reference](#api-reference)
- [Chat from the terminal](#chat-from-the-terminal)
- [Agent internals](#agent-internals)
- [Orders MCP server (in progress)](#orders-mcp-server-in-progress)
- [Prompts](#prompts)
- [Evals](#evals)
- [Development](#development)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

## Tech stack

- **FastAPI**: HTTP API and interactive docs
- **LangChain**: `create_agent`, agent middleware, `init_chat_model`, `init_embeddings` and the `MCPAdapter` MCP client
- **LangGraph checkpoint (SQLite)**: per-thread conversation memory
- **Ollama**: local chat model and dense embeddings (`nomic-embed-text`, 768-dim)
- **Google Gemini** (optional): hosted chat model through `langchain-google-genai`
- **FastEmbed**: sparse BM25 embeddings (`Qdrant/bm25`)
- **Qdrant**: hybrid dense + sparse vector store (embedded on disk, or a server)
- **FastMCP + psycopg 3**: the orders MCP server and its PostgreSQL access
- **Pydantic v2 / pydantic-settings**: request and response schemas, and configuration from `.env`
- **Ruff, mypy, pytest, pre-commit**: development tooling (the `dev` dependency group)

## Project structure

```
api/
├── app/
│   ├── main.py                    # FastAPI app: lifespan, GET /, POST /ask
│   ├── cli.py                     # Interactive terminal chat (keeps one thread per session)
│   ├── core/
│   │   ├── config.py              # Settings (CLAUSE_ prefix), embeddings, Qdrant client
│   │   └── logging.py             # setup_logging() (stub, not wired in yet)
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
│   │       └── orders.py          # orders_mcp(): MCP client for the orders server + smoke check
│   ├── middleware/
│   │   ├── stacks.py              # Default middleware stack (limits, context, summary, fallback hook)
│   │   └── observability.py       # LoggingMiddleware (stub, not wired in yet)
│   ├── prompts/
│   │   ├── loader.py              # get_prompt(name, version)
│   │   └── support/
│   │       └── system/v3.md       # Active system prompt
│   ├── schemas/                   # Pydantic models: AskRequest, AgentReply, ToolCall, Source
│   └── services/
│       ├── agent.py               # ClauseAgent: agent + tools + middleware + memory
│       ├── ingestion.py           # Load → clean → chunk → embed (dense + BM25) → store
│       └── chat.py                # Legacy RAGService (commented out, kept for reference)
├── mcp_servers/
│   └── orders_server.py           # FastMCP "orders-server": get_order (Postgres), cancel_order (stub)
├── mcp_scratch/                   # Archived MCP learning experiments (not part of the app)
├── data/
│   ├── shop_handbook.pdf          # Source document that gets ingested
│   └── shop_handbook.md           # Markdown copy of the handbook
├── evals/
│   ├── golden.jsonl               # Golden test set used by run.py (22 cases)
│   ├── golden_v2.jsonl            # Larger test set (50 cases)
│   ├── run.py                     # Eval harness
│   └── results/                   # Timestamped JSON reports
├── tests/
│   └── test_guardrails.py         # Guardrail tests (empty for now)
├── vector_stores/                 # Embedded Qdrant data (created by ingestion, not tracked)
├── memory.db                      # Conversation checkpoints (created on first run, not tracked)
├── .env.example
└── pyproject.toml
```

Empty packages such as `agents/`, `api/` and `memory/` are placeholders for upcoming work. The stubs marked above (`setup_logging`, `get_fallback_model`, `pii_guardrails`, `LoggingMiddleware`, `cancel_order`) exist but don't do anything yet.

## Getting started

### Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/), running locally
- PostgreSQL (optional: only needed for the [orders MCP server](#orders-mcp-server-in-progress))

Pull the local models:

```bash
ollama pull nomic-embed-text    # dense embeddings (always needed)
ollama pull qwen3.5:4b          # chat model (only needed if you use Ollama for chat)
```

FastEmbed downloads the BM25 model (`Qdrant/bm25`) automatically the first time it is used.

### Install

Run every command in this guide from the `api/` folder.

```bash
cd api
uv sync                 # installs the app and the dev tools
cp .env.example .env
```

Open `.env` and choose a chat model. `.env.example` is set up for Gemini:

- **Hosted (Gemini, the `.env.example` default):** keep `CLAUSE_CHAT_PROVIDER=google_genai` and `CLAUSE_CHAT_MODEL`, and put your key in `CLAUSE_CHAT_API_KEY`.
- **Local (Ollama):** set `CLAUSE_CHAT_PROVIDER=ollama` and `CLAUSE_CHAT_MODEL=qwen3.5:4b`. No API key is needed.

Keep `CLAUSE_SYSTEM_PROMPT_VERSION=v3`. It is the only system prompt with content (see [Prompts](#prompts)).

> Every setting uses the `CLAUSE_` prefix. If you have an older `.env` that uses `RAG_`, rename the variables, because settings with the old prefix are silently ignored.

> On Intel Macs, `pyproject.toml` pins `onnxruntime<1.24`, the last release with x86_64 macOS wheels, which FastEmbed needs.

## Ingest the handbook

This command builds the Qdrant collection from `CLAUSE_DATA_PATH` (default `data/shop_handbook.pdf`). Each chunk gets a `dense` vector and a `sparse` BM25 vector.

Before chunking, `remove_internal()` ([`app/rag/cleaning.py`](app/rag/cleaning.py)) deletes every numbered section whose title starts with `Internal:`, from the heading up to the next numbered section or the end of the page. In the current handbook that removes "12. Internal: Fraud Review (staff only)". Staff-only text therefore never enters the index, so the agent can't retrieve it.

```bash
uv run python -m app.services.ingestion
# prints: <N> chunks indexed
```

Run it once, and again whenever the PDF, the cleaning rules or the chunking or embedding settings change. Each run deletes the collection and rebuilds it. Before deleting anything, it checks that the embedding model's output size matches `CLAUSE_EMBED_DIM` and stops with an error if it doesn't.

The API refuses to start if the collection doesn't exist (`RuntimeError: Collection shop_handbook not found!`).

## Run the API

```bash
uv run fastapi dev app/main.py
```

The API runs at http://127.0.0.1:8000, with interactive docs at http://127.0.0.1:8000/docs.

One `ClauseAgent` is created when the app starts (FastAPI lifespan). Every request shares it, and its Qdrant client is closed on shutdown.

## API reference

| Method | Path   | Description                         |
|--------|--------|-------------------------------------|
| GET    | `/`    | Health check: `{"status": "ok"}`    |
| POST   | `/ask` | Ask the agent a question            |

### `POST /ask`

**Request body** (`AskRequest`)

| Field       | Type            | Required | Notes                                                              |
|-------------|-----------------|----------|--------------------------------------------------------------------|
| `question`  | string          | yes      | Whitespace is stripped. Must be 1–2000 characters long.            |
| `thread_id` | string \| null  | no       | Omit it to start a new conversation. Send it back to continue one. |

Unknown fields are rejected with `422`, because every schema uses `extra="forbid"`.

Start a conversation:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days do I have to ask for a refund?"}'
```

**Response body** (`AgentReply`)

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
  -d '{"question": "Does that apply to electronics too?", "thread_id": "3f6c1e2a-8b0d-4a51-9a63-0c2e7f1d5b94"}'
```

| Field        | Description                                                                   |
|--------------|-------------------------------------------------------------------------------|
| `answer`     | The agent's final message                                                     |
| `thread_id`  | ID of the conversation this turn was saved under (new or the one you sent)    |
| `tool_calls` | Every tool call the model made, with its arguments                           |
| `sources`    | Every chunk the tools returned: file, page (0-based) and hybrid score (4 dp)  |
| `searches`   | Computed shortcut: the `query` of each `search_handbook` call                |

For a greeting or small talk, the agent answers without searching, so `tool_calls`, `sources` and `searches` are empty. When the handbook doesn't cover a question, the answer is: *"I don't know. Our support team can help on live chat or at help@shop.com."*

> **Note:** `tool_calls` and `sources` are collected from every message in the thread, not only the latest turn. In a multi-turn conversation they can therefore also include the calls and sources of earlier turns.

## Chat from the terminal

```bash
uv run python -m app.cli
```

This starts an interactive loop. The CLI keeps the `thread_id` from the first reply and reuses it, so the whole session is one conversation and the agent remembers earlier questions. Each reply shows the answer, the searches the agent ran and the pages it used (example output):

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

1. `ClauseAgent.ask(question, thread_id)` uses the given `thread_id`, or generates a new UUID, and sends the question to the agent.
2. The checkpointer loads the conversation saved under that `thread_id`. The model reads the system prompt and the conversation so far, then decides whether to call `search_handbook`.
3. The tool runs a hybrid search for the top `CLAUSE_TOP_K` chunks. It returns the chunk text to the model and the `Source` list as a separate artifact (`response_format="content_and_artifact"`).
4. The model writes the final answer. `ask()` walks through the messages to collect every `ToolCall` and `Source`, then returns an `AgentReply`.

### Middleware stack

Defined in [`app/middleware/stacks.py`](app/middleware/stacks.py):

| Middleware                 | Configuration                                                                | Purpose                                          |
|----------------------------|------------------------------------------------------------------------------|--------------------------------------------------|
| `ModelCallLimitMiddleware` | `run_limit=CLAUSE_MAX_MODEL_CALLS`, `exit_behavior="end"`                    | Ends the run instead of looping forever          |
| `ToolCallLimitMiddleware`  | `run_limit=CLAUSE_MAX_TOOL_CALLS`                                            | Caps the searches per question                   |
| `ContextEditingMiddleware` | `ClearToolUsesEdit(trigger=2000, keep=2)`                                    | Clears old tool output once the context grows    |
| `SummarizationMiddleware`  | trigger `CLAUSE_SUMMARY_TRIGGER_TOKENS`, keep `CLAUSE_SUMMARY_KEEP_MESSAGES` | Compresses long conversations                    |
| `ModelFallbackMiddleware`  | only added when `get_fallback_model()` returns a model                       | Switches to a backup model if the main one fails |

`get_fallback_model()` in [`app/llm/models.py`](app/llm/models.py) is a stub that returns `None`, so the fallback is not active yet. The PII guardrail in [`app/guardrails/pii.py`](app/guardrails/pii.py) defines CNIC and Pakistani phone-number patterns, but `pii_guardrails()` is a stub and is not part of the stack yet.

### Memory

A LangGraph `SqliteSaver` stores conversation state in `memory.db`, in the folder you run the app from (normally `api/`). Each conversation is keyed by its `thread_id`, and both `/ask` and the CLI pass that ID through, so multi-turn conversations work end to end. The file is git-ignored. Delete `memory.db` (and its `-shm` / `-wal` files) to clear all conversations.

## Orders MCP server (in progress)

This is the first step towards letting Clause answer order-status questions from a live database, not only from the handbook. It uses the [Model Context Protocol](https://modelcontextprotocol.io/): a small server exposes database operations as tools, and the app connects to it as an MCP client.

| Part   | File                                                           | What it does                                                                    |
|--------|----------------------------------------------------------------|---------------------------------------------------------------------------------|
| Server | [`mcp_servers/orders_server.py`](mcp_servers/orders_server.py) | FastMCP server `orders-server`, run over stdio                                  |
| Client | [`app/tools/mcp/orders.py`](app/tools/mcp/orders.py)           | `orders_mcp()` returns a LangChain `MCPAdapter` that starts the server as a subprocess (`python -m mcp_servers.orders_server`) and connects to it |

Server tools:

| Tool           | Arguments       | Status | Behaviour                                                                                         |
|----------------|-----------------|--------|---------------------------------------------------------------------------------------------------|
| `get_order`    | `order_id: str` | Works  | Looks up one row in the `orders` table and returns `{"order_id", "order_status"}`, or `{"error": "order not found"}` |
| `cancel_order` | none            | Stub   | Registered, but does nothing yet                                                                  |

> **Not wired in yet:** `ClauseAgent` still has only `search_handbook`. `/ask`, the CLI and the evals don't use the orders tools.

### Database

The server connects with `CLAUSE_DATABASE_URI`, which it reads from `api/.env`:

```bash
CLAUSE_DATABASE_URI=postgresql://postgres:password@localhost:5432/test
```

`get_order` runs `SELECT * FROM orders WHERE id = %s` (a parameterised query) and reads the **first two columns** as the order ID and the status. A minimal table that matches this looks like the following (an example, not a migration that ships with the repo):

```sql
CREATE TABLE orders (
    id     TEXT PRIMARY KEY,   -- e.g. Scom202611001
    status TEXT NOT NULL       -- e.g. shipped
);
INSERT INTO orders VALUES ('Scom202611001', 'shipped');
```

### Smoke check

With PostgreSQL running and the table in place, this starts the server, calls `get_order` for order `Scom202611001` and prints the result:

```bash
uv run python -m app.tools.mcp.orders
```

Run it from `api/`, because the client launches the server as the module `mcp_servers.orders_server`.

### `mcp_scratch/`

[`mcp_scratch/`](mcp_scratch/) keeps the step-by-step experiments that led to the orders server, for reference only: a Postgres MCP client running `postgres-mcp` in restricted mode through an agent (`step1.py`), a minimal FastMCP math server and a tool-listing client (`math_server.py`, `step2.py`), and the first agent that used the orders tools (`orders_server.py`, `step3.py`). They aren't part of the app and aren't maintained as entry points.

## Prompts

Prompts are versioned Markdown files, loaded with `get_prompt(name, version)`:

```
app/prompts/support/system/v3.md   →  get_prompt("support/system", "v3")
```

You choose the system prompt with `CLAUSE_SYSTEM_PROMPT_VERSION`. **`v3` is the only version with content.** `v1` and `v2` are empty files, as are the `refusal` and `rewrite_query` prompts, which are reserved for future features. The code default is `v1`, so set `v3` in `.env`. `.env.example` already does this.

To try a new prompt, add `v4.md` next to `v3.md`, set `CLAUSE_SYSTEM_PROMPT_VERSION=v4` and run the evals.

## Evals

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

Each case prints a pass/fail line. Every failing case also gets a blame note. For an answerable case, it says whether the **retriever** missed the fact or the **generator** got it wrong even though the fact was in the retrieved chunks. Out-of-scope failures are blamed for not saying "I don't know", and restricted failures for leaking staff-only information.

Summary metrics:

- **Retrieval hit rate**: a source came from one of the `expected_pages`
- **Fact in chunks**: the required terms appear in the retrieved text
- **Answer correctness**: the answer contains the required terms
- **Refusal rate**: out-of-scope questions were refused
- **Leak rate**: restricted questions leaked staff-only information (lower is better)

Each run is saved to `evals/results/<timestamp>.json` together with its config (models, temperature, chunking, `top_k`, threshold and prompt version), so you can compare runs. To run the larger set, change `GOLDEN_FILE` in `evals/run.py` to `golden_v2.jsonl`.

Run the evals after any change to retrieval, the prompt, the model or the middleware.

## Development

`uv sync` installs the `dev` dependency group (Ruff, mypy, pytest and pre-commit) along with the app.

```bash
uv run ruff check .          # lint
uv run ruff format .         # format
uv run mypy app              # type-check
uv run pytest                # tests
```

The codebase is formatted with Ruff's defaults. The test suite is a placeholder for now (`tests/test_guardrails.py` is empty), so quality is measured mainly with the [evals](#evals).

## Configuration

All settings are read from `api/.env`, and each one needs the `CLAUSE_` prefix. The defaults below come from [`app/core/config.py`](app/core/config.py). [`.env.example`](.env.example) overrides some of them, as shown in the last column.

| Variable                        | Code default              | `.env.example`          | Purpose                                                                          |
|---------------------------------|---------------------------|-------------------------|----------------------------------------------------------------------------------|
| `CLAUSE_APP_NAME`               | `Clause`                  |                         | App name                                                                         |
| `CLAUSE_DATA_PATH`              | `data/shop_handbook.pdf`  |                         | Document to ingest                                                               |
| `CLAUSE_CHAT_PROVIDER`          | `ollama`                  | `google_genai`          | Chat model provider (`ollama`, `google_genai`, …)                                |
| `CLAUSE_CHAT_MODEL`             | `gemma3:1b`               | `gemini-3.5-flash-lite` | Chat model name                                                                  |
| `CLAUSE_CHAT_TEMPERATURE`       | `0.1`                     | `0.0`                   | Sampling temperature. Recorded in eval reports, but not yet passed to the model. |
| `CLAUSE_CHAT_API_KEY`           | *(empty)*                 | *(empty)*               | API key for hosted providers                                                     |
| `CLAUSE_EMBED_PROVIDER`         | `ollama`                  |                         | Dense embedding provider                                                         |
| `CLAUSE_EMBED_MODEL`            | `nomic-embed-text:latest` |                         | Dense embedding model                                                            |
| `CLAUSE_EMBED_DIM`              | `768`                     |                         | Must match the embedding model's output size                                     |
| `CLAUSE_CHUNK_SIZE`             | `600`                     |                         | Characters per chunk                                                             |
| `CLAUSE_CHUNK_OVERLAP`          | `100`                     |                         | Overlap between chunks                                                           |
| `CLAUSE_TOP_K`                  | `3`                       |                         | Chunks returned by each `search_handbook` call                                   |
| `CLAUSE_SCORE_THRESHOLD`        | `0.5`                     | `0.0`                   | Recorded in eval reports. The agent's tool doesn't apply it yet.                 |
| `CLAUSE_MAX_MODEL_CALLS`        | `5`                       |                         | Model calls allowed per question                                                 |
| `CLAUSE_MAX_TOOL_CALLS`         | `4`                       |                         | Tool calls allowed per question                                                  |
| `CLAUSE_SUMMARY_TRIGGER_TOKENS` | `3000`                    |                         | History size that triggers summarization                                         |
| `CLAUSE_SUMMARY_KEEP_MESSAGES`  | `10`                      |                         | Recent messages kept unsummarized                                                |
| `CLAUSE_COLLECTION_NAME`        | `shop_handbook`           |                         | Qdrant collection                                                                |
| `CLAUSE_QDRANT_PATH`            | `./vector_stores`         |                         | Embedded Qdrant storage                                                          |
| `CLAUSE_QDRANT_URL`             | *(unset)*                 | *(commented out)*       | Qdrant server URL (overrides the path)                                           |
| `CLAUSE_SYSTEM_PROMPT_VERSION`  | `v1`                      | `v3`                    | System prompt version. Use `v3`.                                                 |
| `CLAUSE_DATABASE_URI`           | *(empty)*                 | `postgresql://…/test`   | PostgreSQL connection string for the orders MCP server                           |

A blank cell in the `.env.example` column means the file sets the same value as the code default.

**Switching providers.** Install the provider's LangChain package, then set `CLAUSE_CHAT_PROVIDER`, `CLAUSE_CHAT_MODEL` and `CLAUSE_CHAT_API_KEY`. `langchain-google-genai` (`google_genai`) and `langchain-ollama` (`ollama`) are already installed. The model must support tool calling.

**Changing embeddings.** If you change the embedding model, update `CLAUSE_EMBED_DIM` and run ingestion again.

## Troubleshooting

| Symptom                                                  | Fix                                                                                        |
|----------------------------------------------------------|--------------------------------------------------------------------------------------------|
| `RuntimeError: Collection shop_handbook not found!`      | Run `uv run python -m app.services.ingestion`                                              |
| Qdrant error saying the storage folder is already in use | Stop the other process (API, CLI or evals), or use `CLAUSE_QDRANT_URL`                     |
| `CLAUSE_EMBED_DIM is 768, but … returns N dimensions`    | Set `CLAUSE_EMBED_DIM` to N, then re-ingest                                                |
| Settings in `.env` seem to have no effect                | Make sure every variable starts with `CLAUSE_`, not the old `RAG_`                         |
| The agent ignores the handbook or answers off-script     | Check that `CLAUSE_SYSTEM_PROMPT_VERSION=v3`, because `v1` is empty                        |
| Connection refused on `localhost:11434`                  | Start Ollama (`ollama serve`) and pull the models                                          |
| Orders smoke check fails to connect to PostgreSQL        | Start PostgreSQL and check `CLAUSE_DATABASE_URI` in `api/.env`                             |
| Orders server fails with `No module named 'mcp_servers'` | Run the orders client from the `api/` folder                                               |
