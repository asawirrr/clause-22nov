# Clause

Clause is a customer-support agent for an online shop. It answers policy questions from the shop handbook and order-status questions from a live orders database, and it shows its work: every reply carries the tool calls it made and the handbook pages it relied on.

Under the hood, Clause is an asynchronous LangChain tool-calling agent with two tools: a hybrid (dense + BM25) RAG search over the handbook, and an order lookup served by a PostgreSQL-backed MCP server. Embeddings run locally with Ollama; the chat model can be local (Ollama) or hosted (Google Gemini).

Clause answers only from what its tools return. If the handbook doesn't cover a question, it says so and points the customer to the support team instead of guessing.

## Highlights

- **Tool-calling agent.** Built with LangChain `create_agent`. The model decides when to search the handbook, when to look up an order, and when a greeting needs no tool at all. It searches once per part of a two-part question.
- **Hybrid retrieval.** Qdrant fuses dense embeddings (`nomic-embed-text`) with sparse BM25 vectors, so it matches both meaning ("send it back" ≈ "return policy") and exact terms (prices, day counts).
- **Live order lookups over MCP.** A FastMCP server exposes `get_order`, backed by a parameterised PostgreSQL query. The agent loads its tools through LangChain's `MCPAdapter` at startup.
- **Grounded answers with sources.** Each response lists the tool calls and the source file, page and score of every handbook chunk the agent read.
- **Staff-only content is never indexed.** Ingestion strips the handbook's `Internal:` sections before chunking, so the agent cannot retrieve them; the system prompt adds a second layer of protection.
- **Conversation memory.** Conversations are checkpointed to SQLite with an async LangGraph checkpointer and identified by a `thread_id`. Long histories are summarized automatically.
- **Guardrails through middleware.** The stack caps model and tool calls per question, trims old tool output and summarizes long conversations.
- **Versioned prompts.** System prompts live in `api/app/prompts/` as Markdown files and are selected with a setting.
- **Evals.** A golden test set measures retrieval hit rate, answer correctness, refusals and leaks of staff-only information.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["1 · Ingest (once)"]
        PDF[shop_handbook.pdf] --> Clean[Clean<br/>drop staff-only sections]
        Clean --> Chunk[Chunk<br/>600 chars, 100 overlap]
        Chunk --> Dense[Dense embed<br/>nomic-embed-text]
        Chunk --> Sparse[Sparse BM25<br/>FastEmbed]
        Dense --> Q[(Qdrant)]
        Sparse --> Q
    end

    subgraph Ask["2 · Ask (every question)"]
        User([Question + thread_id]) --> Agent{{ClauseAgent<br/>LLM + middleware}}
        Agent -- "tool call" --> Tool[search_handbook<br/>hybrid top-k = 3]
        Q --> Tool
        Tool -- "chunks" --> Agent
        Agent -- "tool call (MCP)" --> MCP[orders-server<br/>get_order]
        PG[(PostgreSQL<br/>orders)] --> MCP
        MCP -- "order status" --> Agent
        Mem[(SQLite<br/>memory.db)] <--> Agent
        Agent --> Out[Answer + tool calls + sources]
    end
```

> Expand a step below for details and links to the code.

<details>
<summary><b>1. Load, clean and chunk the handbook</b></summary>

`pypdf` reads the PDF page by page. `remove_internal()` then deletes every numbered section whose title starts with `Internal:` (for example "12. Internal: Fraud Review (staff only)"), so staff-only text never reaches the index. Finally, `RecursiveCharacterTextSplitter` cuts the text into chunks of about 600 characters with 100 characters of overlap, preferring paragraph and line breaks so that an answering sentence is rarely split in half.

Code: [`ingestion.py`](api/app/services/ingestion.py), [`cleaning.py`](api/app/rag/cleaning.py) · Settings: `CLAUSE_DATA_PATH`, `CLAUSE_CHUNK_SIZE`, `CLAUSE_CHUNK_OVERLAP`
</details>

<details>
<summary><b>2. Embed twice and store in Qdrant</b></summary>

Each chunk gets two vectors, both stored in one Qdrant collection:

| Vector   | Model                                | Good at                                        |
|----------|--------------------------------------|------------------------------------------------|
| `dense`  | `nomic-embed-text` (Ollama, 768-dim) | Meaning: "send it back" ≈ "return policy"      |
| `sparse` | BM25 (`Qdrant/bm25`, FastEmbed)      | Exact terms: prices, day counts, product names |

Before the old collection is deleted, ingestion verifies that the embedding model really returns `CLAUSE_EMBED_DIM` dimensions, so a bad configuration can't wipe the index. By default Qdrant runs embedded on disk at `./vector_store`; set `CLAUSE_QDRANT_URL` to use a server instead.

Code: [`ingestion.py`](api/app/services/ingestion.py), [`vectorstore.py`](api/app/rag/vectorstore.py)
</details>

<details>
<summary><b>3. The agent decides which tool to use</b></summary>

`ClauseAgent` wraps a LangChain agent with two tools: `search_handbook` and `get_order`. The `v4` system prompt tells it to:

- search the handbook before answering questions about refunds, delivery, payments, warranty, exchanges, tracking, loyalty, privacy or support hours
- search once for each part of a two-part question
- call `get_order` when a customer asks about their own order, ask for the order number if it is missing, and never guess one
- reply to greetings and small talk without calling a tool

Code: [`agent.py`](api/app/services/agent.py) · Prompt: [`support/system/v4.md`](api/app/prompts/support/system/v4.md)
</details>

<details>
<summary><b>4. Hybrid search tool</b></summary>

`search_handbook` embeds the query both ways, and Qdrant fuses the dense and BM25 results into the top `CLAUSE_TOP_K` chunks. The chunk text goes to the model, while the source metadata (file, page, score) is returned separately as a tool artifact, so the API can report sources without the model having to repeat them.

Code: [`handbook.py`](api/app/tools/knowledge/handbook.py) · Setting: `CLAUSE_TOP_K`
</details>

<details>
<summary><b>5. Orders MCP server</b></summary>

A FastMCP server, `orders-server`, exposes `get_order(order_id)`, which reads an order's status from a PostgreSQL `orders` table with a parameterised query. `cancel_order` is registered as a stub. On the client side, `orders_mcp()` returns a LangChain `MCPAdapter` that launches the server over stdio; `ClauseAgent.create()` discovers its tools at startup and hands them to the agent alongside `search_handbook`.

PostgreSQL is contacted only when an order is looked up, so handbook questions work without a database. Earlier MCP experiments are kept in `api/mcp_scratch/` for reference.

Code: [`orders_server.py`](api/mcp_servers/orders_server.py), [`orders.py`](api/app/tools/mcp/orders.py) · Setting: `CLAUSE_DATABASE_URI`
</details>

<details>
<summary><b>6. Middleware and memory</b></summary>

Every question runs through this middleware stack:

| Middleware                 | What it does                                                                            |
|----------------------------|-----------------------------------------------------------------------------------------|
| `ModelCallLimitMiddleware` | Stops after `CLAUSE_MAX_MODEL_CALLS` model calls per question                           |
| `ToolCallLimitMiddleware`  | Allows at most `CLAUSE_MAX_TOOL_CALLS` tool calls per question                          |
| `ContextEditingMiddleware` | Clears old tool results once the context grows, keeping the last 2                      |
| `SummarizationMiddleware`  | Summarizes old messages once the history reaches `CLAUSE_SUMMARY_TRIGGER_TOKENS` tokens |

The stack also has a hook for `ModelFallbackMiddleware`, added only when `get_fallback_model()` returns a model. That function is currently a stub, so no fallback is active. A PII-redaction guardrail ([`pii.py`](api/app/guardrails/pii.py)) is scaffolded but not wired in yet.

Conversation state is saved by a LangGraph `AsyncSqliteSaver` checkpointer in `memory.db`. Each conversation is keyed by its `thread_id`, which `/ask` accepts and returns, so a client continues a conversation by sending the ID back.

Code: [`stacks.py`](api/app/middleware/stacks.py), [`agent.py`](api/app/services/agent.py)
</details>

<details>
<summary><b>7. Grounded answer with sources</b></summary>

The prompt instructs the model to use only facts returned by its tools, copy numbers exactly, keep answers to one or two sentences and never reveal internal or staff-only information. When the handbook doesn't cover a question, it replies:

> I don't know. Our support team can help on live chat or at help@shop.com.

A response looks like this (example values):

```json
{
  "answer": "You can ask for a refund within 14 days of delivery.",
  "thread_id": "3f6c1e2a-…",
  "tool_calls": [{ "name": "search_handbook", "args": { "query": "refund window" } }],
  "sources": [{ "source": "data/shop_handbook.pdf", "page": 0, "score": 0.82 }],
  "searches": ["refund window"]
}
```
</details>

<details>
<summary><b>8. Evals</b></summary>

A golden test set ([`golden.jsonl`](api/evals/golden.jsonl)) runs every question through `ClauseAgent` and grades the answers for retrieval hit rate, answer correctness, refusals and leaks of staff-only information. Each run is saved with its config to `api/evals/results/`, so runs can be compared.

> **Known issue:** the harness has not yet been migrated to the async `ClauseAgent` API and fails to start until it is. See [`api/README.md`](api/README.md#evals).

Code: [`run.py`](api/evals/run.py)
</details>

## Tech stack

| Layer        | Technology                                                       |
|--------------|------------------------------------------------------------------|
| API          | FastAPI                                                          |
| Agent        | LangChain `create_agent` + agent middleware                      |
| Memory       | LangGraph `AsyncSqliteSaver` checkpointer                        |
| Chat model   | Ollama (local) or Google Gemini, through `init_chat_model`       |
| Embeddings   | Ollama `nomic-embed-text` (dense) + FastEmbed BM25 (sparse)      |
| Vector store | Qdrant (embedded on disk, or a server)                           |
| Tools (MCP)  | FastMCP server + LangChain `MCPAdapter` client                   |
| Database     | PostgreSQL via psycopg 3                                         |
| Validation   | Pydantic v2 + pydantic-settings                                  |
| Tooling      | Python 3.13, uv, Ruff, mypy, pytest, pre-commit                  |

## Repository layout

| Folder        | Contents                                                                                    |
|---------------|---------------------------------------------------------------------------------------------|
| `api/`        | FastAPI backend: agent, RAG tool, orders MCP server, middleware, prompts, evals and CLI      |
| `web/`        | Frontend (not started yet)                                                                  |
| `notebooks/`  | Step-by-step learning notebooks (local only, not tracked)                                   |
| `playground/` | Standalone RAG experiments (local only, not tracked)                                        |

## Quick start

**Prerequisites:** Python 3.13+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). PostgreSQL is optional and needed only for order lookups.

```bash
# 1. Pull the local models
ollama pull nomic-embed-text    # embeddings (always needed)
ollama pull qwen3.5:4b          # chat model (only if you chat through Ollama)

# 2. Install and configure (run everything from api/)
cd api
uv sync
cp .env.example .env            # defaults to Gemini: set CLAUSE_CHAT_API_KEY, or switch to Ollama

# 3. Build the vector store
uv run python -m app.services.ingestion

# 4. Start the API
uv run fastapi dev app/main.py
```

Open http://127.0.0.1:8000/docs and try `POST /ask` (send the returned `thread_id` back to continue the conversation), or chat from the terminal with `uv run python -m app.cli`.

> **Notes**
> - Run the API and CLI from `api/`: the agent launches the orders MCP server as a Python module relative to that folder.
> - Embedded Qdrant can be opened by only one process at a time. Stop the API before you run the CLI, ingestion or evals.

See [`api/README.md`](api/README.md) for the full endpoint reference, configuration, the orders MCP server and database setup, prompts, evals, development tooling and troubleshooting.
