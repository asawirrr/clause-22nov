# AGENTS.md

Clause is a grounded customer-support agent for an online shop. It answers policy questions from a handbook (hybrid RAG) and order-status questions from PostgreSQL (MCP), and returns its tool calls and sources with every reply.

## Layout

| Path   | What                                                        | Guide                          |
|--------|-------------------------------------------------------------|--------------------------------|
| `api/` | Python 3.13 · FastAPI · LangChain agent · Qdrant · MCP      | [`api/AGENTS.md`](api/AGENTS.md) |
| `web/` | Frontend (placeholder, not started)                         | —                              |

The nearest `AGENTS.md` takes precedence. Run every command from the package directory, never the repo root.

## Ground rules

- **Grounded only.** The agent answers from tool output or refuses. Never add behaviour that lets it guess.
- **Staff-only data stays out.** `Internal:` handbook sections are stripped before indexing. Do not weaken this.
- **No secrets in git.** `.env`, `memory.db` and `vector_store/` are local only. Document new settings in `api/.env.example`.
- **Small, verified changes.** Lint, type-check and run the evals before you call AI-facing work done.
- **Keep docs in sync.** A change to behaviour, settings or commands updates the matching `README.md` and `AGENTS.md`.

## Git

- Conventional Commits with a scope: `feat(agent): …`, `fix(evals): …`, `docs(readme): …`.
- Branch from `main`. Commit or push only when asked.
