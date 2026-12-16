# HR Policy Assistant

A working RAG agent that answers HR-policy questions from real policy
documents — retrieval, metadata filtering, hybrid search, and re-ranking
for grounded answers. Hardened with guardrails, memory, and a semantic
cache; deployed to Google Cloud Run behind Google OAuth, with every model
call routed through a LiteLLM fallback (Gemini → Groq).

## Quick start

Local mode needs [uv](https://docs.astral.sh/uv/) and one free Groq key. It
runs search on your machine and needs no cloud account.

```powershell
uv sync                             # installs the locked versions
Copy-Item .env.example .env         # then set GROQ_API_KEY
uv run python ingest.py             # data/ -> Qdrant on disk
uv run streamlit run app.py         # chat UI
```

More in [docs/18-local-mode.md](docs/18-local-mode.md). To run on Google Cloud
(Gemini, Qdrant Cloud, Jina API, Model Armor), set `APP_MODE=cloud` and follow
the [command list](commands/commands_all_phases.md).

## The scripts

| Command | What it does |
|---|---|
| `uv run python ingest.py` | Ingest the corpus: local `data/` → GCS raw → GCS processed → Qdrant. Idempotent — skips a collection that already exists (`--force` to rebuild). |
| `uv run python main.py` | CLI demo — the full secure pipeline (guardrails + scope filter + cache). Bootstraps ingestion on first run if needed. |
| `uv run streamlit run app.py` | The chat UI. Same secure pipeline and bootstrap behavior. |
| `uv run python demo_reliability.py` | The reliability walkthrough — same pipeline against the noisy corpus: guardrails, scope filter, memory, cache. |
| `uv run python evaluate.py` | Answer-quality eval (correctness + groundedness), uploaded to LangSmith. Separate from everything else. |
| `uv run python redteam_test.py` | 7-attack adversarial pass; output to `results/`. |
| `uv run python -m hr_assistant.tracing` | Check that LangSmith tracing is wired up. |

Local Docker: `docker compose up` (app), `docker compose run --rm eval`.

## Documentation

Read `docs/` in order:

**The project** — [01 Overview](docs/01-overview.md) · [02 Tech Stack](docs/02-tech-stack.md)

**The RAG pipeline** — [03 Document Processing](docs/03-document-processing.md) · [04 Chunking & Embeddings](docs/04-chunking-and-embeddings.md) · [05 Retrieval & Vector Storage](docs/05-retrieval-and-vector-storage.md) · [06 Filtering & Hybrid Search](docs/06-filtering-and-hybrid-search.md) · [07 Re-ranking](docs/07-re-ranking.md) · [08 The Agent](docs/08-the-agent.md)

**Reliability** — [09 Noisy Corpus, Memory & Cache](docs/09-reliability.md) · [10 Evaluation & Red-Teaming](docs/10-evaluation-and-redteam.md)

**Deployment & governance** — [11 GCP, APIs & IAM](docs/11-gcp-apis-and-iam.md) · [12 Containerization & Cloud Run](docs/12-containerization-and-cloud-run.md) · [13 Access Control](docs/13-access-control.md) · [14 LLM Routing & Fallback](docs/14-llm-routing.md) · [15 Content Guardrails](docs/15-content-guardrails.md) · [16 Hosting Architecture](docs/16-hosting-architecture.md)

**Troubleshooting** — [17 Troubleshooting](docs/17-troubleshooting.md) (every error hit during build + deploy, and its fix)

**Running it** — [18 Local Mode](docs/18-local-mode.md)

**Reference** — commands folder — every command from project creation to teardown, with real values.
