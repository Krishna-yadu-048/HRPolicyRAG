# HR Policy Agent

[![CI](https://github.com/Krishna-yadu-048/HRPolicyRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/Krishna-yadu-048/HRPolicyRAG/actions/workflows/ci.yml)

An HR agent that answers policy questions with sources, works out an employee's
leave and notice dates, and submits leave requests that a manager approves.

> *"My last day is 31 July. Can I take annual leave from 20 to 22 July, and what
> happens to my unused days?"*

That one question needs three policies, the employee's own balance, date
arithmetic and two approvals.

## How it works

```mermaid
flowchart LR
    Q["Question from a<br/>logged-in user"] --> G["Input check"] --> A["Agent"]
    A <--> R["Read and calculate<br/>policies, balance, rules"]
    A --> S["Submit leave"]
    S --> C["User confirms"] --> M["Manager or HR approves"] --> D["Code updates<br/>the records"]
    A --> O["Output check"] --> ANS["Answer with sources"]
```

- **The model explains, code decides.** Leave rules are plain Python, and a test
  checks their numbers against the policy text.
- **The login decides whose data is read.** No tool accepts an employee ID, so the
  model can't be talked into opening someone else's record.
- **Two pauses before anything changes.** The user confirms, then the manager (and
  sometimes HR) approves. Both pauses are saved and survive a restart.
- **Documents by role.** The manager handbook is filtered out inside the vector
  search, so it never reaches the model for anyone else.

## Results

The agent is tested on 44 tasks, three runs each: policy questions, personal
data, date calculations, requests with approvals, and attempts to get around
permissions. Success is decided by code, from the final records, the tool calls
and the facts in the answer.

**[See the latest results](evals/RESULTS.md)** or read
[how it's measured](docs/19-agent-evaluation.md).

## Try it

You need [uv](https://docs.astral.sh/uv/) and one free key from
[console.groq.com](https://console.groq.com). Nothing else to sign up for.

```powershell
uv sync                             # installs the locked versions
Copy-Item .env.example .env         # then set GROQ_API_KEY
uv run python ingest.py             # data/ -> Qdrant on disk
uv run streamlit run app.py
```

The first run downloads about 1.6 GB of search models. Then, in the sidebar:

1. Act as **Arjun Das**, who is serving notice. Ask *"Submit annual leave from 20
   to 22 July for a family wedding"* and confirm.
2. Act as **Rahul Nair**, his manager. Open **Approvals** and approve it.
3. Act as **Asha Menon** in HR and give the second approval.
4. Act as **Arjun Das** again and open **My requests**.

The company, its people and their records are all made up.

## Skills shown

| Area | What's here |
|---|---|
| Agents | LangChain v1 agent with 9 tools, run limits and tool error handling |
| Human in the loop | Two LangGraph pauses with saved state (SQLite or Postgres) |
| Agent evaluation | Final-state checks, tool-call matching, pass^k, bootstrap intervals, resumable runs |
| RAG | Dense and BM25 hybrid search in Qdrant, Jina reranking, role filters, semantic cache |
| Safety | Model Armor, login-bound identity, code-enforced approvals, audit log |
| Engineering | uv lockfile, pytest, GitHub Actions, Docker, Cloud Run, Gemini with Groq fallback |

## Commands

| Command | What it does |
|---|---|
| `uv run streamlit run app.py` | The app: chat, my requests, approvals |
| `uv run python ingest.py --force` | Make the search index match the files in `data/` |
| `uv run python -m evals run --label NAME` | Run the agent evaluation |
| `uv run python -m evals report` | Rebuild `evals/RESULTS.md` |
| `uv run pytest` | All tests. No keys or network needed |
| `uv run python main.py` | A command-line demo of policy questions |
| `uv run python demo_reliability.py` | Guardrails, scope filter, memory and cache on a noisy corpus |
| `uv run python evaluate.py` | Answer quality, scored by an LLM judge in LangSmith |
| `uv run python redteam_test.py` | Seven prompt attacks |

To run on Google Cloud with Gemini, Qdrant Cloud and Model Armor, set
`APP_MODE=cloud` and follow the [command list](commands/commands_all_phases.md).

## Documentation

**Start here:** [Overview](docs/01-overview.md) · [Local mode](docs/18-local-mode.md) ·
[Agent evaluation](docs/19-agent-evaluation.md) ·
[Identity and tools](docs/20-identity-and-tools.md) ·
[Requests and approval](docs/21-leave-requests-and-approval.md)

**Search:** [Tech stack](docs/02-tech-stack.md) ·
[Documents](docs/03-document-processing.md) ·
[Chunking and embeddings](docs/04-chunking-and-embeddings.md) ·
[Vector storage](docs/05-retrieval-and-vector-storage.md) ·
[Hybrid search](docs/06-filtering-and-hybrid-search.md) ·
[Re-ranking](docs/07-re-ranking.md) · [The agent](docs/08-the-agent.md)

**Reliability:** [Noise, memory and cache](docs/09-reliability.md) ·
[Answer evaluation and red-teaming](docs/10-evaluation-and-redteam.md) ·
[Guardrails](docs/15-content-guardrails.md) · [LLM routing](docs/14-llm-routing.md)

**Deployment:** [GCP and IAM](docs/11-gcp-apis-and-iam.md) ·
[Cloud Run](docs/12-containerization-and-cloud-run.md) ·
[Access control](docs/13-access-control.md) ·
[Hosting](docs/16-hosting-architecture.md) ·
[Troubleshooting](docs/17-troubleshooting.md)

## Limits

- Evaluated on 44 tasks from a made-up company, so only large differences are clear.
- The policies leave some points open. [The readings used](docs/20-identity-and-tools.md#rules-live-in-code) are listed.
- Approved leave can't be cancelled in the app yet.
