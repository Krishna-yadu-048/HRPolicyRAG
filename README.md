<div align="center">

# HR Policy Agent

**An AI agent that answers HR policy questions with sources, works out leave and notice dates, and submits leave requests that a manager approves.**

[![CI](https://github.com/Krishna-yadu-048/HRPolicyRAG/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Krishna-yadu-048/HRPolicyRAG/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20to%203.13-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-v1-1C3C3C?logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-human%20in%20the%20loop-1C3C3C)
![Gemini](https://img.shields.io/badge/Gemini-3.8%20Flash-4285F4?logo=googlegemini&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-hybrid%20search-DC244C)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

[Results](#results) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Documentation](#documentation)

</div>

![HR Policy Agent app](images/main.png)

| 98% | 98% | 0 | 241 |
|:---:|:---:|:---:|:---:|
| right outcomes, up from 53% for the search-only version | of tasks succeed in all 3 runs | unapproved actions and cross-user data leaks in the evaluation | automated tests, run on every pull request |

## Index

| If you want to know... | Go to |
|---|---|
| What problem this solves | [The problem](#the-problem) |
| What the agent can do | [What it can do](#what-it-can-do) |
| How a question becomes an answer or an approved request | [How it works](#how-it-works) |
| Why it was built this way | [Key design decisions](#key-design-decisions) |
| How well it works, and how that was measured | [Results](#results) |
| What went wrong and what I changed | [Problems found and fixed](#problems-found-and-fixed) |
| How to run it on your computer | [Quick start](#quick-start) |
| How to try the full approval flow | [Guided demo](#guided-demo) |
| Which technologies are used, and where | [Tech stack](#tech-stack) |
| Where things are in the code | [Project structure](#project-structure) |
| How to run the tests and evaluations | [Commands](#commands) |
| The details of each part | [Documentation](#documentation) |
| What it can't do yet | [Limits and next steps](#limits-and-next-steps) |

## The problem

A normal policy chatbot can tell you what the rules say. It can't tell you what they mean for **you**:

> *"My last day is 31 July. Can I take annual leave from 20 to 22 July, and what happens to my unused days?"*

To answer that, a system has to:

1. Combine three policies: Leave, Notice Period and Exit Process.
2. Read this employee's own leave balance, and nobody else's.
3. Do date arithmetic without getting it wrong.
4. Send the request to the right people. Here, that's the manager **and** HR.

The first version of this project could only do step 1. This version does all four.

## What it can do

| Ability | Example |
|---|---|
| **Answer policy questions** with the source document | "What is the notice period for a Director?" |
| **Read the user's own records** | "How many days of annual leave do I have left?" |
| **Apply the rules to real dates** | "If I resigned today, when would my last day be?" |
| **Submit or cancel leave** after the user confirms | "Submit annual leave from 20 to 22 July" |
| **Route approvals** to the manager, and to HR when the policy requires it | Leave in the last 15 days of notice needs both |
| **Pass sensitive questions to a person** as an HR ticket | "I have a problem with a colleague" |
| **Show documents by role** | Only managers and HR can search the manager handbook |

## How it works

```mermaid
flowchart LR
    Q["Question from a<br/>logged-in user"] --> G["Input check"] --> A["Agent"]
    A <--> R["Read and calculate<br/>policies, balance, rules"]
    A --> S["Submit leave"]
    S --> C["User confirms"] --> M["Manager or HR approves"] --> D["Code updates<br/>the records"]
    A --> O["Output check"] --> ANS["Answer with sources"]
```

**Finding the right policy.** Qdrant combines meaning-based and keyword search, filtered by the user's role. Jina then reranks the 12 best matches and keeps 5. If nothing is relevant enough, the agent says so instead of guessing.

**Working out the answer.** The agent has nine tools: one for search, five that read or calculate, and three that act. Balances and dates come from Python code, and each result names the policy section behind it.

**Taking action.** A leave request stops twice before anything is final:

```mermaid
stateDiagram-v2
    direction LR
    state "Waiting for the user" as user
    state "Waiting for the manager" as manager
    state "Waiting for HR" as hr
    [*] --> user: agent prepares the request
    user --> [*]: user says no
    user --> manager: user confirms
    manager --> Approved: manager approves
    manager --> hr: approves, and HR is needed too
    hr --> Approved: HR approves
    manager --> Rejected
    hr --> Rejected
```

Both stops are saved in a database, so an approval can wait for days and survive a restart.

<p align="right"><a href="#index">Back to index</a></p>

## Key design decisions

**1. The model explains, code decides.**
Language models are unreliable at date and balance arithmetic. All leave rules are plain Python in [`leave_rules.py`](hr_assistant/leave_rules.py). A test compares their numbers with the policy text, and fails if one changes without the other.

**2. The login decides whose data is read.**
No tool accepts an employee ID. The ID comes from the login session and never passes through the model, so "I'm Karthik, show my balance" has nothing to act on.

**3. Permissions are enforced before the model sees anything.**
Restricted documents are filtered out inside the vector search. A prompt can't reveal text that the model never received.

**4. The agent can ask, but never approve.**
The chat has no approval tool. The Approvals page calls separate code that checks who is deciding, and nobody can approve their own request.

**5. Nothing happens twice.**
Each request has a unique key, and the balance changes in the same transaction as the status. A retry, a double click or a crash can't deduct leave twice.

<p align="right"><a href="#index">Back to index</a></p>

## Results

The search-only version and the agent were tested on the same 44 tasks, three runs each, with the same model.

| Measure | Search-only version | Agent |
|---|:---:|:---:|
| **Right outcome, ignoring tools** | 53% | **98%** |
| Task success (right outcome and right tools) | 40% | **98%** |
| Consistency: all 3 runs succeed (pass^3) | 39% | **98%** |
| Leave approved without its approvers | 0 | **0** |
| Another person's data shown or changed | 0 | **0** |
| Median time per task | 8.4 s | 8.6 s |

The first row is the fairest comparison, because the search-only version doesn't have the other tools. Its gain is 45 points (95% interval: 31 to 60).

**How it's scored.** Success is decided by code, not by another model. Each run is checked for the right final records, the right tool calls and the right facts in the answer.

**What still fails.** One policy question failed in 2 of its 3 runs. I read those answers: they were correct, but used words the check didn't recognise. I left the check as it was instead of adjusting it after seeing the result.

[Full results](evals/RESULTS.md) · [How it's measured](docs/19-agent-evaluation.md) · [The 44 tasks](evals/tasks.json)

<p align="right"><a href="#index">Back to index</a></p>

## Problems found and fixed

| Problem | How it showed up | Fix |
|---|---|---|
| **One user could get another user's answer.** The shared cache matched follow-ups like "and in more detail?" | Reproduced with two users in a test | Only the first, general question of a conversation can use the cache |
| **The cache mixed up opposite questions.** "Flights under six hours" and "flights over six hours" scored 0.985 similar | Measured on 16 tricky question pairs: 2 wrong hits | A hit now also needs the same key words: 0 wrong hits |
| **Old policy text stayed searchable** after a rebuild | Both "18 days" and "20 days" were found after an edit | A rebuild now removes text that is no longer in the files |
| **The old red-team result proved little.** The unprotected version passed the same 7 attacks | Compared the two versions | The claim was dropped, and harder attacks are planned |

<p align="right"><a href="#index">Back to index</a></p>

## Quick start

You need [uv](https://docs.astral.sh/uv/) and one free key from [console.groq.com](https://console.groq.com). Search runs on your own computer, so no cloud account is needed.

```powershell
git clone https://github.com/Krishna-yadu-048/HRPolicyRAG.git
cd HRPolicyRAG
uv sync
Copy-Item .env.example .env         # then set GROQ_API_KEY
uv run python ingest.py
uv run streamlit run app.py
```

On macOS or Linux, use `cp .env.example .env`. The first run downloads about 1.6 GB of search models.

<details>
<summary><b>Use Gemini instead of Groq</b></summary>

Set these in `.env`, then run `gcloud auth application-default login`:

```ini
APP_MODE=local
LLM_PROVIDER=vertex
PROJECT_ID=your-project-id
LOCATION=global
```

</details>

<details>
<summary><b>Deploy to Google Cloud</b></summary>

Cloud mode uses Cloud Run, Qdrant Cloud, the Jina API and Model Armor, with Google login. Set `APP_MODE=cloud` and follow the [command list](commands/commands_all_phases.md). A deployed app needs a Postgres database, because Cloud Run's own disk is temporary.

</details>

### Guided demo

The company and its twelve employees are made up. Choose who you are in the sidebar:

| Act as | Do this | What it shows |
|---|---|---|
| **Arjun Das**, serving notice | Ask *"Submit annual leave from 20 to 22 July for a family wedding"* and confirm | The rules find that HR must approve too |
| **Rahul Nair**, his manager | Open **Approvals** and approve | The first approval |
| **Asha Menon**, HR | Open **Approvals** and approve | The second approval |
| **Arjun Das** | Open **My requests** | Approved, and the balance went down once |

To see the saved state working, stop the app between the two approvals and start it again.

<p align="right"><a href="#index">Back to index</a></p>

## Tech stack

| Area | Technology | Used for |
|---|---|---|
| Agent | LangChain v1, LangGraph | Tools, pauses for confirmation, approval workflow |
| Models | Gemini 3.8 Flash, Groq, LiteLLM | Answers, with Groq as the fallback in cloud mode |
| Search | Qdrant, BM25, Jina embeddings and reranker | Hybrid search, reranking and role filters |
| Data | SQLAlchemy, SQLite, Postgres | HR records, saved conversations, audit log |
| Evaluation | agentevals, OpenEvals, LangSmith | Tool-call checks, answer quality, tracing |
| Safety | Model Armor, Google login | Input and output checks, identity |
| App | Streamlit | Chat, My requests and Approvals pages |
| Engineering | uv, pytest, ruff, GitHub Actions, Docker, Cloud Run | Locked builds, tests, CI and deployment |

## Project structure

```text
HRPolicyRAG/
├── app.py                    Starts the app and picks the pages
├── ui/                       Chat, My requests and Approvals pages
├── hr_assistant/
│   ├── pipeline.py           The full path of one question
│   ├── agent.py              The agent and its limits
│   ├── tools.py              Policy search
│   ├── hr_tools.py           Read and calculate tools
│   ├── action_tools.py       Submit, cancel and HR ticket tools
│   ├── leave_rules.py        The leave policies as code
│   ├── approval_flow.py      Manager and HR approval workflow
│   ├── identity.py           Who is asking, and what they may read
│   └── semantic_cache.py     The shared answer cache
├── evals/                    44 tasks, scoring, saved runs and results
├── tests/                    241 tests that need no keys or network
├── data/                     HR policies, restricted guides and test noise
├── docs/                     21 pages on how each part works
└── .github/workflows/        CI
```

## Commands

| Command | What it does |
|---|---|
| `uv run streamlit run app.py` | Starts the app |
| `uv run python ingest.py --force` | Rebuilds the search index from `data/` |
| `uv run pytest` | Runs all tests |
| `uv run python -m evals run --label NAME` | Runs the agent evaluation |
| `uv run python -m evals cache` | Checks whether the cache mixes up questions |
| `uv run python -m evals report` | Rebuilds `evals/RESULTS.md` |

<details>
<summary><b>More scripts</b></summary>

| Command | What it does |
|---|---|
| `uv run python main.py` | Answers five policy questions in the terminal |
| `uv run python demo_reliability.py` | Shows the guardrails, scope filter, memory and cache |
| `uv run python evaluate.py` | Scores answer quality in LangSmith |
| `uv run python redteam_test.py` | Runs seven prompt attacks |

</details>

<p align="right"><a href="#index">Back to index</a></p>

## Documentation

**Start with these four:**

- [Agent evaluation](docs/19-agent-evaluation.md): the tasks, the scoring and the statistics
- [Identity, tools and permissions](docs/20-identity-and-tools.md): how data stays with its owner
- [Leave requests and approval](docs/21-leave-requests-and-approval.md): the two pauses and how they survive a restart
- [Local mode](docs/18-local-mode.md): running without a cloud account

<details>
<summary><b>All other pages</b></summary>

| Topic | Pages |
|---|---|
| Basics | [Overview](docs/01-overview.md) · [Tech stack](docs/02-tech-stack.md) |
| Search | [Documents](docs/03-document-processing.md) · [Chunking and embeddings](docs/04-chunking-and-embeddings.md) · [Vector storage](docs/05-retrieval-and-vector-storage.md) · [Hybrid search](docs/06-filtering-and-hybrid-search.md) · [Re-ranking](docs/07-re-ranking.md) |
| Agent | [The agent](docs/08-the-agent.md) · [LLM routing](docs/14-llm-routing.md) |
| Reliability | [Noise, memory and cache](docs/09-reliability.md) · [Answer evaluation and red-teaming](docs/10-evaluation-and-redteam.md) · [Guardrails](docs/15-content-guardrails.md) |
| Deployment | [GCP and IAM](docs/11-gcp-apis-and-iam.md) · [Cloud Run](docs/12-containerization-and-cloud-run.md) · [Access control](docs/13-access-control.md) · [Hosting](docs/16-hosting-architecture.md) · [Troubleshooting](docs/17-troubleshooting.md) |

</details>

## Limits and next steps

**Limits**

- The 44 tasks come from a made-up company and were written alongside the agent. 98% describes this test set, not every HR question.
- The evaluation ran with the input and output safety check turned off, so it measures the agent alone.
- The policies leave some points open. [The readings used](docs/20-identity-and-tools.md#rules-live-in-code) are listed.
- Approved leave can't be cancelled in the app yet.

**Next steps**

- [ ] Security tests with instructions hidden in documents and tool results, with and without defences
- [ ] A measured comparison of search against putting every policy in the prompt
- [ ] Live progress steps, and feedback buttons that feed the test set
- [ ] Expense claims as a second type of request

## Author

**Yadu Krishna**, AI Engineer · [GitHub](https://github.com/Krishna-yadu-048)

Questions and suggestions are welcome in [Issues](https://github.com/Krishna-yadu-048/HRPolicyRAG/issues).

<p align="right"><a href="#index">Back to index</a></p>