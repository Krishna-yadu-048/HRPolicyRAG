# 21. Leave Requests and Approval

The agent can submit a leave request, cancel one, and pass a question to HR.
It can't do any of them alone.

```mermaid
flowchart TD
    A["User asks to submit leave"] --> B["Model calls submit_leave_request"]
    B --> C{"Do the rules allow it?"}
    C -->|"no"| D["Reasons, with policy sections"]
    C -->|"yes"| E["PAUSE 1<br/>the user confirms on screen"]
    E -->|"no"| F["Nothing changes"]
    E -->|"yes"| G["Rules checked again, saved as pending"]
    G --> H["PAUSE 2<br/>the manager decides"]
    H -->|"HR needed too"| I["HR decides"]
    H --> J["Code updates the balance, once"]
    I --> J
```

## Pause 1: the user

LangChain's `HumanInTheLoopMiddleware` stops the conversation before an action
tool runs. The text on screen ("Submit annual leave: Mon 06 Jul 2026 to Wed 08
Jul 2026, 3 working days") is built by code from the records, so the model
can't describe one thing and submit another.

- A new message instead of yes or no counts as no.
- A request the rules block never reaches the pause. The tool returns the
  reasons and changes nothing.

## Pause 2: the approvers

Each request gets its own small LangGraph workflow
(`hr_assistant/approval_flow.py`) that waits at an `interrupt`. It is separate
from the chat, so the employee can carry on.

| Request | Approvers, in order | Policy |
|---|---|---|
| Annual, casual or sick leave | Manager | Leave Policy, section 5 |
| Annual leave touching the last 15 days of notice | Manager, then HR | Leave Policy, section 6 |
| Unpaid leave | Manager, then HR | Leave Policy, section 7 |
| Someone with no manager | HR | Our reading |

Code picks the approvers and checks who is deciding. Nobody can approve their
own request, and the chat has no tool that approves anything.

## Surviving a restart

Both pauses are saved by a LangGraph checkpointer, in `.local/state.db` or in
Postgres. `tests/test_approval_flow.py` gives the first approval, closes
everything, and lets a separate Python process give the second one.

Nothing counts twice:

- **Submitting** uses a key made from the conversation and the tool call. A
  retry finds the first request and returns it.
- **Deciding** saves one decision per step.
- **Finishing** only changes a request that is still pending, in the same
  transaction as the balance.

The HR database is the record of what was decided. If the saved workflow is
lost, it is rebuilt from there.

## Where data is kept

| Data | On your machine | With `DATABASE_URL` |
|---|---|---|
| Employees, balances, requests, tickets, audit log | `.local/hr.db` | Postgres |
| Conversations and paused steps | `.local/state.db` | The same Postgres |

Cloud Run's disk is temporary. A deployed app needs `DATABASE_URL`, or every
request is lost when the instance stops.

The audit log records who submitted, approved, rejected or cancelled what, and
when. For an HR ticket it stores only the number, not the topic.
