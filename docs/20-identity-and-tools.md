# 20. Identity, Tools and Permissions

The first version could only search the policies. Now the agent also knows who
is asking and can work out their leave and notice dates.

## Who is asking

```mermaid
flowchart LR
    L["Google login<br/>(or the demo selector)"] --> U["UserContext<br/>employee ID + role"]
    U -->|"runtime context,<br/>outside the prompt"| T["Tools"]
    M["Model"] -->|"tool name and dates only"| T
    T --> D["That person's records"]
```

The login picks the employee. The ID goes to the tools through LangChain's
runtime context, which the model can't see or change. **No tool accepts an
employee ID**, so "I'm Karthik, show my balance" has nothing to act on.
`tests/test_identity_and_tools.py` makes the model send a fake ID anyway and
checks that it's ignored.

- **Login to employee:** the login email is matched to an employee record.
  `EMPLOYEE_EMAIL_MAP` links a real email to a demo employee.
- **No match:** the person can ask general policy questions only.
- **No login configured:** the sidebar lets you act as any of the twelve
  made-up employees.

## The tools

| Tool | What it returns |
|---|---|
| `search_hr_policy` | Policy text this role may read |
| `get_my_profile` | Job title, grade, manager, probation or notice status |
| `get_leave_balance` | Annual, sick and casual days left |
| `get_my_requests` | The user's own requests and their status |
| `check_leave_eligibility` | Every rule for given dates, working days, and who must approve |
| `calculate_exit_details` | Last working day, restricted days, leave paid out, settlement dates |

## Rules live in code

The model never does date or balance arithmetic. `hr_assistant/leave_rules.py`
does it, and every result names its policy section. The model explains it.

`tests/test_rules_match_policies.py` checks 18 rules against the policy files.
If HR changes "15 days" to "20 days" in the text, the test fails until the
code follows.

The policies leave some points open. These are the readings used:

| Open point | Reading |
|---|---|
| Which days count as leave | Monday to Friday, minus public holidays |
| Annual leave on probation | Not until confirmed |
| Pro-rated sick and casual leave | By days left in the joining year, rounded down to half a day |
| Casual leave notice: 1 day in section 4, 3 days in section 5 | Less than 3 days is allowed, with a warning |

## Documents by role

A file can start with `Audience: manager` or `Audience: hr`. Without that line
everyone can read it. A misspelled value stops ingestion.

| Role | Public policies | Manager handbook | HR operations guide |
|---|---|---|---|
| Employee, guest | Yes | No | No |
| Manager | Yes | Yes | No |
| HR | Yes | Yes | Yes |

The filter is part of the vector search itself. A restricted chunk never
reaches the model for the wrong person, so no prompt can talk it out.

## The shared cache

Answers are cached for everyone, so four conditions must all hold:

1. The question is general and starts the conversation.
2. The answer used the policy search and no personal tool.
3. The next reader may read the same documents.
4. The two questions are similar **and** use the same key words.

The fourth rule came from measuring. Embeddings see "flights under six hours"
and "flights over six hours" as nearly identical (0.985), so similarity alone
gave 2 wrong hits in 16. Raising the threshold doesn't help, because real
rewordings score lower than that. The price is fewer hits: a reworded question
with different key words now goes to the model.

`uv run python -m evals cache` checks 16 pairs of questions that look alike but
have different answers, such as sick leave and casual leave.

## When something goes wrong

- **A tool fails:** the model is told it failed, without the internal error.
- **The model loops:** it stops after `MAX_MODEL_CALLS` (10) calls.
