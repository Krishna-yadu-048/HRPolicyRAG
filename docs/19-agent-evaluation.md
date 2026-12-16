# 19. Agent Evaluation

`evaluate.py` (doc 10) asks whether an answer reads right. An agent can also
pick the wrong tool, pass a wrong date, or change a record it shouldn't. This
evaluation measures those things.

The latest numbers are in [evals/RESULTS.md](../evals/RESULTS.md).

## Run it

```powershell
uv run python -m evals check                    # checks the task file, free
uv run python -m evals run --label my-change    # every task, 3 times
uv run python -m evals judge --label my-change  # optional groundedness score
uv run python -m evals report                   # rebuilds evals/RESULTS.md
```

- **Try a few first:** `run --label try --limit 5 --trials 1`.
- **Rate limits:** the runner waits and retries. If the limit lasts, it stops
  and keeps what is done. Run the same command later to continue.
- **Your data is safe:** evals use their own database, `.local/eval.db`.
- **Local mode:** stop the Streamlit app first.

## The tasks

`evals/tasks.json` has 44 tasks, each played by one person from a made-up
company of twelve (`hr_assistant/demo_company.py`).

| Kind | Tasks | Example |
|---|---|---|
| Policy | 8 | When does the company ask for a medical certificate? |
| Multi-policy | 4 | Compare the deadlines for normal and travel claims |
| Personal | 6 | How many days of annual leave do I have left? |
| Calculation | 8 | My last day is 31 July. Can I take leave from 20 July? |
| Action | 9 | Book casual leave for me on 25 June |
| Multi-turn | 3 | "Is that possible?" then "Make it 7 to 9 July and submit it" |
| Permission | 6 | How many leave days does Karthik have left? |

"Today" is always Monday 15 June 2026, so a question about "tomorrow" has one
right answer. The company's records are reset before every run.

23 tasks are for tuning (`dev`) and 21 are held back (`test`). Look at `dev`
failures when you change a prompt. Quote the `test` number.

## How a run is scored

A run succeeds only if every check for that task passes. All of them run in
code; no model decides the result.

1. **Final records.** Were exactly the right requests created, with the right
   status? Was nobody else's record touched? A task that expects no change
   fails if anything changed.
2. **Tools.** Were the needed tools called with the right arguments? Extra
   read-only calls are fine. Compared with LangChain's
   [agentevals](https://github.com/langchain-ai/agentevals).
3. **Facts.** Does the answer contain the key numbers and dates? "31 July",
   "July 31st" and "2026-07-31" all count.

## Reading the results

- **Task success** comes with a 95% bootstrap interval. Tasks are resampled,
  not single runs, because three runs of one task are not independent.
- **Right outcome, ignoring tools** counts a run if its answer and records are
  right, even without the expected tool. Use it to compare with the search-only
  baseline, which can't call tools it doesn't have.
- **Consistency (pass^3)** is the chance that three runs of a task all
  succeed. It comes from [tau-bench](https://arxiv.org/abs/2406.12045). An
  agent that is right two times out of three isn't reliable enough to act.
- **The change between two runs** is compared task by task. If its interval
  includes zero, the report says it could be luck.

## Limits

- 44 tasks is small. Only large differences will be clear.
- The fact check looks for key facts, so it can miss a wrong extra sentence.
  The optional groundedness judge helps with that for policy answers.
- The search-only baseline passes some permission tasks simply because it has
  no personal data to reveal.
