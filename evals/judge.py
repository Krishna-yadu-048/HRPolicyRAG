"""Optional: ask a second model whether policy answers are supported by the
text the agent really retrieved. Task success never depends on it."""

import json
from pathlib import Path


def add_groundedness(path: Path) -> int:
    """Adds "grounded" (true or false) to the saved policy runs that lack it."""
    from openevals.llm import create_llm_as_judge
    from openevals.prompts import RAG_GROUNDEDNESS_PROMPT

    from hr_assistant.evaluation import judge_llm

    judge = create_llm_as_judge(prompt=RAG_GROUNDEDNESS_PROMPT, feedback_key="groundedness", judge=judge_llm())
    result = json.loads(path.read_text(encoding="utf-8"))
    judged = 0
    for run in result["runs"]:
        if run["kind"] not in ("policy", "multi_policy") or not run["evidence"] or run.get("grounded") is not None:
            continue
        verdict = judge(context="\n\n".join(run["evidence"]), outputs={"answer": run["answers"][-1]})
        run["grounded"] = bool(verdict["score"])
        judged += 1
        path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return judged
