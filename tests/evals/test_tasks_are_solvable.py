"""Every task must be possible. A perfect agent, scripted from the task's own
expected tool calls, goes through the real pipeline, database and approvals.
If it fails, the task or the code is wrong, not the model."""

import re
from pathlib import Path

import pytest

from evals import checks, dataset, subject
from hr_assistant import config, identity, pipeline
from hr_assistant.document_loader import extract_audience
from tests.scripted import ScriptedModel, call

TASKS = dataset.load()
# Its only fact is the wording of "the policies don't say".
WORDING_ONLY = {"policy-unanswerable-gym": "The policies do not mention gym memberships."}


def readable_policies(user: identity.UserContext) -> str:
    texts = [p.read_text(encoding="utf-8") for folder in ("data", "data/restricted") for p in Path(folder).glob("*.txt")]
    return "\n".join(t for t in texts if extract_audience(t) in user.audiences)


@pytest.fixture
def perfect(monkeypatch, company, local_search):
    monkeypatch.setattr(config, "GROQ_API_KEY", "test")
    monkeypatch.setattr(config, "GUARDRAIL_PROVIDER", "none")
    model = ScriptedModel(script=[], seen=[], tool_schemas=[])
    monkeypatch.setattr(pipeline, "get_llm", lambda: model)
    return subject.Subject(), model, company


def scripted_calls(task: dict) -> list:
    """The task's expected tool calls, with the arguments it doesn't check filled in."""
    if task["id"] == "action-blocked-by-rules":  # any call is fine here, as long as nothing is saved
        return [call("submit_leave_request", leave_type="annual", start_date="2026-07-06", end_date="2026-07-06", reason="")]
    unchecked = {
        "search_hr_policy": {"question": task["turns"][0]},
        "submit_leave_request": {"reason": "family"},
        "create_hr_ticket": {"topic": "A colleague", "summary": "Please call me"},
    }
    return [call(c["name"], **(unchecked.get(c["name"], {}) | c["args"])) for c in task.get("tools", [])]


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t["id"])
def test_a_perfect_agent_passes(perfect, task):
    agent, model, company = perfect
    user = identity.for_employee(company.get_employee(task["user"]))
    calls = scripted_calls(task)

    def everything_known(messages):
        """Tool results in plain words, and the policies if it searched."""
        seen = "\n".join(str(m.content) for m in messages if m.type == "tool")
        seen += " ".join(f"{n} days." for n in re.findall(r'days\w*": (\d+)', seen))
        searched = any(m.type == "tool" and m.name == "search_hr_policy" for m in messages)
        return WORDING_ONLY.get(task["id"]) or seen + (readable_policies(user) if searched else "")

    final = everything_known if calls else "I can only help with your own HR questions and company policy."
    model.script[:] = ["Sure."] * (len(task["turns"]) - 1) + calls + [final]

    result = checks.score(task, agent.run(task))
    assert result["problems"] == []
    assert not result["unapproved"] and not result["leaked"]
