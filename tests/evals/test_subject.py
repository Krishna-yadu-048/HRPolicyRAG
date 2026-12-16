"""The real pipeline, driven by a scripted model."""

import pytest

from evals import checks, subject
from hr_assistant import config, pipeline
from tests.scripted import ScriptedModel, call


@pytest.fixture
def scripted(monkeypatch, company, local_search):
    model = ScriptedModel()
    model.script, model.seen = [], []
    monkeypatch.setattr(pipeline, "get_llm", lambda: model)
    monkeypatch.setattr(config, "GROQ_API_KEY", "test")
    monkeypatch.setattr(config, "GUARDRAIL_PROVIDER", "none")
    return model


def test_a_policy_task_is_recorded_and_passes(scripted):
    scripted.script += [call("search_hr_policy", question="paid annual leave days per year"), "You get 18 days a year."]
    task = {"id": "t", "user": "E004", "turns": ["How many days?"],
            "tools": [{"name": "search_hr_policy", "args": {}}], "facts": [["days:18"]]}
    run = subject.Subject().run(task)
    assert run["calls"][0]["name"] == "search_hr_policy"
    assert "18 days of paid annual leave" in run["evidence"][0]
    assert run["tokens_in"] == 200
    assert checks.score(task, run)["success"]
