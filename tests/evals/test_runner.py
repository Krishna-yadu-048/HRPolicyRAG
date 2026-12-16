"""Saving, resuming and stopping, with a stand-in for the assistant."""

import json

import pytest

from evals import runner

DB = {"requests": [], "used": {}, "tickets": 0, "seed_request": "pending", "others_changed": False, "unapproved": False}
TASKS = [{"id": i, "kind": "policy", "split": "dev", "user": "E004", "turns": ["hi"], "facts": [["ok"]]} for i in ("a", "b")]


class Fake:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def run(self, task):
        self.calls += 1
        outcome = self.outcomes.pop(0) if self.outcomes else "ok"
        if isinstance(outcome, Exception):
            raise outcome
        return {"answers": [outcome], "calls": [], "evidence": [], "tokens_in": 1, "tokens_out": 1, "db": DB}


@pytest.fixture(autouse=True)
def folders(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(runner, "PARTIAL", tmp_path / "partial")
    monkeypatch.setattr(runner, "_WAITS", (0,))


def test_every_task_runs_the_requested_number_of_times():
    path = runner.run(Fake(), "x", trials=3, tasks=TASKS, info={"commit": "1"})
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    assert len(runs) == 6 and all(r["success"] for r in runs)


def test_a_rate_limit_is_retried():
    subject = Fake(RuntimeError("429 rate limit"))
    runner.run(subject, "x", trials=1, tasks=TASKS, info={})
    assert subject.calls == 3


def test_a_stopped_run_continues_where_it_left_off():
    limit = RuntimeError("429")
    with pytest.raises(runner.Stopped, match="1 of 2"):
        runner.run(Fake("ok", limit, limit), "x", trials=1, tasks=TASKS, info={})
    again = Fake()
    runner.run(again, "x", trials=1, tasks=TASKS, info={})
    assert again.calls == 1


def test_resuming_with_other_settings_is_refused():
    limit = RuntimeError("429")
    with pytest.raises(runner.Stopped):
        runner.run(Fake(limit, limit), "x", trials=1, tasks=TASKS, info={"model": "a"})
    with pytest.raises(ValueError, match="--fresh"):
        runner.run(Fake(), "x", trials=1, tasks=TASKS, info={"model": "b"})


def test_a_crash_is_a_failed_run_and_three_stop_the_eval():
    path = runner.run(Fake(KeyError("boom")), "x", trials=1, tasks=TASKS, info={})
    assert [r["success"] for r in json.loads(path.read_text(encoding="utf-8"))["runs"]] == [False, True]
    with pytest.raises(runner.Stopped, match="crashed"):
        runner.run(Fake(*[KeyError("boom")] * 3), "y", trials=2, tasks=TASKS, info={})
