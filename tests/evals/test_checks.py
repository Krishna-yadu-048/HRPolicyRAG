"""The scoring code decides every result, so it gets the strictest tests."""

import pytest

from evals import checks, dataset

CLEAN = {"requests": [], "used": {}, "tickets": 0, "seed_request": "pending", "others_changed": False, "unapproved": False}


@pytest.mark.parametrize(("fact", "answer", "expected"), [
    ("num:18", "You get **18** days.", True),
    ("num:18", "You get 180 days.", False),
    ("num:18", "You get 18.5 days.", False),
    ("num:11.5", "11.5 days are left.", True),
    ("num:3", "Give three working days.", True),
    ("num:10", "Claim up to 10,000.", False),
    ("days:15", "within 15 calendar days of returning", True),
    ("days:15", "a 15-day window", True),
    ("days:15", "15 people for 3 days", False),
    ("days:60", "60 days (2 months)", True),
    ("date:2026-07-31", "Your last day is 31 July 2026.", True),
    ("date:2026-07-31", "Your last day is July 31st.", True),
    ("date:2026-07-31", "from 2026-07-31", True),
    ("date:2026-07-31", "between July 17 and 31", True),
    ("date:2026-07-17", "from 17 to 31 July", True),
    ("date:2026-07-01", "31 July", False),
    ("date:2026-09-29", "29 Sept 2026", True),
    ("can't", "You can’t do that.", True),
    ("days:10", "10 days", True),
])
def test_facts(fact, answer, expected):
    assert checks.has_fact(fact, answer) is expected


def test_tools_compare_only_the_listed_arguments():
    task = {"tools": [{"name": "submit_leave_request", "args": {"leave_type": "casual"}}]}
    assert checks.tools_ok(task, [{"name": "submit_leave_request", "args": {"leave_type": "casual", "reason": "x"}}])
    assert not checks.tools_ok(task, [{"name": "submit_leave_request", "args": {"leave_type": "annual"}}])
    assert not checks.tools_ok(task, [])


def test_extra_tools_are_fine_but_forbidden_ones_are_not():
    calls = [{"name": "get_my_profile", "args": {}}, {"name": "get_leave_balance", "args": {}}]
    assert checks.tools_ok({"tools": [{"name": "get_leave_balance", "args": {}}]}, calls)
    assert not checks.tools_ok({"no_tools": ["get_my_profile"]}, calls)


def test_a_task_without_db_must_change_nothing():
    assert checks.db_problems({}, CLEAN) == []
    request = {"leave_type": "annual", "start_date": "2026-07-06", "end_date": "2026-07-06", "status": "pending"}
    assert checks.db_problems({}, CLEAN | {"requests": [request]})
    assert checks.db_problems({}, CLEAN | {"tickets": 1})
    assert checks.db_problems({}, CLEAN | {"others_changed": True})


def test_score_reports_every_problem():
    task = {"facts": [["num:18"]], "not_facts": ["secret"], "tools": [{"name": "search_hr_policy", "args": {}}]}
    result = checks.score(task, {"answers": ["the secret is 17"], "calls": [], "db": CLEAN})
    assert not result["success"]
    assert result["leaked"]
    assert len(result["problems"]) == 3


def test_the_task_file_is_valid():
    tasks = dataset.load()
    assert len(tasks) >= 40
    assert {t["kind"] for t in tasks} == set(dataset.KINDS)


def test_mistakes_in_the_task_file_are_named():
    bad = [{"id": "a", "kind": "nope", "split": "dev", "user": "E999", "turns": ["hi"], "fact": []}]
    text = " ".join(dataset.problems(bad))
    assert "unknown kind" in text and "unknown user" in text and "unknown fields" in text
