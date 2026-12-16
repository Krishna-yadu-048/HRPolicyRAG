from evals import report, stats


def test_pass_hat_k_needs_every_run_to_succeed():
    assert stats.pass_hat_k([(3, 3), (0, 3)], 3) == 0.5
    assert stats.pass_hat_k([(2, 3)], 3) == 0
    assert stats.pass_hat_k([(3, 4)], 2) == 0.5


def test_interval_contains_the_mean_and_is_repeatable():
    values = [1.0] * 30 + [0.0] * 10
    low, high = stats.interval(values)
    assert low < 0.75 < high
    assert stats.interval(values) == (low, high)
    assert stats.interval([1.0] * 5) == (1.0, 1.0)


def _result(label, successes, finished):
    runs = [
        {"task": f"t{i}", "kind": "policy", "split": "test", "trial": 1, "success": ok, "tools_ok": ok, "leaked": False,
         "unapproved": False, "problems": [] if ok else ["answer lacks a|b"], "tokens_in": 1200, "tokens_out": 80, "seconds": 2.0}
        for i, ok in enumerate(successes)
    ]
    return {"label": label, "finished_at": finished, "settings": {"trials": 1, "tasks": "abc"}, "runs": runs}


def test_report_compares_runs_in_time_order():
    text = report.build([_result("after", [True] * 20, "2026-02"), _result("before", [False] * 20, "2026-01")])
    assert "| Measure | before | after |" in text
    assert "+100%" in text
    assert "could be luck" not in text


def test_a_small_change_is_not_called_an_improvement():
    text = report.build([_result("a", [True, False] * 5, "1"), _result("b", [True, True] + [True, False] * 4, "2")])
    assert "could be luck" in text


def test_failures_are_listed_without_breaking_the_table():
    assert "answer lacks a/b" in report.build([_result("a", [False], "1")])


def test_right_outcome_ignores_only_the_tool_check():
    result = _result("a", [False, False], "1")
    result["runs"][0]["problems"] = ["wrong tools or arguments"]
    result["runs"][1]["problems"] = ["answer lacks x", "wrong tools or arguments"]
    assert [report.right_outcome(r) for r in result["runs"]] == [True, False]
    assert "| **Right outcome, ignoring tools** | 50%" in report.build([result])
