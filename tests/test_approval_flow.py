"""Who can approve, in which order, and what happens across restarts."""

import os
import subprocess
import sys
from datetime import date

import pytest

from hr_assistant import approval_flow, hr_db, leave_requests, storage
from hr_assistant.leave_requests import NotAllowed


@pytest.fixture
def submit(company):
    def run(employee_id, leave_type, start, end):
        return leave_requests.submit(
            company.get_employee(employee_id), leave_type, date.fromisoformat(start), date.fromisoformat(end),
            "reason", f"{employee_id}-{start}")["id"]

    return run


def used(employee_id, leave_type="annual"):
    return hr_db.get_usage(employee_id)[leave_type]["used"]


def restart():
    storage.reset()
    approval_flow.reset()
    hr_db.reset_engine()


def test_one_approval_takes_the_days_off_the_balance(submit):
    request = submit("E004", "annual", "2026-07-06", "2026-07-08")
    assert used("E004") == 2
    assert approval_flow.decide(request, "E002", True) == "approved"
    assert used("E004") == 5


def test_rejection_leaves_the_balance_alone(submit):
    request = submit("E004", "annual", "2026-07-06", "2026-07-08")
    assert approval_flow.decide(request, "E002", False, "Release week") == "rejected"
    assert used("E004") == 2


def test_the_last_days_of_notice_need_the_manager_then_hr(submit):
    request = submit("E006", "annual", "2026-07-20", "2026-07-22")
    with pytest.raises(NotAllowed):
        approval_flow.decide(request, "E011", True)  # HR can't go first
    assert approval_flow.decide(request, "E002", True) == "pending"
    assert used("E006") == 1
    with pytest.raises(NotAllowed):
        approval_flow.decide(request, "E002", True)  # nor can the manager do both
    assert approval_flow.decide(request, "E011", True) == "approved"
    assert used("E006") == 4


def test_hr_can_still_reject_after_the_manager_approved(submit):
    request = submit("E006", "annual", "2026-07-20", "2026-07-22")
    approval_flow.decide(request, "E002", True)
    assert approval_flow.decide(request, "E001", False) == "rejected"
    assert used("E006") == 1


@pytest.mark.parametrize("approver", ["E004", "E003", "E001", "E012", "E999"])
def test_only_the_right_manager_can_decide(submit, approver):
    request = submit("E004", "annual", "2026-07-06", "2026-07-08")
    with pytest.raises(NotAllowed):
        approval_flow.decide(request, approver, True)
    assert hr_db.get_request(request)["status"] == "pending"


def test_hr_staff_cannot_approve_their_own_request(company, submit):
    with company.engine().begin() as conn:
        conn.execute(company.leave_usage.update().where(company.leave_usage.c.employee_id == "E001").values(used=50))
    request = submit("E001", "unpaid", "2026-07-06", "2026-07-07")
    approval_flow.decide(request, "E012", True)
    with pytest.raises(NotAllowed):
        approval_flow.decide(request, "E001", True)
    assert approval_flow.decide(request, "E011", True) == "approved"


def test_a_cancelled_request_cannot_be_approved(submit):
    request = submit("E004", "annual", "2026-07-06", "2026-07-08")
    leave_requests.cancel(hr_db.get_employee("E004"), request)
    with pytest.raises(NotAllowed):
        approval_flow.decide(request, "E002", True)
    assert used("E004") == 2


def test_an_approval_continues_after_a_restart_and_counts_once(submit):
    request = submit("E006", "annual", "2026-07-20", "2026-07-22")
    approval_flow.decide(request, "E002", True)
    restart()
    assert approval_flow.decide(request, "E011", True) == "approved"
    restart()
    with pytest.raises(NotAllowed):
        approval_flow.decide(request, "E011", True)
    assert used("E006") == 4


def test_a_stop_before_the_last_step_is_finished_later(submit, monkeypatch):
    request = submit("E004", "annual", "2026-07-06", "2026-07-08")
    with monkeypatch.context() as broken:
        broken.setattr(leave_requests, "finish", lambda _: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            approval_flow.decide(request, "E002", True)
    assert hr_db.get_request(request)["status"] == "pending"
    restart()
    approval_flow.finish_interrupted()
    approval_flow.finish_interrupted()
    assert hr_db.get_request(request)["status"] == "approved"
    assert used("E004") == 5


def test_losing_the_saved_workflow_does_not_lose_the_decisions(submit, tmp_path):
    request = submit("E006", "annual", "2026-07-20", "2026-07-22")
    approval_flow.decide(request, "E002", True)
    restart()
    (tmp_path / "state.db").unlink()
    assert approval_flow.decide(request, "E011", True) == "approved"


def test_the_inbox_shows_only_what_this_person_can_decide(submit):
    request = submit("E006", "annual", "2026-07-20", "2026-07-22")

    def inbox(employee_id):
        return [r["id"] for r in leave_requests.waiting_for(hr_db.get_employee(employee_id))]

    assert inbox("E002") == [request] and inbox("E001") == []
    assert inbox("E003") == [1]  # the demo company's own pending request
    approval_flow.decide(request, "E002", True)
    assert inbox("E002") == [] and inbox("E001") == [request]


def test_a_second_program_can_finish_the_approval(submit, tmp_path):
    """The real thing: another process, with nothing shared but the files."""
    request = submit("E006", "annual", "2026-07-20", "2026-07-22")
    approval_flow.decide(request, "E002", True)
    restart()
    code = f"from hr_assistant import approval_flow as a; print(a.decide({request}, 'E011', True))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=os.environ | {"LOCAL_DIR": str(tmp_path), "PYTHONPATH": "."})
    assert done.stdout.strip() == "approved", done.stderr
    assert used("E006") == 4


def test_every_step_is_in_the_audit_log(company, submit):
    request = submit("E004", "annual", "2026-07-06", "2026-07-08")
    approval_flow.decide(request, "E002", True, "Enjoy")
    with company.engine().connect() as conn:
        rows = [(r.actor_id, r.action) for r in conn.execute(company.audit_log.select()) if r.request_id == request]
    assert rows == [("E004", "submitted"), ("E002", "approved as manager"), ("system", "approved")]
