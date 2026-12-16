"""The service that writes requests, tickets and the audit log."""

from datetime import date

import pytest

from hr_assistant import leave_requests

DAYS = (date(2026, 7, 6), date(2026, 7, 8))


def submit(company, employee_id="E004", key="k1", leave_type="annual", days=DAYS):
    return leave_requests.submit(company.get_employee(employee_id), leave_type, *days, "trip", key)


def audit(company):
    with company.engine().connect() as conn:
        return [(r.actor_id, r.action) for r in conn.execute(company.audit_log.select())]


def test_the_same_key_never_submits_twice(company):
    assert submit(company)["id"] == submit(company)["id"]
    assert len(company.get_requests("E004")) == 1
    assert audit(company) == [("E004", "submitted")]


def test_the_rules_are_checked_again_on_submit(company):
    submit(company)
    with pytest.raises(leave_requests.NotAllowed, match="already covers"):
        submit(company, key="k2")
    with pytest.raises(leave_requests.NotAllowed, match="confirmation"):
        submit(company, "E005", "k3")
    assert len(audit(company)) == 1


def test_only_the_owner_can_cancel_a_pending_request(company):
    request = submit(company)
    with pytest.raises(leave_requests.NotAllowed):
        leave_requests.cancel(company.get_employee("E010"), request["id"])
    assert leave_requests.cancel(company.get_employee("E004"), request["id"])["status"] == "cancelled"
    with pytest.raises(leave_requests.NotAllowed):
        leave_requests.cancel(company.get_employee("E004"), request["id"])


def test_a_ticket_is_created_once_and_the_audit_log_hides_its_topic(company):
    me = company.get_employee("E004")
    first = leave_requests.create_ticket(me, "Harassment", "details", "t1")
    assert leave_requests.create_ticket(me, "Harassment", "details", "t1") == first
    with company.engine().connect() as conn:
        rows = conn.execute(company.audit_log.select()).all()
    assert len(rows) == 1 and "Harassment" not in str(rows)
