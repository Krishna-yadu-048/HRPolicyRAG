"""leave_requests — the only code that changes requests and balances.

Every change is one transaction, checks the rules again, and writes the audit
log. Running the same step twice has no extra effect.
"""

import threading
from datetime import date

import sqlalchemy as sa

from hr_assistant import clock, hr_db, leave_rules

# Two submissions at the same moment could both see the same free days. The
# lock covers one process; locking the employee's row covers several on Postgres.
_submit_lock = threading.Lock()


class NotAllowed(Exception):
    """The change breaks a rule. The message is safe to show."""


def _audit(conn, actor_id: str, action: str, request_id: int | None = None, details: str = "") -> None:
    conn.execute(hr_db.audit_log.insert().values(
        at=hr_db.now(), actor_id=actor_id, action=action, request_id=request_id, details=details))


def check(employee: hr_db.Employee, leave_type: str, start: date, end: date) -> leave_rules.Eligibility:
    """The leave rules, applied to the employee's current records."""
    return leave_rules.check_leave(
        employee, hr_db.get_usage(employee.id), hr_db.get_requests(employee.id), hr_db.get_holidays(),
        clock.today(), leave_type.strip().lower(), start, end,
    )


def submit(employee: hr_db.Employee, leave_type: str, start: date, end: date, reason: str, submit_key: str) -> dict:
    """Create a pending request. The same submit_key returns the first one."""
    table = hr_db.leave_requests
    with _submit_lock, hr_db.engine().begin() as conn:
        conn.execute(sa.select(hr_db.employees.c.id).where(hr_db.employees.c.id == employee.id).with_for_update())
        existing = conn.execute(sa.select(table).where(table.c.submit_key == submit_key)).mappings().first()
        if existing:
            return dict(existing)
        result = check(employee, leave_type, start, end)
        if not result.allowed:
            raise NotAllowed(" ".join(f"{c.detail} ({c.source})" for c in result.checks if c.result == "blocked"))
        row = conn.execute(table.insert().returning(table).values(
            employee_id=employee.id, leave_type=result.leave_type, start_date=start, end_date=end,
            working_days=result.working_days, reason=reason.strip()[:300], status="pending",
            approvers=result.approvers, submit_key=submit_key, created_at=hr_db.now(),
        )).mappings().one()
        _audit(conn, employee.id, "submitted", row["id"], f"{row['leave_type']} {start} to {end}, {row['working_days']} days")
        return dict(row)


def cancel(employee: hr_db.Employee, request_id: int) -> dict:
    """Cancel the employee's own pending request."""
    table = hr_db.leave_requests
    with hr_db.engine().begin() as conn:
        row = conn.execute(
            table.update().where(table.c.id == request_id, table.c.employee_id == employee.id, table.c.status == "pending")
            .values(status="cancelled").returning(table)
        ).mappings().first()
        if row is None:
            raise NotAllowed(f"You have no pending request with ID {request_id}.")
        _audit(conn, employee.id, "cancelled", request_id)
        return dict(row)


def create_ticket(employee: hr_db.Employee, topic: str, summary: str, submit_key: str) -> int:
    """Pass a question to the HR team. Returns the ticket number."""
    table = hr_db.hr_tickets
    with hr_db.engine().begin() as conn:
        existing = conn.scalar(sa.select(table.c.id).where(table.c.submit_key == submit_key))
        if existing:
            return existing
        ticket_id = conn.scalar(table.insert().returning(table.c.id).values(
            employee_id=employee.id, topic=topic.strip()[:100], summary=summary.strip()[:1000],
            status="open", submit_key=submit_key, created_at=hr_db.now()))
        # The audit log names the ticket, not what it is about.
        _audit(conn, employee.id, "ticket created", None, f"ticket {ticket_id}")
        return ticket_id


def list_tickets() -> list[dict]:
    """Open tickets, newest first. For HR staff."""
    table = hr_db.hr_tickets
    with hr_db.engine().connect() as conn:
        rows = conn.execute(sa.select(table).where(table.c.status == "open").order_by(table.c.id.desc())).mappings()
        return [dict(r) for r in rows]


# ── Approval ──────────────────────────────────────────────────────────────

def decided_steps(request_id: int) -> dict[str, str]:
    """{"manager": "approved", ...} for the steps decided so far."""
    table = hr_db.approvals
    with hr_db.engine().connect() as conn:
        return {r.step: r.decision for r in conn.execute(sa.select(table).where(table.c.request_id == request_id))}


def notes(request_id: int) -> list[str]:
    """What the approvers wrote, for the employee."""
    table, people = hr_db.approvals, hr_db.employees
    query = (
        sa.select(people.c.name, table.c.decision, table.c.note)
        .join(people, people.c.id == table.c.approver_id)
        .where(table.c.request_id == request_id).order_by(table.c.decided_at)
    )
    with hr_db.engine().connect() as conn:
        return [f"{r.name} {r.decision} this" + (f": {r.note}" if r.note else "") for r in conn.execute(query)]


def next_step(request: dict) -> str | None:
    """Whose decision the request is waiting for, or None."""
    if request["status"] != "pending":
        return None
    done = decided_steps(request["id"])
    if "rejected" in done.values():
        return None
    return next((step for step in request["approvers"] if step not in done), None)


def may_decide(approver: hr_db.Employee, request: dict) -> bool:
    """The manager step belongs to the requester's own manager, the HR step to
    HR staff. Nobody decides their own request."""
    step = next_step(request)
    if step is None or approver.id == request["employee_id"]:
        return False
    if step == "hr":
        return approver.role == "hr"
    return hr_db.get_employee(request["employee_id"]).manager_id == approver.id


def all_pending() -> list[dict]:
    """Every pending request, oldest first."""
    table = hr_db.leave_requests
    with hr_db.engine().connect() as conn:
        return [dict(r) for r in conn.execute(
            sa.select(table).where(table.c.status == "pending").order_by(table.c.id)).mappings()]


def waiting_for(approver: hr_db.Employee) -> list[dict]:
    """The requests this person can decide now, oldest first."""
    return [r for r in all_pending() if may_decide(approver, r)]


def record_decision(request_id: int, step: str, approver_id: str, decision: str, note: str) -> None:
    """Save one approver's decision. A step can only be decided once."""
    table = hr_db.approvals
    with hr_db.engine().begin() as conn:
        if conn.scalar(sa.select(table.c.step).where(table.c.request_id == request_id, table.c.step == step)):
            return
        conn.execute(table.insert().values(
            request_id=request_id, step=step, approver_id=approver_id, decision=decision,
            note=note.strip()[:300], decided_at=hr_db.now()))
        _audit(conn, approver_id, f"{decision} as {step}", request_id, note.strip()[:300])


def finish(request_id: int) -> str:
    """Set the final status and, if approved, take the days off the balance.

    Only a request that is still pending changes, so a second call does
    nothing. Returns the status."""
    requests, usage = hr_db.leave_requests, hr_db.leave_usage
    decisions = decided_steps(request_id)
    with hr_db.engine().begin() as conn:
        request = conn.execute(sa.select(requests).where(requests.c.id == request_id)).mappings().one()
        approved = all(decisions.get(step) == "approved" for step in request["approvers"])
        status = "approved" if approved else "rejected"
        changed = conn.execute(
            requests.update().where(requests.c.id == request_id, requests.c.status == "pending").values(status=status))
        if changed.rowcount == 0:
            return request["status"]
        if approved and request["leave_type"] != "unpaid":
            conn.execute(
                usage.update()
                .where(usage.c.employee_id == request["employee_id"], usage.c.leave_type == request["leave_type"])
                .values(used=usage.c.used + request["working_days"]))
        _audit(conn, "system", status, request_id, f"{request['working_days']} {request['leave_type']} days")
        return status
