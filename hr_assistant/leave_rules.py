"""leave_rules — the leave and notice policies as plain code.

The model never works these out. Tools call this module and the model only
explains the result. Every check names the policy section it comes from, and
tests/test_rules_match_policies.py fails if a number here stops matching the
policy text.

The policies leave a few points open. These are the readings used:
  - Leave is counted in working days: Monday to Friday, minus public holidays.
  - Annual leave opens after confirmation (Probation Policy, sections 5 and 7).
  - Sick and casual leave are pro-rated by days in the joining year, rounded
    down to half a day.
  - Casual leave asks for 1 day's notice in section 4 and 3 days in section 5
    of the Leave Policy. Less than 3 is allowed with a warning.
"""

import math
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

LEAVE_TYPES = ("annual", "sick", "casual", "unpaid")

ANNUAL_PER_MONTH = 1.5
SICK_PER_YEAR = 10
CASUAL_PER_YEAR = 6
CARRY_FORWARD_LIMIT = 10
PLANNED_LEAVE_NOTICE = 3  # working days
UNPAID_LEAVE_NOTICE = 5  # working days
CERTIFICATE_FROM = 3  # consecutive sick days
RESTRICTED_DAYS = 15  # last calendar days of a notice period

NOTICE_PROBATION = 15
NOTICE_STANDARD = 60
NOTICE_DIRECTOR = 90
HANDOVER_BEFORE = 10
SETTLEMENT_WITHIN = 45
RELIEVING_LETTER_WITHIN = 10  # working days


@dataclass(frozen=True)
class Check:
    result: str  # ok | warning | blocked
    detail: str
    source: str


@dataclass
class Eligibility:
    leave_type: str
    start_date: date
    end_date: date
    working_days: int = 0
    checks: list[Check] = field(default_factory=list)
    approvers: list[str] = field(default_factory=list)

    @property
    def allowed(self) -> bool:
        return not any(c.result == "blocked" for c in self.checks)

    def as_dict(self) -> dict:
        return {
            "allowed": self.allowed,
            "leave_type": self.leave_type,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "working_days": self.working_days,
            "approval_needed_from": self.approvers if self.allowed else [],
            "checks": [asdict(c) for c in self.checks],
        }


# ── Counting ──────────────────────────────────────────────────────────────

def is_working_day(day: date, holidays) -> bool:
    return day.weekday() < 5 and day not in holidays


def working_days(start: date, end: date, holidays) -> int:
    """Working days from start to end, both included."""
    return sum(is_working_day(start + timedelta(n), holidays) for n in range((end - start).days + 1))


def notice_given(today: date, start: date, holidays) -> int:
    """Working days between today and the first day of leave, today included."""
    return working_days(today, start - timedelta(1), holidays) if start > today else 0


def add_working_days(day: date, count: int, holidays) -> date:
    while count:
        day += timedelta(1)
        count -= is_working_day(day, holidays)
    return day


def completed_months(start: date, through: date) -> int:
    """Whole months from start up to and including `through`."""
    end = through + timedelta(1)
    months = (end.year - start.year) * 12 + end.month - start.month
    return max(0, months - (end.day < start.day))


def _half_day_floor(value: float) -> float:
    return math.floor(value * 2) / 2


# ── Balances ──────────────────────────────────────────────────────────────

def annual_accrued(employee, on: date) -> float:
    """Annual leave earned this calendar year up to `on`."""
    return ANNUAL_PER_MONTH * completed_months(max(date(on.year, 1, 1), employee.joined_on), on)


def _yearly_entitlement(employee, full: int, on: date) -> float:
    if employee.joined_on.year < on.year:
        return full
    year_days = (date(on.year, 12, 31) - date(on.year, 1, 1)).days + 1
    return _half_day_floor(full * ((date(on.year, 12, 31) - employee.joined_on).days + 1) / year_days)


def balances(employee, usage: dict, requests: list[dict], on: date) -> dict[str, dict]:
    """{"annual": {"available": ..., ...}, "sick": ..., "casual": ...}

    Days in pending requests are held back, so two requests can't spend the
    same day twice."""
    result = {}
    for kind in ("annual", "sick", "casual"):
        row = usage.get(kind, {"carried_forward": 0, "used": 0})
        held = sum(r["working_days"] for r in requests if r["status"] == "pending" and r["leave_type"] == kind)
        if kind == "annual":
            earned = annual_accrued(employee, on)
        else:
            earned = _yearly_entitlement(employee, SICK_PER_YEAR if kind == "sick" else CASUAL_PER_YEAR, on)
        available = row["carried_forward"] + earned - row["used"] - held
        if kind == "annual" and employee.on_probation:
            available = 0.0
        result[kind] = {
            "available": max(0.0, available),
            "carried_forward": row["carried_forward"],
            "earned_this_year": earned,
            "used": row["used"],
            "waiting_for_approval": held,
        }
    return result


# ── Notice periods ────────────────────────────────────────────────────────

def notice_days(employee) -> int:
    if employee.on_probation:
        return NOTICE_PROBATION
    return NOTICE_DIRECTOR if employee.grade == "director" else NOTICE_STANDARD


def restricted_from(last_working_day: date) -> date:
    """First of the last 15 days, when annual leave needs extra approval."""
    return last_working_day - timedelta(RESTRICTED_DAYS - 1)


def exit_details(employee, usage: dict, requests: list[dict], holidays, resignation_date: date) -> dict:
    """Dates and leave payout for someone leaving. Uses the recorded last
    working day if they have already resigned."""
    last_day = employee.last_working_day or resignation_date + timedelta(notice_days(employee))
    unused = balances(employee, usage, requests, last_day)["annual"]["available"]
    return {
        "already_resigned": employee.on_notice,
        "resignation_date": (employee.resigned_on or resignation_date).isoformat(),
        "notice_period_days": notice_days(employee),
        "last_working_day": last_day.isoformat(),
        "annual_leave_restricted_from": restricted_from(last_day).isoformat(),
        "unused_annual_leave_on_last_day": unused,
        "leave_days_paid_out": min(unused, CARRY_FORWARD_LIMIT),
        "handover_document_due": (last_day - timedelta(HANDOVER_BEFORE)).isoformat(),
        "final_settlement_by": (last_day + timedelta(SETTLEMENT_WITHIN)).isoformat(),
        "relieving_letter_by": add_working_days(last_day, RELIEVING_LETTER_WITHIN, holidays).isoformat(),
        "sources": [
            "Probation Policy, section 3" if employee.on_probation
            else "Notice Period Policy, section 3" if employee.grade == "director"
            else "Notice Period Policy, section 2",
            "Leave Policy, section 6",
            "Notice Period Policy, section 5",
            "Exit Process Policy, sections 7 and 8",
        ],
    }


# ── Eligibility ───────────────────────────────────────────────────────────

def check_leave(
    employee, usage: dict, requests: list[dict], holidays, today: date,
    leave_type: str, start: date, end: date,
) -> Eligibility:
    """Every rule that applies to this leave, and who must approve it."""
    result = Eligibility(leave_type, start, end)

    def add(outcome: str, detail: str, source: str) -> None:
        result.checks.append(Check(outcome, detail, source))

    if leave_type not in LEAVE_TYPES:
        add("blocked", f"Unknown leave type. Use one of: {', '.join(LEAVE_TYPES)}.", "Leave Policy")
        return result
    if end < start:
        add("blocked", "The end date is before the start date.", "Leave Policy, section 5")
        return result
    if (end - start).days > 366:
        add("blocked", "The dates cover more than a year.", "Leave Policy, section 5")
        return result

    result.working_days = days = working_days(start, end, holidays)
    skipped = [f"{name} ({day.isoformat()})" for day, name in sorted(holidays.items())
               if start <= day <= end and day.weekday() < 5]
    if skipped:
        add("ok", f"Not deducted from leave: {', '.join(skipped)}.", "Leave Policy, section 8")
    if days == 0:
        add("blocked", "These dates contain no working days, so no leave is needed.", "Leave Policy, section 8")
        return result

    if start < today and leave_type != "sick":
        add("blocked", "The start date is in the past.", "Leave Policy, section 5")
    if employee.last_working_day and end > employee.last_working_day:
        add("blocked", f"The last working day is {employee.last_working_day.isoformat()}.", "Exit Process Policy, section 1")
    clash = next((r for r in requests if r["status"] in ("pending", "approved")
                  and r["start_date"] <= end and r["end_date"] >= start), None)
    if clash:
        add("blocked", f"Request {clash['id']} ({clash['status']}) already covers some of these dates.", "Leave Policy, section 5")

    if leave_type == "annual" and employee.on_probation:
        add("blocked", "Annual leave opens after confirmation. Sick and casual leave are available during probation.",
            "Probation Policy, sections 5 and 7")

    _check_notice(add, leave_type, notice_given(today, start, holidays))
    _check_balance(add, leave_type, days, balances(employee, usage, requests, today))

    if leave_type == "sick" and days >= CERTIFICATE_FROM:
        add("warning", "A medical certificate must reach HR within 5 working days of returning.", "Leave Policy, section 3")

    in_last_days = bool(
        leave_type == "annual" and employee.last_working_day and end >= restricted_from(employee.last_working_day)
    )
    if in_last_days:
        add("warning",
            f"Annual leave in the last {RESTRICTED_DAYS} days of notice (from "
            f"{restricted_from(employee.last_working_day).isoformat()}) needs written approval from the manager and HR.",
            "Leave Policy, section 6")

    result.approvers = _approvers(employee, needs_hr=in_last_days or leave_type == "unpaid")
    return result


def _check_notice(add, leave_type: str, given: int) -> None:
    if leave_type == "annual" and given < PLANNED_LEAVE_NOTICE:
        add("blocked", f"Planned leave needs {PLANNED_LEAVE_NOTICE} working days' notice; this gives {given}.", "Leave Policy, section 5")
    elif leave_type == "casual" and given < PLANNED_LEAVE_NOTICE:
        add("warning", f"This gives {given} working days' notice. Short notice is accepted for genuine emergencies.", "Leave Policy, section 4")
    elif leave_type == "unpaid" and given < UNPAID_LEAVE_NOTICE:
        add("warning", f"Unpaid leave needs {UNPAID_LEAVE_NOTICE} working days' notice except in emergencies; this gives {given}.", "Leave Policy, section 7")


def _check_balance(add, leave_type: str, days: int, left: dict) -> None:
    if leave_type == "unpaid":
        paid = left["annual"]["available"] + left["casual"]["available"]
        if paid >= 1:
            add("blocked", f"Unpaid leave is for employees with no paid leave left; {paid:g} days of annual and casual leave remain.", "Leave Policy, section 7")
        return
    available = left[leave_type]["available"]
    section = {"annual": 2, "sick": 3, "casual": 4}[leave_type]
    if days > available:
        add("blocked", f"This needs {days} days and {available:g} are available.", f"Leave Policy, section {section}")
    else:
        add("ok", f"This needs {days} of {available:g} available days.", f"Leave Policy, section {section}")


def _approvers(employee, needs_hr: bool) -> list[str]:
    """In the order they decide. Someone with no manager goes to HR."""
    if employee.manager_id is None:
        return ["hr"]
    return ["manager", "hr"] if needs_hr else ["manager"]
