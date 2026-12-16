"""hr_tools — what the agent can read and calculate for the signed-in user.

None of these take an employee ID. Each one gets the user from the login
through `runtime`, which the model never sees. The rules are applied in
leave_rules.py; the model explains the result.
"""

import json
from datetime import date

from langchain.tools import ToolRuntime, tool

from hr_assistant import clock, hr_db, leave_rules
from hr_assistant.identity import UserContext

NOT_SIGNED_IN = "NOT_SIGNED_IN: this login has no employee record, so only general policy questions can be answered."


def _employee(runtime: ToolRuntime[UserContext]) -> hr_db.Employee | None:
    user = runtime.context
    return hr_db.get_employee(user.employee_id) if user and user.signed_in else None


def _json(value) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


@tool
def get_my_profile(runtime: ToolRuntime[UserContext]) -> str:
    """Get the signed-in user's own employment record: job title, grade, manager,
    joining date, and whether they are on probation or serving notice."""
    me = _employee(runtime)
    if me is None:
        return NOT_SIGNED_IN
    manager = hr_db.get_employee(me.manager_id) if me.manager_id else None
    return _json({
        "name": me.name,
        "job_title": me.job_title,
        "grade": me.grade,
        "manager": manager.name if manager else None,
        "joined_on": me.joined_on,
        "status": "serving notice" if me.on_notice else "on probation" if me.on_probation else "confirmed",
        "last_working_day": me.last_working_day,
    })


@tool
def get_leave_balance(runtime: ToolRuntime[UserContext]) -> str:
    """Get the signed-in user's own leave balances today: annual, sick and casual.
    "available" is what they can still take."""
    me = _employee(runtime)
    if me is None:
        return NOT_SIGNED_IN
    today = clock.today()
    result = {"as_of": today, "balances": leave_rules.balances(me, hr_db.get_usage(me.id), hr_db.get_requests(me.id), today)}
    if me.on_probation:
        result["note"] = "Annual leave opens after confirmation (Probation Policy, sections 5 and 7)."
    return _json(result)


@tool
def get_my_requests(runtime: ToolRuntime[UserContext]) -> str:
    """List the signed-in user's own leave requests with their ID, dates and status."""
    me = _employee(runtime)
    if me is None:
        return NOT_SIGNED_IN
    fields = ("id", "leave_type", "start_date", "end_date", "working_days", "reason", "status", "approvers")
    requests = [{f: r[f] for f in fields} for r in hr_db.get_requests(me.id)]
    return _json({"requests": requests}) if requests else "The user has no leave requests."


@tool
def check_leave_eligibility(leave_type: str, start_date: str, end_date: str, runtime: ToolRuntime[UserContext]) -> str:
    """Check whether the signed-in user can take leave on these dates. Applies every
    policy rule, counts the working days and says who must approve. Changes nothing.

    Args:
        leave_type: annual, sick, casual or unpaid
        start_date: first day of leave, YYYY-MM-DD
        end_date: last day of leave, YYYY-MM-DD (same as start_date for one day)
    """
    me = _employee(runtime)
    if me is None:
        return NOT_SIGNED_IN
    start, end = parse_day(start_date), parse_day(end_date)
    if start is None or end is None:
        return BAD_DATE
    return _json(check_for(me, leave_type, start, end).as_dict())


@tool
def calculate_exit_details(runtime: ToolRuntime[UserContext], resignation_date: str | None = None) -> str:
    """Work out the signed-in user's notice period, last working day, the days when annual
    leave is restricted, leave paid out, and settlement dates. Changes nothing and does not
    resign for them. If they already resigned, their recorded dates are used.

    Args:
        resignation_date: the day they would resign, YYYY-MM-DD. Leave out for today.
    """
    me = _employee(runtime)
    if me is None:
        return NOT_SIGNED_IN
    resign_on = parse_day(resignation_date) if resignation_date else clock.today()
    if resign_on is None:
        return BAD_DATE
    return _json(leave_rules.exit_details(me, hr_db.get_usage(me.id), hr_db.get_requests(me.id), hr_db.get_holidays(), resign_on))


BAD_DATE = "INVALID_DATE: dates must look like 2026-07-20. Ask the user if the date isn't clear."


def parse_day(text: str) -> date | None:
    try:
        return date.fromisoformat(text.strip())
    except ValueError:
        return None


def check_for(employee: hr_db.Employee, leave_type: str, start: date, end: date) -> leave_rules.Eligibility:
    """leave_rules.check_leave with the employee's current records."""
    return leave_rules.check_leave(
        employee, hr_db.get_usage(employee.id), hr_db.get_requests(employee.id), hr_db.get_holidays(),
        clock.today(), leave_type.strip().lower(), start, end,
    )


READ_TOOLS = [get_my_profile, get_leave_balance, get_my_requests, check_leave_eligibility, calculate_exit_details]
