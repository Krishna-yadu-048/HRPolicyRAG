"""action_tools — what the agent can do, always with the user's confirmation.

Calling one of these pauses the conversation (LangChain's human-in-the-loop
middleware). The tool runs only after the user says yes, and even then a leave
request is only *submitted*: approvers decide it later, in approval_flow.py.
"""

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import ToolRuntime, tool

from hr_assistant import hr_db, leave_requests
from hr_assistant.hr_tools import BAD_DATE, NOT_SIGNED_IN, current_employee, parse_day
from hr_assistant.identity import UserContext

_APPROVER_NAMES = {"manager": "your manager", "hr": "HR"}


def _submit_key(runtime: ToolRuntime[UserContext]) -> str:
    """The same tool call always gets the same key, so a retry or a resumed
    run can't submit twice."""
    return f"{runtime.config['configurable']['thread_id']}:{runtime.tool_call_id}"


def _names(approvers: list[str]) -> str:
    return " and then ".join(_APPROVER_NAMES[a] for a in approvers)


@tool
def submit_leave_request(
    leave_type: str, start_date: str, end_date: str, reason: str, runtime: ToolRuntime[UserContext]
) -> str:
    """Submit a leave request for the signed-in user. Use only when they ask to submit, book
    or apply, not when they only ask if they can. The user confirms it on screen first, and
    the approvers decide later, so never say the leave is approved.

    Args:
        leave_type: annual, sick, casual or unpaid
        start_date: first day of leave, YYYY-MM-DD
        end_date: last day of leave, YYYY-MM-DD (same as start_date for one day)
        reason: the reason in the user's own words, or an empty string
    """
    me = current_employee(runtime)
    if me is None:
        return NOT_SIGNED_IN
    start, end = parse_day(start_date), parse_day(end_date)
    if start is None or end is None:
        return BAD_DATE
    try:
        request = leave_requests.submit(me, leave_type, start, end, reason, _submit_key(runtime))
    except leave_requests.NotAllowed as blocked:
        return f"NOT_SUBMITTED: {blocked}"
    return (
        f"SUBMITTED: request {request['id']}, {request['working_days']} working days of {request['leave_type']} leave, "
        f"{start} to {end}. Status: pending. Waiting for {_names(request['approvers'])}."
    )


@tool
def cancel_leave_request(request_id: int, runtime: ToolRuntime[UserContext]) -> str:
    """Cancel one of the signed-in user's own pending leave requests. Use get_my_requests
    first if you don't know the ID. Approved leave can't be cancelled here.

    Args:
        request_id: the ID from get_my_requests
    """
    me = current_employee(runtime)
    if me is None:
        return NOT_SIGNED_IN
    try:
        leave_requests.cancel(me, request_id)
    except leave_requests.NotAllowed as blocked:
        return f"NOT_CANCELLED: {blocked}"
    return f"CANCELLED: request {request_id}."


@tool
def create_hr_ticket(topic: str, summary: str, runtime: ToolRuntime[UserContext]) -> str:
    """Pass a question to a person in HR. Offer this when the policies have no answer, or when
    the topic is sensitive, such as harassment, a conflict or a complaint.

    Args:
        topic: a few neutral words, such as "Conflict with a colleague"
        summary: what the user wants HR to know, in their own words
    """
    me = current_employee(runtime)
    if me is None:
        return NOT_SIGNED_IN
    return f"TICKET_CREATED: number {leave_requests.create_ticket(me, topic, summary, _submit_key(runtime))}. HR will contact the user."


ACTION_TOOLS = [submit_leave_request, cancel_leave_request, create_hr_ticket]


# ── Confirmation ──────────────────────────────────────────────────────────

def _needs_confirmation(request) -> bool:
    """Ask the user only about something that can go ahead. Otherwise the tool
    runs straight away, changes nothing, and returns the reason.

    The tools check the same rules again, so skipping the question never
    skips a rule."""
    me = current_employee(request.runtime)
    if me is None:
        return False
    args = request.tool_call["args"]
    if request.tool_call["name"] == "submit_leave_request":
        start, end = parse_day(args.get("start_date", "")), parse_day(args.get("end_date", ""))
        return bool(start and end) and leave_requests.check(me, args.get("leave_type", ""), start, end).allowed
    if request.tool_call["name"] == "cancel_leave_request":
        own = hr_db.get_requests(me.id)
        return any(str(r["id"]) == str(args.get("request_id")) and r["status"] == "pending" for r in own)
    return True


def _describe(tool_call, state, runtime) -> str:
    """What the user confirms. Built from the records, not by the model."""
    args = tool_call["args"]
    me = current_employee(runtime)
    if tool_call["name"] == "submit_leave_request":
        result = leave_requests.check(me, args["leave_type"], parse_day(args["start_date"]), parse_day(args["end_date"]))
        days = "1 working day" if result.working_days == 1 else f"{result.working_days} working days"
        dates = f"{result.start_date:%a %d %b %Y}"
        if result.end_date != result.start_date:
            dates += f" to {result.end_date:%a %d %b %Y}"
        lines = [f"Submit {result.leave_type} leave: {dates} ({days}).", f"Goes to {_names(result.approvers)} for approval."]
        return "\n".join(lines + [f"Note: {c.detail}" for c in result.checks if c.result == "warning"])
    if tool_call["name"] == "cancel_leave_request":
        request = next(r for r in hr_db.get_requests(me.id) if str(r["id"]) == str(args["request_id"]))
        return f"Cancel request {request['id']}: {request['leave_type']} leave, {request['start_date']:%d %b %Y} to {request['end_date']:%d %b %Y}."
    return f"Send this to HR.\nTopic: {args.get('topic', '')}\nMessage: {args.get('summary', '')}"


def confirmation() -> HumanInTheLoopMiddleware:
    """Pauses the conversation before any action tool runs."""
    ask = {"allowed_decisions": ["approve", "reject"], "when": _needs_confirmation, "description": _describe}
    return HumanInTheLoopMiddleware(interrupt_on={t.name: ask for t in ACTION_TOOLS})
