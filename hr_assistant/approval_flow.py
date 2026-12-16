"""approval_flow — a submitted request waits here for its approvers.

A small LangGraph workflow, one per request, separate from the chat:

    wait for decision -> record it -> next approver, or finish
          ^                                |
          +--------------------------------+

`interrupt` pauses the workflow and the checkpointer saves it, so it can wait
for days and survive restarts. The employee can keep chatting meanwhile.

The database is the record of what was decided. If the saved workflow is
missing or out of step, it is rebuilt from the database.
"""

import threading
from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from hr_assistant import hr_db, leave_requests, storage
from hr_assistant.leave_requests import NotAllowed

_decide_lock = threading.Lock()


class ApprovalState(TypedDict, total=False):
    request_id: int
    step: str
    approver_id: str
    decision: str
    note: str


def _wait_for_decision(state: ApprovalState) -> dict:
    """Pauses here. LangGraph re-runs this function on resume, so nothing
    before the interrupt may change any data."""
    step = leave_requests.next_step(hr_db.get_request(state["request_id"]))
    answer = interrupt({"request_id": state["request_id"], "step": step})
    return {"step": step, **answer}


def _record(state: ApprovalState) -> dict:
    leave_requests.record_decision(
        state["request_id"], state["step"], state["approver_id"], state["decision"], state["note"])
    return {}


def _after_decision(state: ApprovalState) -> str:
    return "wait_for_decision" if leave_requests.next_step(hr_db.get_request(state["request_id"])) else "finish"


def _finish(state: ApprovalState) -> dict:
    leave_requests.finish(state["request_id"])
    return {}


@lru_cache(maxsize=1)
def _graph():
    builder = StateGraph(ApprovalState)
    builder.add_node("wait_for_decision", _wait_for_decision)
    builder.add_node("record", _record)
    builder.add_node("finish", _finish)
    builder.add_edge(START, "wait_for_decision")
    builder.add_edge("wait_for_decision", "record")
    builder.add_conditional_edges("record", _after_decision, ["wait_for_decision", "finish"])
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=storage.checkpointer())


def reset() -> None:
    """Forget the compiled workflow, after storage.reset()."""
    _graph.cache_clear()


def _thread(request: dict) -> dict:
    return {"configurable": {"thread_id": f"approval:{request['submit_key']}"}}


def _make_ready(request: dict) -> None:
    """Bring the workflow to its pause, whatever state it was left in."""
    waiting_at = _graph().get_state(_thread(request)).next
    if waiting_at and waiting_at != ("wait_for_decision",):
        # The program stopped between two steps. Carry on from there.
        _graph().invoke(None, _thread(request))
        waiting_at = _graph().get_state(_thread(request)).next
    if not waiting_at and leave_requests.next_step(hr_db.get_request(request["id"])):
        storage.checkpointer().delete_thread(_thread(request)["configurable"]["thread_id"])
        _graph().invoke({"request_id": request["id"]}, _thread(request))


def decide(request_id: int, approver_id: str, approved: bool, note: str = "") -> str:
    """Record one approver's decision and continue the workflow.

    Returns the request's status afterwards. Raises NotAllowed if this person
    can't decide it now. The check is here, in code: the chat has no tool
    that leads to this function."""
    with _decide_lock:
        request = hr_db.get_request(request_id)
        if request is None:
            raise NotAllowed(f"There is no request {request_id}.")
        _make_ready(request)
        request = hr_db.get_request(request_id)
        approver = hr_db.get_employee(approver_id)
        if approver is None or not leave_requests.may_decide(approver, request):
            raise NotAllowed(f"Request {request_id} is not waiting for your decision.")
        answer = {"approver_id": approver_id, "decision": "approved" if approved else "rejected", "note": note}
        _graph().invoke(Command(resume=answer), _thread(request))
    return hr_db.get_request(request_id)["status"]


def finish_interrupted() -> None:
    """Complete requests whose decisions are all in, but whose workflow was
    stopped before the last step. Safe to call at any time."""
    with _decide_lock:
        for request in leave_requests.all_pending():
            if leave_requests.next_step(request) is None:
                _make_ready(request)
                leave_requests.finish(request["id"])  # in case the saved workflow was lost
