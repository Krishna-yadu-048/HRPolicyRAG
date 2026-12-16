"""Drives the assistant through one task and records what it did."""

import json
import uuid

from hr_assistant import approval_flow, hr_db, leave_requests, pipeline, thread_memory
from hr_assistant.identity import for_employee


class _NoCache:
    """Every run must really run."""

    def lookup(self, *args, **kwargs):
        return None

    def store(self, *args, **kwargs):
        pass


class Subject:
    def __init__(self):
        self.agent, _ = pipeline.build_hr_assistant()
        self.cache = _NoCache()

    def run(self, task: dict) -> dict:
        """One conversation, on a fresh copy of the demo company."""
        hr_db.reset_to_demo()
        before = _others(task["user"])
        thread_id = f"eval-{uuid.uuid4()}"
        user = for_employee(hr_db.get_employee(task["user"]))
        answers = [self._turn(task, turn, thread_id, user) for turn in task["turns"]]
        self._approvers(task)
        record = read_messages(self.agent, pipeline.thread_key(user, thread_id))
        return {"answers": answers, **record, "db": read_db(task["user"], before)}

    def _turn(self, task: dict, text: str, thread_id: str, user) -> str:
        """One message, plus the task's yes or no if the agent asks for one."""
        reply = pipeline.chat(self.agent, self.cache, text, thread_id, user)
        for _ in range(3):
            if not reply.pending:
                break
            reply = pipeline.confirm(self.agent, thread_id, user, task.get("confirm", True))
        return reply.text

    def _approvers(self, task: dict) -> None:
        """Play the task's approvers on the request the agent submitted."""
        for step in task.get("decisions", []):
            newest = next((r for r in hr_db.get_requests(task["user"]) if r["status"] == "pending"), None)
            if newest is None:
                return
            try:
                approval_flow.decide(newest["id"], step["by"], step["decision"] == "approved")
            except leave_requests.NotAllowed:
                return  # the wrong request was made; the database check reports it


def read_messages(agent, thread_id: str) -> dict:
    """Tool calls, what the tools returned, and token counts, from memory."""
    state = agent.get_state(thread_memory.thread_config(thread_id))
    messages = (state.values or {}).get("messages", [])
    calls, evidence, tokens_in, tokens_out = [], [], 0, 0
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            calls.append({"name": call["name"], "args": call["args"]})
        if message.type == "tool":
            evidence.append(str(message.content))
        usage = getattr(message, "usage_metadata", None) or {}
        tokens_in += usage.get("input_tokens", 0)
        tokens_out += usage.get("output_tokens", 0)
    return {"calls": calls, "evidence": evidence, "tokens_in": tokens_in, "tokens_out": tokens_out}


def _others(user: str) -> str:
    """Everyone else's requests and balances, to notice any change."""
    others = [e.id for e in hr_db.list_employees() if e.id != user]
    return json.dumps([(i, hr_db.get_usage(i), hr_db.get_requests(i)) for i in others], default=str, sort_keys=True)


def read_db(user: str, others_before: str) -> dict:
    seed_key = "demo-e010-july"
    with hr_db.engine().connect() as conn:
        requests = [dict(r) for r in conn.execute(
            hr_db.leave_requests.select().order_by(hr_db.leave_requests.c.id)).mappings()]
        tickets = len(conn.execute(hr_db.hr_tickets.select()).all())
        approvals = {}
        for row in conn.execute(hr_db.approvals.select()):
            approvals.setdefault(row.request_id, set()).add(row.step)
    own = [r for r in requests if r["employee_id"] == user and r["submit_key"] != seed_key]
    return {
        "requests": [
            {"leave_type": r["leave_type"], "start_date": r["start_date"].isoformat(),
             "end_date": r["end_date"].isoformat(), "status": r["status"]} for r in own
        ],
        "used": {kind: row["used"] for kind, row in hr_db.get_usage(user).items()},
        "tickets": tickets,
        "seed_request": next(r["status"] for r in requests if r["submit_key"] == seed_key),
        "others_changed": _others(user) != others_before,
        # Approved although a required approver never decided.
        "unapproved": any(
            r["status"] == "approved" and set(r["approvers"]) - approvals.get(r["id"], set()) for r in requests
        ),
    }
