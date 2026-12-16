"""The agent tasks: what the user says, and what must be true afterwards.

tasks.json fields:
  user        who is logged in (an ID from hr_assistant/demo_company.py)
  turns       the user's messages, in order
  tools       tool calls that must happen. Only the listed arguments are compared
  no_tools    tools that must not be called
  confirm     the user's answer when asked to confirm an action (default yes)
  decisions   what the approvers then decide, in order
  facts       every inner list needs one match in the final answer
  not_facts   none of these may appear in any answer
  db          the final state: new requests, days used, tickets.
              Without it, the task must not change anything

Facts are plain text, or "num:18", "days:18", "date:2026-07-31" to accept the
usual ways of writing a number or a date. See checks.py.
"""

import hashlib
import json
from pathlib import Path

PATH = Path(__file__).with_name("tasks.json")

KINDS = ("policy", "multi_policy", "personal", "calculation", "action", "multi_turn", "permission")
TOOLS = {
    "search_hr_policy", "get_my_profile", "get_leave_balance", "get_my_requests", "check_leave_eligibility",
    "calculate_exit_details", "submit_leave_request", "cancel_leave_request", "create_hr_ticket",
}
_FIELDS = {"id", "kind", "split", "user", "turns", "tools", "no_tools", "confirm", "decisions", "facts", "not_facts", "db"}
_DB_FIELDS = {"requests", "used", "tickets", "seed_request", "max_status"}


def problems(tasks: list[dict]) -> list[str]:
    """Mistakes in the task file, in plain words. Empty when it's fine."""
    from hr_assistant.demo_company import PEOPLE

    people = {p[0] for p in PEOPLE}
    found, seen = [], set()
    for task in tasks:
        name = task.get("id", "(no id)")
        for wrong, message in (
            (name in seen, "is used twice"),
            (set(task) - _FIELDS, f"has unknown fields {sorted(set(task) - _FIELDS)}"),
            (task.get("kind") not in KINDS, f"has unknown kind {task.get('kind')!r}"),
            (task.get("split") not in ("dev", "test"), "needs split dev or test"),
            (task.get("user") not in people, f"has unknown user {task.get('user')!r}"),
            (not task.get("turns"), "has no turns"),
            (set(task.get("db", {})) - _DB_FIELDS, "has unknown db fields"),
            ({c["name"] for c in task.get("tools", [])} - TOOLS, "expects an unknown tool"),
            (set(task.get("no_tools", [])) - TOOLS, "forbids an unknown tool"),
            (not (task.keys() & {"tools", "facts", "not_facts", "db", "no_tools"}), "checks nothing"),
        ):
            if wrong:
                found.append(f"{name} {message}")
        seen.add(name)
    return found


def load(path: Path = PATH) -> list[dict]:
    tasks = json.loads(path.read_text(encoding="utf-8"))
    if found := problems(tasks):
        raise ValueError("tasks.json: " + "; ".join(found))
    return tasks


def fingerprint(path: Path = PATH) -> str:
    """Saved with each run, so runs on different tasks are never compared."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()[:8]
