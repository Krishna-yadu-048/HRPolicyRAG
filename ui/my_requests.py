"""The employee's own balances and requests."""

import streamlit as st

from hr_assistant import clock, hr_db, leave_requests, leave_rules
from ui import session

_STATUS = {"pending": "Waiting", "approved": "Approved", "rejected": "Rejected", "cancelled": "Cancelled"}
_STEP = {"manager": "your manager", "hr": "HR"}


def _days(count: float) -> str:
    return "1 day" if count == 1 else f"{count:g} days"


def page(user) -> None:
    st.title("My requests")
    me = hr_db.get_employee(user.employee_id)
    requests = hr_db.get_requests(me.id)
    balance = leave_rules.balances(me, hr_db.get_usage(me.id), requests, clock.today())
    for column, kind in zip(st.columns(3), ("annual", "sick", "casual"), strict=True):
        column.metric(f"{kind.title()} leave left", _days(balance[kind]["available"]))
    st.caption(f"As of {clock.today():%d %B %Y}. Days in waiting requests are already held back.")

    if not requests:
        st.info("You have no requests yet. Ask for leave in the chat.")
    for request in requests:
        with st.container(border=True):
            st.markdown(f"**{request['leave_type'].title()} leave, {session.dates(request)}** ({session.count_days(request)})")
            step = leave_requests.next_step(request)
            st.caption(f"Request {request['id']}: {_STATUS[request['status']]}" + (f" for {_STEP[step]}" if step else ""))
            for note in leave_requests.notes(request["id"]):
                st.text(note)
            if request["status"] == "pending" and st.button("Cancel request", key=f"cancel-{request['id']}"):
                try:
                    leave_requests.cancel(me, request["id"])
                except leave_requests.NotAllowed as blocked:
                    st.error(str(blocked))
                else:
                    st.rerun()
