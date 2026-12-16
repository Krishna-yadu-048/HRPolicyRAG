"""Requests waiting for this manager or HR person. The buttons call
approval_flow.decide, which checks the approver again."""

import streamlit as st

from hr_assistant import approval_flow, hr_db, leave_requests
from ui import session


def page(user) -> None:
    st.title("Approvals")
    me = hr_db.get_employee(user.employee_id)
    waiting = leave_requests.waiting_for(me)
    if not waiting:
        st.info("Nothing is waiting for you.")
    for request in waiting:
        _card(me, request)
    if me.role == "hr":
        _tickets()


def _card(me, request: dict) -> None:
    employee = hr_db.get_employee(request["employee_id"])
    key = request["id"]
    with st.container(border=True):
        st.markdown(f"**{employee.name}: {request['leave_type']} leave, {session.dates(request)}** ({session.count_days(request)})")
        # st.text shows what the employee wrote as it is, never as formatting.
        st.text(f"Reason: {request['reason'] or 'none given'}")
        if employee.last_working_day:
            st.caption(f"Serving notice. Last working day: {employee.last_working_day:%d %b %Y}")
        if len(request["approvers"]) > 1:
            st.caption("Needs the manager first, then HR.")
        note = st.text_input("Note to the employee (optional)", key=f"note-{key}")
        yes, no = st.columns(2)
        decision = None
        if yes.button("Approve", key=f"approve-{key}", type="primary", use_container_width=True):
            decision = True
        if no.button("Reject", key=f"reject-{key}", use_container_width=True):
            decision = False
        if decision is not None:
            try:
                approval_flow.decide(key, me.id, decision, note)
            except leave_requests.NotAllowed as blocked:
                st.error(str(blocked))
            else:
                st.rerun()


def _tickets() -> None:
    st.subheader("HR tickets")
    tickets = leave_requests.list_tickets()
    if not tickets:
        st.caption("No open tickets.")
    for ticket in tickets:
        with st.expander(f"Ticket {ticket['id']} from {hr_db.get_employee(ticket['employee_id']).name}"):
            st.text(f"{ticket['topic']}\n\n{ticket['summary']}")
