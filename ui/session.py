"""Signing in, and the things every page needs."""

import uuid

import streamlit as st

from hr_assistant import approval_flow, config, hr_db, pipeline, storage
from hr_assistant.identity import UserContext, for_employee, from_email


def _auth_configured() -> bool:
    """True only when Streamlit's [auth] block is present (i.e. the
    streamlit-auth secret is mounted, as it is on Cloud Run)."""
    try:
        return bool(st.secrets.get("auth"))
    except Exception:
        return False


def sign_in() -> UserContext:
    """The verified user, or the employee chosen in demo mode. Stops the page
    for everyone else."""
    if _auth_configured():
        return _google_user()
    if config.DEMO_MODE:
        return _demo_user()
    # A deployed app with a missing login secret must not open up to everyone.
    st.error("Login is not configured. Add the Google login secrets, or set DEMO_MODE=true for a public demo.")
    st.stop()


def _google_user() -> UserContext:
    if not st.user.is_logged_in:
        st.info("Please log in with your company Google account.")
        st.button("Log in with Google", on_click=st.login, args=("google",))
        st.stop()
    if st.user.email not in config.ALLOWED_EMPLOYEE_EMAILS:
        st.error(f"'{st.user.email}' isn't on the approved employee list.")
        st.button("Log out", on_click=st.logout)
        st.stop()
    user = from_email(st.user.email)
    st.sidebar.caption(f"Logged in as {st.user.email}")
    if not user.signed_in:
        st.sidebar.info("No employee record for this email. Policy questions only.")
    st.sidebar.button("Log out", on_click=st.logout)
    return user


def _demo_user() -> UserContext:
    people = {e.id: e for e in hr_db.list_employees()}
    # The choice is kept in the address, so a reload keeps the same person.
    start = st.query_params.get("as")
    chosen = st.sidebar.selectbox(
        "Act as", list(people), index=list(people).index(start if start in people else "E004"), key="act_as",
        format_func=lambda i: f"{people[i].name}, {people[i].job_title}",
    )
    st.query_params["as"] = chosen
    st.sidebar.caption("Demo mode. Every person and record is made up.")
    if st.sidebar.button("Reset demo data", help="Deletes all requests and tickets made here."):
        hr_db.reset_to_demo()
        st.toast("Demo data reset.")
    return for_employee(people[chosen])


@st.cache_resource(show_spinner="Setting up the assistant (only happens once)...")
def get_agent():
    """(agent, cache), shared by everyone. Conversations are saved."""
    approval_flow.finish_interrupted()
    return pipeline.build_hr_assistant(checkpointer=storage.checkpointer())


def new_conversation() -> None:
    st.session_state.thread_id = str(uuid.uuid4())


def current_thread(user: UserContext) -> str:
    """This browser's conversation. The ID is kept in the address, so a reload
    reopens it. Only its owner can: see pipeline.thread_key."""
    if st.session_state.get("employee_id", user.employee_id) != user.employee_id:
        new_conversation()  # someone else is now signed in
    st.session_state.employee_id = user.employee_id
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = st.query_params.get("chat") or str(uuid.uuid4())
    st.query_params["chat"] = st.session_state.thread_id
    return st.session_state.thread_id


def dates(request: dict) -> str:
    start, end = request["start_date"], request["end_date"]
    return f"{start:%d %b %Y}" if start == end else f"{start:%d %b} to {end:%d %b %Y}"


def count_days(request: dict) -> str:
    return "1 day" if request["working_days"] == 1 else f"{request['working_days']} days"
