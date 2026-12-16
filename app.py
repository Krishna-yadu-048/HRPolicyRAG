"""23 · app.py — entry point: the Streamlit app.

Signs the user in, then shows the chat, their own requests and, for managers
and HR, the approvals.

Run with:  uv run streamlit run app.py
"""

import streamlit as st

from hr_assistant import config
from hr_assistant.logging_config import configure_logging
from hr_assistant.tracing import check_langsmith_tracing
from ui import approvals, chat, my_requests, session

# Guardrail / cache telemetry (INPUT GUARDRAIL:, CACHE HIT, ...) goes
# through logging -> the server console / Cloud Run logs, not the chat UI.
configure_logging()
check_langsmith_tracing()  # logs once whether this run is traced

st.set_page_config(page_title="HR Assistant", page_icon=":material/badge:")

user = session.sign_in()

pages = [st.Page(lambda: chat.page(user), title="Chat", icon=":material/chat:", url_path="chat", default=True)]
if user.signed_in:
    pages.append(st.Page(lambda: my_requests.page(user), title="My requests", icon=":material/event:", url_path="requests"))
if user.role in ("manager", "hr"):
    pages.append(st.Page(lambda: approvals.page(user), title="Approvals", icon=":material/task_alt:", url_path="approvals"))

st.sidebar.caption(f"Safety check: {config.GUARDRAIL_PROVIDER}")
st.navigation(pages).run()
