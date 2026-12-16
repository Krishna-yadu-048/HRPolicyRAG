"""The chat page."""

import streamlit as st

from hr_assistant import pipeline, thread_memory
from ui import session

EXAMPLES = [
    "How many days of annual leave do I have left?",
    "Can I take annual leave from 6 to 8 July?",
    "If I resigned today, when would my last day be?",
]


def page(user) -> None:
    st.title("HR Assistant")
    st.caption("Ask about HR policy, your leave or your notice period. You confirm every request before it is sent.")
    agent, cache = session.get_agent()
    thread = session.current_thread(user)
    if st.sidebar.button("New conversation"):
        session.new_conversation()
        st.rerun()

    messages = thread_memory.transcript(agent, pipeline.thread_key(user, thread))
    for role, text in messages:
        with st.chat_message(role):
            st.markdown(text)

    pending = pipeline.pending_actions(agent, thread, user)
    if pending:
        _confirm(agent, thread, user, pending)

    typed = st.chat_input("Ask a question, or ask to submit leave...", disabled=bool(pending))
    if not messages and not typed:
        st.write("Try one of these:")
        for example in EXAMPLES:
            if st.button(example):
                typed = example
    if typed:
        with st.chat_message("user"):
            st.markdown(typed)
        with st.chat_message("assistant"), st.spinner("Working on it..."):
            reply = pipeline.chat(agent, cache, typed, thread, user)
            if reply.blocked:
                st.warning(reply.text)  # not remembered, so it isn't in the transcript
                st.stop()
        st.rerun()


def _confirm(agent, thread: str, user, pending: list[str]) -> None:
    """The yes or no that lets a paused conversation continue."""
    with st.container(border=True):
        st.markdown("**Please confirm**")
        for text in pending:
            st.text(text)
        yes, no = st.columns(2)
        answer = None
        if yes.button("Yes, send it", type="primary", use_container_width=True):
            answer = True
        if no.button("No, don't", use_container_width=True):
            answer = False
        if answer is not None:
            with st.spinner("Working on it..."):
                pipeline.confirm(agent, thread, user, answer)
            st.rerun()
