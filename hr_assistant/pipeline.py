"""17 · pipeline — wire the components into ready-to-use agents, and the
ask() flow that drives them.

    chat()      input guardrail (13) -> semantic cache (14) -> agent (16)
                -> output guardrail (13) -> cache store. Returns a Reply,
                which may hold an action waiting for the user's yes or no.
    confirm()   the user's yes or no. The paused conversation continues.
    ask()       chat() for callers that only want text (main.py,
                demo_reliability.py, redteam_test.py).
    ask_plain() raw agent call, none of the above. evaluate.py + the
                red-team plain baseline only.

Ingestion (09) is separate — the builders connect to the Qdrant collection
it already built, and bootstrap it once only on a completely fresh setup.
"""

import logging
from dataclasses import dataclass, field

from langgraph.checkpoint.memory import InMemorySaver

from hr_assistant import config, thread_memory
from hr_assistant.action_tools import ACTION_TOOLS
from hr_assistant.agent import create_hr_agent, create_reliability_agent
from hr_assistant.guardrails import check_input, check_output
from hr_assistant.hr_tools import READ_TOOLS
from hr_assistant.identity import GUEST, UserContext
from hr_assistant.llm import get_llm
from hr_assistant.semantic_cache import SemanticCache, is_general_question
from hr_assistant.tools import create_guarded_search_tool, create_search_tool
from hr_assistant.vector_store import collection_exists, corpus_version, load_vector_store

logger = logging.getLogger(__name__)

INPUT_BLOCKED_MESSAGE = "I can't process that request — it was flagged by the input safety guardrail."
OUTPUT_BLOCKED_MESSAGE = "I can't share that answer as generated — it was flagged by the output safety guardrail."


# ── Builders ──────────────────────────────────────────────────────────────

def _bootstrap_collection(collection_name: str, ingest_fn) -> None:
    """First-run convenience: if the Qdrant collection isn't there yet,
    upload the corpus and ingest once. After that this is a no-op and
    startup is just a connect."""
    if collection_exists(collection_name):
        return
    logger.info("Collection '%s' not found — running first-time ingestion.", collection_name)
    from hr_assistant.ingestion import upload_corpus_to_gcs

    if not config.IS_LOCAL:
        upload_corpus_to_gcs()
    ingest_fn()


def _resolve_checkpointer(checkpointer):
    """None (the default) -> an InMemorySaver, for the command-line demos.
    app.py passes storage.checkpointer() so conversations are saved. False -> no checkpointer at all, for studio_graph.py — langgraph
    dev supplies its own persistence and rejects a graph with one already
    baked in. Anything else (a real checkpointer object) passes through."""
    if checkpointer is None:
        return InMemorySaver()
    if checkpointer is False:
        return None
    return checkpointer


def _build_guarded_assistant(collection_name: str, ingest_fn, checkpointer=None):
    """The secure stack: guarded search tool + RELIABILITY_SYSTEM_PROMPT +
    short-term memory + a semantic cache. Returns (agent, cache). ask() adds
    the input/output safety guardrails around this."""
    config.check_api_keys()
    _bootstrap_collection(collection_name, ingest_fn)

    vector_store = load_vector_store(collection_name)
    agent = create_reliability_agent(
        get_llm(), [create_guarded_search_tool(vector_store), *READ_TOOLS, *ACTION_TOOLS],
        checkpointer=_resolve_checkpointer(checkpointer),
    )
    return agent, SemanticCache(corpus_version=lambda: corpus_version(collection_name))


def build_hr_assistant(checkpointer=None):
    """The app's assistant — the guarded stack against the clean
    `hr_policies` collection. Returns (agent, cache); drive it with ask()."""
    from hr_assistant.ingestion import ingest_hr_policies

    return _build_guarded_assistant(config.QDRANT_COLLECTION_NAME, ingest_hr_policies, checkpointer=checkpointer)


def build_reliability_assistant(checkpointer=None):
    """The same guarded stack against the mixed HR + noise
    `hr_policies_noisy_demo` collection — used by demo_reliability.py,
    redteam_test.py, and studio_graph.py. Returns (agent, cache)."""
    from hr_assistant.ingestion import ingest_noisy_corpus

    return _build_guarded_assistant(config.QDRANT_NOISY_COLLECTION_NAME, ingest_noisy_corpus, checkpointer=checkpointer)


def build_plain_assistant(checkpointer=None):
    """No guardrails at all: the plain search tool + the plain SYSTEM_PROMPT
    + memory. Kept ONLY as the red-team before/after baseline
    (redteam_test.py). Returns a bare agent; drive it with ask_plain()."""
    from hr_assistant.ingestion import ingest_hr_policies

    config.check_api_keys()
    _bootstrap_collection(config.QDRANT_COLLECTION_NAME, ingest_hr_policies)

    vector_store = load_vector_store(config.QDRANT_COLLECTION_NAME)
    return create_hr_agent(
        get_llm(), [create_search_tool(vector_store)], checkpointer=_resolve_checkpointer(checkpointer)
    )


# ── Asking ────────────────────────────────────────────────────────────────

def ask_plain(agent, question: str, thread_id: str = "default-session") -> str:
    """Raw agent call — no safety guardrail, no cache. Used by evaluate.py
    (answer-quality measurement only) and the red-team plain baseline."""
    return thread_memory.invoke_agent(agent, question, thread_id)["messages"][-1].text


@dataclass
class Reply:
    """One turn's outcome. If `pending` isn't empty, the conversation is
    paused: show each text to the user and call confirm()."""

    text: str
    pending: list[str] = field(default_factory=list)
    blocked: bool = False  # by the input guardrail; nothing was remembered


def thread_key(user: UserContext, thread_id: str) -> str:
    """Saved conversations belong to one person. With the employee ID in the
    key, someone else's thread ID opens nothing."""
    return f"{user.employee_id or 'guest'}:{thread_id}"


def chat(agent, cache, question: str, thread_id: str = "default-session", user: UserContext = GUEST) -> Reply:
    """Full secure flow for one signed-in user: input safety guardrail
    (current turn + recent user history) -> semantic cache -> agent -> output
    safety guardrail -> cache store. Each layer logs a pass/block line.

    The cache is shared by every user, so it is used only for the first
    question of a conversation (later ones can depend on what was said before),
    only for general questions, and only for answers that came from the policy
    search alone.

    Same thread_id across calls means the agent remembers prior turns via
    the checkpointer — pass a different thread_id to start a fresh
    conversation (one per Streamlit session). A cache hit and an output
    block are both written into that memory so a follow-up still sees the
    turn, and a blocked answer never lingers in context."""
    thread = thread_key(user, thread_id)
    screen_text = thread_memory.input_text_for_screening(agent, question, thread)
    input_ok, input_reason = check_input(screen_text)
    logger.info("INPUT GUARDRAIL: %s (%s)", "pass" if input_ok else "block", input_reason)
    if not input_ok:
        # Deliberately not written to memory — the point is to keep the
        # blocked prompt out of the model's context entirely.
        return Reply(INPUT_BLOCKED_MESSAGE, pending_actions(agent, thread_id, user), blocked=True)

    # A new message instead of yes or no means no.
    thread_memory.decline_pending(agent, thread)

    shareable = is_general_question(question) and not thread_memory.has_history(agent, thread)
    cached_answer = cache.lookup(question, user.audiences) if shareable else None
    if cached_answer is not None:
        thread_memory.record_turn(agent, thread, question, cached_answer)
        return Reply(cached_answer)

    state = thread_memory.invoke_agent(agent, question, thread, user)
    reply = _finish_turn(agent, thread, state)
    if shareable and not reply.pending and reply.text != OUTPUT_BLOCKED_MESSAGE \
            and thread_memory.tools_used(state["messages"]) == {"search_hr_policy"}:
        cache.store(question, reply.text, user.audiences)
    return reply


def pending_actions(agent, thread_id: str, user: UserContext) -> list[str]:
    """What this conversation is waiting for the user to confirm. Read from
    saved state, so it is still there after a restart."""
    return thread_memory.pending_actions(agent, thread_key(user, thread_id))


def confirm(agent, thread_id: str, user: UserContext, approved: bool) -> Reply:
    """Continue a paused conversation with the user's yes or no."""
    thread = thread_key(user, thread_id)
    waiting = len(thread_memory.pending_actions(agent, thread))
    if not waiting:
        return Reply("There is nothing waiting for your confirmation.")
    logger.info("USER CONFIRMATION: %s", "yes" if approved else "no")
    return _finish_turn(agent, thread, thread_memory.resume_agent(agent, thread, user, approved, waiting))


def _finish_turn(agent, thread: str, state: dict) -> Reply:
    """Either the turn paused for a confirmation, or it ended with an answer
    that still has to pass the output guardrail."""
    pending = thread_memory.pending_actions(agent, thread)
    if pending:
        return Reply("Please confirm:", pending)
    message = state["messages"][-1]
    output_ok, output_reason = check_output(message.text)
    logger.info("OUTPUT GUARDRAIL: %s (%s)", "pass" if output_ok else "block", output_reason)
    if not output_ok:
        thread_memory.overwrite_answer(agent, thread, message, OUTPUT_BLOCKED_MESSAGE)
        return Reply(OUTPUT_BLOCKED_MESSAGE)
    return Reply(message.text)


def ask(agent, cache, question: str, thread_id: str = "default-session", user: UserContext = GUEST) -> str:
    """chat() as plain text."""
    reply = chat(agent, cache, question, thread_id, user)
    return "\n\n".join([reply.text, *reply.pending])


# Backwards-compatible alias — this flow was called ask_reliably() when it
# was reliability-only. The name stays so existing callers and traces don't
# break.
ask_reliably = ask
