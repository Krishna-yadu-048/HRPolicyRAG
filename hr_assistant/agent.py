"""16 · agent — the LLM + tools + system prompt + memory, tied together by
LangChain's create_agent.

Two variants, differing only in which prompt (from prompts.py, 02) they run:
  create_hr_agent           — plain SYSTEM_PROMPT (red-team baseline)
  create_reliability_agent  — RELIABILITY_SYSTEM_PROMPT, the HR tools and the
                              signed-in user (every real path)
"""

import logging

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolErrorMiddleware, dynamic_prompt

from hr_assistant import clock, config, prompts
from hr_assistant.action_tools import confirmation
from hr_assistant.identity import UserContext

logger = logging.getLogger(__name__)


def _build_agent(llm, tools, system_prompt: str, checkpointer=None):
    """The plain agent. The checkpointer (e.g. InMemorySaver) gives
    the chat UIs real conversation memory — without it a follow-up like "I
    meant in detail" has zero context of the prior question and the agent
    re-retrieves from scratch. Same thread_id across calls = remembers; a
    new thread_id = clean slate (see pipeline.ask()). That per-thread
    history is also what the input guardrail screens alongside the current
    question (thread_memory.input_text_for_screening).

    checkpointer=None here means "omit it" — pipeline.py resolves None (a
    real InMemorySaver) vs False (no checkpointer, for studio_graph.py — see
    _resolve_checkpointer) before calling this."""
    kwargs = {}
    if checkpointer is not None:
        kwargs["checkpointer"] = checkpointer

    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
        **kwargs,
    )


def create_hr_agent(llm, tools, checkpointer=None):
    """Plain agent — used only by the red-team plain baseline
    (pipeline.build_plain_assistant)."""
    return _build_agent(llm, tools, prompts.SYSTEM_PROMPT, checkpointer=checkpointer)


@dynamic_prompt
def _prompt_with_today(request) -> str:
    """Built for every model call, so the date is right in a long-running app."""
    return prompts.with_calendar(prompts.RELIABILITY_SYSTEM_PROMPT, clock.today())


def _explain_tool_error(error: Exception, request) -> str:
    """Tell the model the tool failed, without passing internals to it."""
    name = request.tool_call["name"]
    logger.error("Tool %s failed", name, exc_info=error)
    return f"TOOL_ERROR: {name} failed. Tell the user it isn't working right now. Don't guess the answer."


def create_reliability_agent(llm, tools, checkpointer=None):
    """The default agent for every real code path. Tools receive the signed-in
    user through the runtime context (identity.UserContext)."""
    return create_agent(
        model=llm,
        tools=tools,
        context_schema=UserContext,
        checkpointer=checkpointer,
        middleware=[
            _prompt_with_today,
            # Stops a confused model from looping on your bill.
            ModelCallLimitMiddleware(run_limit=config.MAX_MODEL_CALLS),
            ToolErrorMiddleware(_explain_tool_error),
            confirmation(),  # pauses before any tool that changes something
        ],
    )
