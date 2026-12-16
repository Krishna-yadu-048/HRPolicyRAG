"""A chat model that follows a script, for testing the agent loop offline."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def call(name: str, **args) -> AIMessage:
    """A model turn that calls one tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


class ScriptedModel(BaseChatModel):
    """Replies with each item of `script` in turn: a string, a message, or a
    function of the messages so far. `seen` keeps every prompt it was given."""

    script: list = []
    seen: list = []
    tool_schemas: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.tool_schemas[:] = list(tools)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        if not self.script:
            raise AssertionError("The model was called more often than the script allows.")
        reply = self.script.pop(0)
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, str):
            reply = AIMessage(content=reply)
        reply = reply.model_copy(update={
            "id": f"ai-{len(self.seen)}",
            "tool_calls": [c | {"id": f"{c['id']}-{len(self.seen)}"} for c in reply.tool_calls],
            "usage_metadata": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
        })
        return ChatResult(generations=[ChatGeneration(message=reply)])
