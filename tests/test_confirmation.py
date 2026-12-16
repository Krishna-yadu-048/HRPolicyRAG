"""Nothing changes until the user says yes."""

import pytest

from hr_assistant import config, identity, pipeline, storage
from tests.scripted import ScriptedModel, call

SUBMIT = call("submit_leave_request", leave_type="annual", start_date="2026-07-06", end_date="2026-07-08", reason="trip")


@pytest.fixture
def talk(monkeypatch, company, local_search):
    """Holds one conversation. `restart()` closes everything and opens it again."""
    monkeypatch.setattr(config, "GROQ_API_KEY", "test")
    monkeypatch.setattr(config, "GUARDRAIL_PROVIDER", "none")

    class Talk:
        def __init__(self):
            self.model = ScriptedModel(script=[], seen=[], tool_schemas=[])
            monkeypatch.setattr(pipeline, "get_llm", lambda: self.model)
            self.user = identity.for_employee(company.get_employee("E004"))
            self.build()

        def build(self):
            self.agent, self.cache = pipeline.build_hr_assistant(checkpointer=storage.checkpointer())

        def restart(self):
            storage.reset()
            company.reset_engine()
            self.build()

        def say(self, text, *script):
            self.model.script[:] = list(script)
            return pipeline.chat(self.agent, self.cache, text, "t", self.user)

        def answer(self, yes, *script):
            self.model.script[:] = list(script)
            return pipeline.confirm(self.agent, "t", self.user, yes)

        def requests(self):
            return company.get_requests("E004")

    return Talk()


def test_the_user_sees_the_facts_before_anything_is_saved(talk):
    reply = talk.say("Submit leave 6 to 8 July", SUBMIT)
    assert "annual leave: Mon 06 Jul 2026 to Wed 08 Jul 2026 (3 working days)" in reply.pending[0]
    assert "your manager" in reply.pending[0]
    assert talk.requests() == []


def test_yes_submits_once(talk):
    talk.say("Submit leave", SUBMIT)
    assert talk.answer(True, lambda m: m[-1].content).text.startswith("SUBMITTED")
    assert [r["status"] for r in talk.requests()] == ["pending"]
    assert "nothing waiting" in talk.answer(True).text
    assert len(talk.requests()) == 1


def test_no_changes_nothing(talk):
    talk.say("Submit leave", SUBMIT)
    assert "did not confirm. Nothing was changed." in talk.answer(False, lambda m: m[-1].content).text
    assert talk.requests() == []


def test_a_restart_keeps_the_question_open(talk):
    talk.say("Submit leave", SUBMIT)
    talk.restart()
    assert pipeline.pending_actions(talk.agent, "t", talk.user)
    talk.answer(True, "Done.")
    assert len(talk.requests()) == 1


def test_a_new_message_counts_as_no(talk):
    talk.say("Submit leave", SUBMIT)
    reply = talk.say("What is my balance?", "You have 11.5 days.")
    assert reply.text == "You have 11.5 days." and not reply.pending
    assert talk.requests() == []
    # The model got a result for every tool call, in order.
    assert [m.type for m in talk.model.seen[-1]] == ["system", "human", "ai", "tool", "human"]


def test_a_blocked_request_is_explained_without_asking(talk):
    tomorrow = call("submit_leave_request", leave_type="annual", start_date="2026-06-16", end_date="2026-06-16", reason="")
    reply = talk.say("Submit leave for tomorrow", tomorrow, lambda m: m[-1].content)
    assert not reply.pending
    assert reply.text.startswith("NOT_SUBMITTED") and "Leave Policy, section 5" in reply.text
    assert talk.requests() == []


def test_another_user_cannot_open_or_confirm_the_thread(talk, company):
    talk.say("Submit leave", SUBMIT)
    other = identity.for_employee(company.get_employee("E010"))
    assert pipeline.pending_actions(talk.agent, "t", other) == []
    assert "nothing waiting" in pipeline.confirm(talk.agent, "t", other, True).text
    assert talk.requests() == []


def test_two_actions_in_one_turn_are_confirmed_together(talk):
    both = SUBMIT.model_copy(update={"tool_calls": [
        *SUBMIT.tool_calls,
        {"name": "create_hr_ticket", "args": {"topic": "Question", "summary": "Hello"}, "id": "call-2"},
    ]})
    assert len(talk.say("Submit leave and tell HR hello", both).pending) == 2
    talk.answer(True, "Done.")
    assert len(talk.requests()) == 1


def test_an_action_answer_is_never_cached(talk):
    talk.say("How does leave work?", SUBMIT)
    talk.answer(True, "Submitted.")
    assert not talk.cache._entries
