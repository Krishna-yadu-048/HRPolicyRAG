"""The shared answer cache must never mix up conversations."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from hr_assistant import config, pipeline, prompts
from hr_assistant.semantic_cache import SemanticCache, is_general_question, key_words
from tests.fakes import WordEmbeddings


class TopicAgent:
    """Answers about the last topic of the thread, as the real agent does."""

    def __init__(self):
        self.threads = {}
        self.calls = 0
        self.tool = "search_hr_policy"

    def invoke(self, payload, config, context=None):
        self.calls += 1
        history = self.threads.setdefault(config["configurable"]["thread_id"], [])
        history.append(HumanMessage(content=payload["messages"][0]["content"]))
        topic = next(m.content for m in reversed(history) if m.type == "human" and "detail" not in m.content)
        history.append(AIMessage(content="", tool_calls=[{"name": self.tool, "args": {}, "id": "1"}]))
        history.append(AIMessage(content=f"About: {topic}"))
        return {"messages": list(history)}

    def get_state(self, config):
        messages = self.threads.get(config["configurable"]["thread_id"], [])
        return type("State", (), {"values": {"messages": messages}})()

    def update_state(self, config, values):
        self.threads.setdefault(config["configurable"]["thread_id"], []).extend(values["messages"])


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr("hr_assistant.semantic_cache.get_embeddings_model", WordEmbeddings)
    monkeypatch.setattr(config, "GUARDRAIL_PROVIDER", "none")
    version = {"value": "v1"}
    return TopicAgent(), SemanticCache(corpus_version=lambda: version["value"]), version


def test_a_follow_up_never_gets_another_users_answer(setup):
    agent, cache, _ = setup
    pipeline.ask(agent, cache, "How does maternity leave work?", "alice")
    assert "maternity" in pipeline.ask(agent, cache, "and in more detail?", "alice")
    pipeline.ask(agent, cache, "How do travel expenses work?", "bob")
    assert "travel" in pipeline.ask(agent, cache, "and in more detail?", "bob")


def test_the_same_first_question_is_served_from_the_cache(setup):
    agent, cache, _ = setup
    first = pipeline.ask(agent, cache, "How does maternity leave work?", "alice")
    assert pipeline.ask(agent, cache, "How does maternity leave work?", "bob") == first
    assert agent.calls == 1
    # Bob's follow-up still knows his topic after a cached answer.
    assert "maternity" in pipeline.ask(agent, cache, "and in more detail?", "bob")


def test_a_policy_change_empties_the_cache(setup):
    agent, cache, version = setup
    pipeline.ask(agent, cache, "How many leave days?", "alice")
    version["value"] = "v2"
    pipeline.ask(agent, cache, "How many leave days?", "bob")
    assert agent.calls == 2


def test_a_prompt_change_empties_the_cache(setup, monkeypatch):
    agent, cache, _ = setup
    pipeline.ask(agent, cache, "How many leave days?", "alice")
    monkeypatch.setattr(prompts, "VERSION", "other")
    pipeline.ask(agent, cache, "How many leave days?", "bob")
    assert agent.calls == 2


def test_expired_entries_are_ignored(setup):
    _, cache, _ = setup
    cache.store("How many leave days?", "18")
    assert cache.lookup("How many leave days?") == "18"
    cache._entries[0]["stored_at"] -= cache.ttl_seconds + 1
    assert cache.lookup("How many leave days?") is None


def test_an_answer_from_personal_data_is_never_shared(setup):
    agent, cache, _ = setup
    agent.tool = "get_leave_balance"
    pipeline.ask(agent, cache, "How many leave days?", "alice")
    pipeline.ask(agent, cache, "How many leave days?", "bob")
    assert agent.calls == 2


@pytest.mark.parametrize(("question", "general"), [
    ("How many days of paid annual leave do employees get?", True),
    ("What is the notice period during probation?", True),
    ("How does maternity leave work?", True),
    ("How many leave days do I have left?", False),
    ("Can I take leave on 20 July?", False),
    ("What is my balance?", False),
    ("Submit casual leave for tomorrow", False),
    ("Has my request been approved?", False),
])
def test_personal_questions_skip_the_cache(question, general):
    assert is_general_question(question) is general


class AlwaysSimilar(WordEmbeddings):
    """The worst case: every question looks the same to the embeddings."""

    def embed_query(self, text):
        return [1.0, 0.0]


@pytest.mark.parametrize(("stored", "asked", "hit"), [
    ("Which class is booked for flights under six hours?", "Which class is booked for flights over six hours?", False),
    ("Who approves claims under the limit?", "Who approves claims over the limit?", False),
    ("Is sick leave paid?", "Is casual leave paid?", False),
    ("Which expenses are reimbursable?", "Which expenses are not reimbursable?", False),
    ("What happens before the last working day?", "What happens after the last working day?", False),
    ("What is the minimum notice for leave?", "What is the maximum notice for leave?", False),
    ("What is the notice period during probation?", "How long is the notice period during probation?", True),
    ("How many sick leave days do employees get?", "How many days of sick leave do I get?", True),
])
def test_a_hit_needs_the_same_key_words(monkeypatch, stored, asked, hit):
    monkeypatch.setattr("hr_assistant.semantic_cache.get_embeddings_model", AlwaysSimilar)
    cache = SemanticCache()
    cache.store(stored, "answer")
    assert (cache.lookup(asked) is not None) is hit


def test_not_is_a_key_word():
    assert key_words("What can't be claimed?") == key_words("What cannot be claimed?") != key_words("What can be claimed?")
