"""What happens when the safety provider blocks, passes or fails."""

import pytest

from hr_assistant import config, guardrails


@pytest.fixture
def broken_provider(monkeypatch):
    def fail(text, direction):
        raise TimeoutError("provider down")

    monkeypatch.setattr(config, "GUARDRAIL_PROVIDER", "model_armor")
    monkeypatch.setattr(guardrails, "_check_with_model_armor", fail)


def test_input_fails_closed(broken_provider):
    assert guardrails.check_input("hello")[0] is False


def test_output_fails_open(broken_provider):
    assert guardrails.check_output("hello")[0] is True


def test_disabled_provider_passes(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAIL_PROVIDER", "none")
    assert guardrails.check_input("anything") == (True, "guardrail disabled")


def test_block_is_passed_through(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAIL_PROVIDER", "model_armor")
    monkeypatch.setattr(guardrails, "_check_with_model_armor", lambda text, direction: (False, "flagged"))
    assert guardrails.check_input("bad") == (False, "flagged")
