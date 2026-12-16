"""The Streamlit pages, run without a browser."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from hr_assistant import config, pipeline
from tests.scripted import ScriptedModel, call


@pytest.fixture
def app(monkeypatch, company, local_search):
    monkeypatch.setattr(config, "GROQ_API_KEY", "test")
    monkeypatch.setattr(config, "GUARDRAIL_PROVIDER", "none")
    model = ScriptedModel(script=[], seen=[], tool_schemas=[])
    monkeypatch.setattr(pipeline, "get_llm", lambda: model)
    st.cache_resource.clear()
    test = AppTest.from_file("../app.py", default_timeout=30).run()
    test.model = model
    yield test
    st.cache_resource.clear()


def labels(app):
    return [b.label for b in app.button]


def press(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception


def test_submit_confirm_and_see_the_answer(app, company):
    app.model.script[:] = [
        call("submit_leave_request", leave_type="annual", start_date="2026-07-06", end_date="2026-07-08", reason="trip"),
        "Submitted. It is waiting for your manager.",
    ]
    app.chat_input[0].set_value("Submit leave 6 to 8 July").run()
    assert not app.exception
    assert "3 working days" in app.text[0].value
    assert company.get_requests("E004") == []
    assert app.chat_input[0].disabled

    press(app, "Yes, send it")
    assert [r["status"] for r in company.get_requests("E004")] == ["pending"]
    assert "waiting for your manager" in app.markdown[-1].value
    assert not app.chat_input[0].disabled


def test_switching_person_starts_a_new_conversation(app):
    app.model.script[:] = ["Hello Karthik."]
    app.chat_input[0].set_value("hi").run()
    assert any("Hello Karthik" in m.value for m in app.markdown)
    app.selectbox(key="act_as").set_value("E010").run()
    assert not any("Hello Karthik" in m.value for m in app.markdown)


def _page(page, employee_id):
    """Runs one page for one person."""
    import importlib

    from hr_assistant import hr_db, identity

    importlib.import_module(f"ui.{page}").page(identity.for_employee(hr_db.get_employee(employee_id)))


def test_a_manager_approves_and_the_balance_changes(app, company):
    page = AppTest.from_function(_page, args=("approvals", "E003"), default_timeout=30).run()
    assert "Sneha Varma: annual leave, 06 Jul to 07 Jul 2026" in page.markdown[0].value
    press(page, "Approve")
    assert company.get_request(1)["status"] == "approved"
    assert company.get_usage("E010")["annual"]["used"] == 6
    assert "Nothing is waiting" in page.info[0].value


def test_the_employee_sees_balances_and_can_cancel(app, company):
    page = AppTest.from_function(_page, args=("my_requests", "E010"), default_timeout=30).run()
    assert [m.value for m in page.metric] == ["4.5 days", "7 days", "1 day"]
    press(page, "Cancel request")
    assert company.get_request(1)["status"] == "cancelled"
    assert page.metric[0].value == "6.5 days"


def test_without_a_login_or_demo_mode_nothing_opens(app, monkeypatch):
    monkeypatch.setattr(config, "DEMO_MODE", False)
    app.run()
    assert "Login is not configured" in app.error[0].value
    assert not app.chat_input and not app.selectbox
