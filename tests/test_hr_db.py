"""The demo company and the database behind it."""

from datetime import date, timedelta

import pytest

from hr_assistant import clock, hr_db
from hr_assistant.demo_company import HOLIDAYS


def test_the_demo_company_covers_the_policy_cases(company):
    people = {e.id: e for e in company.list_employees()}
    assert len(people) == 12
    assert people["E005"].on_probation
    assert people["E006"].on_notice
    assert people["E009"].grade == "director"
    assert sum(e.role == "hr" for e in people.values()) == 2


def test_dates_follow_the_policies(company):
    arjun = company.get_employee("E006")
    assert arjun.last_working_day - arjun.resigned_on == timedelta(days=60)
    meera = company.get_employee("E005")
    assert (clock.today() - meera.joined_on).days < 90
    assert len(HOLIDAYS) == 12


def test_emails_are_matched_without_case(company):
    assert company.find_by_email(" Karthik.Rao@Demo-Company.example ").id == "E004"
    assert company.find_by_email("nobody@example.com") is None


def test_records_survive_a_restart_and_reset_on_request(company):
    with company.engine().begin() as conn:
        conn.execute(company.leave_usage.update().where(company.leave_usage.c.employee_id == "E004").values(used=9))
    company.reset_engine()
    assert company.get_usage("E004")["annual"]["used"] == 9
    company.reset_to_demo()
    assert company.get_usage("E004")["annual"]["used"] == 2


def test_today_can_be_set(monkeypatch):
    assert clock.today() == date(2026, 6, 15)
    monkeypatch.setenv("HR_TODAY", "2026-12-01")
    assert clock.today() == date(2026, 12, 1)
    monkeypatch.setenv("HR_TODAY", "real")
    assert clock.today() == date.today()


@pytest.mark.parametrize("given", ["postgres://u:p@h/db", "postgresql://u:p@h/db"])
def test_hosted_postgres_addresses_are_accepted(monkeypatch, given):
    monkeypatch.setenv("DATABASE_URL", given)
    assert hr_db.database_url() == "postgresql+psycopg://u:p@h/db"
