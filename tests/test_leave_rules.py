"""One test per rule, on the demo company's records."""

from datetime import date

import pytest

from hr_assistant import clock, leave_rules


@pytest.fixture
def check(company):
    def run(employee_id, leave_type, start, end=None):
        return leave_rules.check_leave(
            company.get_employee(employee_id), company.get_usage(employee_id), company.get_requests(employee_id),
            company.get_holidays(), clock.today(), leave_type, date.fromisoformat(start), date.fromisoformat(end or start),
        )

    return run


@pytest.fixture
def left(company):
    def run(employee_id, on=None):
        result = leave_rules.balances(
            company.get_employee(employee_id), company.get_usage(employee_id), company.get_requests(employee_id), on or clock.today())
        return {kind: row["available"] for kind, row in result.items()}

    return run


def reasons(result):
    return " ".join(c.detail for c in result.checks if c.result == "blocked")


def test_balances(left):
    # 6 carried + 5 full months x 1.5 - 2 used
    assert left("E004") == {"annual": 11.5, "sick": 9, "casual": 4}


def test_pending_days_are_held_back(left):
    # 3 + 7.5 - 4 used - 2 waiting
    assert left("E010")["annual"] == 4.5


def test_a_mid_year_joiner_gets_a_share_of_sick_and_casual_leave(left):
    # 256 of 365 days: 7.0 and 4.2, rounded down to half a day; 1 sick day used
    assert left("E005") == {"annual": 0, "sick": 6, "casual": 4}


@pytest.mark.parametrize(("start", "through", "months"), [
    ("2026-01-01", "2026-06-15", 5), ("2026-01-01", "2026-06-30", 6), ("2026-01-01", "2026-01-30", 0), ("2026-04-20", "2026-06-19", 2),
])
def test_completed_months(start, through, months):
    assert leave_rules.completed_months(date.fromisoformat(start), date.fromisoformat(through)) == months


def test_weekends_and_public_holidays_are_not_counted(check):
    # Thursday to Monday, with a holiday on the Friday
    result = check("E004", "annual", "2026-06-25", "2026-06-29")
    assert result.allowed and result.working_days == 2
    assert "Founders' Day" in result.checks[0].detail


def test_a_weekend_needs_no_leave(check):
    assert "no working days" in reasons(check("E004", "annual", "2026-07-04", "2026-07-05"))


def test_planned_leave_needs_three_working_days(check):
    assert "notice" in reasons(check("E004", "annual", "2026-06-17"))
    assert check("E004", "annual", "2026-06-18").allowed


def test_casual_leave_at_short_notice_is_a_warning(check):
    result = check("E004", "casual", "2026-06-16")
    assert result.allowed
    assert any(c.result == "warning" and "emergencies" in c.detail for c in result.checks)


def test_not_enough_days(check):
    assert "4.5 are available" in reasons(check("E010", "annual", "2026-08-03", "2026-08-14"))


def test_no_annual_leave_on_probation(check):
    assert "confirmation" in reasons(check("E005", "annual", "2026-07-06"))
    assert check("E005", "casual", "2026-07-06").allowed


def test_the_last_fifteen_days_of_notice_need_hr_as_well(check):
    assert check("E006", "annual", "2026-07-16").approvers == ["manager"]
    assert check("E006", "annual", "2026-07-17").approvers == ["manager", "hr"]
    assert check("E006", "annual", "2026-07-15", "2026-07-17").approvers == ["manager", "hr"]


def test_no_leave_after_the_last_working_day(check):
    assert "last working day" in reasons(check("E006", "annual", "2026-07-30", "2026-08-03"))


def test_unpaid_leave_only_when_paid_leave_is_used_up(check):
    assert "15.5 days" in reasons(check("E004", "unpaid", "2026-07-06"))
    result = check("E007", "unpaid", "2026-06-29", "2026-07-01")
    assert result.allowed and result.approvers == ["manager", "hr"]


def test_long_sick_leave_asks_for_a_certificate(check):
    def asks(end):
        return any("certificate" in c.detail for c in check("E004", "sick", "2026-06-15", end).checks)

    assert asks("2026-06-17") and not asks("2026-06-16")


def test_overlapping_requests_are_blocked(check):
    assert "Request 1 (pending)" in reasons(check("E010", "annual", "2026-07-07", "2026-07-08"))


@pytest.mark.parametrize(("leave_type", "start", "end"), [
    ("annual", "2026-07-08", "2026-07-06"), ("annual", "2026-06-01", "2026-06-02"),
    ("holiday", "2026-07-06", "2026-07-06"), ("annual", "2026-07-06", "2030-07-06"),
])
def test_impossible_requests_are_blocked(check, leave_type, start, end):
    assert not check("E004", leave_type, start, end).allowed


def test_someone_without_a_manager_goes_to_hr(check):
    assert check("E012", "annual", "2026-08-03").approvers == ["hr"]


def exit_for(company, employee_id, on="2026-06-15"):
    return leave_rules.exit_details(
        company.get_employee(employee_id), company.get_usage(employee_id), company.get_requests(employee_id),
        company.get_holidays(), date.fromisoformat(on))


def test_exit_for_someone_serving_notice(company):
    result = exit_for(company, "E006")
    assert result["last_working_day"] == "2026-07-31"
    assert result["annual_leave_restricted_from"] == "2026-07-17"
    # 17.5 unused days by then, paid out up to the carry-forward limit
    assert (result["unused_annual_leave_on_last_day"], result["leave_days_paid_out"]) == (17.5, 10)
    assert result["final_settlement_by"] == "2026-09-14"


@pytest.mark.parametrize(("employee_id", "days"), [("E005", 15), ("E004", 60), ("E009", 90)])
def test_notice_length_depends_on_the_person(company, employee_id, days):
    result = exit_for(company, employee_id)
    assert result["notice_period_days"] == days
    assert (date.fromisoformat(result["last_working_day"]) - date(2026, 6, 15)).days == days
