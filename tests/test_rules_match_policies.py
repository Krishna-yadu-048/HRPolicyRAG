"""The numbers in leave_rules.py must be the ones in the policy text. If HR
edits a policy, this fails until the code follows."""

from pathlib import Path

import pytest

from hr_assistant import leave_rules as rules

CASES = [
    ("leave_policy", f"accrued at a rate of {rules.ANNUAL_PER_MONTH} days per completed month"),
    ("leave_policy", f"up to a maximum of {rules.CARRY_FORWARD_LIMIT} days"),
    ("leave_policy", f"entitled to {rules.SICK_PER_YEAR} days of paid sick leave"),
    ("leave_policy", f"up to {rules.CASUAL_PER_YEAR} days of casual leave"),
    ("leave_policy", f"at least {rules.PLANNED_LEAVE_NOTICE} working days in advance for planned leave (annual and casual leave)"),
    ("leave_policy", f"sick leave of {rules.CERTIFICATE_FROM} or more consecutive days"),
    ("leave_policy", f"during the last {rules.RESTRICTED_DAYS} days of their notice period without explicit written approval from their manager and HR"),
    ("leave_policy", f"at least {rules.UNPAID_LEAVE_NOTICE} working days' notice except in emergencies"),
    ("leave_policy", "must be approved by both the direct manager and HR"),
    ("leave_policy", "approved by the employee's direct manager"),
    ("leave_policy", "is not deducted from the employee's annual leave balance"),
    ("probation_policy", f"{rules.NOTICE_PROBATION} days' written notice"),
    ("probation_policy", "eligible for sick leave and casual leave on a pro-rated basis"),
    ("notice_period_policy", f"the standard notice period is {rules.NOTICE_STANDARD} days"),
    ("notice_period_policy", f"required to serve a notice period of {rules.NOTICE_DIRECTOR} days"),
    ("notice_period_policy", f"no later than {rules.HANDOVER_BEFORE} days before the last working day"),
    ("exit_process_policy", f"processed within {rules.SETTLEMENT_WITHIN} days of the last working day"),
    ("exit_process_policy", f"within {rules.RELIEVING_LETTER_WITHIN} working days of the last working day"),
]


@pytest.mark.parametrize(("policy", "words"), CASES, ids=lambda v: v[:45])
def test_rule_matches_policy(policy, words):
    text = " ".join(Path("data", f"{policy}.txt").read_text(encoding="utf-8").split())
    assert words in text
