"""clock — what "today" is, in one place.

The demo company is made up and its records are set around one date, so
balances and notice periods always add up. HR_TODAY picks the date:

  unset        2026-06-15, the demo company's date
  YYYY-MM-DD   that date
  real         the actual date
"""

import os
from datetime import date

DEMO_TODAY = date(2026, 6, 15)  # a Monday


def today() -> date:
    value = os.getenv("HR_TODAY", "").strip().lower()
    if not value:
        return DEMO_TODAY
    if value == "real":
        return date.today()
    return date.fromisoformat(value)
