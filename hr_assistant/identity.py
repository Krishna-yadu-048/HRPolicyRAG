"""identity — who is asking.

The login decides this, never the conversation. UserContext is handed to the
tools through LangChain's runtime context: the model can't see it, change it
or pass a different employee ID, because no tool accepts one.
"""

import os
from dataclasses import dataclass

from hr_assistant import hr_db


_AUDIENCES = {"manager": ("all", "manager"), "hr": ("all", "manager", "hr")}


@dataclass(frozen=True)
class UserContext:
    employee_id: str | None = None
    role: str = "guest"  # guest | employee | manager | hr

    @property
    def signed_in(self) -> bool:
        return self.employee_id is not None

    @property
    def audiences(self) -> tuple[str, ...]:
        """The document audiences this person may read. Anything unexpected
        gets the public policies only."""
        return _AUDIENCES.get(self.role, ("all",))


# Someone who passed the login but has no employee record: policy questions only.
GUEST = UserContext()


def for_employee(employee: hr_db.Employee) -> UserContext:
    return UserContext(employee.id, employee.role)


def _email_map() -> dict[str, str]:
    """EMPLOYEE_EMAIL_MAP="you@gmail.com=E004,other@gmail.com=E002" lets a real
    login act as one of the demo employees."""
    pairs = (p.split("=", 1) for p in os.getenv("EMPLOYEE_EMAIL_MAP", "").split(",") if "=" in p)
    return {email.strip().lower(): employee_id.strip() for email, employee_id in pairs}


def from_email(email: str) -> UserContext:
    """The employee behind a verified login email, or GUEST."""
    mapped = _email_map().get(email.strip().lower())
    employee = hr_db.get_employee(mapped) if mapped else hr_db.find_by_email(email)
    return for_employee(employee) if employee else GUEST
