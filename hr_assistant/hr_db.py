"""hr_db — employee records, leave balances, requests and the audit log.

SQLite on your machine (.local/hr.db), Postgres when DATABASE_URL is set.
Both run the same SQLAlchemy code.

This module only reads and writes rows. The leave rules live in
leave_rules.py and who may see what is decided by the callers.
"""

import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache

import sqlalchemy as sa

from hr_assistant import config

metadata = sa.MetaData()

employees = sa.Table(
    "employees", metadata,
    sa.Column("id", sa.String, primary_key=True),
    sa.Column("name", sa.String, nullable=False),
    sa.Column("email", sa.String, nullable=False, unique=True),
    sa.Column("job_title", sa.String, nullable=False),
    sa.Column("role", sa.String, nullable=False),  # employee | manager | hr
    sa.Column("grade", sa.String, nullable=False),  # staff | director
    sa.Column("manager_id", sa.String, sa.ForeignKey("employees.id")),
    sa.Column("joined_on", sa.Date, nullable=False),
    sa.Column("confirmed_on", sa.Date),  # empty while on probation
    sa.Column("resigned_on", sa.Date),
    sa.Column("last_working_day", sa.Date),
)

leave_usage = sa.Table(
    "leave_usage", metadata,
    sa.Column("employee_id", sa.String, sa.ForeignKey("employees.id"), primary_key=True),
    sa.Column("leave_type", sa.String, primary_key=True),  # annual | sick | casual
    sa.Column("carried_forward", sa.Float, nullable=False, default=0),
    sa.Column("used", sa.Float, nullable=False, default=0),
)

public_holidays = sa.Table(
    "public_holidays", metadata,
    sa.Column("day", sa.Date, primary_key=True),
    sa.Column("name", sa.String, nullable=False),
)

leave_requests = sa.Table(
    "leave_requests", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("employee_id", sa.String, sa.ForeignKey("employees.id"), nullable=False),
    sa.Column("leave_type", sa.String, nullable=False),  # annual | sick | casual | unpaid
    sa.Column("start_date", sa.Date, nullable=False),
    sa.Column("end_date", sa.Date, nullable=False),
    sa.Column("working_days", sa.Integer, nullable=False),
    sa.Column("reason", sa.String, nullable=False, default=""),
    sa.Column("status", sa.String, nullable=False),  # pending | approved | rejected | cancelled
    sa.Column("approvers", sa.JSON, nullable=False),  # ordered: ["manager", "hr"]
    sa.Column("submit_key", sa.String, nullable=False, unique=True),  # stops double submissions
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)

approvals = sa.Table(
    "approvals", metadata,
    sa.Column("request_id", sa.Integer, sa.ForeignKey("leave_requests.id"), primary_key=True),
    sa.Column("step", sa.String, primary_key=True),  # manager | hr
    sa.Column("approver_id", sa.String, sa.ForeignKey("employees.id"), nullable=False),
    sa.Column("decision", sa.String, nullable=False),  # approved | rejected
    sa.Column("note", sa.String, nullable=False, default=""),
    sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
)

hr_tickets = sa.Table(
    "hr_tickets", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("employee_id", sa.String, sa.ForeignKey("employees.id"), nullable=False),
    sa.Column("topic", sa.String, nullable=False),
    sa.Column("summary", sa.String, nullable=False),
    sa.Column("status", sa.String, nullable=False, default="open"),
    sa.Column("submit_key", sa.String, nullable=False, unique=True),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)

audit_log = sa.Table(
    "audit_log", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("actor_id", sa.String, nullable=False),
    sa.Column("action", sa.String, nullable=False),
    sa.Column("request_id", sa.Integer),
    sa.Column("details", sa.String, nullable=False, default=""),
)


@dataclass(frozen=True)
class Employee:
    id: str
    name: str
    email: str
    job_title: str
    role: str
    grade: str
    manager_id: str | None
    joined_on: date
    confirmed_on: date | None
    resigned_on: date | None
    last_working_day: date | None

    @property
    def on_probation(self) -> bool:
        return self.confirmed_on is None

    @property
    def on_notice(self) -> bool:
        return self.last_working_day is not None


def database_url() -> str:
    """DATABASE_URL, or a SQLite file in LOCAL_DIR."""
    url = os.getenv("DATABASE_URL", "").strip()
    if url:
        # Hosting providers hand out postgres:// or postgresql://
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix):]
        return url
    os.makedirs(config.LOCAL_DIR, exist_ok=True)
    return "sqlite:///" + os.path.join(config.LOCAL_DIR, "hr.db").replace("\\", "/")


@lru_cache(maxsize=1)
def engine() -> sa.Engine:
    """One engine for the process. The first call creates the tables, and
    fills them with the demo company if there are no employees yet."""
    from hr_assistant import demo_company

    eng = sa.create_engine(database_url(), pool_pre_ping=True)
    if eng.dialect.name == "sqlite":
        sa.event.listen(eng, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON"))
    metadata.create_all(eng)
    with eng.begin() as conn:
        if conn.scalar(sa.select(sa.func.count()).select_from(employees)) == 0:
            demo_company.fill(conn)
    return eng


def reset_engine() -> None:
    """Forget the current connection, so the next call opens a new one."""
    if engine.cache_info().currsize:
        engine().dispose()
    engine.cache_clear()


def reset_to_demo() -> None:
    """Delete every row and load the demo company again."""
    from hr_assistant import demo_company

    with engine().begin() as conn:
        for table in reversed(metadata.sorted_tables):
            conn.execute(table.delete())
        demo_company.fill(conn)


def now() -> datetime:
    return datetime.now(timezone.utc)


def get_employee(employee_id: str) -> Employee | None:
    with engine().connect() as conn:
        row = conn.execute(sa.select(employees).where(employees.c.id == employee_id)).mappings().first()
    return Employee(**row) if row else None


def find_by_email(email: str) -> Employee | None:
    with engine().connect() as conn:
        row = conn.execute(
            sa.select(employees).where(sa.func.lower(employees.c.email) == email.strip().lower())
        ).mappings().first()
    return Employee(**row) if row else None


def list_employees() -> list[Employee]:
    with engine().connect() as conn:
        return [Employee(**r) for r in conn.execute(sa.select(employees).order_by(employees.c.id)).mappings()]


def get_usage(employee_id: str) -> dict[str, dict]:
    """{leave type: {"carried_forward": ..., "used": ...}}"""
    with engine().connect() as conn:
        rows = conn.execute(sa.select(leave_usage).where(leave_usage.c.employee_id == employee_id)).mappings()
        return {r["leave_type"]: {"carried_forward": r["carried_forward"], "used": r["used"]} for r in rows}


def get_holidays() -> dict[date, str]:
    with engine().connect() as conn:
        return {r.day: r.name for r in conn.execute(sa.select(public_holidays))}


def get_requests(employee_id: str) -> list[dict]:
    """The employee's leave requests, newest first."""
    with engine().connect() as conn:
        rows = conn.execute(
            sa.select(leave_requests)
            .where(leave_requests.c.employee_id == employee_id)
            .order_by(leave_requests.c.id.desc())
        ).mappings()
        return [dict(r) for r in rows]


def get_request(request_id: int) -> dict | None:
    with engine().connect() as conn:
        row = conn.execute(sa.select(leave_requests).where(leave_requests.c.id == request_id)).mappings().first()
    return dict(row) if row else None
