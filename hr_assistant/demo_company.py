"""demo_company — twelve made-up people covering the cases the policies name.

Every person, email and record is invented. Dates are set around
clock.DEMO_TODAY (Monday 15 June 2026).
"""

from datetime import date, datetime, timezone

# id, name, job title, role, grade, manager, joined, confirmed, resigned, last working day
PEOPLE = [
    ("E001", "Asha Menon", "HR Business Partner", "hr", "staff", "E012", date(2019, 4, 1), date(2019, 7, 1), None, None),
    ("E002", "Rahul Nair", "Engineering Manager", "manager", "staff", "E012", date(2018, 8, 6), date(2018, 11, 6), None, None),
    ("E003", "Divya Iyer", "Sales Manager", "manager", "staff", "E012", date(2020, 1, 13), date(2020, 4, 13), None, None),
    # Confirmed, with a healthy balance: the normal case.
    ("E004", "Karthik Rao", "Software Engineer", "employee", "staff", "E002", date(2022, 3, 7), date(2022, 6, 7), None, None),
    # On probation: no annual leave or standing work from home yet.
    ("E005", "Meera Pillai", "Software Engineer", "employee", "staff", "E002", date(2026, 4, 20), None, None, None),
    # Serving notice: 60 days from 1 June, so the last 15 days start on 17 July.
    ("E006", "Arjun Das", "Data Analyst", "employee", "staff", "E002", date(2021, 9, 1), date(2021, 12, 1), date(2026, 6, 1), date(2026, 7, 31)),
    # No paid leave left: the unpaid leave case.
    ("E007", "Fathima Basheer", "QA Engineer", "employee", "staff", "E002", date(2023, 5, 15), date(2023, 8, 15), None, None),
    ("E008", "Joseph Kurian", "Account Executive", "employee", "staff", "E003", date(2021, 2, 1), date(2021, 5, 1), None, None),
    # Director: a 90-day notice period.
    ("E009", "Neha Kapoor", "Director of Partnerships", "employee", "director", "E012", date(2017, 6, 5), date(2017, 9, 5), None, None),
    ("E010", "Sneha Varma", "Account Executive", "employee", "staff", "E003", date(2024, 10, 7), date(2025, 1, 7), None, None),
    # A second HR person, so HR staff never have to approve their own leave.
    ("E011", "Imran Sheikh", "HR Operations Lead", "hr", "staff", "E012", date(2020, 11, 2), date(2021, 2, 2), None, None),
    ("E012", "Latha Krishnan", "Chief Operating Officer", "manager", "director", None, date(2015, 1, 5), date(2015, 4, 5), None, None),
]

# employee: (annual carried forward, annual used, sick used, casual used)
USAGE = {
    "E001": (4, 3, 1, 1),
    "E002": (10, 6, 0, 2),
    "E003": (2, 5, 2, 0),
    "E004": (6, 2, 1, 2),
    "E005": (0, 0, 1, 0),
    "E006": (8, 1, 0, 1),
    "E007": (0, 7, 4, 6),
    "E008": (10, 0, 0, 0),
    "E009": (5, 4, 0, 0),
    "E010": (3, 4, 3, 5),
    "E011": (1, 2, 0, 1),
    "E012": (10, 8, 0, 0),
}

# Twelve a year, as the Public Holidays Policy says.
HOLIDAYS = [
    ((1, 1), "New Year's Day"), ((1, 26), "Republic Day"), ((3, 4), "Spring Festival"), ((4, 3), "Good Friday"),
    ((5, 1), "Labour Day"), ((6, 26), "Founders' Day"), ((8, 15), "Independence Day"), ((8, 26), "Harvest Festival"),
    ((10, 2), "Gandhi Jayanti"), ((10, 20), "Autumn Festival"), ((11, 9), "Festival of Lights"), ((12, 25), "Christmas Day"),
]
HOLIDAY_YEARS = range(2025, 2029)

# One request already waiting for a manager.
PENDING = {
    "employee_id": "E010", "leave_type": "annual", "start_date": date(2026, 7, 6), "end_date": date(2026, 7, 7),
    "working_days": 2, "reason": "Family visit", "status": "pending", "approvers": ["manager"],
    "submit_key": "demo-e010-july", "created_at": datetime(2026, 6, 12, 9, 30, tzinfo=timezone.utc),
}


def _email(name: str) -> str:
    return name.lower().replace(" ", ".") + "@demo-company.example"


def fill(conn) -> None:
    """Insert the demo company into empty tables."""
    from hr_assistant import hr_db

    columns = ("id", "name", "job_title", "role", "grade", "manager_id", "joined_on", "confirmed_on", "resigned_on", "last_working_day")
    rows = [dict(zip(columns, person, strict=True)) | {"email": _email(person[1])} for person in PEOPLE]
    rows.sort(key=lambda r: r["manager_id"] is not None)  # the COO first: others refer to her
    rows.sort(key=lambda r: r["manager_id"] not in (None, "E012"))  # then the people who report to her
    for row in rows:
        conn.execute(hr_db.employees.insert().values(**row))

    conn.execute(hr_db.leave_usage.insert(), [
        {"employee_id": eid, "leave_type": kind, "carried_forward": carried, "used": used}
        for eid, (carry, annual, sick, casual) in USAGE.items()
        for kind, carried, used in (("annual", carry, annual), ("sick", 0, sick), ("casual", 0, casual))
    ])
    conn.execute(hr_db.public_holidays.insert(), [
        {"day": date(year, month, day), "name": name} for year in HOLIDAY_YEARS for (month, day), name in HOLIDAYS
    ])
    conn.execute(hr_db.leave_requests.insert().values(**PENDING))
