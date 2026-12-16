"""HR assistant package.

Version 1 files are numbered in reading order — start at config.py (01) and
follow the numbers. Ingestion is 01-09, the query pipeline 10-17, tracing 18,
evaluation 19-20, then the entry-point scripts (21-27) at the repo root.

Version 2 adds, in reading order:
  clock, hr_db, demo_company      the HR records
  leave_rules                     the policies as code
  identity, hr_tools              who is asking, and what the agent can read
  leave_requests, action_tools    what the agent can do, after a yes
  storage, approval_flow          saved conversations and approvals
"""
