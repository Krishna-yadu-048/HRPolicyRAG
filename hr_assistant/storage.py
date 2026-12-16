"""storage — where conversations and paused approvals are saved.

A paused step must survive a restart, so it can't live in memory. LangGraph
saves it after every step: in .local/state.db, or in the same Postgres as the
HR records when DATABASE_URL points to one.
"""

import os
import sqlite3
from functools import lru_cache

from hr_assistant import config, hr_db


@lru_cache(maxsize=1)
def checkpointer():
    """One saver for the process, shared by the chats and the approvals."""
    url = hr_db.database_url()
    if url.startswith("postgresql"):
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            url.replace("postgresql+psycopg://", "postgresql://"),
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            min_size=1, max_size=5, open=True,
        )
        saver = PostgresSaver(pool)
    else:
        from langgraph.checkpoint.sqlite import SqliteSaver

        path = os.getenv("STATE_DB") or os.path.join(config.LOCAL_DIR, "state.db")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        saver = SqliteSaver(sqlite3.connect(path, check_same_thread=False))
    saver.setup()
    return saver


def reset() -> None:
    """Close the saver, so the next call opens a new one."""
    if checkpointer.cache_info().currsize:
        saver = checkpointer()
        saver.conn.close()
    checkpointer.cache_clear()
