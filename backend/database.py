from __future__ import annotations

import sqlite3
from pathlib import Path

from backend.security import DB_PATH

SCHEMA_PATH = Path(__file__).resolve().parent / "db" / "schema.sql"


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {
        row[1] for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }


def _migrate(connection: sqlite3.Connection) -> None:
    """Bring a database created by an older schema up to the current columns.

    ``schema.sql`` only creates missing tables, so columns added later have to be
    added here. Each step is idempotent and safe on a fresh database.
    """
    session_columns = _columns(connection, "chat_sessions")
    additions = {
        "user_id": "TEXT",
        "max_new_tokens": "INTEGER",
        "temperature": "REAL",
        "top_p": "REAL",
    }
    for name, sql_type in additions.items():
        if name not in session_columns:
            connection.execute(
                f"ALTER TABLE chat_sessions ADD COLUMN {name} {sql_type}"
            )

    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_chat_sessions_user "
        "ON chat_sessions(user_id, updated_at DESC)"
    )

    if "user_id" not in _columns(connection, "task_history"):
        connection.execute("ALTER TABLE task_history ADD COLUMN user_id TEXT")

    if "token_version" not in _columns(connection, "users"):
        connection.execute(
            "ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 0"
        )

    # Rows written before ownership existed belong to the only account on a
    # local install. With more than one account there is no safe guess, so those
    # legacy rows stay unowned instead of being handed to a stranger.
    users = [
        row[0]
        for row in connection.execute("SELECT username FROM users").fetchall()
    ]
    if len(users) == 1:
        for table in ("chat_sessions", "task_history"):
            connection.execute(
                f"UPDATE {table} SET user_id = ? WHERE user_id IS NULL", (users[0],)
            )


def initialize_database(db_path: str | None = None) -> None:
    """Create the SQLite schema if it is missing. Safe to call on every boot."""
    target = Path(db_path or DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    with sqlite3.connect(target) as connection:
        connection.executescript(schema)
        _migrate(connection)
        connection.commit()
