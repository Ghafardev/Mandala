from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import backend.database as database


def test_initialize_database_creates_schema_idempotently(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "mandala.db"

    database.initialize_database(str(db_path))
    database.initialize_database(str(db_path))

    with sqlite3.connect(db_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        user_count = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    assert {"users", "system_config", "task_history"} <= tables
    assert user_count == 0


#: ``chat_sessions`` as it shipped before ownership and sampling defaults.
LEGACY_SCHEMA = """
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    last_login DATETIME
);
CREATE TABLE chat_sessions (
    id TEXT PRIMARY KEY,
    model_id TEXT,
    title TEXT,
    system_prompt TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE task_history (
    id TEXT PRIMARY KEY,
    task_type TEXT NOT NULL,
    input_source TEXT,
    output_artifact TEXT,
    execution_mode TEXT NOT NULL,
    status TEXT NOT NULL,
    execution_time_ms REAL,
    telemetry_json TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
"""


def test_legacy_chat_sessions_gain_ownership_and_sampling(tmp_path: Path) -> None:
    db_path = tmp_path / "mandala.db"
    with sqlite3.connect(db_path) as connection:
        connection.executescript(LEGACY_SCHEMA)
        connection.execute(
            "INSERT INTO users (username, password_hash) VALUES ('admin', 'hash')"
        )
        connection.execute(
            "INSERT INTO chat_sessions (id, title) VALUES ('old-thread', 'Kept')"
        )
        connection.execute(
            "INSERT INTO task_history (id, task_type, execution_mode, status) "
            "VALUES ('old-task', 'BENCHMARK', 'CPU-Fallback', 'SUCCESS')"
        )
        connection.commit()

    # The first call upgrades the table; the second must be a no-op.
    database.initialize_database(str(db_path))
    database.initialize_database(str(db_path))

    with sqlite3.connect(db_path) as connection:
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(chat_sessions)")
        }
        row = connection.execute(
            "SELECT user_id, title, max_new_tokens, temperature, top_p "
            "FROM chat_sessions WHERE id = 'old-thread'"
        ).fetchone()
        indexes = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        task_columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(task_history)")
        }
        task_owner = connection.execute(
            "SELECT user_id FROM task_history WHERE id = 'old-task'"
        ).fetchone()

    assert {"user_id", "max_new_tokens", "temperature", "top_p"} <= columns
    assert row == ("admin", "Kept", None, None, None)
    assert "idx_chat_sessions_user" in indexes
    assert "user_id" in task_columns
    assert task_owner == ("admin",)


def test_initialize_database_raises_when_schema_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(database, "SCHEMA_PATH", tmp_path / "missing.sql")

    with pytest.raises(FileNotFoundError):
        database.initialize_database(str(tmp_path / "mandala.db"))
