"""Copilot turns, persisted per account.

The sidebar used to forget everything on reload while the model's answers were
spent. These rows are the account's own thread: user text plus the assistant's
summary and full diagnosis payload, so the same renderer can replay it.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any, Literal

Role = Literal["user", "assistant"]


def append_message(
    db_path: str,
    user_id: str,
    role: Role,
    content: str,
    *,
    diagnosis: dict[str, Any] | None = None,
) -> None:
    """Record one turn; never raises into the request that produced it."""
    try:
        with sqlite3.connect(db_path) as connection:
            connection.execute(
                """
                INSERT INTO copilot_messages (id, user_id, role, content, diagnosis_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    user_id,
                    role,
                    content,
                    json.dumps(diagnosis, default=str) if diagnosis else None,
                ),
            )
            connection.commit()
    except sqlite3.Error:  # pragma: no cover - history is best effort
        pass


def list_messages(db_path: str, user_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
    """The newest *limit* turns for *user_id*, oldest first."""
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT * FROM (
                SELECT rowid AS seq, * FROM copilot_messages WHERE user_id = ?
                ORDER BY created_at DESC, rowid DESC LIMIT ?
            ) ORDER BY created_at, seq
            """,
            (user_id, limit),
        ).fetchall()
    messages: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        raw = item.pop("diagnosis_json", None)
        try:
            item["diagnosis"] = json.loads(raw) if raw else None
        except (TypeError, ValueError):
            item["diagnosis"] = None
        item["source"] = (item["diagnosis"] or {}).get("source")
        messages.append(item)
    return messages
