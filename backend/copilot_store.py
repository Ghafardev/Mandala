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
    """Record one turn; the caller decides whether a failed write may surface."""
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


def list_messages(db_path: str, user_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
    """The newest *limit* turns for *user_id*, oldest first.

    Assistant rows store the ``{source, diagnosis}`` payload that was streamed,
    so this unpacks it: callers get the diagnosis fields and the source that
    answered, not the envelope.
    """
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT * FROM copilot_messages WHERE user_id = ?
            ORDER BY created_at DESC, rowid DESC LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()

    messages: list[dict[str, Any]] = []
    for row in reversed(rows):
        item = dict(row)
        raw = item.pop("diagnosis_json", None)
        try:
            stored = json.loads(raw) if raw else None
        except (TypeError, ValueError):
            stored = None
        envelope = stored if isinstance(stored, dict) else {}
        item["diagnosis"] = envelope.get("diagnosis")
        item["source"] = envelope.get("source")
        messages.append(item)
    return messages
