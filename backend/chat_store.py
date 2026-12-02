"""SQLite persistence for chat sessions and their messages.

Sessions are rows in ``chat_sessions``; a session is bound to one registered
model. Messages keep their insertion order (``ORDER BY rowid``) because
``created_at`` has one-second resolution and two rows from the same stream would
otherwise sort arbitrarily.
"""

from __future__ import annotations

import sqlite3
import uuid
from typing import Literal

from pydantic import BaseModel

MessageRole = Literal["system", "user", "assistant"]


class ChatSession(BaseModel):
    id: str
    model_id: str | None = None
    title: str | None = None
    system_prompt: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class ChatMessage(BaseModel):
    id: str
    session_id: str
    role: MessageRole
    content: str
    token_count: int | None = None
    latency_ms: float | None = None
    created_at: str | None = None


def _connect(db_path: str) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    return connection


def _fetch(
    connection: sqlite3.Connection, query: str, row_id: str
) -> sqlite3.Row:
    """Read back a row this function just wrote."""
    row = connection.execute(query, (row_id,)).fetchone()
    if row is None:  # pragma: no cover - the insert above always returns it
        raise KeyError(row_id)
    return row


def create_session(
    db_path: str,
    model_id: str,
    title: str | None = None,
    system_prompt: str | None = None,
) -> ChatSession:
    """Insert a new session bound to *model_id*; the caller validates the model."""
    session_id = str(uuid.uuid4())
    with _connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO chat_sessions (id, model_id, title, system_prompt)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, model_id, title, system_prompt),
        )
        connection.commit()
        row = _fetch(
            connection, "SELECT * FROM chat_sessions WHERE id = ?", session_id
        )
    return ChatSession.model_validate(dict(row))


def get_session(db_path: str, session_id: str) -> ChatSession | None:
    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM chat_sessions WHERE id = ?", (session_id,)
        ).fetchone()
    return ChatSession.model_validate(dict(row)) if row else None


def list_messages(db_path: str, session_id: str) -> list[ChatMessage]:
    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY rowid",
            (session_id,),
        ).fetchall()
    return [ChatMessage.model_validate(dict(row)) for row in rows]


def append_message(
    db_path: str,
    session_id: str,
    role: MessageRole,
    content: str,
    *,
    token_count: int | None = None,
    latency_ms: float | None = None,
) -> ChatMessage:
    """Append one message and bump the session's ``updated_at``."""
    message_id = str(uuid.uuid4())
    with _connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO chat_messages
                (id, session_id, role, content, token_count, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (message_id, session_id, role, content, token_count, latency_ms),
        )
        connection.execute(
            "UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (session_id,),
        )
        connection.commit()
        row = _fetch(
            connection, "SELECT * FROM chat_messages WHERE id = ?", message_id
        )
    return ChatMessage.model_validate(dict(row))
