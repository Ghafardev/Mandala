"""SQLite persistence for chat sessions and their messages.

Sessions are rows in ``chat_sessions``; a session is bound to one registered
model and owned by the user who created it (``user_id`` holds the account
username). Messages keep their insertion order (``ORDER BY rowid``) because
``created_at`` has one-second resolution and two rows from the same stream would
otherwise sort arbitrarily.

Sampling defaults live on the session, so a thread keeps its temperature and
token budget across reloads; a request may still override them per turn.
"""

from __future__ import annotations

import sqlite3
import uuid
from typing import Any, Literal

from pydantic import BaseModel

MessageRole = Literal["system", "user", "assistant"]

class ChatSession(BaseModel):
    id: str
    user_id: str | None = None
    model_id: str | None = None
    title: str | None = None
    system_prompt: str | None = None
    max_new_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    created_at: str | None = None
    updated_at: str | None = None
    message_count: int | None = None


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
    *,
    user_id: str | None = None,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> ChatSession:
    """Insert a new session bound to *model_id*; the caller validates the model."""
    session_id = str(uuid.uuid4())
    with _connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO chat_sessions
                (id, user_id, model_id, title, system_prompt,
                 max_new_tokens, temperature, top_p)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                user_id,
                model_id,
                title,
                system_prompt,
                max_new_tokens,
                temperature,
                top_p,
            ),
        )
        connection.commit()
        row = _fetch(
            connection, "SELECT * FROM chat_sessions WHERE id = ?", session_id
        )
    return ChatSession.model_validate(dict(row))


def get_session(
    db_path: str, session_id: str, *, user_id: str | None = None
) -> ChatSession | None:
    """The session, scoped to *user_id* when one is given.

    A session owned by someone else is indistinguishable from a missing one on
    purpose: the routes answer 404 rather than confirming the id exists.
    """
    query = "SELECT * FROM chat_sessions WHERE id = ?"
    params: list[Any] = [session_id]
    if user_id is not None:
        query += " AND user_id = ?"
        params.append(user_id)
    with _connect(db_path) as connection:
        row = connection.execute(query, params).fetchone()
    return ChatSession.model_validate(dict(row)) if row else None


def list_sessions(
    db_path: str,
    user_id: str,
    *,
    model_id: str | None = None,
) -> list[ChatSession]:
    """Newest-first threads for *user_id*, optionally only one model's."""
    query = """
        SELECT s.*, (
            SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id
        ) AS message_count
        FROM chat_sessions s
        WHERE s.user_id = ?
    """
    params: list[Any] = [user_id]
    if model_id is not None:
        query += " AND s.model_id = ?"
        params.append(model_id)
    query += " ORDER BY s.updated_at DESC, s.rowid DESC"
    with _connect(db_path) as connection:
        rows = connection.execute(query, params).fetchall()
    return [ChatSession.model_validate(dict(row)) for row in rows]


def update_session(
    db_path: str, session_id: str, fields: dict[str, Any]
) -> ChatSession | None:
    """Write the given columns; returns the updated row, or ``None``.

    The keys are the router's own Pydantic fields, so this builds the SET list
    directly instead of keeping a second allow-list in sync with the schema.
    """
    if not fields:
        return get_session(db_path, session_id)

    columns = ", ".join(f"{key} = ?" for key in fields)
    with _connect(db_path) as connection:
        cursor = connection.execute(
            f"UPDATE chat_sessions SET {columns}, updated_at = CURRENT_TIMESTAMP "
            "WHERE id = ?",
            [*fields.values(), session_id],
        )
        connection.commit()
        if cursor.rowcount == 0:
            return None
        row = _fetch(
            connection, "SELECT * FROM chat_sessions WHERE id = ?", session_id
        )
    return ChatSession.model_validate(dict(row))


def delete_session(db_path: str, session_id: str) -> bool:
    """Delete a session; its messages go with it (``ON DELETE CASCADE``)."""
    with _connect(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM chat_sessions WHERE id = ?", (session_id,)
        )
        connection.commit()
    return cursor.rowcount > 0


def list_messages(db_path: str, session_id: str) -> list[ChatMessage]:
    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY rowid",
            (session_id,),
        ).fetchall()
    return [ChatMessage.model_validate(dict(row)) for row in rows]


def delete_trailing_assistant(db_path: str, session_id: str) -> bool:
    """Drop the last message when it is an assistant reply (regenerate)."""
    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT id, role FROM chat_messages WHERE session_id = ? "
            "ORDER BY rowid DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        if row is None or row["role"] != "assistant":
            return False
        connection.execute("DELETE FROM chat_messages WHERE id = ?", (row["id"],))
        connection.commit()
    return True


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
