"""Truthful ``task_history`` rows for work the studio actually performed.

The table used to be written only by model registration, so the history panel
stayed nearly empty while the runtime loaded models, unloaded them and answered
chats. These rows describe what happened (and how long it took) without ever
turning bookkeeping into a failure of the operation it records.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any, Literal

TaskStatus = Literal["PENDING", "SUCCESS", "FAILED"]

#: Task types this module writes. Kept together so the history panel has a
#: stable vocabulary instead of free-form strings.
MODEL_LOAD = "MODEL_LOAD"
MODEL_UNLOAD = "MODEL_UNLOAD"
CHAT_REPLY = "CHAT_REPLY"
KERNEL_EXECUTION = "KERNEL_EXECUTION"


def execution_mode_for(device: str | None) -> str:
    """Map a runtime device label onto the table's documented execution modes.

    PyTorch reports a ROCm device as ``cuda:0``, so ``ROCm`` is only claimed when
    the label says so; everything GPU-ish that is not explicitly ROCm is CUDA and
    everything else is the CPU fallback.
    """
    label = (device or "").lower()
    if "rocm" in label or "hip" in label:
        return "ROCm"
    if "cuda" in label or label.startswith("gpu"):
        return "CUDA"
    return "CPU-Fallback"


def record_task(
    db_path: str,
    task_type: str,
    *,
    user_id: str | None = None,
    status: TaskStatus = "SUCCESS",
    input_source: str | None = None,
    output_artifact: str | None = None,
    execution_mode: str = "CPU-Fallback",
    execution_time_ms: float | None = None,
    telemetry: dict[str, Any] | None = None,
) -> str | None:
    """Insert one history row and return its id, or ``None`` if it failed.

    Never raises: a history insert must not turn a completed load or a streamed
    reply into an error.
    """
    task_id = str(uuid.uuid4())
    try:
        with sqlite3.connect(db_path) as connection:
            connection.execute(
                """
                INSERT INTO task_history (
                    id, user_id, task_type, input_source, output_artifact,
                    execution_mode, status, execution_time_ms, telemetry_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    user_id,
                    task_type,
                    input_source,
                    output_artifact,
                    execution_mode,
                    status,
                    execution_time_ms,
                    json.dumps(telemetry, default=str) if telemetry else None,
                ),
            )
            connection.commit()
        return task_id
    except Exception:  # pragma: no cover - history is best effort by design
        return None


def get_task(db_path: str, task_id: str, *, user_id: str) -> dict[str, Any] | None:
    """One row owned by *user_id*; another account's work is simply not found."""
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT * FROM task_history WHERE id = ? AND user_id = ?",
            (task_id, user_id),
        ).fetchone()
    return dict(row) if row is not None else None


def list_tasks(
    db_path: str, user_id: str, *, limit: int = 50
) -> list[dict[str, Any]]:
    """The caller's work plus system rows (loads, registrations) with no owner."""
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT * FROM task_history "
            "WHERE user_id IS NULL OR user_id = ? "
            "ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]
