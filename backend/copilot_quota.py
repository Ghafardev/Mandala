"""Per-account daily Copilot allowance.

Every Copilot reply that reaches the local model spends the owner's compute, so
the routes check this before asking it. The counter is per process and per day:
a restart starts a fresh day, which is honest for a single-user desktop studio
and avoids another table for a number that is only advisory.
"""

from __future__ import annotations

from datetime import date
from threading import Lock

_USAGE: dict[tuple[str, str], int] = {}
_LOCK = Lock()


def consume(user_id: str, limit: int, *, today: date | None = None) -> bool:
    """Take one reply from *user_id*'s allowance; ``False`` when it is spent.

    ``limit <= 0`` means unlimited and is never counted.
    """
    if limit <= 0:
        return True
    day = (today or date.today()).isoformat()
    key = (user_id, day)
    with _LOCK:
        used = _USAGE.get(key, 0)
        if used >= limit:
            return False
        _USAGE[key] = used + 1
        # One local account, one day: yesterday's counts cannot matter again.
        for stale in [entry for entry in _USAGE if entry[1] != day]:
            _USAGE.pop(stale, None)
    return True


def reset() -> None:
    """Drop every counter (tests and an explicit operator reset)."""
    with _LOCK:
        _USAGE.clear()
