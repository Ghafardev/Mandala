"""Single source of truth for Mandala's environment configuration.

These settings used to be read with ad-hoc ``os.getenv`` calls scattered across the
backend, each with its own default and parsing rules, so the documented surface and
the code could drift apart. They now live here, mirroring ``.env.example``.

Values are read from the process environment on access, which lets tests change
them with ``monkeypatch.setenv`` and lets a running server see the same rules.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_COPILOT_MODEL = "qwen3.5:b"
DEFAULT_OLLAMA_URL = "http://localhost:11434/v1"
DEFAULT_TELEMETRY_INTERVAL_SECONDS = 1.0
MIN_TELEMETRY_INTERVAL_SECONDS = 0.05
DEFAULT_PROCESS_INTERVAL_SECONDS = 5.0
MIN_PROCESS_INTERVAL_SECONDS = 1.0

DEFAULT_DB_PATH = PROJECT_ROOT / "backend" / "db" / "mandala.db"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MAX_MODEL_UPLOAD_GB = 20.0
# A load that has not finished by then is reported as a failure instead of
# holding the lifecycle lock and the only resident slot forever.
DEFAULT_MODEL_LOAD_TIMEOUT_SECONDS = 900.0
MIN_MODEL_LOAD_TIMEOUT_SECONDS = 1.0

DEFAULT_LOGIN_MAX_ATTEMPTS = 5
DEFAULT_LOGIN_LOCKOUT_SECONDS = 300
DEFAULT_COPILOT_DAILY_LIMIT = 100

# Keeps existing session cookies valid across restarts. Production must override it.
DEFAULT_SECRET_KEY = "mandala-local-fallback-secret-key-32bytes-change-me"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _raw(name: str, default: str) -> str:
    """Read a variable, treating an empty value as unset."""
    return os.getenv(name, "").strip() or default


def _int(name: str, default: int) -> int:
    """Read an integer variable, falling back on anything unparseable."""
    try:
        return int(_raw(name, str(default)))
    except ValueError:
        return default


def load_env_file(path: Path | str | None = None) -> Path | None:
    """Seed unset variables from ``.env``; real environment variables win.

    Stdlib-only on purpose: the backend reads the file documented in
    ``.env.example`` without pulling in another dependency.
    """
    env_path = Path(path or os.getenv("MANDALA_ENV_FILE") or PROJECT_ROOT / ".env")
    if not env_path.is_file():
        return None

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or key in os.environ:
            continue
        os.environ[key] = value.strip().strip("\"'")

    return env_path


def copilot_model() -> str:
    """Ollama model tag that serves Copilot replies."""
    return _raw("MANDALA_COPILOT_MODEL", DEFAULT_COPILOT_MODEL)


def ollama_url() -> str:
    """Base URL of the local Ollama OpenAI-compatible endpoint, without a trailing slash."""
    return _raw("MANDALA_OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def telemetry_interval_seconds() -> float:
    """Seconds between shared telemetry samples."""
    raw = _raw("MANDALA_TELEMETRY_INTERVAL", str(DEFAULT_TELEMETRY_INTERVAL_SECONDS))
    try:
        interval = float(raw)
    except ValueError:
        return DEFAULT_TELEMETRY_INTERVAL_SECONDS
    return max(MIN_TELEMETRY_INTERVAL_SECONDS, interval)


def process_attribution_interval_seconds() -> float:
    """Seconds between per-process VRAM refreshes, slower than the frame itself."""
    raw = _raw("MANDALA_PROCESS_INTERVAL", str(DEFAULT_PROCESS_INTERVAL_SECONDS))
    try:
        interval = float(raw)
    except ValueError:
        return DEFAULT_PROCESS_INTERVAL_SECONDS
    return max(MIN_PROCESS_INTERVAL_SECONDS, interval)


def login_max_attempts() -> int:
    """Failed logins allowed from one client before a temporary lockout."""
    return max(1, _int("MANDALA_LOGIN_MAX_ATTEMPTS", DEFAULT_LOGIN_MAX_ATTEMPTS))


def login_lockout_seconds() -> int:
    """How long a locked-out client must wait, in seconds."""
    return max(1, _int("MANDALA_LOGIN_LOCKOUT_SECONDS", DEFAULT_LOGIN_LOCKOUT_SECONDS))


def copilot_daily_limit() -> int:
    """Copilot replies per account per day; 0 means no limit."""
    return max(0, _int("MANDALA_COPILOT_DAILY_LIMIT", DEFAULT_COPILOT_DAILY_LIMIT))


def copilot_allowed_models() -> tuple[str, ...]:
    """Optional comma-separated allowlist; empty means the configured model only."""
    raw = _raw("MANDALA_COPILOT_ALLOWED_MODELS", "")
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def cookie_secure() -> bool:
    """Whether the session cookie carries the ``Secure`` flag (HTTPS deployments).

    Only an explicit truthy value opts in: a typo or an empty value must never turn
    the flag on and lock people out of the UI.
    """
    return _raw("MANDALA_COOKIE_SECURE", "0").lower() in _TRUE_VALUES


def secret_key() -> str:
    """HS256 key that signs session tokens."""
    return _raw("MANDALA_SECRET_KEY", DEFAULT_SECRET_KEY)


def db_path() -> str:
    """SQLite file holding accounts, the model registry and task history."""
    return _raw("MANDALA_DB_PATH", str(DEFAULT_DB_PATH))


def models_dir() -> Path:
    """Only directory the model registry may read or write model files in."""
    return Path(_raw("MANDALA_MODELS_DIR", str(DEFAULT_MODELS_DIR))).expanduser().resolve()


def model_load_timeout_seconds() -> float:
    """Seconds an adapter load may take before it is reported as failed."""
    raw = _raw(
        "MANDALA_MODEL_LOAD_TIMEOUT_S", str(DEFAULT_MODEL_LOAD_TIMEOUT_SECONDS)
    )
    try:
        timeout = float(raw)
    except ValueError:
        return DEFAULT_MODEL_LOAD_TIMEOUT_SECONDS
    return max(MIN_MODEL_LOAD_TIMEOUT_SECONDS, timeout)


def max_model_upload_bytes() -> int:
    """Largest accepted ``.gguf`` upload, in bytes."""
    raw = _raw("MANDALA_MAX_MODEL_UPLOAD_GB", str(DEFAULT_MAX_MODEL_UPLOAD_GB))
    try:
        gigabytes = float(raw)
    except ValueError:
        gigabytes = DEFAULT_MAX_MODEL_UPLOAD_GB
    return int(gigabytes * 1024**3)


load_env_file()
