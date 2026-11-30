"""Contract shared by every inference engine adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, ClassVar


class RuntimeLoadError(RuntimeError):
    """A load or unload the runtime could not complete, with a readable reason."""


class RuntimeBusyError(RuntimeLoadError):
    """A model operation is already running, or the resident slots are full."""


class RuntimeUnavailableError(RuntimeLoadError):
    """A required dependency, device or engine is missing on this host."""


class RuntimeAdmissionError(RuntimeLoadError):
    """This host cannot hold the model right now (no GPU, not enough free VRAM)."""


@dataclass(frozen=True, slots=True)
class LoadTarget:
    """The registry facts an adapter needs to load a model."""

    model_id: str
    display_name: str
    source_kind: str
    source_ref: str
    engine: str
    dtype: str
    quantization: str
    context_length: int | None
    params_billions: float | None
    architecture: str | None


@dataclass(slots=True)
class LoadedModel:
    """A resident engine handle plus the facts the API may report."""

    target: LoadTarget
    adapter: str
    device: str
    handle: Any
    vram_bytes: int | None = None
    loaded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


class ModelRuntime:
    """One inference engine (transformers, llama.cpp, ...).

    ``load`` returns a real handle or raises a :class:`RuntimeLoadError`
    subclass; it never returns a placeholder the registry could mistake for a
    resident model.
    """

    engine: ClassVar[str]

    def unavailable_reason(self) -> str | None:
        """Return why this engine cannot be used here, or ``None`` when it can."""
        return None

    def load(self, target: LoadTarget) -> LoadedModel:
        raise NotImplementedError

    def unload(self, loaded: LoadedModel) -> None:
        raise NotImplementedError

    def _require_available(self) -> None:
        reason = self.unavailable_reason()
        if reason is not None:
            raise RuntimeUnavailableError(reason)
