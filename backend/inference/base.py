"""Contract shared by every inference engine adapter."""

from __future__ import annotations

import threading
from collections.abc import Iterator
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


class RuntimeGenerationError(RuntimeError):
    """A generation attempt the runtime could not finish, with a readable reason."""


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


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    """One sampling request against a resident handle."""

    prompt: str
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9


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
    resident model. ``generate_stream`` is a blocking generator: callers run it
    off the event loop.
    """

    engine: ClassVar[str]

    def unavailable_reason(self) -> str | None:
        """Return why this engine cannot be used here, or ``None`` when it can."""
        return None

    def load(self, target: LoadTarget) -> LoadedModel:
        raise NotImplementedError

    def unload(self, loaded: LoadedModel) -> None:
        raise NotImplementedError

    def generate_stream(
        self,
        loaded: LoadedModel,
        request: GenerationRequest,
        stop: threading.Event | None = None,
    ) -> Iterator[str]:
        """Yield text deltas until the model stops or ``stop`` is set.

        Raises :class:`RuntimeGenerationError` when the handle is gone or the
        engine fails mid-stream; earlier deltas stay valid.
        """
        raise NotImplementedError

    def count_tokens(self, loaded: LoadedModel, text: str) -> int | None:
        """Token count for *text* with this engine's tokenizer, when it has one."""
        return None

    def _require_available(self) -> None:
        reason = self.unavailable_reason()
        if reason is not None:
            raise RuntimeUnavailableError(reason)
