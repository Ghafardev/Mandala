"""Contract shared by every inference engine adapter."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, ClassVar

# Used when the registry and the handle both leave the window unknown.
DEFAULT_CONTEXT_LENGTH = 4096
# Room kept for the tokens the template appends after the prompt (BOS, generation
# prefix) so a prompt that measures exactly at the budget still fits.
PROMPT_HEADROOM_TOKENS = 32
MIN_PROMPT_BUDGET = 128
# Rough fallback only: engines without a tokenizer cannot measure tokens.
CHARS_PER_TOKEN = 4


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


@dataclass(frozen=True, slots=True)
class ChatTurn:
    """One chat message, before an engine's template turns it into text."""

    role: str
    content: str


@dataclass(frozen=True, slots=True)
class PromptBuild:
    """A prompt that fits the model's window, plus what it cost to make it fit."""

    text: str
    dropped_messages: int = 0
    truncated_chars: int = 0
    prompt_tokens: int | None = None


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

    def context_length(self, loaded: LoadedModel) -> int:
        """The conversation window this handle was loaded with."""
        return loaded.target.context_length or DEFAULT_CONTEXT_LENGTH

    def render_chat(
        self, loaded: LoadedModel, messages: Sequence[ChatTurn]
    ) -> str:
        """Turn chat messages into the text this engine expects.

        The base class has no tokenizer and therefore no template, so it writes a
        plain role-labelled transcript. Engines override this to apply their own
        chat template; a model prompted with this fallback is out of distribution.
        """
        return "\n\n".join(f"{turn.role}: {turn.content}" for turn in messages)

    def build_chat_prompt(
        self,
        loaded: LoadedModel,
        messages: Sequence[ChatTurn],
        *,
        max_new_tokens: int,
    ) -> PromptBuild:
        """Render the template and drop history until it fits the window.

        The system turn and the newest turn are kept; older turns are dropped
        oldest-first, and if the newest turn alone still does not fit it is
        trimmed from the front. The returned counts are what the caller reports,
        so a truncated conversation is visible instead of silent.
        """
        budget = max(
            MIN_PROMPT_BUDGET,
            self.context_length(loaded) - max_new_tokens - PROMPT_HEADROOM_TOKENS,
        )
        system = [turn for turn in messages if turn.role == "system"][:1]
        turns = [turn for turn in messages if turn.role != "system"]
        if not turns:
            turns = [ChatTurn(role="user", content="")]

        dropped = 0

        def render() -> tuple[str, int | None]:
            text = self.render_chat(loaded, [*system, *turns])
            try:
                used = self.count_tokens(loaded, text)
            except Exception:  # pragma: no cover - a tokenizer that cannot encode
                used = None
            return text, used

        def cost(text: str, used: int | None) -> int:
            if used is not None:
                return used
            return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)

        text, used = render()
        while cost(text, used) > budget and len(turns) > 1:
            turns.pop(0)
            dropped += 1
            text, used = render()

        truncated = 0
        if cost(text, used) > budget:
            content = turns[0].content
            overflow = cost(text, used) - budget
            keep = max(0, len(content) - overflow * CHARS_PER_TOKEN - 8)
            truncated = len(content) - keep
            turns[0] = ChatTurn(
                role=turns[0].role, content=content[len(content) - keep :]
            )
            text, used = render()

        return PromptBuild(
            text=text,
            dropped_messages=dropped,
            truncated_chars=truncated,
            prompt_tokens=used,
        )

    def _require_available(self) -> None:
        reason = self.unavailable_reason()
        if reason is not None:
            raise RuntimeUnavailableError(reason)
