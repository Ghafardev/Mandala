"""Chat over the resident model handle.

One streaming route, ``POST /api/v1/chat/{session_id}/stream``, answers with
Server-Sent Events in a fixed order::

    meta -> token* -> stats -> done

``error`` replaces ``stats``/``done`` when the engine fails mid-stream. The user
message is written before generation starts, and the assistant text is written
from a ``finally`` block, so a client disconnect keeps the partial reply instead
of losing it.

Sessions are owned by the account that created them: every route looks the
session up with the caller's username, so another account's thread is simply not
found. Sampling defaults are stored on the session and may be overridden per
turn. ``regenerate`` drops the last assistant reply and answers the same user
turn again; ``POST /{session_id}/stop`` ends an in-flight stream early.

Prompt construction is the engine's job: each adapter applies its own chat
template and drops history until it fits the context window.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Iterator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from backend import chat_store, kernel_runs, model_registry, task_history
from backend.inference.base import (
    ChatTurn,
    GenerationRequest,
    LoadedModel,
    ModelRuntime,
    PromptBuild,
)
from backend.inference.registry import resident_engine
from backend.security import DB_PATH, get_current_user

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])

# Upper bound on the turns handed to the prompt builder. The token budget is the
# real limit; this only keeps a very long thread from being re-rendered for no
# reason while the budget trims it anyway.
HISTORY_MESSAGES = 40
SSE_HEADERS = {"Cache-Control": "no-cache, no-transform"}

# Sampling values a request inherits when neither the session nor the payload
# chooses one. They live on the dataclass so the API and the engines agree.
_SAMPLING_DEFAULTS = GenerationRequest(prompt="")

# In-flight streams by session id, so a stop request can end one early. A dict
# guarded by nothing but the GIL is enough: each value is a distinct Event and
# the operations are single assignments.
_ACTIVE_STREAMS: dict[str, threading.Event] = {}


class SamplingOverrides(BaseModel):
    """Fields every chat payload shares; ``None`` means "use the thread's"""

    max_new_tokens: int | None = Field(default=None, ge=1, le=8192)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)


class CreateSessionRequest(SamplingOverrides):
    """Bind a new chat thread to a loaded model."""

    model_id: str
    title: str | None = Field(default=None, max_length=200)
    system_prompt: str | None = Field(default=None, max_length=8000)


class UpdateSessionRequest(SamplingOverrides):
    """Patch a thread's title, system prompt or sampling defaults."""

    title: str | None = Field(default=None, max_length=200)
    system_prompt: str | None = Field(default=None, max_length=8000)


class StreamRequest(SamplingOverrides):
    """One user turn, with optional per-turn sampling overrides."""

    message: str = Field(default="", max_length=32000)
    regenerate: bool = False
    #: A recorded kernel run this turn should reason about; the server reads the
    #: measured values from task_history rather than trusting client text.
    kernel_run_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _needs_a_turn(self) -> "StreamRequest":
        if not self.regenerate and not self.message.strip():
            raise ValueError("message must not be empty")
        return self


def _sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def _require_ready_model(model_id: str) -> model_registry.ModelRecord:
    """The registry row for *model_id*, or the HTTP error that explains the gap."""
    record = model_registry.get_model(DB_PATH, model_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Model not found."
        )
    if record.state != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Load {record.display_name} before chatting "
                f"(its state is {record.state})."
            ),
        )
    return record


def _load_session(session_id: str, user_id: str) -> chat_store.ChatSession:
    """The caller's session, or 404 when it is missing or owned by someone else."""
    session = chat_store.get_session(DB_PATH, session_id, user_id=user_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found."
        )
    return session


def build_chat_messages(
    session: chat_store.ChatSession,
    history: list[chat_store.ChatMessage],
    message: str | None,
    *,
    context: str | None = None,
) -> list[ChatTurn]:
    """The turns a prompt is rendered from: system, recent history, newest turn.

    *message* is ``None`` when the newest user turn is already the last row in
    *history* (regenerate), so it is not added twice. *context* is measured
    server-side data for this turn (a kernel run) and rides in the system turn so
    the token budget protects it like any other instruction.
    """
    turns: list[ChatTurn] = []
    system_prompt = "\n\n".join(
        part for part in (context, session.system_prompt) if part
    )
    if system_prompt:
        turns.append(ChatTurn(role="system", content=system_prompt))
    for item in history[-HISTORY_MESSAGES:]:
        if item.role == "system":
            continue
        turns.append(ChatTurn(role=item.role, content=item.content))
    if message:
        turns.append(ChatTurn(role="user", content=message))
    return turns


def _resolve_sampling(
    session: chat_store.ChatSession, payload: StreamRequest
) -> tuple[int, float, float]:
    """Per-turn override, then the session default, then the runtime default."""

    def pick(override, stored, default):
        return override if override is not None else stored if stored is not None else default

    return (
        pick(
            payload.max_new_tokens,
            session.max_new_tokens,
            _SAMPLING_DEFAULTS.max_new_tokens,
        ),
        pick(
            payload.temperature,
            session.temperature,
            _SAMPLING_DEFAULTS.temperature,
        ),
        pick(payload.top_p, session.top_p, _SAMPLING_DEFAULTS.top_p),
    )


def request_stop(session_id: str) -> bool:
    """Ask the stream answering *session_id* to stop; ``False`` when idle."""
    event = _ACTIVE_STREAMS.get(session_id)
    if event is None:
        return False
    event.set()
    return True


async def _iterate_in_thread(iterator: Iterator[str]) -> AsyncIterator[str]:
    """Relay a blocking generator through a queue, off the event loop."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str | BaseException | None] = asyncio.Queue()

    def publish(item: str | BaseException | None) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:  # pragma: no cover - the request loop is already gone
            pass

    def pump() -> None:
        try:
            for item in iterator:
                publish(item)
        except BaseException as error:  # surfaced to the consumer below
            publish(error)
        finally:
            publish(None)

    threading.Thread(target=pump, name="mandala-chat-pump", daemon=True).start()

    while True:
        item = await queue.get()
        if item is None:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


def _persist_reply(
    session_id: str,
    text: str,
    latency_ms: float,
    engine: ModelRuntime,
    loaded: LoadedModel,
) -> chat_store.ChatMessage | None:
    """Write the streamed text, including when the client already disconnected.

    Deliberately synchronous: this runs from a ``finally`` block, where awaiting
    ``to_thread`` can be cancelled again. A single row insert is fast enough.
    """
    if not text.strip():
        return None
    try:
        tokens = engine.count_tokens(loaded, text)
    except Exception:  # pragma: no cover - a tokenizer that cannot encode
        tokens = None
    try:
        return chat_store.append_message(
            DB_PATH,
            session_id,
            "assistant",
            text,
            token_count=tokens,
            latency_ms=latency_ms,
        )
    except Exception:  # pragma: no cover - the database refused the write
        return None


async def _reply_events(
    session_id: str,
    engine: ModelRuntime,
    loaded: LoadedModel,
    request: GenerationRequest,
    stop: threading.Event,
    built: PromptBuild,
    regenerated: bool,
    user_id: str,
    kernel_run_id: str | None,
) -> AsyncIterator[str]:
    _ACTIVE_STREAMS[session_id] = stop
    try:
        yield _sse(
            "meta",
            {
                "session_id": session_id,
                "model_id": loaded.target.model_id,
                "display_name": loaded.target.display_name,
                "adapter": loaded.adapter,
                "device": loaded.device,
                "max_new_tokens": request.max_new_tokens,
                "temperature": request.temperature,
                "top_p": request.top_p,
                "prompt_tokens": built.prompt_tokens,
                "dropped_messages": built.dropped_messages,
                "truncated_chars": built.truncated_chars,
                "regenerated": regenerated,
                "kernel_run_id": kernel_run_id,
            },
        )

        chunks: list[str] = []
        started = time.perf_counter()
        failure_text: str | None = None
        latency_ms = 0.0
        reply: chat_store.ChatMessage | None = None

        try:
            async for delta in _iterate_in_thread(
                engine.generate_stream(loaded, request, stop)
            ):
                chunks.append(delta)
                yield _sse("token", {"text": delta})
        except Exception as failure:  # engine failure, or a handle unloaded mid-turn
            failure_text = str(failure) or failure.__class__.__name__
        finally:
            # CancelledError and GeneratorExit are BaseExceptions: they land here
            # too, which is what keeps a disconnected client's text.
            stop.set()
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            reply = _persist_reply(
                session_id, "".join(chunks), latency_ms, engine, loaded
            )

        tokens = reply.token_count if reply is not None else None
        task_history.record_task(
            DB_PATH,
            task_history.CHAT_REPLY,
            user_id=user_id,
            status="FAILED" if failure_text is not None else "SUCCESS",
            input_source=session_id,
            output_artifact=(
                failure_text
                if failure_text is not None
                else "".join(chunks)[:280]
            ),
            execution_mode=task_history.execution_mode_for(loaded.device),
            execution_time_ms=latency_ms,
            telemetry={
                "model_id": loaded.target.model_id,
                "model": loaded.target.display_name,
                "adapter": loaded.adapter,
                "generated_tokens": tokens,
                "latency_ms": latency_ms,
                "prompt_tokens": built.prompt_tokens,
                "dropped_messages": built.dropped_messages,
                "truncated_chars": built.truncated_chars,
                "regenerated": regenerated,
                "kernel_run_id": kernel_run_id,
                "stopped": stop.is_set(),
            },
        )

        if failure_text is not None:
            yield _sse(
                "error",
                {
                    "detail": failure_text,
                    "message_id": reply.id if reply is not None else None,
                },
            )
            return

        yield _sse(
            "stats",
            {
                "generated_tokens": tokens,
                "latency_ms": latency_ms,
                "tokens_per_second": (
                    round(tokens / (latency_ms / 1000), 2)
                    if tokens and latency_ms > 0
                    else None
                ),
                "stopped": stop.is_set(),
            },
        )
        yield _sse(
            "done",
            {
                "message_id": reply.id if reply is not None else None,
                "session_id": session_id,
                "regenerated": regenerated,
            },
        )
    finally:
        _ACTIVE_STREAMS.pop(session_id, None)


@router.post(
    "/sessions",
    response_model=chat_store.ChatSession,
    status_code=status.HTTP_201_CREATED,
)
async def create_session(
    payload: CreateSessionRequest,
    current_user: str = Depends(get_current_user),
) -> chat_store.ChatSession:
    """Open a thread for a model that is already loaded."""
    record = await asyncio.to_thread(_require_ready_model, payload.model_id)
    return await asyncio.to_thread(
        chat_store.create_session,
        DB_PATH,
        record.id,
        payload.title,
        payload.system_prompt,
        user_id=current_user,
        max_new_tokens=payload.max_new_tokens,
        temperature=payload.temperature,
        top_p=payload.top_p,
    )


@router.get("/sessions", response_model=list[chat_store.ChatSession])
async def list_sessions(
    model_id: str | None = None,
    current_user: str = Depends(get_current_user),
) -> list[chat_store.ChatSession]:
    """The caller's threads, newest first, optionally for one model."""
    return await asyncio.to_thread(
        chat_store.list_sessions, DB_PATH, current_user, model_id=model_id
    )


@router.patch("/{session_id}", response_model=chat_store.ChatSession)
async def update_session(
    session_id: str,
    payload: UpdateSessionRequest,
    current_user: str = Depends(get_current_user),
) -> chat_store.ChatSession:
    """Retitle a thread or change its system prompt / sampling defaults."""
    await asyncio.to_thread(_load_session, session_id, current_user)
    fields = payload.model_dump(exclude_unset=True)
    updated = await asyncio.to_thread(
        chat_store.update_session, DB_PATH, session_id, fields
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found."
        )
    return updated


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    current_user: str = Depends(get_current_user),
) -> None:
    """Delete the thread and its messages."""
    await asyncio.to_thread(_load_session, session_id, current_user)
    deleted = await asyncio.to_thread(chat_store.delete_session, DB_PATH, session_id)
    if not deleted:  # pragma: no cover - the lookup above already found it
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found."
        )


@router.get("/{session_id}/messages", response_model=list[chat_store.ChatMessage])
async def read_messages(
    session_id: str,
    current_user: str = Depends(get_current_user),
) -> list[chat_store.ChatMessage]:
    """The persisted thread, in insertion order."""
    await asyncio.to_thread(_load_session, session_id, current_user)
    return await asyncio.to_thread(chat_store.list_messages, DB_PATH, session_id)


@router.post("/{session_id}/stop")
async def stop_reply(
    session_id: str,
    current_user: str = Depends(get_current_user),
) -> dict[str, bool]:
    """Ask the in-flight reply to stop at its next generated token."""
    await asyncio.to_thread(_load_session, session_id, current_user)
    return {"stopped": request_stop(session_id)}


@router.post("/{session_id}/stream")
async def stream_reply(
    session_id: str,
    payload: StreamRequest,
    current_user: str = Depends(get_current_user),
) -> StreamingResponse:
    """Stream one assistant reply as Server-Sent Events."""
    session = await asyncio.to_thread(_load_session, session_id, current_user)
    if not session.model_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This chat session is not bound to a model.",
        )

    record = await asyncio.to_thread(_require_ready_model, session.model_id)
    resident = resident_engine(record.id)
    if resident is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"{record.display_name} has no resident handle; load it again.",
        )
    engine, loaded = resident

    history = await asyncio.to_thread(chat_store.list_messages, DB_PATH, session_id)

    regenerated = False
    user_turn: str | None = payload.message
    if payload.regenerate:
        if not history or history[-1].role != "assistant":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="There is no assistant reply to regenerate.",
            )
        removed = await asyncio.to_thread(
            chat_store.delete_trailing_assistant, DB_PATH, session_id
        )
        if not removed:  # pragma: no cover - the check above already saw it
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="There is no assistant reply to regenerate.",
            )
        history = history[:-1]
        regenerated = True
        user_turn = None

    context = None
    if payload.kernel_run_id:
        run = await asyncio.to_thread(
            task_history.get_task, DB_PATH, payload.kernel_run_id, user_id=current_user
        )
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Kernel run not found.",
            )
        context = kernel_runs.render_kernel_run(run)

    messages = build_chat_messages(session, history, user_turn, context=context)
    max_new_tokens, temperature, top_p = _resolve_sampling(session, payload)

    try:
        built = await asyncio.to_thread(
            engine.build_chat_prompt,
            loaded,
            messages,
            max_new_tokens=max_new_tokens,
        )
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"The prompt could not be built: {error}",
        ) from error

    request = GenerationRequest(
        prompt=built.text,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    # Persist the user turn before any tokens exist, so it survives a failure.
    # On regenerate the turn is already in the thread.
    if user_turn is not None:
        await asyncio.to_thread(
            chat_store.append_message, DB_PATH, session_id, "user", user_turn
        )

    return StreamingResponse(
        _reply_events(
            session_id,
            engine,
            loaded,
            request,
            threading.Event(),
            built,
            regenerated,
            current_user,
            payload.kernel_run_id,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
