"""Chat over the resident model handle.

One streaming route, ``POST /api/v1/chat/{session_id}/stream``, answers with
Server-Sent Events in a fixed order::

    meta -> token* -> stats -> done

``error`` replaces ``stats``/``done`` when the engine fails mid-stream. The user
message is written before generation starts, and the assistant text is written
from a ``finally`` block, so a client disconnect keeps the partial reply instead
of losing it.

Generation is a blocking engine iterator, so it runs in a worker thread and its
deltas are relayed onto the event loop through a queue.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Iterator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend import chat_store, model_registry
from backend.inference.base import GenerationRequest, LoadedModel, ModelRuntime
from backend.inference.registry import resident_engine
from backend.security import DB_PATH, get_current_user

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])

HISTORY_MESSAGES = 20
SSE_HEADERS = {"Cache-Control": "no-cache, no-transform"}


class CreateSessionRequest(BaseModel):
    """Bind a new chat thread to a loaded model."""

    model_id: str
    title: str | None = Field(default=None, max_length=200)
    system_prompt: str | None = Field(default=None, max_length=8000)


class StreamRequest(BaseModel):
    """One user turn. Sampling stays on the server's defaults."""

    message: str = Field(min_length=1, max_length=32000)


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


def build_prompt(
    session: chat_store.ChatSession,
    history: list[chat_store.ChatMessage],
    message: str,
) -> str:
    """Role-labelled transcript; the engine-specific chat template is not applied."""
    sections: list[str] = []
    if session.system_prompt:
        sections.append(f"system: {session.system_prompt}")
    for item in history[-HISTORY_MESSAGES:]:
        sections.append(f"{item.role}: {item.content}")
    sections.append(f"user: {message}")
    return "\n\n".join(sections)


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
) -> AsyncIterator[str]:
    yield _sse(
        "meta",
        {
            "session_id": session_id,
            "model_id": loaded.target.model_id,
            "display_name": loaded.target.display_name,
            "adapter": loaded.adapter,
            "device": loaded.device,
        },
    )

    chunks: list[str] = []
    stop = threading.Event()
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
        reply = _persist_reply(session_id, "".join(chunks), latency_ms, engine, loaded)

    if failure_text is not None:
        yield _sse(
            "error",
            {
                "detail": failure_text,
                "message_id": reply.id if reply is not None else None,
            },
        )
        return

    tokens = reply.token_count if reply is not None else None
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
        },
    )
    yield _sse(
        "done",
        {
            "message_id": reply.id if reply is not None else None,
            "session_id": session_id,
        },
    )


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
    )


@router.get("/{session_id}/messages", response_model=list[chat_store.ChatMessage])
async def read_messages(
    session_id: str,
    current_user: str = Depends(get_current_user),
) -> list[chat_store.ChatMessage]:
    """The persisted thread, in insertion order."""
    session = await asyncio.to_thread(chat_store.get_session, DB_PATH, session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found."
        )
    return await asyncio.to_thread(chat_store.list_messages, DB_PATH, session_id)


@router.post("/{session_id}/stream")
async def stream_reply(
    session_id: str,
    payload: StreamRequest,
    current_user: str = Depends(get_current_user),
) -> StreamingResponse:
    """Stream one assistant reply as Server-Sent Events."""
    session = await asyncio.to_thread(chat_store.get_session, DB_PATH, session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found."
        )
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
    request = GenerationRequest(prompt=build_prompt(session, history, payload.message))

    # Persist the user turn before any tokens exist, so it survives a failure.
    await asyncio.to_thread(
        chat_store.append_message, DB_PATH, session_id, "user", payload.message
    )

    return StreamingResponse(
        _reply_events(session_id, engine, loaded, request),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
