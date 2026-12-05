"""Copilot diagnosis, buffered and streamed.

``POST /api/v1/copilot/stream`` is the same answer as
``POST /api/v1/copilot/chat``, emitted as Server-Sent Events::

    meta -> partial* -> done

``meta`` names the runtime about to be asked (it makes no claim about who will
answer), ``partial`` carries only the diagnosis fields the model has produced so
far, and ``done`` carries the final validated diagnosis together with the
``source`` that actually answered. When the model fails, ``notice`` explains why
and the rule-engine diagnosis follows in ``done``, so the client never has to
guess who answered.

Both routes build their prompt here and call the same ``copilot_agent``, so the
streamed and buffered answers cannot drift apart.

Guardrails, all enforced before the model is asked:

* every route requires the session user, so one account cannot spend another's
  allowance;
* ``MANDALA_COPILOT_ALLOWED_MODELS`` (optional) refuses a configured model that
  is not on the list;
* ``MANDALA_COPILOT_DAILY_LIMIT`` bounds replies per account per day (0 = off).

Turns are persisted per account and replayed through ``GET /history``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend import config, copilot_store
from backend.copilot_agent import fallback_copilot_diagnosis
from backend.copilot_quota import consume
from backend.copilot_status import (
    configured_endpoint,
    configured_model,
    is_model_allowed,
)
from backend.security import DB_PATH, get_current_user

router = APIRouter(prefix="/api/v1/copilot", tags=["Copilot"])

SSE_HEADERS = {"Cache-Control": "no-cache, no-transform"}

# Set by main-api.py after the agent is constructed; tests replace it directly.
copilot_agent: Any | None = None


class CopilotChatRequest(BaseModel):
    message: str
    conversation_history: Optional[list] = []
    current_kernel_context: Optional[Dict[str, Any]] = None


def build_copilot_prompt(
    message: str,
    conversation_history: Optional[list],
    current_kernel_context: Optional[Dict[str, Any]],
) -> str:
    """Fold every declared request field into the single prompt the agent receives."""
    sections: list = []

    if current_kernel_context:
        sections.append(
            f"[Active kernel in GUI] {json.dumps(current_kernel_context, sort_keys=True, default=str)}"
        )

    for item in (conversation_history or [])[-6:]:
        if not isinstance(item, dict):
            continue
        content = item.get("content") or item.get("text")
        if content:
            sections.append(f"{item.get('role', 'user')}: {content}")

    sections.append(f"user: {message}")
    return "\n\n".join(sections)


def _guard_model_use(user: str) -> None:
    """Refuse a request that would spend the model outside its limits.

    The rule engine costs nothing, so these checks only apply when an agent
    exists — a missing agent already means the deterministic answer.
    """
    if copilot_agent is None:
        return

    model = configured_model()
    if not is_model_allowed(model):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"'{model}' is not in MANDALA_COPILOT_ALLOWED_MODELS. "
                "Change the allowlist or the configured model."
            ),
        )

    limit = config.copilot_daily_limit()
    if not consume(user, limit):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Daily Copilot limit reached ({limit} replies). "
                "Raise MANDALA_COPILOT_DAILY_LIMIT or continue tomorrow."
            ),
        )


async def _remember(
    user: str,
    role: str,
    content: str,
    diagnosis: Dict[str, Any] | None = None,
) -> None:
    """Record a turn without letting history trouble the answer."""
    try:
        await asyncio.to_thread(
            copilot_store.append_message, DB_PATH, user, role, content, diagnosis=diagnosis
        )
    except Exception:  # pragma: no cover - history is best effort
        pass


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def _diagnosis(output: Any) -> Dict[str, Any]:
    """The validated output as a plain object (Pydantic v2 and older agents)."""
    if hasattr(output, "model_dump"):
        return output.model_dump()
    if hasattr(output, "dict"):
        return output.dict()
    return {"summary": str(output)}


def _partial(output: Any) -> Dict[str, Any]:
    """Only the fields emitted so far; a half-built model is not a diagnosis."""
    if not hasattr(output, "model_dump"):
        return {}
    try:
        return output.model_dump(exclude_unset=True)
    except Exception:  # pragma: no cover - a partial that cannot be serialized
        return {}


def _rule_engine_payload(request: CopilotChatRequest) -> Dict[str, Any]:
    return {
        "source": "pydantic_ai_rule_engine",
        "diagnosis": fallback_copilot_diagnosis(
            request.message, request.current_kernel_context
        ),
    }


async def _diagnosis_events(
    request: CopilotChatRequest, user: str
) -> AsyncIterator[str]:
    prompt = build_copilot_prompt(
        request.message, request.conversation_history, request.current_kernel_context
    )
    yield _sse(
        "meta", {"model": configured_model(), "endpoint": configured_endpoint()}
    )

    payload: Dict[str, Any] | None = None
    agent = copilot_agent
    if agent is not None:
        try:
            async with agent.run_stream(prompt) as stream:
                seen: set[str] = set()
                async for partial in stream.stream_output():
                    fields = _partial(partial)
                    marker = json.dumps(fields, sort_keys=True)
                    if not fields or marker in seen:
                        continue
                    seen.add(marker)
                    yield _sse("partial", {"diagnosis": fields})
                output = await stream.get_output()
        except Exception as error:
            yield _sse(
                "notice",
                {
                    "detail": (
                        f"The local model did not answer ({error}). "
                        "Replying from the rule engine."
                    )
                },
            )
        else:
            payload = {"source": "pydantic_ai_ollama", "diagnosis": _diagnosis(output)}

    if payload is None:
        payload = _rule_engine_payload(request)

    await _remember(
        user,
        "assistant",
        str(payload["diagnosis"].get("summary", "")),
        diagnosis=payload,
    )
    yield _sse("done", payload)


@router.get("/history")
async def copilot_history(
    limit: int = Query(20, ge=1, le=200),
    current_user: str = Depends(get_current_user),
) -> dict[str, Any]:
    """This account's recent Copilot turns, oldest first."""
    messages = await asyncio.to_thread(
        copilot_store.list_messages, DB_PATH, current_user, limit=limit
    )
    return {"messages": messages}


@router.post("/chat")
async def copilot_chat(
    request: CopilotChatRequest,
    current_user: str = Depends(get_current_user),
):
    """The whole diagnosis at once, for callers that cannot read a stream."""
    _guard_model_use(current_user)
    await _remember(current_user, "user", request.message)

    agent = copilot_agent
    if agent is not None:
        prompt = build_copilot_prompt(
            request.message, request.conversation_history, request.current_kernel_context
        )
        try:
            result = await agent.run(prompt)
            # Pydantic AI V2 exposes ``output``; older releases used ``data``.
            output = getattr(result, "output", None)
            if output is None:
                output = result.data
            payload = {"source": "pydantic_ai_ollama", "diagnosis": _diagnosis(output)}
            await _remember(
                current_user,
                "assistant",
                str(payload["diagnosis"].get("summary", "")),
                diagnosis=payload,
            )
            return payload
        except Exception as error:
            # Fall back gracefully, but leave a trace of why the model was skipped.
            print(f"Copilot agent unavailable, using rule engine: {error}")

    payload = _rule_engine_payload(request)
    await _remember(
        current_user,
        "assistant",
        str(payload["diagnosis"].get("summary", "")),
        diagnosis=payload,
    )
    return payload


@router.post("/stream")
async def copilot_chat_stream(
    request: CopilotChatRequest,
    current_user: str = Depends(get_current_user),
) -> StreamingResponse:
    """The same diagnosis, painted as the model produces it."""
    _guard_model_use(current_user)
    await _remember(current_user, "user", request.message)
    return StreamingResponse(
        _diagnosis_events(request, current_user),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
