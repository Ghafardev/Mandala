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
streamed and buffered answers cannot drift apart. Per-user quota, a model
allowlist and persisted Copilot threads are not implemented yet.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, Dict, Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend.copilot_agent import fallback_copilot_diagnosis
from backend.copilot_status import configured_endpoint, configured_model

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


async def _diagnosis_events(request: CopilotChatRequest) -> AsyncIterator[str]:
    prompt = build_copilot_prompt(
        request.message, request.conversation_history, request.current_kernel_context
    )
    yield _sse(
        "meta", {"model": configured_model(), "endpoint": configured_endpoint()}
    )

    agent = copilot_agent
    if agent is not None:
        try:
            async with agent.run_stream(prompt) as stream:
                seen: set[str] = set()
                async for partial in stream.stream_output():
                    payload = _partial(partial)
                    marker = json.dumps(payload, sort_keys=True)
                    if not payload or marker in seen:
                        continue
                    seen.add(marker)
                    yield _sse("partial", {"diagnosis": payload})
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
            yield _sse(
                "done", {"source": "pydantic_ai_ollama", "diagnosis": _diagnosis(output)}
            )
            return

    yield _sse(
        "done",
        {
            "source": "pydantic_ai_rule_engine",
            "diagnosis": fallback_copilot_diagnosis(
                request.message, request.current_kernel_context
            ),
        },
    )


@router.post("/chat")
async def copilot_chat(request: CopilotChatRequest):
    """The whole diagnosis at once, for callers that cannot read a stream."""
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
            return {"source": "pydantic_ai_ollama", "diagnosis": _diagnosis(output)}
        except Exception as error:
            # Fall back gracefully, but leave a trace of why the model was skipped.
            print(f"Copilot agent unavailable, using rule engine: {error}")

    return {
        "source": "pydantic_ai_rule_engine",
        "diagnosis": fallback_copilot_diagnosis(
            request.message, request.current_kernel_context
        ),
    }


@router.post("/stream")
async def copilot_chat_stream(request: CopilotChatRequest) -> StreamingResponse:
    """The same diagnosis, painted as the model produces it."""
    return StreamingResponse(
        _diagnosis_events(request),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
