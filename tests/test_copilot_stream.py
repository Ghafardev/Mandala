from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.copilot_agent import KernelOptimizationResult
from backend.copilot_quota import reset as reset_quota
from backend.database import initialize_database
from backend.routers import copilot as copilot_routes
from backend.security import get_current_user

FINAL = KernelOptimizationResult(
    summary="Tuned for MI300X Wave64",
    suggested_block_m=128,
    suggested_block_n=128,
    suggested_block_k=64,
    suggested_warps=8,
    suggested_stages=2,
    root_cause_diagnosis=None,
    repaired_kernel_code=None,
)


class FakeStream:
    """The slice of ``AgentStream`` the route uses."""

    def __init__(self, partials=(), output=None, fail_on_enter=None, fail_after=None):
        self.partials = list(partials)
        self.output = output
        self.fail_on_enter = fail_on_enter
        self.fail_after = fail_after

    async def __aenter__(self):
        if self.fail_on_enter:
            raise RuntimeError(self.fail_on_enter)
        return self

    async def __aexit__(self, *_):
        return False

    async def stream_output(self):
        for index, partial in enumerate(self.partials):
            if self.fail_after is not None and index == self.fail_after:
                raise RuntimeError("the model dropped the connection")
            yield partial

    async def get_output(self):
        return self.output


class FakeAgent:
    def __init__(self, stream=None, output=None):
        self.stream = stream
        self.output = output
        self.prompts: list[str] = []

    def run_stream(self, prompt):
        self.prompts.append(prompt)
        return self.stream

    async def run(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(output=self.output)


def _events(lines) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    current = "message"
    for line in lines:
        if not line:
            continue
        if line.startswith("event: "):
            current = line[len("event: ") :]
        elif line.startswith("data: "):
            events.append((current, json.loads(line[len("data: ") :])))
    return events


@pytest.fixture()
def api(monkeypatch: pytest.MonkeyPatch, tmp_path):
    db_path = tmp_path / "copilot.db"
    initialize_database(str(db_path))
    monkeypatch.setattr(copilot_routes, "DB_PATH", str(db_path))
    reset_quota()

    app = FastAPI()
    app.include_router(copilot_routes.router)
    # These tests exercise the agent contract, not the session machinery.
    app.dependency_overrides[get_current_user] = lambda: "admin"

    def use(agent):
        monkeypatch.setattr(copilot_routes, "copilot_agent", agent)

    return SimpleNamespace(client=TestClient(app), use=use)


def _post(api, payload=None):
    with api.client.stream(
        "POST",
        "/api/v1/copilot/stream",
        json=payload or {"message": "how should I tune BLOCK_SIZE?"},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        return _events(response.iter_lines())


def test_stream_paints_the_summary_before_the_rest(api) -> None:
    partials = [
        KernelOptimizationResult.model_construct(summary="Tuned for MI300X"),
        FINAL,
    ]
    agent = FakeAgent(
        stream=FakeStream(partials=partials, output=FINAL), output=FINAL
    )
    api.use(agent)

    events = _post(api)

    assert [name for name, _ in events] == ["meta", "partial", "partial", "done"]
    # A partial carries only what the model has emitted, never filled-in defaults.
    assert events[1][1]["diagnosis"] == {"summary": "Tuned for MI300X"}
    assert events[3][1]["source"] == "pydantic_ai_ollama"
    assert events[3][1]["diagnosis"]["suggested_block_m"] == 128
    assert len(agent.prompts) == 1 and agent.prompts[0].endswith(
        "user: how should I tune BLOCK_SIZE?"
    )


def test_identical_partials_are_sent_once(api) -> None:
    agent = FakeAgent(
        stream=FakeStream(partials=[FINAL, FINAL, FINAL], output=FINAL), output=FINAL
    )
    api.use(agent)

    names = [name for name, _ in _post(api)]

    assert names == ["meta", "partial", "done"]


def test_meta_does_not_claim_who_will_answer(api) -> None:
    api.use(FakeAgent(stream=FakeStream(partials=[FINAL], output=FINAL), output=FINAL))

    meta = _post(api)[0][1]

    assert "source" not in meta
    assert meta["model"]
    assert meta["endpoint"]


def test_model_failure_falls_back_to_the_rule_engine(api) -> None:
    api.use(FakeAgent(stream=FakeStream(fail_on_enter="connect refused")))

    events = _post(api)

    assert [name for name, _ in events] == ["meta", "notice", "done"]
    assert "did not answer" in events[1][1]["detail"]
    assert events[2][1]["source"] == "pydantic_ai_rule_engine"
    assert events[2][1]["diagnosis"]["summary"]


def test_failure_after_the_first_partial_still_answers(api) -> None:
    api.use(
        FakeAgent(
            stream=FakeStream(
                partials=[FINAL, FINAL], output=FINAL, fail_after=1
            )
        )
    )

    names = [name for name, _ in _post(api)]

    assert names == ["meta", "partial", "notice", "done"]


def test_without_an_agent_the_rule_engine_answers_immediately(api) -> None:
    api.use(None)

    events = _post(api)

    assert [name for name, _ in events] == ["meta", "done"]
    assert events[1][1]["source"] == "pydantic_ai_rule_engine"


def test_prompt_carries_the_kernel_context(api) -> None:
    agent = FakeAgent(stream=FakeStream(partials=[FINAL], output=FINAL), output=FINAL)
    api.use(agent)

    _post(
        api,
        {
            "message": "why is it slow?",
            "conversation_history": [{"role": "assistant", "content": "earlier"}],
            "current_kernel_context": {"vram_percent": 97.5},
        },
    )

    prompt = agent.prompts[0]
    assert "[Active kernel in GUI]" in prompt
    assert "assistant: earlier" in prompt


def test_chat_route_keeps_the_buffered_contract(api) -> None:
    api.use(FakeAgent(output=FINAL))

    response = api.client.post(
        "/api/v1/copilot/chat", json={"message": "tune block size"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "pydantic_ai_ollama"
    assert body["diagnosis"]["suggested_warps"] == 8


def test_chat_route_falls_back_when_the_model_fails(api) -> None:
    class Broken:
        async def run(self, _prompt):
            raise RuntimeError("ollama is down")

    api.use(Broken())

    body = api.client.post(
        "/api/v1/copilot/chat", json={"message": "tune block size"}
    ).json()

    assert body["source"] == "pydantic_ai_rule_engine"
    assert body["diagnosis"]["summary"]
