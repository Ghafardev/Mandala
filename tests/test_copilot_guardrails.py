from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.copilot_agent import KernelOptimizationResult
from backend.copilot_quota import reset as reset_quota
from backend.database import initialize_database
from backend.routers import copilot as copilot_routes
from backend.security import get_current_user


class StubAgent:
    """Answers immediately; the stream is not used by these tests."""

    def __init__(self) -> None:
        self.calls = 0

    async def run(self, prompt: str):
        self.calls += 1
        return SimpleNamespace(
            output=KernelOptimizationResult.model_construct(
                summary="Use 128x128 tiles with four stages"
            )
        )


@pytest.fixture()
def api(tmp_path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "copilot-guardrails.db"
    initialize_database(str(db_path))
    monkeypatch.setattr(copilot_routes, "DB_PATH", str(db_path))
    monkeypatch.setattr(copilot_routes, "copilot_agent", None)
    monkeypatch.delenv("MANDALA_COPILOT_DAILY_LIMIT", raising=False)
    monkeypatch.delenv("MANDALA_COPILOT_ALLOWED_MODELS", raising=False)
    reset_quota()

    current = {"user": "admin"}
    app = FastAPI()
    app.include_router(copilot_routes.router)
    app.dependency_overrides[get_current_user] = lambda: current["user"]

    with TestClient(app) as client:
        yield SimpleNamespace(client=client, current=current)
    reset_quota()


def _chat(api, message: str = "how should I tune BLOCK_SIZE?"):
    return api.client.post("/api/v1/copilot/chat", json={"message": message})


def test_daily_limit_refuses_the_next_model_reply(api, monkeypatch) -> None:
    # Given: a one-reply daily allowance and a working agent.
    monkeypatch.setenv("MANDALA_COPILOT_DAILY_LIMIT", "1")
    monkeypatch.setattr(copilot_routes, "copilot_agent", StubAgent())

    assert _chat(api).status_code == 200

    # Then: the next reply is refused before the model is asked.
    refused = _chat(api)
    assert refused.status_code == 429
    assert "Daily Copilot limit" in refused.json()["detail"]


def test_rule_engine_replies_are_not_counted(api, monkeypatch) -> None:
    # Given: a one-reply allowance and no agent, so nothing is spent.
    monkeypatch.setenv("MANDALA_COPILOT_DAILY_LIMIT", "1")

    assert _chat(api).status_code == 200
    assert _chat(api).status_code == 200


def test_a_model_outside_the_allowlist_is_refused(api, monkeypatch) -> None:
    # Given: an allowlist that excludes the configured model.
    monkeypatch.setenv("MANDALA_COPILOT_ALLOWED_MODELS", "some-other-model:7b")
    monkeypatch.setattr(copilot_routes, "copilot_agent", StubAgent())

    response = _chat(api)

    assert response.status_code == 403
    assert "MANDALA_COPILOT_ALLOWED_MODELS" in response.json()["detail"]
    assert copilot_routes.copilot_agent.calls == 0

    # The rule engine needs no model, so it still answers.
    monkeypatch.setattr(copilot_routes, "copilot_agent", None)
    assert _chat(api).status_code == 200


def test_turns_are_stored_per_account_and_replayed(api) -> None:
    # Given: one exchange answered by the rule engine.
    assert _chat(api, "why is my kernel slow?").status_code == 200

    # Then: the account reads its own turns, oldest first, with their source.
    history = api.client.get("/api/v1/copilot/history").json()["messages"]
    assert [message["role"] for message in history] == ["user", "assistant"]
    assert history[0]["content"] == "why is my kernel slow?"
    assert history[1]["source"] == "pydantic_ai_rule_engine"
    # The replayed diagnosis is the model payload, not the stored envelope.
    assert history[1]["diagnosis"]["summary"] == history[1]["content"]
    assert history[1]["diagnosis"]["suggested_block_m"]

    # And another account sees nothing of it.
    api.current["user"] = "someone-else"
    assert api.client.get("/api/v1/copilot/history").json()["messages"] == []
