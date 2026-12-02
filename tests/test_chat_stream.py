from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import chat_store
from backend.database import initialize_database
from backend.inference.base import (
    GenerationRequest,
    LoadedModel,
    LoadTarget,
    ModelRuntime,
    RuntimeGenerationError,
)
from backend.routers import chat as chat_routes
from backend.security import get_current_user

MODEL_ID = "model-1"


class FakeRuntime(ModelRuntime):
    engine = "transformers"

    def __init__(self, chunks=("Hello", " world"), fail_after: int | None = None) -> None:
        self.chunks = chunks
        self.fail_after = fail_after
        self.requests: list[GenerationRequest] = []
        self.stopped = False

    def load(self, target: LoadTarget) -> LoadedModel:  # pragma: no cover - unused
        raise NotImplementedError

    def unload(self, loaded: LoadedModel) -> None:  # pragma: no cover - unused
        pass

    def generate_stream(self, loaded, request, stop=None):
        self.requests.append(request)
        for index, chunk in enumerate(self.chunks):
            if self.fail_after is not None and index == self.fail_after:
                raise RuntimeGenerationError("engine exploded")
            yield chunk
        if stop is not None:
            self.stopped = stop.is_set()

    def count_tokens(self, loaded, text):
        return len(text.split())


def _target() -> LoadTarget:
    return LoadTarget(
        model_id=MODEL_ID,
        display_name="Tiny",
        source_kind="local_path",
        source_ref="tiny-llm",
        engine="transformers",
        dtype="bfloat16",
        quantization="none",
        context_length=2048,
        params_billions=None,
        architecture="LlamaForCausalLM",
    )


def _insert_model(db_path: Path, state: str = "ready") -> str:
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO models (id, display_name, source_kind, source_ref, engine, state)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (MODEL_ID, "Tiny", "local_path", "tiny-llm", "transformers", state),
        )
        connection.commit()
    return MODEL_ID


@pytest.fixture()
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "mandala.db"
    initialize_database(str(db_path))
    monkeypatch.setattr(chat_routes, "DB_PATH", str(db_path))

    engine = FakeRuntime()
    loaded = LoadedModel(
        target=_target(), adapter="transformers", device="cuda:0", handle=object()
    )
    resident = {"value": (engine, loaded)}

    monkeypatch.setattr(
        chat_routes, "resident_engine", lambda _model_id: resident["value"]
    )

    app = FastAPI()
    app.include_router(chat_routes.router)
    app.dependency_overrides[get_current_user] = lambda: "admin"

    return SimpleNamespace(
        client=TestClient(app), db_path=db_path, engine=engine, resident=resident
    )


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


def _open_session(client: TestClient) -> str:
    response = client.post("/api/v1/chat/sessions", json={"model_id": MODEL_ID})
    assert response.status_code == 201
    return response.json()["id"]


def test_chat_routes_require_authentication(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "mandala.db"
    initialize_database(str(db_path))
    monkeypatch.setattr(chat_routes, "DB_PATH", str(db_path))

    app = FastAPI()
    app.include_router(chat_routes.router)
    client = TestClient(app)

    assert client.post("/api/v1/chat/sessions", json={"model_id": MODEL_ID}).status_code == 401
    assert client.get("/api/v1/chat/any/messages").status_code == 401
    assert client.post("/api/v1/chat/any/stream", json={"message": "hi"}).status_code == 401


def test_session_needs_a_registered_ready_model(api) -> None:
    client = api.client

    missing = client.post("/api/v1/chat/sessions", json={"model_id": "unknown"})
    assert missing.status_code == 404

    _insert_model(api.db_path, state="registered")
    not_ready = client.post("/api/v1/chat/sessions", json={"model_id": MODEL_ID})
    assert not_ready.status_code == 409
    assert "Load Tiny" in not_ready.json()["detail"]


def test_stream_emits_meta_token_stats_done_and_persists(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)

    with api.client.stream(
        "POST", f"/api/v1/chat/{session_id}/stream", json={"message": "hi"}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _events(response.iter_lines())

    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-2:] == ["stats", "done"]
    assert names.count("token") == 2
    assert "".join(data["text"] for name, data in events if name == "token") == "Hello world"

    meta = events[0][1]
    assert meta["model_id"] == MODEL_ID
    assert meta["display_name"] == "Tiny"
    stats = dict(events)["stats"]
    assert stats["generated_tokens"] == 2
    assert stats["tokens_per_second"] == round(2 / (stats["latency_ms"] / 1000), 2)
    assert dict(events)["done"]["message_id"]

    stored = chat_store.list_messages(str(api.db_path), session_id)
    assert [message.role for message in stored] == ["user", "assistant"]
    assert stored[0].content == "hi"
    assert stored[1].content == "Hello world"
    assert stored[1].token_count == 2
    assert api.engine.requests[0].prompt.endswith("user: hi")


def test_engine_failure_keeps_the_partial_reply(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)
    api.engine.fail_after = 1

    with api.client.stream(
        "POST", f"/api/v1/chat/{session_id}/stream", json={"message": "hi"}
    ) as response:
        assert response.status_code == 200
        events = _events(response.iter_lines())

    names = [name for name, _ in events]
    assert "token" in names
    assert names[-1] == "error"
    assert "stats" not in names
    assert "exploded" in dict(events)["error"]["detail"]

    stored = chat_store.list_messages(str(api.db_path), session_id)
    assert [message.role for message in stored] == ["user", "assistant"]
    assert stored[1].content == "Hello"


def test_disconnect_keeps_the_streamed_text(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)

    with api.client.stream(
        "POST", f"/api/v1/chat/{session_id}/stream", json={"message": "hi"}
    ) as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            if line.startswith("data: ") and "text" in line:
                break
        # Leaving the context closes the response before the stream finishes.

    stored = chat_store.list_messages(str(api.db_path), session_id)
    assert [message.role for message in stored] == ["user", "assistant"]
    assert stored[1].content


def test_stream_refuses_when_the_model_is_not_resident(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)
    api.resident["value"] = None

    response = api.client.post(
        f"/api/v1/chat/{session_id}/stream", json={"message": "hi"}
    )

    assert response.status_code == 409
    assert "resident handle" in response.json()["detail"]
    assert chat_store.list_messages(str(api.db_path), session_id) == []


def test_stream_refuses_after_the_model_is_unloaded(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)
    with sqlite3.connect(api.db_path) as connection:
        connection.execute("UPDATE models SET state = 'registered' WHERE id = ?", (MODEL_ID,))
        connection.commit()

    response = api.client.post(
        f"/api/v1/chat/{session_id}/stream", json={"message": "hi"}
    )

    assert response.status_code == 409
    assert "Load Tiny" in response.json()["detail"]


def test_unknown_session_is_not_found(api) -> None:
    _insert_model(api.db_path)

    assert api.client.get("/api/v1/chat/missing/messages").status_code == 404
    assert (
        api.client.post(
            "/api/v1/chat/missing/stream", json={"message": "hi"}
        ).status_code
        == 404
    )
