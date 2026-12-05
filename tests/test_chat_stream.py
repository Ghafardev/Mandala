from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import chat_store, kernel_runs
from backend.database import initialize_database
from backend.inference.base import (
    GenerationRequest,
    LoadedModel,
    LoadTarget,
    ModelRuntime,
    RuntimeGenerationError,
)
from backend.runtime import (
    CompileCompleted,
    CompileRunRequest,
    ComputeBackend,
    ExecutionEnvironment,
    RuntimeCapability,
    RuntimeStatus,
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

    identity = {"user": "admin"}
    app = FastAPI()
    app.include_router(chat_routes.router)
    app.dependency_overrides[get_current_user] = lambda: identity["user"]

    return SimpleNamespace(
        client=TestClient(app),
        db_path=db_path,
        engine=engine,
        resident=resident,
        identity=identity,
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
    assert client.get("/api/v1/chat/sessions").status_code == 401
    assert client.get("/api/v1/chat/any/messages").status_code == 401
    assert client.patch("/api/v1/chat/any", json={"title": "x"}).status_code == 401
    assert client.delete("/api/v1/chat/any").status_code == 401
    assert client.post("/api/v1/chat/any/stop").status_code == 401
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


def test_prompt_uses_the_engine_chat_template(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)
    api.engine.render_chat = lambda _loaded, messages: "".join(
        f"<|{turn.role}|>{turn.content}" for turn in messages
    )

    api.client.post(
        f"/api/v1/chat/{session_id}/stream", json={"message": "hi"}
    )

    assert api.engine.requests[-1].prompt == "<|user|>hi"


def test_long_history_is_dropped_to_fit_the_context_window(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)
    for index in range(12):
        chat_store.append_message(
            str(api.db_path),
            session_id,
            "user",
            f"OLDEST{index} " + "word " * 40,
        )
        chat_store.append_message(
            str(api.db_path), session_id, "assistant", "reply " * 40
        )

    # A 256-token window with the default 256-token reply leaves ~128 tokens of
    # prompt, far less than the 24 stored turns.
    api.engine.context_length = lambda _loaded: 256

    with api.client.stream(
        "POST", f"/api/v1/chat/{session_id}/stream", json={"message": "hi"}
    ) as response:
        events = _events(response.iter_lines())

    meta = events[0][1]
    assert meta["dropped_messages"] > 0
    prompt = api.engine.requests[-1].prompt
    assert "OLDEST0" not in prompt
    assert prompt.endswith("user: hi")


def test_an_oversized_turn_is_trimmed_not_sent_whole(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)
    api.engine.context_length = lambda _loaded: 200

    with api.client.stream(
        "POST",
        f"/api/v1/chat/{session_id}/stream",
        json={"message": "MARKER " + "word " * 400},
    ) as response:
        events = _events(response.iter_lines())

    meta = events[0][1]
    assert meta["truncated_chars"] > 0
    assert len(api.engine.requests[-1].prompt.split()) < 200


def test_sessions_are_listed_patched_and_deleted(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)

    listed = api.client.get("/api/v1/chat/sessions", params={"model_id": MODEL_ID})
    assert listed.status_code == 200
    assert [session["id"] for session in listed.json()] == [session_id]
    assert listed.json()[0]["message_count"] == 0
    assert listed.json()[0]["user_id"] == "admin"

    patched = api.client.patch(
        f"/api/v1/chat/{session_id}",
        json={"title": "Kernel notes", "temperature": 0.1, "max_new_tokens": 64},
    )
    assert patched.status_code == 200
    assert patched.json()["title"] == "Kernel notes"
    assert patched.json()["temperature"] == 0.1
    assert patched.json()["max_new_tokens"] == 64

    assert api.client.delete(f"/api/v1/chat/{session_id}").status_code == 204
    assert (
        api.client.get(f"/api/v1/chat/{session_id}/messages").status_code == 404
    )
    assert api.client.get("/api/v1/chat/sessions").json() == []
    assert chat_store.list_messages(str(api.db_path), session_id) == []


def test_another_account_cannot_reach_the_thread(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)

    api.identity["user"] = "intruder"

    assert api.client.get("/api/v1/chat/sessions").json() == []
    assert api.client.get(f"/api/v1/chat/{session_id}/messages").status_code == 404
    assert (
        api.client.post(
            f"/api/v1/chat/{session_id}/stream", json={"message": "hi"}
        ).status_code
        == 404
    )
    assert (
        api.client.patch(
            f"/api/v1/chat/{session_id}", json={"title": "mine now"}
        ).status_code
        == 404
    )
    assert api.client.delete(f"/api/v1/chat/{session_id}").status_code == 404
    assert api.client.post(f"/api/v1/chat/{session_id}/stop").status_code == 404


def test_sampling_comes_from_the_session_and_the_turn_can_override_it(api) -> None:
    _insert_model(api.db_path)
    created = api.client.post(
        "/api/v1/chat/sessions",
        json={
            "model_id": MODEL_ID,
            "max_new_tokens": 64,
            "temperature": 0.2,
            "top_p": 0.5,
        },
    )
    assert created.status_code == 201
    session_id = created.json()["id"]

    api.client.post(
        f"/api/v1/chat/{session_id}/stream", json={"message": "hi"}
    )
    stored = api.engine.requests[-1]
    assert (stored.max_new_tokens, stored.temperature, stored.top_p) == (64, 0.2, 0.5)

    api.client.post(
        f"/api/v1/chat/{session_id}/stream",
        json={"message": "again", "temperature": 1.1, "max_new_tokens": 8},
    )
    overridden = api.engine.requests[-1]
    assert (overridden.max_new_tokens, overridden.temperature, overridden.top_p) == (
        8,
        1.1,
        0.5,
    )


def test_regenerate_replaces_the_last_reply(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)
    api.client.post(
        f"/api/v1/chat/{session_id}/stream", json={"message": "hi"}
    )

    with api.client.stream(
        "POST",
        f"/api/v1/chat/{session_id}/stream",
        json={"regenerate": True},
    ) as response:
        events = _events(response.iter_lines())

    assert events[0][1]["regenerated"] is True
    stored = chat_store.list_messages(str(api.db_path), session_id)
    assert [message.role for message in stored] == ["user", "assistant"]
    assert stored[0].content == "hi"
    assert stored[1].content == "Hello world"
    assert len(api.engine.requests) == 2
    assert api.engine.requests[-1].prompt.endswith("user: hi")


def test_regenerate_needs_an_assistant_reply(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)

    response = api.client.post(
        f"/api/v1/chat/{session_id}/stream", json={"regenerate": True}
    )

    assert response.status_code == 409
    assert "regenerate" in response.json()["detail"]


def _record_kernel_run(db_path: Path, user_id: str = "admin") -> str:
    capability = RuntimeCapability(
        status=RuntimeStatus.AVAILABLE,
        backend=ComputeBackend.ROCM,
        triton_available=True,
        execution_environment=ExecutionEnvironment.ROCM_LOCAL,
        device_name="AMD Radeon RX 7900 XTX",
        device_arch="gfx1100",
    )
    result = CompileCompleted(
        kernel_type="vector_add",
        capability=capability,
        elapsed_us=420.5,
        verified=True,
        max_absolute_error=1.2e-07,
    )
    request = CompileRunRequest(kernel_type="vector_add", vector_size=1_048_576)
    run_id = kernel_runs.record_kernel_run(
        str(db_path), user_id=user_id, request=request, result=result, telemetry=None
    )
    assert run_id
    return run_id


def test_kernel_run_context_reaches_the_prompt(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)
    run_id = _record_kernel_run(api.db_path)

    with api.client.stream(
        "POST",
        f"/api/v1/chat/{session_id}/stream",
        json={"message": "why is this slow?", "kernel_run_id": run_id},
    ) as response:
        events = _events(response.iter_lines())

    prompt = api.engine.requests[-1].prompt
    assert prompt.startswith("system: [Measured kernel run")
    assert "vector_size=1048576" in prompt
    assert "measured kernel latency: 0.420 ms" in prompt
    assert events[0][1]["kernel_run_id"] == run_id


def test_unknown_kernel_run_is_refused(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)

    response = api.client.post(
        f"/api/v1/chat/{session_id}/stream",
        json={"message": "hi", "kernel_run_id": "missing"},
    )

    assert response.status_code == 404
    assert "Kernel run" in response.json()["detail"]


def test_another_accounts_kernel_run_cannot_be_attached(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)
    run_id = _record_kernel_run(api.db_path, user_id="someone-else")

    response = api.client.post(
        f"/api/v1/chat/{session_id}/stream",
        json={"message": "hi", "kernel_run_id": run_id},
    )

    assert response.status_code == 404


def test_empty_message_is_refused_unless_regenerating(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)

    response = api.client.post(
        f"/api/v1/chat/{session_id}/stream", json={"message": "   "}
    )

    assert response.status_code == 422


def test_stop_reports_whether_a_reply_is_running(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)

    idle = api.client.post(f"/api/v1/chat/{session_id}/stop")
    assert idle.status_code == 200
    assert idle.json() == {"stopped": False}

    import threading

    event = threading.Event()
    chat_routes._ACTIVE_STREAMS[session_id] = event
    try:
        active = api.client.post(f"/api/v1/chat/{session_id}/stop")
        assert active.json() == {"stopped": True}
        assert event.is_set()
    finally:
        chat_routes._ACTIVE_STREAMS.pop(session_id, None)


def test_chat_turns_are_recorded_in_task_history(api) -> None:
    _insert_model(api.db_path)
    session_id = _open_session(api.client)

    api.client.post(
        f"/api/v1/chat/{session_id}/stream", json={"message": "hi"}
    )

    with sqlite3.connect(api.db_path) as connection:
        rows = connection.execute(
            "SELECT execution_mode, status, execution_time_ms "
            "FROM task_history WHERE task_type = 'CHAT_REPLY'"
        ).fetchall()

    assert len(rows) == 1
    mode, status, elapsed = rows[0]
    assert mode == "CUDA"
    assert status == "SUCCESS"
    assert elapsed is not None and elapsed >= 0
