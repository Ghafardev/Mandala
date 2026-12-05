from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import pytest

from backend import model_registry
from backend.database import initialize_database
from backend.inference import llama_cpp_engine, transformers_engine, vram
from backend.inference.base import (
    LoadTarget,
    LoadedModel,
    ModelRuntime,
    RuntimeAdmissionError,
    RuntimeBusyError,
    RuntimeLoadError,
    RuntimeUnavailableError,
)
from backend.inference.registry import ModelRuntimeManager
from backend.inference.vram import AdmissionDecision
from backend.model_registry import ModelRecord, ModelSource, RegisterRequest, RuntimePlan


def _make_model(models_dir: Path, name: str) -> None:
    directory = models_dir / name
    directory.mkdir()
    (directory / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "num_hidden_layers": 4,
                "hidden_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "max_position_embeddings": 2048,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (directory / "model.safetensors").write_bytes(b"\0" * 4096)


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setenv("MANDALA_MODELS_DIR", str(models))
    db_path = str(tmp_path / "mandala.db")
    initialize_database(db_path)
    return models, db_path


def _register(
    models: Path,
    db_path: str,
    name: str,
    engine: str = "transformers",
) -> ModelRecord:
    _make_model(models, name)
    return model_registry.create_model(
        db_path,
        RegisterRequest(
            source=ModelSource(kind="local_path", ref=name),
            display_name=name,
            plan=RuntimePlan(engine=engine),
        ),
    )


class FakeEngine(ModelRuntime):
    engine = "transformers"

    def __init__(self, fail_with: Exception | None = None) -> None:
        self.loaded: list[LoadTarget] = []
        self.unloaded = 0
        self.fail_with = fail_with

    def load(self, target: LoadTarget) -> LoadedModel:
        if self.fail_with is not None:
            raise self.fail_with
        self.loaded.append(target)
        return LoadedModel(
            target=target,
            adapter=self.engine,
            device="cuda:0",
            handle=object(),
            vram_bytes=2_000_000_000,
        )

    def unload(self, loaded: LoadedModel) -> None:
        self.unloaded += 1


def _admit(record: ModelRecord) -> AdmissionDecision:
    return AdmissionDecision("admitted", None, record.est_vram_gb, 80.0)


def _manager(
    engine: ModelRuntime,
    admission=_admit,
) -> ModelRuntimeManager:
    return ModelRuntimeManager(
        adapters={"transformers": engine, "vllm": engine},
        admission=admission,
    )


def test_load_transitions_registered_to_ready(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    engine = FakeEngine()
    manager = _manager(engine)

    info = manager.load(db_path, record.id)

    assert info.state == "ready"
    assert info.adapter == "transformers"
    assert info.device == "cuda:0"
    assert info.vram_used_gb == 2.0
    assert info.loaded_at
    assert engine.loaded[0].model_id == record.id

    stored = model_registry.get_model(db_path, record.id)
    assert stored is not None
    assert stored.state == "ready"
    assert stored.last_used_at is not None
    assert manager.summary() is not None
    assert manager.summary()["model_id"] == record.id


def test_load_is_idempotent_while_resident(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    engine = FakeEngine()
    manager = _manager(engine)

    manager.load(db_path, record.id)
    second = manager.load(db_path, record.id)

    assert second.state == "ready"
    assert len(engine.loaded) == 1


def test_unload_returns_model_to_registered(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    engine = FakeEngine()
    manager = _manager(engine)
    manager.load(db_path, record.id)

    info = manager.unload(db_path, record.id)

    assert info.state == "registered"
    assert info.adapter is None
    assert engine.unloaded == 1
    assert manager.summary() is None
    stored = model_registry.get_model(db_path, record.id)
    assert stored is not None
    assert stored.state == "registered"
    assert stored.last_error is None


def test_second_model_is_refused_while_one_is_resident(workspace) -> None:
    models, db_path = workspace
    first = _register(models, db_path, "tiny-a")
    second = _register(models, db_path, "tiny-b")
    manager = _manager(FakeEngine())

    manager.load(db_path, first.id)

    with pytest.raises(RuntimeBusyError, match="unload one first"):
        manager.load(db_path, second.id)

    stored = model_registry.get_model(db_path, second.id)
    assert stored is not None
    assert stored.state == "registered"


def test_admission_refusal_leaves_model_registered(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    engine = FakeEngine()

    def refuse(_record: ModelRecord) -> AdmissionDecision:
        return AdmissionDecision("unavailable", "No CUDA or ROCm GPU is available.", 8.0, None)

    manager = _manager(engine, admission=refuse)

    with pytest.raises(RuntimeAdmissionError, match="No CUDA"):
        manager.load(db_path, record.id)

    assert engine.loaded == []
    stored = model_registry.get_model(db_path, record.id)
    assert stored is not None
    assert stored.state == "registered"


def test_adapter_failure_is_recorded_as_error(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    manager = _manager(FakeEngine(fail_with=RuntimeLoadError("weights missing")))

    with pytest.raises(RuntimeLoadError, match="weights missing"):
        manager.load(db_path, record.id)

    stored = model_registry.get_model(db_path, record.id)
    assert stored is not None
    assert stored.state == "error"
    assert stored.last_error is not None
    assert "weights missing" in stored.last_error
    assert manager.summary() is None


def test_summary_does_not_wait_for_an_in_flight_load(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    load_started = threading.Event()
    release_load = threading.Event()

    class SlowEngine(FakeEngine):
        def load(self, target: LoadTarget) -> LoadedModel:
            load_started.set()
            if not release_load.wait(timeout=5):
                raise RuntimeLoadError("test did not release the load")
            return super().load(target)

    manager = _manager(SlowEngine())
    worker = threading.Thread(target=manager.load, args=(db_path, record.id))
    worker.start()
    try:
        assert load_started.wait(timeout=5)
        observed: list[dict[str, object] | None] = []
        reader = threading.Thread(target=lambda: observed.append(manager.summary()))
        reader.start()
        reader.join(timeout=1.0)

        assert not reader.is_alive(), "summary() waited for the in-flight load"
        assert observed == [None]
    finally:
        release_load.set()
        worker.join(timeout=5)

    assert not worker.is_alive()
    assert manager.summary() is not None
    assert manager.summary()["model_id"] == record.id


def test_ready_write_failure_releases_the_loaded_handle(workspace, monkeypatch) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    engine = FakeEngine()
    manager = _manager(engine)
    original = model_registry.set_model_state

    def failing(db_path: str, model_id: str, state: str, *, last_error=None):
        if state == "ready":
            raise RuntimeError("database is locked")
        return original(db_path, model_id, state, last_error=last_error)

    monkeypatch.setattr(model_registry, "set_model_state", failing)

    with pytest.raises(RuntimeLoadError, match="registry write failed"):
        manager.load(db_path, record.id)

    assert engine.unloaded == 1
    assert manager.is_resident(record.id) is False
    stored = model_registry.get_model(db_path, record.id)
    assert stored is not None
    assert stored.state == "error"
    assert stored.last_error is not None
    assert "database is locked" in stored.last_error


def test_is_resident_tracks_the_lifecycle(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    manager = _manager(FakeEngine())

    assert manager.is_resident(record.id) is False
    manager.load(db_path, record.id)
    assert manager.is_resident(record.id) is True
    manager.unload(db_path, record.id)
    assert manager.is_resident(record.id) is False


def test_unload_refuses_a_model_that_is_not_loaded(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    manager = _manager(FakeEngine())

    with pytest.raises(RuntimeBusyError, match="not loaded"):
        manager.unload(db_path, record.id)


def test_stale_ready_row_is_reconciled_before_load(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    model_registry.set_model_state(db_path, record.id, "ready")
    engine = FakeEngine()
    manager = _manager(engine)

    info = manager.load(db_path, record.id)

    assert info.state == "ready"
    assert len(engine.loaded) == 1


def test_unknown_engine_is_unavailable(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm", engine="vllm")
    manager = ModelRuntimeManager(adapters={}, admission=_admit)

    with pytest.raises(RuntimeUnavailableError, match="vllm"):
        manager.load(db_path, record.id)

    stored = model_registry.get_model(db_path, record.id)
    assert stored is not None
    assert stored.state == "registered"


def test_a_load_that_exceeds_its_deadline_is_reported_and_released(
    workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    started = threading.Event()
    release = threading.Event()

    class HangingEngine(FakeEngine):
        def load(self, target: LoadTarget) -> LoadedModel:
            started.set()
            release.wait(timeout=5)
            return super().load(target)

    engine = HangingEngine()
    manager = _manager(engine)
    monkeypatch.setattr(
        "backend.inference.registry.config.model_load_timeout_seconds",
        lambda: 0.05,
    )

    with pytest.raises(RuntimeLoadError, match="did not finish"):
        manager.load(db_path, record.id)

    assert started.is_set()
    assert manager.is_resident(record.id) is False
    stored = model_registry.get_model(db_path, record.id)
    assert stored is not None
    assert stored.state == "error"
    assert "did not finish" in (stored.last_error or "")

    # The load cannot be interrupted, so the handle it produces is discarded
    # instead of holding VRAM the registry never recorded.
    release.set()
    deadline = threading.Event()
    for _ in range(100):
        if engine.unloaded:
            break
        deadline.wait(0.02)
    assert engine.unloaded == 1
    assert manager.is_resident(record.id) is False


def test_load_and_unload_are_written_to_task_history(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    manager = _manager(FakeEngine())

    manager.load(db_path, record.id)
    manager.unload(db_path, record.id)

    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            "SELECT task_type, status, execution_mode FROM task_history "
            "WHERE task_type IN ('MODEL_LOAD', 'MODEL_UNLOAD') ORDER BY created_at"
        ).fetchall()

    assert [row[0] for row in rows] == ["MODEL_LOAD", "MODEL_UNLOAD"]
    assert {row[1] for row in rows} == {"SUCCESS"}
    assert {row[2] for row in rows} == {"CUDA"}


def test_reset_transient_states_returns_models_to_registered(workspace) -> None:
    models, db_path = workspace
    record = _register(models, db_path, "tiny-llm")
    model_registry.set_model_state(db_path, record.id, "loading")

    assert model_registry.reset_transient_model_states(db_path) == 1

    stored = model_registry.get_model(db_path, record.id)
    assert stored is not None
    assert stored.state == "registered"


def test_max_loaded_models_reads_seeded_config(workspace) -> None:
    _models, db_path = workspace

    assert model_registry.max_loaded_models(db_path) == 1


def test_transformers_engine_reports_missing_pytorch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transformers_engine, "find_spec", lambda _name: None)

    reason = transformers_engine.TransformersEngine().unavailable_reason()

    assert reason is not None
    assert "pytorch" in reason.lower()


def test_llama_cpp_engine_reports_missing_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llama_cpp_engine, "find_spec", lambda _name: None)

    reason = llama_cpp_engine.LlamaCppEngine().unavailable_reason()

    assert reason is not None
    assert "llama-cpp-python" in reason


def _record(engine: str, est_vram_gb: float | None) -> ModelRecord:
    return ModelRecord(
        id="model-1",
        display_name="Test",
        source_kind="local_path",
        source_ref="/models/test",
        engine=engine,
        est_vram_gb=est_vram_gb,
        state="registered",
    )


def test_admission_refuses_transformers_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vram, "find_spec", lambda _name: None)

    decision = vram.check_admission(_record("transformers", 2.0))

    assert decision.status == "unavailable"


def test_admission_refuses_when_free_vram_is_short(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vram, "find_spec", lambda _name: object())
    monkeypatch.setattr(vram, "free_vram_gb", lambda: 1.0)

    decision = vram.check_admission(_record("transformers", 8.0))

    assert decision.status == "insufficient"
    assert decision.reason is not None
    assert "8.00" in decision.reason


def test_llama_cpp_admission_allows_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vram, "free_vram_gb", lambda: None)

    decision = vram.check_admission(_record("llama_cpp", 4.0))

    assert decision.status == "admitted"
