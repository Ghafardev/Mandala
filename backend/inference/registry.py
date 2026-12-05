"""In-process resident-model manager, driven by the SQLite registry.

The database records lifecycle state; this module owns the engine handles.
``load_model`` moves ``registered -> loading -> ready`` and ``unload_model``
moves ``ready -> unloading -> registered``, so the API never reports a state the
process cannot back with a live handle.

Single process only: the handles live in this process while lifecycle state lives
in SQLite. Run uvicorn with one worker; a second worker would treat the first
worker's ``ready`` rows as stale and would enforce ``max_loaded_models`` only
against its own handles.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from typing import Literal

from pydantic import BaseModel

from backend import config, model_registry, task_history
from backend.model_registry import ModelRecord

from .base import (
    LoadTarget,
    LoadedModel,
    ModelRuntime,
    RuntimeAdmissionError,
    RuntimeBusyError,
    RuntimeLoadError,
    RuntimeUnavailableError,
)
from .llama_cpp_engine import LlamaCppEngine
from .transformers_engine import TransformersEngine
from .vram import AdmissionDecision, check_admission

ModelState = Literal["registered", "loading", "ready", "unloading", "error"]


class ModelRuntimeInfo(BaseModel):
    """What the API may report about a model's resident state."""

    model_id: str
    display_name: str
    state: ModelState
    engine: str
    adapter: str | None = None
    device: str | None = None
    vram_used_gb: float | None = None
    loaded_at: str | None = None
    last_error: str | None = None


_ADAPTERS: dict[str, ModelRuntime] = {
    "transformers": TransformersEngine(),
    "llama_cpp": LlamaCppEngine(),
}


def target_from_record(record: ModelRecord) -> LoadTarget:
    """Copy the registry facts into the adapter's load target."""
    quantization = record.quantization or "none"
    if record.engine != "transformers":
        # GGUF quantization belongs to the file, not to a transformers load plan.
        quantization = "none"
    return LoadTarget(
        model_id=record.id,
        display_name=record.display_name,
        source_kind=record.source_kind,
        source_ref=record.source_ref,
        engine=record.engine,
        dtype=record.torch_dtype or "bfloat16",
        quantization=quantization,
        context_length=record.context_length,
        params_billions=record.params_billions,
        architecture=record.architecture,
    )


def _info(handle: LoadedModel, state: ModelState = "ready") -> ModelRuntimeInfo:
    return ModelRuntimeInfo(
        model_id=handle.target.model_id,
        display_name=handle.target.display_name,
        state=state,
        engine=handle.target.engine,
        adapter=handle.adapter,
        device=handle.device,
        vram_used_gb=(
            round(handle.vram_bytes / 1e9, 3) if handle.vram_bytes else None
        ),
        loaded_at=handle.loaded_at,
    )


def _record_info(record: ModelRecord) -> ModelRuntimeInfo:
    return ModelRuntimeInfo(
        model_id=record.id,
        display_name=record.display_name,
        state=record.state,
        engine=record.engine,
        last_error=record.last_error,
    )


def _record_load_failure(
    db_path: str, record: ModelRecord, message: str, started: float
) -> None:
    """One FAILED MODEL_LOAD row; history never raises into the load path."""
    task_history.record_task(
        db_path,
        task_history.MODEL_LOAD,
        status="FAILED",
        input_source=f"{record.source_kind}:{record.source_ref}",
        output_artifact=message,
        execution_mode=task_history.execution_mode_for(None),
        execution_time_ms=round((time.perf_counter() - started) * 1000, 2),
        telemetry={"model_id": record.id, "engine": record.engine},
    )


def _summary_for(handle: LoadedModel) -> dict[str, object]:
    return {
        "model_id": handle.target.model_id,
        "display_name": handle.target.display_name,
        "engine": handle.target.engine,
        "adapter": handle.adapter,
        "device": handle.device,
        "vram_used_gb": (
            round(handle.vram_bytes / 1e9, 3) if handle.vram_bytes else None
        ),
        "loaded_at": handle.loaded_at,
    }


class ModelRuntimeManager:
    """Owns the loaded handles for one process and their registry transitions."""

    def __init__(
        self,
        adapters: Mapping[str, ModelRuntime] | None = None,
        admission: Callable[[ModelRecord], AdmissionDecision] = check_admission,
    ) -> None:
        self._adapters = adapters
        self._admission = admission
        self._lock = threading.Lock()
        self._loaded: dict[str, LoadedModel] = {}
        # Lock-free snapshot for ``/health``: reading it must never queue behind
        # an adapter.load() that can take minutes.
        self._summary: dict[str, object] | None = None

    def _adapter_for(self, engine: str) -> ModelRuntime:
        adapters = self._adapters if self._adapters is not None else _ADAPTERS
        adapter = adapters.get(engine)
        if adapter is None:
            raise RuntimeUnavailableError(
                f"No runtime adapter exists for engine {engine!r}."
            )
        return adapter

    def _refresh_summary(self) -> None:
        """Rebuild the health snapshot; callers must hold ``self._lock``."""
        handle = next(iter(self._loaded.values()), None)
        self._summary = _summary_for(handle) if handle is not None else None

    def is_resident(self, model_id: str) -> bool:
        """Whether this process holds a handle, including a failed unload.

        A plain membership check, so it stays answerable while ``load`` holds the
        lifecycle lock. Used by DELETE to avoid dropping a row whose VRAM is
        still held in ``error`` state.
        """
        return model_id in self._loaded

    def load(self, db_path: str, model_id: str) -> ModelRuntimeInfo:
        """Load a registered model, refusing honestly when this host cannot."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeBusyError("Another model load or unload is in progress.")
        try:
            record = model_registry.get_model(db_path, model_id)
            if record is None:
                raise KeyError(model_id)

            existing = self._loaded.get(model_id)
            if existing is not None:
                return _info(existing)

            if record.state in {"loading", "unloading"}:
                raise RuntimeBusyError(f"Model is already {record.state}.")

            if record.state == "ready":
                # A row from a previous process claims a handle this one lacks.
                record = model_registry.set_model_state(
                    db_path, model_id, "registered"
                )

            limit = model_registry.max_loaded_models(db_path)
            if len(self._loaded) >= limit:
                resident = ", ".join(
                    handle.target.display_name for handle in self._loaded.values()
                )
                raise RuntimeBusyError(
                    f"{limit} model(s) are already resident ({resident}); unload one first."
                )

            adapter = self._adapter_for(record.engine)

            decision = self._admission(record)
            if decision.status != "admitted":
                raise RuntimeAdmissionError(decision.reason or "Load was refused.")

            model_registry.set_model_state(db_path, model_id, "loading")
            started = time.perf_counter()
            try:
                handle = self._load_adapter(adapter, record, db_path)
            except Exception as error:
                message = (
                    str(error)
                    if isinstance(error, RuntimeLoadError)
                    else f"Load failed: {error}"
                )
                model_registry.set_model_state(
                    db_path, model_id, "error", last_error=message
                )
                _record_load_failure(db_path, record, message, started)
                if isinstance(error, RuntimeLoadError):
                    raise
                raise RuntimeLoadError(message) from error

            try:
                model_registry.set_model_state(db_path, model_id, "ready")
            except Exception as error:
                # The weights are loaded but the registry cannot record it. Free
                # the handle instead of reporting a resident model the database
                # disagrees with.
                try:
                    adapter.unload(handle)
                except Exception:  # pragma: no cover - best-effort cleanup
                    pass
                try:
                    model_registry.set_model_state(
                        db_path,
                        model_id,
                        "error",
                        last_error=f"Registry write failed after load: {error}",
                    )
                except Exception:  # pragma: no cover - the database is already failing
                    pass
                raise RuntimeLoadError(
                    f"Model loaded but the registry write failed: {error}"
                ) from error

            self._loaded[model_id] = handle
            self._refresh_summary()
            task_history.record_task(
                db_path,
                task_history.MODEL_LOAD,
                input_source=f"{record.source_kind}:{record.source_ref}",
                output_artifact=handle.target.display_name,
                execution_mode=task_history.execution_mode_for(handle.device),
                execution_time_ms=round((time.perf_counter() - started) * 1000, 2),
                telemetry={
                    "model_id": model_id,
                    "engine": record.engine,
                    "adapter": handle.adapter,
                    "device": handle.device,
                    "vram_gb": (
                        round(handle.vram_bytes / 1e9, 3) if handle.vram_bytes else None
                    ),
                },
            )
            return _info(handle)
        finally:
            self._lock.release()

    def _load_adapter(
        self, adapter: ModelRuntime, record: ModelRecord, db_path: str
    ) -> LoadedModel:
        """Run ``adapter.load`` with a deadline, discarding a late arrival.

        A hung load used to hold the lifecycle lock and the only resident slot
        forever. It cannot be interrupted from Python, so the deadline reports
        the failure, marks the row ``error`` and releases the slot; if the load
        does finish later, its handle is unloaded instead of leaking VRAM that
        the registry never recorded.
        """
        timeout = config.model_load_timeout_seconds()
        outcome: dict[str, object] = {}

        def attempt() -> None:
            try:
                outcome["handle"] = adapter.load(target_from_record(record))
            except BaseException as error:  # reported to the waiter below
                outcome["error"] = error

        worker = threading.Thread(
            target=attempt, name="mandala-model-load", daemon=True
        )
        worker.start()
        worker.join(timeout=timeout)

        if worker.is_alive():
            message = (
                f"Loading {record.display_name} did not finish within "
                f"{timeout:.0f}s; it was abandoned and the model marked error."
            )
            model_registry.set_model_state(
                db_path, record.id, "error", last_error=message
            )

            def discard() -> None:
                worker.join()
                late = outcome.get("handle")
                if late is None:
                    return
                try:
                    adapter.unload(late)  # type: ignore[arg-type]
                except Exception:  # pragma: no cover - best-effort cleanup
                    pass

            threading.Thread(
                target=discard, name="mandala-model-load-discard", daemon=True
            ).start()
            raise RuntimeLoadError(message)

        error = outcome.get("error")
        if isinstance(error, RuntimeLoadError):
            raise error
        if isinstance(error, BaseException):
            raise RuntimeLoadError(f"Load failed: {error}") from error

        handle = outcome.get("handle")
        if not isinstance(handle, LoadedModel):  # pragma: no cover - adapters obey the contract
            raise RuntimeLoadError(
                f"{record.display_name} loaded without a usable handle."
            )
        return handle

    def unload(self, db_path: str, model_id: str) -> ModelRuntimeInfo:
        """Release the resident handle and return the model to ``registered``."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeBusyError("Another model load or unload is in progress.")
        try:
            record = model_registry.get_model(db_path, model_id)
            if record is None:
                raise KeyError(model_id)

            handle = self._loaded.get(model_id)
            if handle is None:
                if record.state == "ready":
                    # Stale row from a previous process: nothing to release.
                    return _record_info(
                        model_registry.set_model_state(
                            db_path, model_id, "registered"
                        )
                    )
                raise RuntimeBusyError("Model is not loaded.")

            adapter = self._adapter_for(handle.target.engine)
            model_registry.set_model_state(db_path, model_id, "unloading")
            try:
                adapter.unload(handle)
            except Exception as error:
                message = f"Unload failed: {error}"
                model_registry.set_model_state(
                    db_path, model_id, "error", last_error=message
                )
                raise RuntimeLoadError(message) from error

            del self._loaded[model_id]
            self._refresh_summary()
            task_history.record_task(
                db_path,
                task_history.MODEL_UNLOAD,
                input_source=handle.target.source_ref,
                output_artifact=handle.target.display_name,
                execution_mode=task_history.execution_mode_for(handle.device),
                telemetry={"model_id": model_id, "engine": handle.target.engine},
            )
            return _record_info(
                model_registry.set_model_state(db_path, model_id, "registered")
            )
        finally:
            self._lock.release()

    def resident(self, model_id: str) -> tuple[ModelRuntime, LoadedModel] | None:
        """The adapter and live handle serving *model_id*, or ``None``.

        A plain dictionary read, so a stream can look up its engine without
        queueing behind the lifecycle lock.
        """
        handle = self._loaded.get(model_id)
        if handle is None or handle.handle is None:
            return None
        return self._adapter_for(handle.target.engine), handle

    def summary(self) -> dict[str, object] | None:
        """The resident model for ``/health.loaded_model``; ``None`` when idle.

        Reads the snapshot without taking the lifecycle lock, so a health probe
        is answered even while a load is in progress; the snapshot is replaced
        atomically after each completed transition.
        """
        return self._summary


manager = ModelRuntimeManager()


def load_model(db_path: str, model_id: str) -> ModelRuntimeInfo:
    return manager.load(db_path, model_id)


def is_model_resident(model_id: str) -> bool:
    return manager.is_resident(model_id)


def unload_model(db_path: str, model_id: str) -> ModelRuntimeInfo:
    return manager.unload(db_path, model_id)


def loaded_model_summary() -> dict[str, object] | None:
    return manager.summary()


def resident_engine(model_id: str) -> tuple[ModelRuntime, LoadedModel] | None:
    return manager.resident(model_id)
