from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import task_history
from backend.database import initialize_database
from backend.runtime import (
    CompileCompleted,
    ComputeBackend,
    ExecutionEnvironment,
    RuntimeCapability,
    RuntimeStatus,
)
from backend.security import get_current_user

MAIN_API = Path(__file__).resolve().parent.parent / "main-api.py"


def _load_main_api() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mandala_main_api", MAIN_API)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _completed(kernel_type: str) -> CompileCompleted:
    capability = RuntimeCapability(
        status=RuntimeStatus.AVAILABLE,
        backend=ComputeBackend.ROCM,
        triton_available=True,
        execution_environment=ExecutionEnvironment.ROCM_LOCAL,
        device_name="AMD Radeon RX 7900 XTX",
        device_arch="gfx1100",
    )
    return CompileCompleted(
        kernel_type=kernel_type,
        capability=capability,
        elapsed_us=420.5,
        verified=True,
        max_absolute_error=1.2e-07,
    )


@pytest.fixture()
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = str(tmp_path / "mandala.db")
    initialize_database(db_path)
    module = _load_main_api()
    monkeypatch.setattr(module, "DB_PATH", db_path)
    # No GPU here: what the route owes us is validate -> record -> return the id.
    monkeypatch.setattr(
        module, "execute_compile_request", lambda request: _completed(request.kernel_type)
    )
    module.app.dependency_overrides[get_current_user] = lambda: "admin"
    return SimpleNamespace(client=TestClient(module.app), db_path=db_path, module=module)


def test_kernel_run_is_recorded_and_returns_its_id(api) -> None:
    response = api.client.post(
        "/api/v1/triton/compile-and-run",
        json={"kernel_type": "vector_add", "vector_size": 1024},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["run_id"]

    row = task_history.get_task(api.db_path, payload["run_id"], user_id="admin")
    assert row is not None
    assert row["task_type"] == task_history.KERNEL_EXECUTION
    assert row["execution_mode"] == "ROCm"
    assert payload["elapsed_us"] == 420.5


def test_kernel_run_requires_a_session(api) -> None:
    del api.module.app.dependency_overrides[get_current_user]

    response = api.client.post(
        "/api/v1/triton/compile-and-run",
        json={"kernel_type": "vector_add", "vector_size": 1024},
    )

    assert response.status_code == 401
