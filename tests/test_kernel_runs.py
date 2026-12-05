from __future__ import annotations

from pathlib import Path

import pytest

from backend import kernel_runs, task_history
from backend.database import initialize_database
from backend.runtime import (
    CompileCompleted,
    CompileRunRequest,
    ComputeBackend,
    ExecutionEnvironment,
    RuntimeCapability,
    RuntimeStatus,
)

TELEMETRY = {
    "gpus": [
        {
            "name": "AMD Radeon RX 7900 XTX",
            "vram_used_gb": 12.3,
            "vram_total_gb": 24.0,
            "vram_percent": 51.2,
            "utilization_percent": 98,
            "temp_edge_c": 71,
            "power_watts": 210,
            "power_cap_watts": 250,
        }
    ]
}


def _capability() -> RuntimeCapability:
    return RuntimeCapability(
        status=RuntimeStatus.AVAILABLE,
        backend=ComputeBackend.ROCM,
        triton_available=True,
        execution_environment=ExecutionEnvironment.ROCM_LOCAL,
        device_name="AMD Radeon RX 7900 XTX",
        device_arch="gfx1100",
    )


def _result() -> CompileCompleted:
    return CompileCompleted(
        kernel_type="vector_add",
        capability=_capability(),
        elapsed_us=420.5,
        verified=True,
        max_absolute_error=1.2e-07,
    )


def _request() -> CompileRunRequest:
    return CompileRunRequest(
        kernel_type="vector_add", vector_size=1_048_576, target_arch="gfx1100"
    )


@pytest.fixture()
def db(tmp_path: Path) -> str:
    path = str(tmp_path / "mandala.db")
    initialize_database(path)
    return path


def test_recorded_run_is_readable_only_by_its_owner(db: str) -> None:
    run_id = kernel_runs.record_kernel_run(
        db, user_id="admin", request=_request(), result=_result(), telemetry=TELEMETRY
    )

    assert run_id
    row = task_history.get_task(db, run_id, user_id="admin")
    assert row is not None
    assert row["task_type"] == task_history.KERNEL_EXECUTION
    assert row["execution_mode"] == "ROCm"
    assert row["execution_time_ms"] == 0.42
    assert task_history.get_task(db, run_id, user_id="intruder") is None


def test_rendered_context_carries_only_measured_values(db: str) -> None:
    run_id = kernel_runs.record_kernel_run(
        db, user_id="admin", request=_request(), result=_result(), telemetry=TELEMETRY
    )
    row = task_history.get_task(db, run_id, user_id="admin")
    assert row is not None

    text = kernel_runs.render_kernel_run(row)

    assert "vector_add (vector_size=1048576)" in text
    assert "SUCCESS on rocm (AMD Radeon RX 7900 XTX)" in text
    assert "target arch: gfx1100" in text
    assert "measured kernel latency: 0.420 ms" in text
    assert "reference check: within tolerance (max absolute error 1.200e-07)" in text
    assert "temp_edge_c=71" in text
    assert "do not invent others" in text


def test_a_failed_reference_check_is_not_rendered_as_verified(db: str) -> None:
    result = CompileCompleted(
        kernel_type="vector_add",
        capability=_capability(),
        elapsed_us=900.0,
        verified=False,
        max_absolute_error=0.031,
    )
    run_id = kernel_runs.record_kernel_run(
        db, user_id="admin", request=_request(), result=result, telemetry=None
    )
    row = task_history.get_task(db, run_id, user_id="admin")
    assert row is not None

    text = kernel_runs.render_kernel_run(row)

    assert "outside tolerance" in text
    assert "within tolerance" not in text
    assert "GPU during the run" not in text


def test_telemetry_summary_skips_absent_sensors() -> None:
    assert kernel_runs.summarize_telemetry(None) is None
    assert kernel_runs.summarize_telemetry({"gpus": []}) is None
    assert kernel_runs.summarize_telemetry({}) is None
    assert kernel_runs.summarize_telemetry({"gpus": [{"name": "Card"}]}) == {
        "name": "Card"
    }


def test_task_list_includes_system_rows_and_hides_other_accounts(db: str) -> None:
    kernel_runs.record_kernel_run(
        db, user_id="admin", request=_request(), result=_result(), telemetry=None
    )
    kernel_runs.record_kernel_run(
        db, user_id="other", request=_request(), result=_result(), telemetry=None
    )
    task_history.record_task(
        db, task_history.MODEL_LOAD, output_artifact="Tiny", execution_mode="CUDA"
    )

    rows = task_history.list_tasks(db, "admin")

    assert {row["task_type"] for row in rows} == {
        task_history.KERNEL_EXECUTION,
        task_history.MODEL_LOAD,
    }
    assert all(row["user_id"] in (None, "admin") for row in rows)
