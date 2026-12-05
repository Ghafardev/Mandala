"""Kernel runs as measured facts, shared by the API and the chat prompt.

A run is recorded in ``task_history`` with only what the runtime measured: the
kernel shape, elapsed time, the reference comparison, the execution mode and the
GPU readings captured during the run. The chat path renders that row back into a
prompt, so a model answers from measurements instead of a client-supplied
description of them.
"""

from __future__ import annotations

import json
from typing import Any

from backend import task_history
from backend.runtime import CompileCompleted, CompileRunRequest

#: Telemetry keys worth carrying into a prompt, in the units the panel uses.
_GPU_FIELDS = (
    "name",
    "vram_used_gb",
    "vram_total_gb",
    "vram_percent",
    "utilization_percent",
    "temp_edge_c",
    "temp_junction_c",
    "power_watts",
    "power_cap_watts",
)


def _as_number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def summarize_telemetry(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """The first GPU's readings from one normalized telemetry frame."""
    if not payload:
        return None
    gpus = payload.get("gpus")
    if not isinstance(gpus, list) or not gpus or not isinstance(gpus[0], dict):
        return None
    gpu = gpus[0]
    summary = {
        key: gpu[key]
        for key in _GPU_FIELDS
        if isinstance(gpu.get(key), (str, int, float)) and not isinstance(gpu.get(key), bool)
    }
    return summary or None


def _shape(request: CompileRunRequest) -> str:
    if request.kernel_type == "vector_add":
        return f"vector_size={request.vector_size}"
    return f"M={request.M} N={request.N} K={request.K}"


def execution_mode(backend: str | None) -> str:
    """The table's documented modes, from the capability that ran the kernel."""
    value = (backend or "").lower()
    if value == "rocm":
        return "ROCm"
    if value == "cuda":
        return "CUDA"
    return "CPU-Fallback"


def record_kernel_run(
    db_path: str,
    *,
    user_id: str,
    request: CompileRunRequest,
    result: CompileCompleted,
    telemetry: dict[str, Any] | None,
) -> str | None:
    """Write the run and return its id, which the client sends back with a question."""
    capability = result.capability
    return task_history.record_task(
        db_path,
        task_history.KERNEL_EXECUTION,
        user_id=user_id,
        input_source=f"{request.kernel_type} {_shape(request)}",
        output_artifact=(
            f"verified={result.verified} "
            f"max_absolute_error={result.max_absolute_error:.6g}"
        ),
        execution_mode=execution_mode(capability.backend.value),
        execution_time_ms=round(result.elapsed_us / 1000, 3),
        telemetry={
            "kernel_type": str(request.kernel_type),
            "shape": _shape(request),
            "target_arch": request.target_arch,
            "elapsed_us": result.elapsed_us,
            "verified": result.verified,
            "max_absolute_error": result.max_absolute_error,
            "backend": capability.backend.value,
            "device": capability.device_name,
            "arch": capability.device_arch,
            "gpu": summarize_telemetry(telemetry),
        },
    )


def _telemetry(row: dict[str, Any]) -> dict[str, Any]:
    try:
        parsed = json.loads(row.get("telemetry_json") or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def render_kernel_run(row: dict[str, Any]) -> str:
    """A prompt block for one recorded run, with no value the row does not hold."""
    details = _telemetry(row)
    backend = details.get("backend")
    device = details.get("device")
    lines = [
        "[Measured kernel run, from Mandala's task history]",
        f"kernel: {details.get('kernel_type') or row.get('task_type')} ({details.get('shape') or 'size not recorded'})",
        f"status: {row.get('status')} on {backend or 'unknown backend'}"
        + (f" ({device})" if device else ""),
    ]
    if details.get("arch"):
        lines.append(f"target arch: {details['arch']}")
    elapsed = _as_number(row.get("execution_time_ms"))
    if elapsed is not None:
        lines.append(f"measured kernel latency: {elapsed:.3f} ms")
    verified = details.get("verified")
    if isinstance(verified, bool):
        error = _as_number(details.get("max_absolute_error"))
        lines.append(
            "reference check: "
            + ("within tolerance" if verified else "outside tolerance")
            + (f" (max absolute error {error:.3e})" if error is not None else "")
        )
    gpu = details.get("gpu")
    if isinstance(gpu, dict) and gpu:
        readings = ", ".join(f"{key}={value}" for key, value in gpu.items())
        lines.append(f"GPU during the run: {readings}")
    if row.get("output_artifact") and not isinstance(verified, bool):
        lines.append(f"result: {row['output_artifact']}")
    lines.append(
        "These are the only values measured for this run; do not invent others."
    )
    return "\n".join(lines)
