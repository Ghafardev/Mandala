"""Admission check run before a model is loaded.

The required figure comes from the registry's explainable VRAM estimate; the
available figure is read from the active GPU at load time. A CPU-only host is
refused for ``transformers`` instead of silently falling back to CPU, because
the registered plan promised GPU execution. ``llama_cpp`` is the explicit
CPU-capable engine choice and needs no VRAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from typing import Literal

from backend.model_registry import ModelRecord

# Leave room for the allocator, CUDA context and activation buffers.
_VRAM_HEADROOM = 0.9


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    status: Literal["admitted", "insufficient", "unavailable"]
    reason: str | None
    required_gb: float | None
    available_gb: float | None


def free_vram_gb() -> float | None:
    """Free memory on the active GPU, or ``None`` when no GPU is visible."""
    try:
        import torch
    except ModuleNotFoundError:
        return None

    try:
        if not torch.cuda.is_available():
            return None
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        return free_bytes / 1e9
    except Exception:  # pragma: no cover - driver-specific failures
        return None


def check_admission(record: ModelRecord) -> AdmissionDecision:
    """Decide whether *record* may be loaded on this host right now."""
    if record.engine == "llama_cpp":
        # CPU inference is an explicit engine choice, so no VRAM is required.
        return AdmissionDecision("admitted", None, 0.0, free_vram_gb())

    if find_spec("torch") is None:
        return AdmissionDecision(
            "unavailable",
            "PyTorch is not installed.",
            record.est_vram_gb,
            None,
        )

    available = free_vram_gb()
    if available is None:
        return AdmissionDecision(
            "unavailable",
            "No CUDA or ROCm GPU is available; transformers loads require one. "
            "Register the model with engine llama_cpp for CPU inference.",
            record.est_vram_gb,
            None,
        )

    if record.est_vram_gb is None:
        return AdmissionDecision(
            "insufficient",
            "The model has no VRAM estimate to admit against.",
            None,
            available,
        )

    required = float(record.est_vram_gb)
    if required > available * _VRAM_HEADROOM:
        return AdmissionDecision(
            "insufficient",
            f"Needs about {required:.2f} GB but only {available:.2f} GB of GPU memory is free.",
            required,
            available,
        )
    return AdmissionDecision("admitted", None, required, available)
