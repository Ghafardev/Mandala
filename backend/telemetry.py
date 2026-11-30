"""Telemetry normalization and truthful backend capability handling.

This module exists to provide a stable, testable interface for GPU telemetry and to
avoid presenting simulated values as real hardware data.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass(frozen=True)
class RocmSmiCommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


def _as_float(value: Any) -> float:
    """Coerce a hardware reading to float; missing, ``None`` or ``"N/A"`` read as 0.0."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


# Static product specifications keyed by a substring of the card name. These are
# *specs*, not measurements: the per-frame readings (utilization, VRAM, temps,
# power) still come only from the driver, and ``spec_source`` marks which rows
# borrowed static values.
_GPU_SPEC_TABLE: Dict[str, Dict[str, Any]] = {
    "mi300x": {
        "arch": "gfx942 (CDNA 3)",
        "compute_units": 304,
        "stream_processors": 19_456,
        "matrix_cores": "CDNA 3 Matrix Cores (MFMA)",
        "hbm_peak_bandwidth_tbs": 5.3,
    },
    "mi250x": {
        "arch": "gfx90a (CDNA 2)",
        "compute_units": 220,
        "stream_processors": 14_080,
        "matrix_cores": "CDNA 2 Matrix Cores (MFMA)",
        "hbm_peak_bandwidth_tbs": 3.2,
    },
    "mi210": {
        "arch": "gfx90a (CDNA 2)",
        "compute_units": 104,
        "stream_processors": 6_656,
        "matrix_cores": "CDNA 2 Matrix Cores (MFMA)",
        "hbm_peak_bandwidth_tbs": 1.6,
    },
    "7900 xtx": {
        "arch": "gfx1100 (RDNA 3)",
        "compute_units": 96,
        "stream_processors": 6_144,
        "matrix_cores": "RDNA 3 AI accelerators (WMMA)",
        "hbm_peak_bandwidth_tbs": 0.96,
    },
    "h100": {
        "arch": "sm90 (Hopper)",
        "compute_units": 132,
        "stream_processors": 16_896,
        "matrix_cores": "4th-gen Tensor Cores",
        "hbm_peak_bandwidth_tbs": 3.35,
    },
    "a100": {
        "arch": "sm80 (Ampere)",
        "compute_units": 108,
        "stream_processors": 6_912,
        "matrix_cores": "3rd-gen Tensor Cores",
        "hbm_peak_bandwidth_tbs": 2.0,
    },
    "rtx 4090": {
        "arch": "sm89 (Ada Lovelace)",
        "compute_units": 128,
        "stream_processors": 16_384,
        "matrix_cores": "4th-gen Tensor Cores",
        "hbm_peak_bandwidth_tbs": 1.01,
    },
    "t4": {
        "arch": "sm75 (Turing)",
        "compute_units": 40,
        "stream_processors": 2_560,
        "matrix_cores": "Turing Tensor Cores",
        "hbm_peak_bandwidth_tbs": 0.32,
    },
}


_GPU_SPEC_PATTERNS = [
    (re.compile(rf"\b{re.escape(key)}\b", re.IGNORECASE), spec)
    for key, spec in _GPU_SPEC_TABLE.items()
]


def _gpu_specs(name: str) -> Optional[Dict[str, Any]]:
    """Match whole model tokens, so e.g. a T400 cannot borrow the T4 spec."""
    for pattern, spec in _GPU_SPEC_PATTERNS:
        if pattern.search(name):
            return spec
    return None


def _build_gpu_record(
    *,
    card_id: str,
    name: str,
    gpu_utilization: float,
    vram_used_bytes: float,
    vram_total_bytes: float,
    temp_edge_c: float = 0.0,
    temp_junction_c: float = 0.0,
    temp_hbm_c: float = 0.0,
    power_watts: float = 0.0,
    power_cap_watts: float = 0.0,
    memory_bandwidth_util: float = 0.0,
) -> Dict[str, Any]:
    """Build one ``gpus[]`` entry; shared so every vendor emits the same shape."""
    vram_total_gb = vram_total_bytes / (1024 ** 3)
    vram_used_gb = vram_used_bytes / (1024 ** 3)
    vram_percent = (vram_used_gb / vram_total_gb * 100.0) if vram_total_gb > 0 else 0.0
    spec = _gpu_specs(name)

    return {
        "id": str(card_id),
        "name": name,
        "arch": spec["arch"] if spec else "",
        "compute_units": spec["compute_units"] if spec else 0,
        "stream_processors": spec["stream_processors"] if spec else 0,
        "matrix_cores": spec["matrix_cores"] if spec else "",
        "vram_used_gb": round(vram_used_gb, 2),
        "vram_total_gb": round(vram_total_gb, 2),
        "vram_percent": round(vram_percent, 1),
        "gpu_utilization": round(gpu_utilization, 1),
        "memory_bandwidth_util": round(memory_bandwidth_util, 1),
        "hbm_peak_bandwidth_tbs": spec["hbm_peak_bandwidth_tbs"] if spec else 0.0,
        "temp_edge_c": round(temp_edge_c, 1),
        "temp_junction_c": round(temp_junction_c, 1),
        "temp_hbm_c": round(temp_hbm_c, 1),
        "power_watts": round(power_watts, 1),
        "power_cap_watts": round(power_cap_watts, 1),
        "fan_speed_rpm": 0,
        "pcie_link": "",
        "infinity_fabric_bandwidth_gbps": 0.0,
        "status": "available",
        "hsa_node": "",
        "spec_source": "product_spec" if spec else None,
    }


def normalize_rocm_smi_json(raw_json: str, timestamp: Optional[float] = None) -> Dict[str, Any]:
    """Normalize raw rocm-smi JSON into the frontend-facing telemetry shape."""
    parsed: Any
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"rocm-smi-invalid-json: {exc}") from exc

    cards: List[Dict[str, Any]] = []
    if isinstance(parsed, dict):
        for card_key, card_data in parsed.items():
            if not isinstance(card_data, dict):
                continue
            cards.append(
                _build_gpu_record(
                    card_id=card_key,
                    name=str(card_data.get("Card series") or card_key),
                    gpu_utilization=_as_float(card_data.get("GPU use (%)")),
                    vram_used_bytes=_as_float(card_data.get("VRAM Total Used Memory (B)")),
                    vram_total_bytes=_as_float(card_data.get("VRAM Total Memory (B)")),
                    temp_edge_c=_as_float(card_data.get("Temperature (Sensor edge) (C)")),
                    temp_junction_c=_as_float(
                        card_data.get("Temperature (Sensor junction) (C)")
                    ),
                    temp_hbm_c=_as_float(card_data.get("Temperature (Sensor memory) (C)")),
                    power_watts=_as_float(card_data.get("Average Graphics Package Power (W)")),
                    power_cap_watts=_as_float(
                        card_data.get("Max Graphics Package Power (W)")
                    ),
                )
            )

    payload = {
        "detected": bool(cards),
        "is_emulated": False,
        "driver": "ROCm SMI",
        "timestamp": timestamp if timestamp is not None else time.time(),
        "gpus": cards,
    }
    if cards:
        payload["status"] = "available"
    else:
        payload["status"] = "unavailable"
    return payload


def normalize_nvml_devices(
    devices: Optional[List[Dict[str, Any]]], timestamp: Optional[float] = None
) -> Dict[str, Any]:
    """Normalize pynvml device readings into the same shape as the ROCm normalizer.

    ``devices`` holds one plain dict per card (``index``, ``name``, ``gpu_utilization``,
    ``memory_utilization``, ``vram_used_bytes``, ``vram_total_bytes``, ``temp_edge_c``,
    ``power_watts``). Readings the driver refused to report may be ``None``.
    """
    cards: List[Dict[str, Any]] = []
    for position, device in enumerate(devices or []):
        card_id = device.get("index", position)
        cards.append(
            _build_gpu_record(
                card_id=f"card{card_id}",
                name=str(device.get("name") or f"NVIDIA GPU {card_id}"),
                gpu_utilization=_as_float(device.get("gpu_utilization")),
                vram_used_bytes=_as_float(device.get("vram_used_bytes")),
                vram_total_bytes=_as_float(device.get("vram_total_bytes")),
                temp_edge_c=_as_float(device.get("temp_edge_c")),
                temp_junction_c=_as_float(device.get("temp_junction_c")),
                power_watts=_as_float(device.get("power_watts")),
                power_cap_watts=_as_float(device.get("power_cap_watts")),
                memory_bandwidth_util=_as_float(device.get("memory_utilization")),
            )
        )

    return {
        "detected": bool(cards),
        "is_emulated": False,
        "driver": "CUDA NVML",
        "timestamp": timestamp if timestamp is not None else time.time(),
        "gpus": cards,
        "status": "available" if cards else "unavailable",
    }


class TelemetryProvider:
    """Synchronous provider that reads real telemetry when available."""

    def __init__(
        self,
        rocm_smi: Optional[Any] = None,
        cuda_reader: Optional[Callable[[], Any]] = None,
        timestamp_provider: Optional[Callable[[], float]] = None,
    ) -> None:
        self.rocm_smi = rocm_smi or _default_rocm_smi()
        self.cuda_reader = cuda_reader
        self.timestamp_provider = timestamp_provider or time.time

    def sample(self) -> Dict[str, Any]:
        """Return a truthful telemetry payload or an explicit unavailable state."""
        diagnostics: List[str] = []

        try:
            command_result = self.rocm_smi.run()
        except FileNotFoundError:
            command_result = None
        except Exception as exc:  # pragma: no cover - defensive fallback
            command_result = None
            diagnostics.append(f"rocm-smi-failure: {exc}")

        if command_result is not None:
            if command_result.returncode == 0 and command_result.stdout.strip():
                try:
                    payload = normalize_rocm_smi_json(command_result.stdout, timestamp=self.timestamp_provider())
                    return {
                        **payload,
                        "status": "available" if payload.get("gpus") else "unavailable",
                        "diagnostics": diagnostics,
                    }
                except ValueError as exc:
                    diagnostics.append(f"rocm-smi-invalid-json")
                    diagnostics.append(str(exc))
            elif command_result.stderr.strip():
                diagnostics.append(command_result.stderr.strip())

        if self.cuda_reader is not None:
            try:
                cuda_data = self.cuda_reader()
                if cuda_data is not None:
                    return {
                        "detected": True,
                        "is_emulated": False,
                        "driver": "CUDA",
                        "timestamp": self.timestamp_provider(),
                        "gpus": cuda_data,
                        "status": "available",
                        "diagnostics": diagnostics,
                    }
            except Exception as exc:  # pragma: no cover - defensive fallback
                diagnostics.append(f"cuda-reader-failure: {exc}")

        return {
            "detected": False,
            "is_emulated": False,
            "driver": "unavailable",
            "timestamp": self.timestamp_provider(),
            "gpus": [],
            "status": "unavailable",
            "diagnostics": diagnostics,
        }


class _DefaultRocmSmi:
    def run(self) -> RocmSmiCommandResult:
        result = subprocess.run(
            ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--showtemp", "--json"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        return RocmSmiCommandResult(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)


def _default_rocm_smi() -> _DefaultRocmSmi:
    return _DefaultRocmSmi()


def parse_rocm_smi() -> Dict[str, Any]:
    """Compatibility wrapper for the older project API."""
    provider = TelemetryProvider()
    return provider.sample()
