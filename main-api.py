"""
Mandala Backend API Engine (FastAPI)
Entry point for AMD ROCm & Triton LLM Studio backend.
Exposes WebSocket telemetry, dynamic Triton compilation, and AI Copilot endpoints.
"""
import asyncio
import json
import os
import platform
import subprocess
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional
from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError

from backend import config
from backend.kernel_runs import record_kernel_run
from backend.runtime import (
    CompileCompleted,
    CompileRejected,
    CompileRunRequest,
    RuntimeStatus,
    detect_execution_environment,
    detect_runtime_capability,
    execute_compile_request,
)
from backend.copilot_agent import create_pydantic_ai_agent
from backend.copilot_status import detect_copilot_runtime
from backend.telemetry_hub import TelemetryHub

from backend.routers import copilot as copilot_routes
from backend.routers.auth import router as auth_router
from backend.routers.chat import router as chat_router
from backend.routers.models import router as models_router
from backend.routers.task import task_router
from backend.database import initialize_database
from backend.inference.registry import loaded_model_summary
from backend.model_registry import reset_transient_model_states
from backend.security import (
    DB_PATH,
    get_current_user,
    reject_default_secret_in_secure_mode,
)
from backend.telemetry import normalize_nvml_devices, normalize_rocm_smi_json
from backend.telemetry_processes import ProcessAttributionCache


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Create the SQLite schema and start the single telemetry sampler."""
    # Refuse a Secure-cookie deployment signed with the shipped fallback key.
    reject_default_secret_in_secure_mode()
    await asyncio.to_thread(initialize_database)
    # No engine handles survive a restart, so clear any stale lifecycle state.
    await asyncio.to_thread(reset_transient_model_states, DB_PATH)
    await telemetry_hub.start()
    try:
        yield
    finally:
        await telemetry_hub.stop()


app = FastAPI(
    title="Mandala - AMD ROCm & Triton API Engine",
    description="Low-code API engine to compile Triton kernels and stream ROCm/CUDA hardware telemetry",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for the local Vite client. Credentialed requests (the session cookie)
# require an explicit origin; the wildcard "*" is rejected by browsers.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(task_router)
app.include_router(models_router)
app.include_router(chat_router)
app.include_router(copilot_routes.router)

# Initialize Pydantic AI agent if available
copilot_agent = create_pydantic_ai_agent()
copilot_routes.copilot_agent = copilot_agent


def get_cpu_telemetry() -> Dict[str, Any]:
    """Read system-wide CPU specifications and live status via psutil."""
    try:
        import psutil
    except ModuleNotFoundError:
        return {}

    per_core = [round(value, 1) for value in psutil.cpu_percent(interval=None, percpu=True)]
    frequency = psutil.cpu_freq()  # None where the platform has no frequency data
    load_average = (
        [round(value, 2) for value in psutil.getloadavg()]
        if hasattr(psutil, "getloadavg")
        else None  # Windows has no load average
    )

    return {
        "specs": {
            "cpu_model": platform.processor() or platform.uname().processor or "Unknown",
            "physical_cores": psutil.cpu_count(logical=False),
            "total_cores": psutil.cpu_count(logical=True),
            "frequency_mhz": round(frequency.current) if frequency else None,
        },
        "status": {
            "overall_utilization": round(sum(per_core) / len(per_core), 1) if per_core else 0.0,
            "per_core_utilization": per_core,
            "load_average": load_average,
        },
    }


def get_rocm_telemetry() -> Dict[str, Any]:
    """Read rocm-smi and normalize it into the frontend ``gpus[]`` contract."""
    result = subprocess.run(
        [
            "rocm-smi",
            "--showuse",
            "--showmeminfo",
            "vram",
            "--showtemp",
            "--showpower",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )

    return {
        **normalize_rocm_smi_json(result.stdout),
        "backend": "rocm",
        "vendor": "AMD",
    }


def get_cuda_telemetry() -> Dict[str, Any]:
    """Read NVML via pynvml and normalize it into the frontend ``gpus[]`` contract."""
    import pynvml

    pynvml.nvmlInit()

    try:
        devices = []

        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)

            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")

            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)

            # Sensors that are unsupported on some SKUs are simply left missing (0.0).
            try:
                temperature = pynvml.nvmlDeviceGetTemperature(
                    handle,
                    pynvml.NVML_TEMPERATURE_GPU,
                )
            except Exception:
                temperature = None

            try:
                power_watts = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            except Exception:
                power_watts = None

            # The enforced cap is the limit actually in effect (may be below the
            # card's maximum); NVML reports it in milliwatts.
            try:
                power_cap_watts = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0
            except Exception:
                power_cap_watts = None

            devices.append(
                {
                    "index": index,
                    "name": name,
                    "gpu_utilization": utilization.gpu,
                    "memory_utilization": utilization.memory,
                    "vram_used_bytes": memory.used,
                    "vram_total_bytes": memory.total,
                    "temp_edge_c": temperature,
                    "power_watts": power_watts,
                    "power_cap_watts": power_cap_watts,
                }
            )

        return {
            **normalize_nvml_devices(devices),
            "backend": "cuda",
            "vendor": "NVIDIA",
        }

    finally:
        pynvml.nvmlShutdown()

def get_gpu_telemetry_universal() -> Dict[str, Any]:
    # AMD ROCm
    try:
        return get_rocm_telemetry()
    except Exception as rocm_error:
        rocm_message = str(rocm_error)

    # NVIDIA CUDA
    try:
        return get_cuda_telemetry()
    except Exception as cuda_error:
        cuda_message = str(cuda_error)

    # CPU-only fallback: keep the frontend contract (``gpus`` is always a list).
    return {
        "backend": "none",
        "vendor": "unknown",
        "detected": False,
        "driver": "unavailable",
        "gpus": [],
        "status": "unavailable",
        "message": "GPU Backend isn't found",
        "errors": {
              "rocm": rocm_message,
              "cuda": cuda_message,
        },
    }

# Attribution costs a second vendor command and changes slowly, so it keeps its
# own cadence instead of stretching the ~1 Hz frame the sparklines assume.
process_attribution = ProcessAttributionCache(
    config.process_attribution_interval_seconds()
)


def sample_telemetry_frame() -> Dict[str, Any]:
    """Blocking hardware read, executed by the hub in a worker thread.

    GPU and CPU readings are taken on every frame; per-process attribution reuses
    the last known list between its own, slower refreshes, so neither the vendor
    queries nor their latency ever touch the event loop or the frame period.
    """
    return {
        **get_gpu_telemetry_universal(),
        "cpu": get_cpu_telemetry(),
        "processes": process_attribution.read(),
    }


telemetry_hub = TelemetryHub(
    sample_telemetry_frame,
    interval_seconds=config.telemetry_interval_seconds(),
)


def detect_compute_backend() -> str:
    capability = detect_runtime_capability()
    return capability.backend.value


@app.get("/api/v1/health")
async def health_check():
    capability = detect_runtime_capability()
    # Reuse the shared sampler frame instead of running rocm-smi on the request path.
    frame = telemetry_hub.latest
    if frame is None:
        frame = await telemetry_hub.sample_once()
    telemetry = frame.payload
    execution_environment = (
        capability.execution_environment.value
        if capability.execution_environment is not None
        else detect_execution_environment().value
    )

    return {
        "status": "online" if capability.status is RuntimeStatus.AVAILABLE else "degraded",
        "ready_for_execution": capability.status is RuntimeStatus.AVAILABLE,
        "service": "Mandala ROCm Engine",
        "frameworks": ["PyTorch", "Triton", "FastAPI"],
        "compute_backend": capability.backend.value,
        "execution_environment": execution_environment,
        "runtime_capability": capability.model_dump(mode="json"),
        "telemetry_backend": telemetry.get("backend"),
        "gpu_vendor": telemetry.get("vendor", "unknown"),
        "telemetry_sampled_at": frame.sampled_at,
        "telemetry_sampler": telemetry_hub.status(),
        "loaded_model": loaded_model_summary(),
        "diagnostic": capability.diagnostic,
    }


@app.websocket("/ws/gpu-telemetry")
async def websocket_gpu_telemetry(websocket: WebSocket):
    """Fans out the single shared sample: one hardware read for every client."""
    await websocket.accept()
    queue = telemetry_hub.subscribe()
    try:
        while True:
            await websocket.send_json(await queue.get())

    except WebSocketDisconnect:
        pass

    except Exception as error:
        print(f"WebSocket telemetry error: {error}")

    finally:
        telemetry_hub.unsubscribe(queue)

@app.post("/api/v1/triton/compile-and-run")
async def compile_and_run(
    request_data: dict, current_user: str = Depends(get_current_user)
):
    """Evaluates a small, safe kernel request against the real runtime capability.

    The frontend sends either the legacy shape or the typed runtime model shape. This
    route accepts both and converts them into the same backend contract.
    """
    try:
        payload = dict(request_data)
        if "kernel_type" not in payload:
            raise HTTPException(status_code=400, detail="kernel_type is required.")

        # Support the older GUI payload shape by translating it to the typed runtime request.
        if "vector_size" not in payload and "M" not in payload:
            payload["vector_size"] = payload.get("vector_size") or payload.get("N")

        if "kernel_type" in payload and payload["kernel_type"] == "vector_add":
            payload["kernel_type"] = "vector_add"
        elif "kernel_type" in payload and payload["kernel_type"] == "gemm":
            payload["kernel_type"] = "gemm"

        request = CompileRunRequest.model_validate(payload)
        # Kernel work is CPU/GPU bound and blocking; keep it off the event loop.
        result = await asyncio.to_thread(execute_compile_request, request)
        if isinstance(result, CompileRejected):
            raise HTTPException(status_code=409, detail=result.model_dump(mode="json"))
        if isinstance(result, Exception):
            raise HTTPException(status_code=500, detail=str(result))

        payload = result.model_dump(mode="json")
        if isinstance(result, CompileCompleted):
            # The id is what the chat route resolves back into a prompt; the
            # measured values never travel from the browser.
            frame = telemetry_hub.latest
            payload["run_id"] = await asyncio.to_thread(
                record_kernel_run,
                DB_PATH,
                user_id=current_user,
                request=request,
                result=result,
                telemetry=frame.payload if frame else None,
            )
        return payload
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive safety net
        raise HTTPException(status_code=500, detail=f"Kernel compilation failed: {exc}") from exc


@app.get("/api/v1/copilot/status")
async def copilot_status():
    """Report which runtime would answer, instead of assuming the local model."""
    return await asyncio.to_thread(
        detect_copilot_runtime, agent_configured=copilot_agent is not None
    )


if __name__ == "__main__":
    import uvicorn
    # The resident-model registry is per process: keep uvicorn at one worker
    # (do not pass --workers N) or loaded handles and SQLite state will diverge.
    uvicorn.run(
        app,
        host=os.getenv("MANDALA_HOST", "127.0.0.1"),
        port=int(os.getenv("MANDALA_PORT", "8000")),
    )
