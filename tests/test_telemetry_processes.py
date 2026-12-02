"""Contract tests for per-process VRAM attribution (Tier 2 #9)."""

from __future__ import annotations

import subprocess
from typing import Any

from backend.telemetry_processes import (
    ProcessAttributionCache,
    parse_nvidia_compute_apps,
    parse_rocm_showpids,
    read_gpu_processes,
)


def completed(stdout: str, returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr="")


class FakeCommands:
    """A command boundary that answers each call with the next scripted outcome."""

    def __init__(self, *outcomes: Any) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[Any] = []

    def __call__(self, command):
        self.calls.append(list(command))
        outcome = self._outcomes[min(len(self.calls) - 1, len(self._outcomes) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_parse_rocm_showpids_skips_the_banner_and_reads_each_process() -> None:
    # Given: the real KFD table rocm-smi prints, banner lines included
    stdout = (
        "============================ ROCm System Management Interface ======================\n"
        "===================================== KFD Processes =================================\n"
        "KFD process information:\n"
        "PID    \tPROCESS NAME\tGPU(s)\tVRAM USED\tSDMA USED\tCU OCCUPANCY\t\n"
        "2254756\tollama_llama_se\t1\t8790306816\t0\t9\n"
        "2328   \tollama      \t0\t0        \t0\tUNKNOWN\n"
        "====================================================================================\n"
    )

    # When: the table is parsed
    processes = parse_rocm_showpids(stdout)

    # Then: only real rows survive, with byte values converted to GiB
    assert processes == [
        {"pid": 2254756, "name": "ollama_llama_se", "gpu_id": "1", "vram_used_gb": 8.19},
        {"pid": 2328, "name": "ollama", "gpu_id": "0", "vram_used_gb": 0.0},
    ]


def test_parse_rocm_showpids_keeps_an_unreadable_reading_unknown() -> None:
    # Given: a host where the driver refuses per-process VRAM
    stdout = (
        "get_compute_process_info_by_pid, Not supported on the given system\n"
        "PID     PROCESS NAME    GPU(s)  VRAM USED   SDMA USED   CU OCCUPANCY\n"
        "55573   gmx_mpi         1       UNKNOWN     UNKNOWN     UNKNOWN\n"
    )

    # When: the table is parsed
    processes = parse_rocm_showpids(stdout)

    # Then: the process is reported, but no memory figure is invented
    assert processes == [
        {"pid": 55573, "name": "gmx_mpi", "gpu_id": "1", "vram_used_gb": None}
    ]


def test_parse_rocm_showpids_never_reads_vram_as_a_gpu_id() -> None:
    # Given: a space-separated row whose GPU(s) column was omitted entirely
    stdout = (
        "PID     PROCESS NAME    GPU(s)  VRAM USED   SDMA USED   CU OCCUPANCY\n"
        "65737   ollama_llama_se 8790306816  0           UNKNOWN\n"
    )

    # When: the table is parsed
    processes = parse_rocm_showpids(stdout)

    # Then: the byte count stays the VRAM figure and the device is left unknown
    assert processes == [
        {"pid": 65737, "name": "ollama_llama_se", "gpu_id": "", "vram_used_gb": 8.19}
    ]


def test_parse_rocm_showpids_keeps_a_blank_gpu_cell_in_place() -> None:
    # Given: a tab-separated row whose GPU(s) cell is present but blank
    stdout = (
        "PID\tPROCESS NAME\tGPU(s)\tVRAM USED\tSDMA USED\tCU OCCUPANCY\n"
        "2328\tollama\t\t8790306816\t0\tUNKNOWN\n"
    )

    # When: the table is parsed
    processes = parse_rocm_showpids(stdout)

    # Then: the blank cell is not a shift, so VRAM still comes from its own column
    assert processes == [
        {"pid": 2328, "name": "ollama", "gpu_id": "", "vram_used_gb": 8.19}
    ]


def test_parse_nvidia_compute_apps_converts_mib_to_gib() -> None:
    # Given: nvidia-smi CSV output with one readable and one unreadable figure
    stdout = "1234, python3, 20480\n5678, /usr/bin/vllm, [N/A]\n"

    # When: it is parsed
    processes = parse_nvidia_compute_apps(stdout)

    # Then: MiB becomes GiB and the refused reading stays unknown
    assert processes == [
        {"pid": 1234, "name": "python3", "gpu_id": "", "vram_used_gb": 20.0},
        {"pid": 5678, "name": "/usr/bin/vllm", "gpu_id": "", "vram_used_gb": None},
    ]


def test_attribution_cache_reuses_the_last_list_between_refreshes() -> None:
    # Given: a cache refreshing every 5 s over a clock the test drives
    now = [1000.0]
    reads: list[float] = []

    def reader() -> dict[str, Any]:
        reads.append(now[0])
        return {
            "available": True,
            "source": "rocm-smi --showpids",
            "note": None,
            "items": [
                {"pid": 4242, "name": "python", "gpu_id": "0", "vram_used_gb": 4.0}
            ],
        }

    cache = ProcessAttributionCache(
        interval_seconds=5.0, reader=reader, clock=lambda: now[0]
    )

    # When: five frames pass inside four seconds
    for step in range(5):
        now[0] = 1000.0 + step
        frame = cache.read()

    # Then: the vendor query ran once and that list served every frame
    assert reads == [1000.0]
    assert frame["items"][0]["pid"] == 4242


def test_attribution_cache_refreshes_once_its_interval_elapses() -> None:
    # Given: a cache refreshing every 5 s
    now = [0.0]
    reads: list[float] = []

    def reader() -> dict[str, Any]:
        reads.append(now[0])
        return {"available": False, "source": None, "note": "n", "items": []}

    cache = ProcessAttributionCache(5.0, reader=reader, clock=lambda: now[0])

    # When: frames land just inside the interval, then exactly on it
    cache.read()
    now[0] = 4.9
    cache.read()
    now[0] = 5.0
    cache.read()

    # Then: only the first frame and the one at the boundary ran the query
    assert reads == [0.0, 5.0]


def test_read_gpu_processes_reports_the_tool_that_answered() -> None:
    # Given: a ROCm host where rocm-smi answers
    commands = FakeCommands(
        completed("PID\tPROCESS NAME\tGPU(s)\tVRAM USED\n77\tpython\t0\t1073741824\n")
    )

    # When: attribution is read
    attribution = read_gpu_processes(runner=commands)

    # Then: the source is named, the row is attributed, and the shape is fixed
    assert attribution == {
        "available": True,
        "source": "rocm-smi --showpids",
        "note": None,
        "items": [{"pid": 77, "name": "python", "gpu_id": "0", "vram_used_gb": 1.0}],
    }


def test_read_gpu_processes_falls_back_to_nvidia_smi() -> None:
    # Given: an NVIDIA host, so the ROCm tool is absent
    commands = FakeCommands(FileNotFoundError("rocm-smi"), completed("4321, python3, 10240\n"))

    # When: attribution is read
    attribution = read_gpu_processes(runner=commands)

    # Then: the NVIDIA query supplies the rows
    assert attribution["available"] is True
    assert attribution["source"] == "nvidia-smi --query-compute-apps"
    assert attribution["items"] == [
        {"pid": 4321, "name": "python3", "gpu_id": "", "vram_used_gb": 10.0}
    ]


def test_read_gpu_processes_falls_through_an_unsupported_rocm_table() -> None:
    # Given: rocm-smi exits 0 but says KFD process info is unsupported here
    commands = FakeCommands(
        completed(
            "get_compute_process_info_by_pid, Not supported on the given system\n"
            "PID     PROCESS NAME    GPU(s)  VRAM USED   SDMA USED   CU OCCUPANCY\n"
        ),
        completed("4321, python3, 10240\n"),
    )

    # When: attribution is read
    attribution = read_gpu_processes(runner=commands)

    # Then: an empty table is not an answer, so the NVIDIA query supplies the rows
    assert attribution["available"] is True
    assert attribution["source"] == "nvidia-smi --query-compute-apps"
    assert attribution["items"] == [
        {"pid": 4321, "name": "python3", "gpu_id": "", "vram_used_gb": 10.0}
    ]


def test_read_gpu_processes_never_claims_an_idle_gpu() -> None:
    # Given: both tools exit 0 without listing a single process
    commands = FakeCommands(
        completed("PID\tPROCESS NAME\tGPU(s)\tVRAM USED\n"), completed("")
    )

    # When: attribution is read
    attribution = read_gpu_processes(runner=commands)

    # Then: it reports being unable to see processes, not that none exist
    assert attribution["available"] is False
    assert attribution["items"] == []
    assert attribution["source"] is None
    assert attribution["note"] == (
        "rocm-smi --showpids reported no processes; "
        "nvidia-smi --query-compute-apps reported no processes."
    )


def test_read_gpu_processes_explains_instead_of_claiming_nothing_runs() -> None:
    # Given: a host with neither vendor tool installed
    commands = FakeCommands(FileNotFoundError("rocm-smi"), FileNotFoundError("nvidia-smi"))

    # When: attribution is read
    attribution = read_gpu_processes(runner=commands)

    # Then: it reports being unavailable, not an empty list of processes
    assert attribution["available"] is False
    assert attribution["items"] == []
    assert attribution["source"] is None
    assert "not installed" in attribution["note"]


def test_read_gpu_processes_survives_a_tool_that_cannot_run() -> None:
    # Given: rocm-smi hangs past its timeout and nvidia-smi exits with an error
    commands = FakeCommands(
        subprocess.TimeoutExpired(cmd="rocm-smi", timeout=2),
        completed("", returncode=9),
    )

    # When: attribution is read
    attribution = read_gpu_processes(runner=commands)

    # Then: both reasons are reported instead of a crash or a false empty list
    assert attribution["available"] is False
    assert "timed out" in attribution["note"]
    assert "exited 9" in attribution["note"]
