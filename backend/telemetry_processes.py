"""Per-process GPU memory attribution.

The question an AMD user actually opens the telemetry panel to answer is *what is
holding 60 GB*. Device-wide VRAM gives the total; only the vendor tools say which
process owns it:

* ``rocm-smi --showpids`` prints a KFD table with
  ``PID  PROCESS NAME  GPU(s)  VRAM USED  SDMA USED  CU OCCUPANCY``.
* ``nvidia-smi --query-compute-apps`` prints one CSV row per compute process.

Both are blocking subprocess calls, so this runs on the shared sampler's worker
thread (``backend/telemetry_hub.py``), never on the event loop.

Nothing here invents a number: a process whose VRAM the driver refuses to report
carries ``vram_used_gb: None``. A tool that exits 0 without listing a single
process is not treated as an answer either — ``rocm-smi`` prints "Not supported
on the given system" and still returns 0, and a vendor that cannot see processes
looks exactly like an idle GPU — so the next vendor is asked, and when none
reports a row the result is ``available: false`` with the reason in ``note``
rather than an empty list that would read as "no process is using the GPU".
"""

from __future__ import annotations

import re
import subprocess
import time
from typing import Any, Callable, Sequence

BYTES_PER_GIB = 1024**3
MIB_PER_GIB = 1024.0

ROCM_PIDS_COMMAND: tuple[str, ...] = ("rocm-smi", "--showpids")
NVIDIA_APPS_COMMAND: tuple[str, ...] = (
    "nvidia-smi",
    "--query-compute-apps=pid,process_name,used_memory",
    "--format=csv,noheader,nounits",
)

ProcessRow = dict[str, Any]
CommandRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


def _run(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(command), capture_output=True, text=True, timeout=2.0)


def _gib(raw: str, divisor: float) -> float | None:
    """Convert a driver figure to GiB; ``UNKNOWN``/``N/A`` stays unknown."""
    try:
        return round(float(raw.strip()) / divisor, 2)
    except ValueError:
        return None


def _process(
    pid: str, name: str, gpu_id: str, vram_used_gb: float | None
) -> ProcessRow:
    """One row; both vendors emit the identical shape."""
    return {
        "pid": int(pid),
        "name": name,
        "gpu_id": gpu_id,
        "vram_used_gb": vram_used_gb,
    }


# A GPU column holds a device index or a comma-separated list of them ("0",
# "0,1"). Per-process memory is a byte count, orders of magnitude above any
# device index, so a value failing this test cannot be a GPU id.
_GPU_IDS = re.compile(r"\d+(?:,\d+)*")
_MAX_GPU_INDEX = 15


def _is_gpu_ids(value: str) -> bool:
    if _GPU_IDS.fullmatch(value) is None:
        return False
    return all(int(part) <= _MAX_GPU_INDEX for part in value.split(","))


def _split_row(line: str) -> list[str]:
    """Split one table row, keeping empty cells when the tool tab-separates.

    Splitting on tabs preserves a blank ``GPU(s)`` cell; a whitespace split of the
    same row would drop it and shift every later column one place left.
    """
    if "\t" in line:
        return [field.strip() for field in line.split("\t")]
    return line.split()


def parse_rocm_showpids(stdout: str) -> list[ProcessRow]:
    """Parse the KFD process table printed by ``rocm-smi --showpids``.

    Banner, header and ``Not supported on the given system`` lines are skipped:
    a row only counts when its first field is a PID. ``--showpids`` tab-separates
    its columns on most releases and space-separates on others (KFD truncates
    process names to 15 characters, so a name never contains a space).

    A space-separated row that omits the ``GPU(s)`` column puts the VRAM figure
    where the device id belongs. A byte count is never a device index, so such a
    row is reported with an unknown device instead of a memory figure masquerading
    as a GPU id.
    """
    processes: list[ProcessRow] = []
    for line in stdout.splitlines():
        fields = _split_row(line)
        if len(fields) < 4 or not fields[0].isdigit():
            continue

        gpu_id, vram_raw = fields[2], fields[3]
        if gpu_id and not _is_gpu_ids(gpu_id):
            gpu_id, vram_raw = "", fields[2]

        processes.append(
            _process(fields[0], fields[1], gpu_id, _gib(vram_raw, BYTES_PER_GIB))
        )
    return processes


def parse_nvidia_compute_apps(stdout: str) -> list[ProcessRow]:
    """Parse ``nvidia-smi --query-compute-apps=pid,process_name,used_memory`` CSV.

    ``used_memory`` is in MiB because the query passes ``nounits``. This query has
    no per-device column, so NVIDIA rows carry an empty ``gpu_id`` rather than a
    guessed one.
    """
    processes: list[ProcessRow] = []
    for line in stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3 or not fields[0].isdigit():
            continue
        processes.append(
            _process(
                fields[0],
                fields[1] or "unknown process",
                "",
                _gib(fields[2], MIB_PER_GIB),
            )
        )
    return processes


# Tried in order: an AMD host answers the first, an NVIDIA host the second.
_VENDOR_QUERIES = (
    (ROCM_PIDS_COMMAND, "rocm-smi --showpids", parse_rocm_showpids),
    (NVIDIA_APPS_COMMAND, "nvidia-smi --query-compute-apps", parse_nvidia_compute_apps),
)


def _attribution(
    available: bool,
    *,
    source: str | None = None,
    note: str | None = None,
    items: list[ProcessRow] | None = None,
) -> dict[str, Any]:
    return {"available": available, "source": source, "note": note, "items": items or []}


DEFAULT_ATTRIBUTION_INTERVAL_SECONDS = 5.0


class ProcessAttributionCache:
    """Per-process attribution refreshed on a slower cadence than the frame.

    The frame is sampled once per ``MANDALA_TELEMETRY_INTERVAL`` (~1 Hz) and its
    sparklines and threshold events assume that period. The vendor query behind
    this list can take hundreds of milliseconds on a busy host, so it must not run
    inside every frame; it refreshes every ``interval_seconds`` and the last known
    list is reused in between, leaving the frame period untouched.
    """

    def __init__(
        self,
        interval_seconds: float = DEFAULT_ATTRIBUTION_INTERVAL_SECONDS,
        reader: Callable[[], dict[str, Any]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._interval = max(0.0, float(interval_seconds))
        self._reader = reader or read_gpu_processes
        self._clock = clock
        self._last: dict[str, Any] | None = None
        self._sampled_at = 0.0

    @property
    def interval_seconds(self) -> float:
        return self._interval

    def read(self) -> dict[str, Any]:
        """The newest attribution, refreshed when the interval has elapsed."""
        now = self._clock()
        if self._last is None or now - self._sampled_at >= self._interval:
            self._last = self._reader()
            self._sampled_at = now
        return self._last


def read_gpu_processes(runner: CommandRunner = _run) -> dict[str, Any]:
    """Per-process VRAM from whichever vendor tool is installed.

    *runner* is the command boundary: tests hand in recorded tool output instead
    of executing a GPU query.
    """
    failures: list[str] = []
    for command, label, parse in _VENDOR_QUERIES:
        try:
            result = runner(command)
        except FileNotFoundError:
            failures.append(f"{label} is not installed")
            continue
        except subprocess.TimeoutExpired:
            failures.append(f"{label} timed out")
            continue
        except OSError as error:  # pragma: no cover - a binary that cannot be run
            failures.append(f"{label} failed: {error}")
            continue

        if result.returncode != 0:
            failures.append(f"{label} exited {result.returncode}")
            continue

        items = parse(result.stdout or "")
        if items:
            return _attribution(True, source=label, items=items)

        failures.append(f"{label} reported no processes")

    return _attribution(False, note="; ".join(failures) + ".")
