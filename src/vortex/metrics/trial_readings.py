"""Processor and GPU state read next to a timed interval, never inside it.

A value that the platform does not give is None, never zero or an estimate. NVML, the
driver's own library, is called directly: starting nvidia-smi for each reading would put
a new process and its processor time right next to the clock.
"""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from pathlib import Path
import time

CPU_COUNTERS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal", "guest", "guest_nice")
# Recorded name: NVML function, its selector and its result type.
GPU_VALUES = {
    "gpu_sm_clock_mhz": ("nvmlDeviceGetClockInfo", (1,), ctypes.c_uint),  # NVML_CLOCK_SM
    "gpu_temperature_celsius": ("nvmlDeviceGetTemperature", (0,), ctypes.c_uint),  # NVML_TEMPERATURE_GPU
    "gpu_throttle_reasons": ("nvmlDeviceGetCurrentClocksEventReasons", (), ctypes.c_ulonglong),
}


def system_cpu_ticks() -> dict[str, int] | None:
    """Return the aggregate cpu counters of /proc/stat since boot, or None."""
    try:
        name, *fields = Path("/proc/stat").read_text(encoding="ascii").split("\n", 1)[0].split()
        ticks = dict(zip(CPU_COUNTERS, map(int, fields)))
    except (OSError, ValueError):
        return None
    # Some sandboxes print only zeros. A running system cannot have used no time at all.
    valid = name == "cpu" and len(ticks) == len(CPU_COUNTERS) and min(ticks.values()) >= 0 and any(ticks.values())
    return ticks if valid else None


def _open_gpu(uuid: str | None) -> Callable[[], dict[str, int | None]]:
    device = None
    if uuid is not None:
        try:
            nvml, handle = ctypes.CDLL("libnvidia-ml.so.1"), ctypes.c_void_p()
            if (nvml.nvmlInit_v2() == 0
                    and nvml.nvmlDeviceGetHandleByUUID(uuid.encode("ascii"), ctypes.byref(handle)) == 0):
                device = handle
        except (OSError, AttributeError):
            pass  # No driver library, or one without these functions.

    def read() -> dict[str, int | None]:
        values: dict[str, int | None] = dict.fromkeys(GPU_VALUES)
        if device is not None:
            for name, (function, selector, kind) in GPU_VALUES.items():
                query, value = getattr(nvml, function, None), kind()
                if query is not None and query(device, *selector, ctypes.byref(value)) == 0:
                    values[name] = value.value
        return values
    return read


def open_readings(gpu_uuid: str | None) -> Callable[[str], dict[str, object]]:
    """Open the driver library once and return a reader for the moments "before" and "after".

    gpu_uuid is the NVML name of the timed GPU, or None without one. The library stays
    open until the process ends. The reader does not raise for an unavailable value.
    Process CPU seconds cover all threads. They are read last before the interval and
    first after it, so their difference leaves out the cost of the other readings.
    """
    gpu = _open_gpu(gpu_uuid)

    def read(moment: str) -> dict[str, object]:
        if moment == "before":
            return {**gpu(), "system_cpu_ticks": system_cpu_ticks(), "process_cpu_seconds": time.process_time()}
        return {"process_cpu_seconds": time.process_time(), "system_cpu_ticks": system_cpu_ticks(), **gpu()}
    return read
