"""Instrumentation: per-stage latency and peak memory.

A single background thread samples the process's resident memory; every open
stage keeps the highest value seen while it was running. On Windows, RSS is the
working set. Models are memory-mapped, so pages count only once touched.
"""
from __future__ import annotations

import os
import platform
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

import psutil

_MB = 1024 * 1024
_process = psutil.Process(os.getpid())


def rss_mb() -> float:
    return _process.memory_info().rss / _MB


class _Tracker:
    __slots__ = ("peak",)

    def __init__(self) -> None:
        self.peak = rss_mb()


class _Sampler(threading.Thread):
    def __init__(self, interval: float) -> None:
        super().__init__(daemon=True, name="edgedoc-memory-sampler")
        self.interval = interval
        self.trackers: set[_Tracker] = set()
        self.lock = threading.Lock()

    def run(self) -> None:
        while True:
            with self.lock:
                active = list(self.trackers)
            if active:
                current = rss_mb()
                for tracker in active:
                    if current > tracker.peak:
                        tracker.peak = current
            time.sleep(self.interval)


_sampler: _Sampler | None = None
_sampler_lock = threading.Lock()


def _get_sampler(interval: float) -> _Sampler:
    global _sampler
    with _sampler_lock:
        if _sampler is None:
            _sampler = _Sampler(interval)
            _sampler.start()
        return _sampler


@dataclass
class StageRecord:
    stage: str
    seconds: float
    rss_peak_mb: float
    extra: dict = field(default_factory=dict)


class Recorder:
    """Collects stage records for one operation (one query, one ingestion)."""

    def __init__(self, label: str = "", interval_ms: int = 50) -> None:
        self.run_id = uuid.uuid4().hex[:12]
        self.label = label
        self.interval = max(interval_ms, 5) / 1000
        self.records: list[StageRecord] = []

    @contextmanager
    def stage(self, name: str, **extra):
        sampler = _get_sampler(self.interval)
        tracker = _Tracker()
        with sampler.lock:
            sampler.trackers.add(tracker)
        info: dict = {}
        start = time.perf_counter()
        try:
            yield info
        finally:
            seconds = time.perf_counter() - start
            with sampler.lock:
                sampler.trackers.discard(tracker)
            peak = max(tracker.peak, rss_mb())
            self.records.append(StageRecord(name, seconds, peak, {**extra, **info}))

    def seconds(self, name: str) -> float:
        return sum(r.seconds for r in self.records if r.stage == name)

    def summary(self) -> dict:
        stages: dict[str, float] = {}
        for record in self.records:
            stages[record.stage] = round(stages.get(record.stage, 0.0) + record.seconds, 4)
        return {
            "run_id": self.run_id,
            "stages_s": stages,
            "total_s": round(sum(stages.values()), 4),
            "rss_peak_mb": round(max((r.rss_peak_mb for r in self.records), default=rss_mb()), 1),
        }


def gpu_memory_mb() -> float | None:
    """Used VRAM on the first NVIDIA GPU, if nvidia-ml-py is installed."""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(handle).used / _MB
    except Exception:
        return None


def system_info() -> dict:
    """Hardware and software description stored with every evaluation run."""
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "python": platform.python_version(),
    }
    try:
        import llama_cpp

        info["llama_cpp_python"] = llama_cpp.__version__
    except Exception:
        info["llama_cpp_python"] = None
    battery = getattr(psutil, "sensors_battery", lambda: None)()
    if battery is not None:
        info["on_battery"] = not battery.power_plugged
    return info
