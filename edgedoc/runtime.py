"""Process-wide model registry and CPU budget.

Every model (the SLM and the embedder) is loaded at most once per process and
kept until the process exits. Callers ask for a model through `shared()`; the
first call loads it, every later call gets the same object. Loading is
serialized, so two threads asking at the same time still produce one load.
"""
from __future__ import annotations

import os
import threading
from collections import Counter
from typing import Callable, Hashable

import psutil

_models: dict[Hashable, object] = {}
_lock = threading.RLock()  # re-entrant: a factory may itself ask for another shared model
load_counts: Counter = Counter()  # key -> number of real loads (always 0 or 1)


def physical_cores() -> int:
    return psutil.cpu_count(logical=False) or os.cpu_count() or 2


def inference_threads(requested: int = 0) -> int:
    """Threads llama.cpp may use: never more than the physical cores minus one.

    One core is left free so the interface and the rest of the system stay
    responsive. `requested` can only lower the number (0 = use the limit).
    """
    limit = max(1, physical_cores() - 1)
    return limit if requested <= 0 else max(1, min(requested, limit))


def shared(key: Hashable, factory: Callable[[], object]):
    """Return the model registered under `key`, loading it on the first call only."""
    with _lock:
        if key not in _models:
            _models[key] = factory()  # an exception leaves the registry untouched
            load_counts[key] += 1
        return _models[key]


def loaded() -> list[Hashable]:
    with _lock:
        return list(_models)
