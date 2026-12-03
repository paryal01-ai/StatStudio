"""Bounded parallelism helpers.

Polars and scikit-learn already use multiple cores. This module resolves the
user-configured core budget (``performance/cores``) so estimators and optional
helpers honour a single setting.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")

DEFAULT_MAX_WORKERS = 8
SETTINGS_ORGANIZATION = "StatStudio"
SETTINGS_APPLICATION = "StatStudio"
SETTINGS_KEY = "performance/cores"
ENVIRONMENT_VARIABLE = "STATSTUDIO_CORES"


def available_cores() -> int:
    try:
        return max(1, os.cpu_count() or 1)
    except Exception:  # pragma: no cover - defensive
        return 1


def _raw_setting() -> Any:
    try:
        from PySide6.QtCore import QSettings

        return QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION).value(SETTINGS_KEY, "auto")
    except Exception:  # pragma: no cover - PySide6 is optional in headless use
        return os.environ.get(ENVIRONMENT_VARIABLE, "auto")


def configured_workers() -> int:
    """Resolve the configured worker count, never exceeding available cores."""
    total = available_cores()
    value = _raw_setting()
    if value is None:
        return min(total, DEFAULT_MAX_WORKERS)
    text = str(value).strip().lower()
    if text in {"", "auto", "none"}:
        return min(total, DEFAULT_MAX_WORKERS)
    if text in {"all", "max", "0"}:
        return total
    try:
        count = int(float(text))
    except (TypeError, ValueError):
        return min(total, DEFAULT_MAX_WORKERS)
    return max(1, min(total, count))


def parallel_map(
    func: Callable[[T], R],
    items: Iterable[T],
    *,
    prefer: str = "threads",
    workers: int | None = None,
) -> list[R]:
    """Map ``func`` over ``items``, using joblib when it is worthwhile.

    ``prefer="threads"`` is the default because the heavy work here (numpy,
    scipy, polars) releases the GIL and threads avoid pickling large frames.
    """
    values = list(items)
    if len(values) <= 1:
        return [func(item) for item in values]
    count = configured_workers() if workers is None else max(1, int(workers))
    count = min(count, len(values))
    if count <= 1:
        return [func(item) for item in values]
    try:
        from joblib import Parallel, delayed
    except Exception:  # pragma: no cover - joblib ships with scikit-learn
        return [func(item) for item in values]
    return list(Parallel(n_jobs=count, prefer=prefer)(delayed(func)(item) for item in values))


def parallel_replicates(
    func: Callable[[int], R],
    count: int,
    *,
    prefer: str = "threads",
    workers: int | None = None,
) -> list[R]:
    """Run ``func(0..count-1)`` in parallel; convenient for bootstrap loops."""
    return parallel_map(func, range(max(0, int(count))), prefer=prefer, workers=workers)
