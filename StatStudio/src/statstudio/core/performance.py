"""Optional memory-saving helpers controlled by user settings."""

from __future__ import annotations

import os

import polars as pl

from statstudio.core.parallel import SETTINGS_APPLICATION, SETTINGS_ORGANIZATION

DOWNCAST_KEY = "performance/downcast"
DOWNCAST_ENVIRONMENT_VARIABLE = "STATSTUDIO_DOWNCAST"
_INT32_MIN = -2_147_483_648
_INT32_MAX = 2_147_483_647


def _raw_bool(key: str, environment_variable: str) -> bool:
    environment = os.environ.get(environment_variable)
    if environment is not None and environment.strip():
        return environment.strip().lower() in {"1", "true", "yes", "on"}
    try:
        from PySide6.QtCore import QSettings

        value = QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION).value(key, False)
    except Exception:  # pragma: no cover - PySide6 is optional in headless use
        value = False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def downcast_enabled() -> bool:
    return _raw_bool(DOWNCAST_KEY, DOWNCAST_ENVIRONMENT_VARIABLE)


def downcast_frame(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Halve float width and shrink in-range integers when the setting is enabled."""
    if not downcast_enabled():
        return frame
    is_lazy = isinstance(frame, pl.LazyFrame)
    if is_lazy:
        collect = getattr(frame, "collect_schema", None)
        schema = collect() if collect is not None else frame.schema
    else:
        schema = frame.schema
    expressions = []
    int_columns = [name for name in schema.names() if schema.get(name) == pl.Int64]
    if int_columns:
        aggregates = []
        for name in int_columns:
            aggregates.append(pl.col(name).min().alias(f"__min__{name}"))
            aggregates.append(pl.col(name).max().alias(f"__max__{name}"))
        bounds = frame.select(aggregates)
        bounds = bounds.collect() if is_lazy else bounds
        row = bounds.row(0, named=True)
        for name in int_columns:
            low = row[f"__min__{name}"]
            high = row[f"__max__{name}"]
            if low is not None and high is not None and _INT32_MIN <= low and high <= _INT32_MAX:
                expressions.append(pl.col(name).cast(pl.Int32))
    for name in schema.names():
        if schema.get(name) == pl.Float64:
            expressions.append(pl.col(name).cast(pl.Float32))
    if expressions:
        return frame.with_columns(expressions)
    return frame
