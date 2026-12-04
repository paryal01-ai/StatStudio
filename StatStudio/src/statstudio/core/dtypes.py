"""Shared dtype and missing-value helpers for the polars/numpy data layer.

This module centralises dtype and missing-value inspection for the polars/numpy
data layer so the rest of the application stays decoupled from backend details.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import polars as pl

_INTEGER = (
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
)
_FLOAT = (pl.Float32, pl.Float64)
_TEMPORAL = (pl.Date, pl.Datetime, pl.Time)
_CATEGORICAL = (pl.Categorical, pl.Enum)
_STRING = (pl.Utf8, getattr(pl, "String", pl.Utf8))


def is_integer(dtype: Any) -> bool:
    return any(dtype == item for item in _INTEGER)


def is_float(dtype: Any) -> bool:
    return any(dtype == item for item in _FLOAT)


def is_decimal(dtype: Any) -> bool:
    return isinstance(dtype, pl.Decimal)


def is_numeric(dtype: Any) -> bool:
    return is_integer(dtype) or is_float(dtype) or is_decimal(dtype)


def is_boolean(dtype: Any) -> bool:
    return dtype == pl.Boolean


def is_temporal(dtype: Any) -> bool:
    return any(isinstance(dtype, item) or dtype == item for item in _TEMPORAL)


def is_string(dtype: Any) -> bool:
    return any(dtype == item for item in _STRING)


def is_categorical(dtype: Any) -> bool:
    return any(isinstance(dtype, item) or dtype == item for item in _CATEGORICAL)


def data_type(dtype: Any) -> str:
    if is_boolean(dtype):
        return "categorical"
    if is_numeric(dtype):
        return "numeric"
    if is_temporal(dtype):
        return "date"
    if is_categorical(dtype) or is_string(dtype):
        return "text"
    return "text"


def modeling_type(dtype: Any) -> str:
    if is_numeric(dtype) and not is_boolean(dtype):
        return "continuous"
    if is_temporal(dtype):
        return "continuous"
    return "nominal"


def normalize_modeling_type(data_type: str, modeling_type: str | None) -> str:
    """Return a modeling type consistent with the column's storage type.

    Numeric and date columns can be continuous, nominal, or ordinal.  Text and
    categorical columns are stored as strings, so treating them as continuous
    is contradictory; such requests fall back to nominal.
    """
    kind = str(data_type or "").strip().lower()
    modeling = str(modeling_type or "").strip().lower()
    if modeling not in {"continuous", "nominal", "ordinal"}:
        modeling = "continuous" if kind in {"numeric", "date"} else "nominal"
    if modeling == "continuous" and kind not in {"numeric", "date"}:
        return "nominal"
    return modeling


def is_missing(value: Any) -> bool:
    """Scalar missing check that works for python, numpy, and polars values."""
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(math.isnan(float(value)))
    if isinstance(value, np.datetime64):
        return bool(np.isnat(value))
    return False


def not_missing(value: Any) -> bool:
    return not is_missing(value)


def numeric_values(series: pl.Series) -> np.ndarray:
    """Return a float numpy array, mapping non-numeric entries to NaN."""
    if is_numeric(series.dtype):
        return series.cast(pl.Float64, strict=False).to_numpy()
    try:
        return series.cast(pl.Float64, strict=False).to_numpy()
    except Exception:
        return np.full(len(series), np.nan, dtype=float)


def to_list(series: pl.Series) -> list[Any]:
    return series.to_list()


def column_names(frame: pl.DataFrame, exclude: Iterable[str] = ()) -> list[str]:
    blocked = set(exclude)
    return [name for name in frame.columns if name not in blocked]


def frame_schema(frame: pl.DataFrame | pl.LazyFrame) -> Any:
    if isinstance(frame, pl.LazyFrame):
        collect = getattr(frame, "collect_schema", None)
        return collect() if collect is not None else frame.schema
    return frame.schema


def schema_names(schema: Any) -> list[str]:
    names = getattr(schema, "names", None)
    if callable(names):
        return list(names())
    return list(schema.keys())
