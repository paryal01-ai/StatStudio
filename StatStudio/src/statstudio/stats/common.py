from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import polars as pl

from statstudio.core import dtypes

_SAFE_Q_NAME = re.compile(r'Q\("([A-Za-z_][A-Za-z0-9_]*)"\)')


def display_formula(value: Any) -> str:
    return _SAFE_Q_NAME.sub(r"\1", str(value))


def _float_array(values: Any) -> np.ndarray:
    if isinstance(values, pl.Series):
        return values.cast(pl.Float64, strict=False).to_numpy()
    if isinstance(values, np.ndarray):
        try:
            return values.astype(float)
        except (TypeError, ValueError):
            return np.asarray([_as_float(item) for item in values], dtype=float)
    return np.asarray([_as_float(item) for item in values], dtype=float)


def _as_float(value: Any) -> float:
    if value is None or dtypes.is_missing(value):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def moment_skewness(values: Any) -> float:
    array = _float_array(values)
    valid = array[np.isfinite(array)]
    if len(valid) < 2:
        return float("nan")
    center = float(np.mean(valid))
    spread = float(np.std(valid, ddof=1))
    if not np.isfinite(spread) or spread <= 0:
        return float("nan")
    moments = (valid - center) / spread
    return float(np.mean(moments**3))


def moment_kurtosis(values: Any) -> float:
    array = _float_array(values)
    valid = array[np.isfinite(array)]
    if len(valid) < 2:
        return float("nan")
    center = float(np.mean(valid))
    spread = float(np.std(valid, ddof=1))
    if not np.isfinite(spread) or spread <= 0:
        return float("nan")
    moments = (valid - center) / spread
    return float(np.mean(moments**4) - 3.0)


def numeric_frame(df: pl.DataFrame, columns: Iterable[str]) -> pl.DataFrame:
    data = {}
    for column in columns:
        if column not in df.columns:
            raise KeyError(column)
        data[column] = df[column].cast(pl.Float64, strict=False)
    return pl.DataFrame(data)


def numeric_columns(df: pl.DataFrame) -> list[str]:
    return [str(c) for c in df.columns if dtypes.is_numeric(df.schema[c])]


def categorical_columns(df: pl.DataFrame) -> list[str]:
    return [str(c) for c in df.columns if not dtypes.is_numeric(df.schema[c])]


def p_stars(p: float) -> str:
    if p is None or dtypes.is_missing(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


@dataclass
class RoleData:
    frame: pl.DataFrame
    weight: pl.Series | None = None
    by: str | None = None
    row_ids: list[object] | None = None


def resolve_roles(
    df: pl.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    by: str | None = None,
    freq: str | None = None,
    weight: str | None = None,
    dropna: bool = True,
) -> RoleData:
    """Resolve optional By/Freq/Weight roles into a working frame."""
    columns = list(columns or [])
    for role in (by, freq, weight):
        if role and role not in df.columns:
            raise KeyError(role)
    required = [c for c in columns if c not in df.columns]
    if required:
        raise KeyError(f"Missing columns: {', '.join(required)}")
    keep = list(dict.fromkeys(columns + [c for c in (by, freq, weight) if c]))
    frame = df.select(keep) if keep else df.clone()
    if freq:
        counts = frame[freq].cast(pl.Float64, strict=False).fill_null(0).to_numpy()
        counts = np.rint(counts).astype("int64")
        if (counts < 0).any():
            raise ValueError("Frequency values cannot be negative.")
        repeated = np.repeat(np.arange(frame.height), counts)
        frame = pl.DataFrame({column: frame[column].gather(repeated) for column in frame.columns})
    if weight:
        frame = frame.with_columns(pl.col(weight).cast(pl.Float64, strict=False))
        negative = frame[weight].drop_nulls()
        if (negative < 0).any():
            raise ValueError("Weights cannot be negative.")
    if dropna and columns:
        frame = frame.drop_nulls(subset=columns)
    weights = frame[weight] if weight else None
    return RoleData(frame=frame, weight=weights, by=by, row_ids=list(range(frame.height)))


def weighted_mean(values: Iterable[float], weights: Iterable[float] | None = None) -> float:
    array = _float_array(list(values))
    if weights is None:
        return float(np.nanmean(array)) if np.isfinite(array).any() else float("nan")
    weight_array = _float_array(list(weights))
    if len(weight_array) != len(array):
        raise ValueError("Weights and values must have the same length.")
    valid = np.isfinite(array) & np.isfinite(weight_array)
    if not valid.any() or float(np.sum(weight_array[valid])) == 0:
        return float("nan")
    return float(np.average(array[valid], weights=weight_array[valid]))


def weighted_std(values: Iterable[float], weights: Iterable[float] | None = None) -> float:
    array = _float_array(list(values))
    if weights is None:
        valid = array[np.isfinite(array)]
        return float(np.std(valid, ddof=1)) if len(valid) > 1 else float("nan")
    weight_array = _float_array(list(weights))
    if len(weight_array) != len(array):
        raise ValueError("Weights and values must have the same length.")
    valid = np.isfinite(array) & np.isfinite(weight_array)
    if valid.sum() < 2 or float(np.sum(weight_array[valid])) == 0:
        return float("nan")
    values_valid = array[valid]
    weights_valid = weight_array[valid]
    mean = np.average(values_valid, weights=weights_valid)
    variance = np.average((values_valid - mean) ** 2, weights=weights_valid)
    denominator = 1.0 - np.sum(weights_valid**2) / (np.sum(weights_valid) ** 2)
    return float(np.sqrt(variance / denominator)) if denominator > 0 else float("nan")
