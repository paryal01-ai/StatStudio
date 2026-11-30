from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

_SAFE_Q_NAME = re.compile(r'Q\("([A-Za-z_][A-Za-z0-9_]*)"\)')


def display_formula(value: Any) -> str:
    return _SAFE_Q_NAME.sub(r"\1", str(value))


def moment_skewness(values: pd.Series) -> float:
    center = float(values.mean())
    spread = float(values.std(ddof=1))
    if not np.isfinite(spread) or spread <= 0:
        return np.nan
    moments = (values - center) / spread
    return float(np.mean(moments**3))


def moment_kurtosis(values: pd.Series) -> float:
    center = float(values.mean())
    spread = float(values.std(ddof=1))
    if not np.isfinite(spread) or spread <= 0:
        return np.nan
    moments = (values - center) / spread
    return float(np.mean(moments**4) - 3.0)


def numeric_frame(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    result = pd.DataFrame(index=df.index)
    for column in columns:
        if column not in df.columns:
            raise KeyError(column)
        result[column] = pd.to_numeric(df[column], errors="coerce")
    return result


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [str(c) for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return [str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]




def p_stars(p: float) -> str:
    if p is None or pd.isna(p):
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
    frame: pd.DataFrame
    weight: pd.Series | None = None
    by: str | None = None
    row_ids: list[object] | None = None


def resolve_roles(
    df: pd.DataFrame,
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
    frame = df.loc[:, keep].copy() if keep else df.copy()
    if freq:
        counts = pd.to_numeric(frame[freq], errors="coerce").fillna(0)
        counts = np.rint(counts).astype("int64")
        if (counts < 0).any():
            raise ValueError("Frequency values cannot be negative.")
        frame = frame.loc[frame.index.repeat(counts.to_numpy())].reset_index(drop=True)
    if weight:
        frame[weight] = pd.to_numeric(frame[weight], errors="coerce")
        if (frame[weight].dropna() < 0).any():
            raise ValueError("Weights cannot be negative.")
    if dropna and columns:
        frame = frame.dropna(subset=columns)
    weights = frame[weight] if weight else None
    return RoleData(frame=frame, weight=weights, by=by, row_ids=list(frame.index))


def weighted_mean(values: Iterable[float], weights: Iterable[float] | None = None) -> float:
    array = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(dtype=float)
    if weights is None:
        return float(np.nanmean(array)) if np.isfinite(array).any() else float("nan")
    weight_array = pd.to_numeric(pd.Series(list(weights)), errors="coerce").to_numpy(dtype=float)
    if len(weight_array) != len(array):
        raise ValueError("Weights and values must have the same length.")
    valid = np.isfinite(array) & np.isfinite(weight_array)
    if not valid.any() or float(np.sum(weight_array[valid])) == 0:
        return float("nan")
    return float(np.average(array[valid], weights=weight_array[valid]))


def weighted_std(values: Iterable[float], weights: Iterable[float] | None = None) -> float:
    array = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(dtype=float)
    if weights is None:
        return float(pd.Series(array).std(ddof=1))
    weight_array = pd.to_numeric(pd.Series(list(weights)), errors="coerce").to_numpy(dtype=float)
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
