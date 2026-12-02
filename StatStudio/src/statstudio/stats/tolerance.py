from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats

from statstudio.stats.results import AnalysisResult


def _normal_factor(n: int, coverage: float, confidence: float, sided: str) -> float:
    if n < 2:
        raise ValueError("At least two observations are required.")
    if sided != "two-sided":
        z_value = stats.norm.ppf(coverage)
        delta = z_value * math.sqrt(n)
        return float(stats.nct.ppf(confidence, n - 1, delta) / math.sqrt(n))
    z_value = stats.norm.ppf((1 + coverage) / 2)
    chi_value = stats.chi2.ppf(1 - confidence, n - 1)
    if chi_value <= 0:
        raise ValueError("Invalid confidence level.")
    return float(z_value * math.sqrt((n - 1) * (1 + 1 / n) / chi_value))


def _values(series: pl.Series) -> np.ndarray:
    raw = series.cast(pl.Float64, strict=False).to_numpy()
    return raw[~np.isnan(raw)]


def tolerance_interval(
    df: pl.DataFrame,
    column: str,
    coverage: float = 0.95,
    confidence: float = 0.95,
    sided: str = "two-sided",
    method: str = "normal",
) -> AnalysisResult:
    if column not in df.columns:
        raise KeyError(column)
    if not (0 < coverage < 1 and 0 < confidence < 1):
        raise ValueError("Coverage and confidence must be between 0 and 1.")
    if sided not in {"two-sided", "lower", "upper"}:
        raise ValueError("sided must be two-sided, lower, or upper.")
    method = method.lower()
    values = _values(df[column])
    n = len(values)
    if n < 2:
        raise ValueError("At least two observations are required.")
    order_label = "Parametric"
    achieved = confidence
    if method in {"normal", "parametric"}:
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1))
        factor = _normal_factor(n, coverage, confidence, sided)
        if sided == "two-sided":
            lower, upper = mean - factor * std, mean + factor * std
        elif sided == "lower":
            lower, upper = mean - factor * std, np.inf
        else:
            lower, upper = -np.inf, mean + factor * std
        method_label = "Normal tolerance interval"
    else:
        ordered = np.sort(values)
        tail = 1 if sided != "two-sided" else 2
        chosen = 1
        achieved = 0.0
        for k in range(1, n // tail + 1):
            alpha = n - tail * k + 1
            beta = tail * k
            probability = float(stats.beta.sf(coverage, alpha, beta)) if alpha > 0 else 0.0
            if k == 1:
                achieved = probability
            if probability >= confidence:
                chosen = k
                achieved = probability
                break
            if k == 1:
                achieved = probability
        if sided == "two-sided":
            lower, upper = float(ordered[chosen - 1]), float(ordered[-chosen])
            order_label = f"X({chosen}) and X({n - chosen + 1})"
        elif sided == "lower":
            lower, upper = float(ordered[chosen - 1]), np.inf
            order_label = f"X({chosen})"
        else:
            lower, upper = -np.inf, float(ordered[-chosen])
            order_label = f"X({n - chosen + 1})"
        factor = np.nan
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1))
        method_label = "Nonparametric tolerance interval"
    table = pl.DataFrame([{
        "Method": method_label,
        "N": n,
        "Mean": mean,
        "Std Dev": std,
        "Coverage": coverage,
        "Confidence": confidence,
        "Sided": sided,
        "K Factor": factor,
        "Order Statistics": order_label,
        "Achieved Confidence": achieved,
        "Lower Limit": lower,
        "Upper Limit": upper,
    }])
    result = AnalysisResult(
        title=f"Tolerance Interval: {column}",
        analysis_type="tolerance_interval",
        params={"column": column, "coverage": coverage, "confidence": confidence, "sided": sided, "method": method},
    )
    result.add_table("Tolerance Interval", table)
    result.add_plot("histogram", {"column": column}, title=f"Tolerance Interval: {column}", data=df)
    result.summary = (
        f"{method_label} for {coverage:.0%} coverage with {confidence:.0%} confidence: "
        f"[{lower:.6g}, {upper:.6g}]."
    )
    if method not in {"normal", "parametric"} and achieved + 1e-12 < confidence:
        result.notes = (
            f"The largest available distribution-free interval reaches "
            f"{achieved:.1%} confidence, below the requested {confidence:.1%}. "
            "Collect more observations to meet the requested confidence."
        )
    return result


def sample_size_tolerance(
    standard_deviation: float,
    margin: float,
    coverage: float = 0.95,
    confidence: float = 0.95,
    sided: str = "two-sided",
) -> AnalysisResult:
    if standard_deviation <= 0 or margin <= 0:
        raise ValueError("Standard deviation and margin must be positive.")
    for n in range(2, 1_000_000):
        factor = _normal_factor(n, coverage, confidence, sided)
        if factor * standard_deviation <= margin:
            break
    else:
        raise ValueError("Could not find a sample size.")
    result = AnalysisResult(
        title="Sample Size for Tolerance Interval",
        analysis_type="tolerance_sample_size",
        params={"standard_deviation": standard_deviation, "margin": margin, "coverage": coverage, "confidence": confidence, "sided": sided},
    )
    result.add_table(
        "Sample Size",
        pl.DataFrame([{
            "N": n,
            "Std Dev": standard_deviation,
            "Margin": margin,
            "Coverage": coverage,
            "Confidence": confidence,
            "K Factor": factor,
        }]),
    )
    result.summary = f"Requires {n} observations for a {coverage:.0%}/{confidence:.0%} tolerance interval within {margin:g}."
    return result
