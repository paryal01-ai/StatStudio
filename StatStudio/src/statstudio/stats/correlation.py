from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import polars as pl
from scipy import stats
from statsmodels.stats.multitest import multipletests

from statstudio.core import dtypes
from statstudio.stats.results import AnalysisResult


def _numeric_frame(df: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    return df.select([pl.col(column).cast(pl.Float64, strict=False) for column in columns])


def _matrix_frame(values: np.ndarray, columns: Sequence[str]) -> pl.DataFrame:
    frame = pl.DataFrame({column: values[:, index] for index, column in enumerate(columns)})
    return frame.with_columns(pl.Series("Variable", list(columns))).select(["Variable", *columns])


def correlation_matrix(
    df: pl.DataFrame,
    columns: Sequence[str] | None = None,
    method: str = "pearson",
    covariance: bool = False,
) -> AnalysisResult:
    method = method.lower()
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("Method must be pearson, spearman, or kendall.")
    if columns is None:
        columns = [
            str(c)
            for c in df.columns
            if dtypes.is_numeric(df.schema[c])
        ]
    columns = [c for c in columns if c in df.columns]
    if len(columns) < 2:
        raise ValueError("Choose at least two numeric columns.")
    numeric = _numeric_frame(df, columns)
    size = len(columns)
    corr = np.full((size, size), np.nan)
    pvalues = np.full((size, size), np.nan)
    counts = np.zeros((size, size), dtype=int)
    for i, first in enumerate(columns):
        for j, second in enumerate(columns):
            if i == j:
                counts[i, j] = int(numeric[first].drop_nulls().drop_nans().len())
                corr[i, j] = 1.0
                pvalues[i, j] = 0.0
                continue
            pair = numeric.select([pl.col(first), pl.col(second)]).drop_nulls().drop_nans().to_numpy()
            counts[i, j] = len(pair)
            if len(pair) < 3:
                continue
            if method == "pearson":
                statistic, pvalue = stats.pearsonr(pair[:, 0], pair[:, 1])
            elif method == "spearman":
                statistic, pvalue = stats.spearmanr(pair[:, 0], pair[:, 1])
            else:
                statistic, pvalue = stats.kendalltau(pair[:, 0], pair[:, 1])
            corr[i, j] = statistic
            pvalues[i, j] = pvalue
    adjusted = pvalues.copy()
    upper = [(i, j) for i in range(size) for j in range(i + 1, size)]
    raw_p = [pvalues[i, j] for i, j in upper if not dtypes.is_missing(pvalues[i, j])]
    if raw_p:
        corrected = multipletests(raw_p, method="fdr_bh")[1]
        iterator = iter(corrected)
        for i, j in upper:
            if not dtypes.is_missing(pvalues[i, j]):
                value = float(next(iterator))
                adjusted[i, j] = value
                adjusted[j, i] = value
    ci_low = np.full((size, size), np.nan)
    ci_high = np.full((size, size), np.nan)
    if method == "pearson":
        for i, first in enumerate(columns):
            for j in range(i + 1, size):
                value = corr[i, j]
                n = counts[i, j]
                if dtypes.is_missing(value) or n <= 3 or abs(value) >= 1:
                    continue
                z_value = stats.norm.ppf(0.975)
                center = math.atanh(float(value))
                se = 1 / math.sqrt(n - 3)
                low, high = math.tanh(center - z_value * se), math.tanh(center + z_value * se)
                ci_low[i, j] = ci_low[j, i] = low
                ci_high[i, j] = ci_high[j, i] = high
    result = AnalysisResult(
        title=f"{method.title()} Correlation",
        analysis_type="correlation",
        params={"columns": list(columns), "method": method, "covariance": bool(covariance)},
    )
    corr_table = _matrix_frame(corr, columns)
    p_table = _matrix_frame(pvalues, columns)
    adjusted_table = _matrix_frame(adjusted, columns)
    count_table = _matrix_frame(counts, columns)
    result.add_table("Correlation Matrix", corr_table)
    result.add_table("p-values", p_table)
    result.add_table("FDR-adjusted p-values", adjusted_table)
    if method == "pearson":
        result.add_table("Fisher 95% CI Low", _matrix_frame(ci_low, columns))
        result.add_table("Fisher 95% CI High", _matrix_frame(ci_high, columns))
    else:
        result.notes = "Fisher z confidence intervals are only reported for Pearson correlations."
    result.add_table("Pairwise N", count_table)
    result.add_plot("correlation_heatmap", {"columns": list(columns), "method": method}, title="Correlation Heatmap", data=numeric)
    if len(columns) <= 6:
        result.add_plot("pairplot", {"columns": list(columns)}, title="Scatterplot Matrix", data=numeric)
    strongest = _strongest_pair(columns, corr, pvalues)
    if strongest:
        result.summary = (
            f"Strongest association: {strongest[0]} and {strongest[1]} "
            f"(r = {strongest[2]:.3f}, p = {strongest[3]:.4g})."
        )
    else:
        result.summary = f"Computed {method} correlations for {len(columns)} variables."
    if covariance:
        covariance_result = covariance_matrix(df, columns)
        result.tables.extend(covariance_result.tables)
    return result


def _strongest_pair(columns: Sequence[str], corr: np.ndarray, pvalues: np.ndarray):
    best = None
    for i, first in enumerate(columns):
        for j in range(i + 1, len(columns)):
            value = corr[i, j]
            if dtypes.is_missing(value):
                continue
            if best is None or abs(value) > abs(best[2]):
                best = (first, columns[j], value, pvalues[i, j])
    return best


def covariance_matrix(df: pl.DataFrame, columns: Sequence[str] | None = None) -> AnalysisResult:
    if columns is None:
        columns = [str(c) for c in df.columns if dtypes.is_numeric(df.schema[c])]
    numeric = _numeric_frame(df, columns)
    size = len(columns)
    covariance = np.full((size, size), np.nan)
    for i in range(size):
        for j in range(i, size):
            if i == j:
                pair = numeric[columns[i]].drop_nulls().drop_nans().to_numpy()
                value = float(np.var(pair, ddof=1)) if len(pair) > 1 else np.nan
            else:
                pair = numeric.select([pl.col(columns[i]), pl.col(columns[j])]).drop_nulls().drop_nans().to_numpy()
                value = float(np.cov(pair, rowvar=False, ddof=1)[0, 1]) if len(pair) > 1 else np.nan
            covariance[i, j] = value
            covariance[j, i] = value
    table = _matrix_frame(covariance, columns)
    result = AnalysisResult(title="Covariance Matrix", analysis_type="covariance", params={"columns": list(columns)})
    result.add_table("Covariance", table)
    return result
