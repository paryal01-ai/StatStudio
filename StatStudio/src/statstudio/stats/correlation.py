from __future__ import annotations

import math
from typing import Sequence

import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from statstudio.stats.results import AnalysisResult


def correlation_matrix(
    df: pd.DataFrame,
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
            if pd.api.types.is_numeric_dtype(df[c])
        ]
    columns = [c for c in columns if c in df.columns]
    if len(columns) < 2:
        raise ValueError("Choose at least two numeric columns.")
    numeric = df.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    corr = pd.DataFrame(index=columns, columns=columns, dtype=float)
    pvalues = pd.DataFrame(index=columns, columns=columns, dtype=float)
    counts = pd.DataFrame(index=columns, columns=columns, dtype=int)
    for i, first in enumerate(columns):
        for j, second in enumerate(columns):
            pair = numeric[[first, second]].dropna()
            counts.loc[first, second] = len(pair)
            if i == j:
                corr.loc[first, second] = 1.0
                pvalues.loc[first, second] = 0.0
                continue
            if len(pair) < 3:
                corr.loc[first, second] = float("nan")
                pvalues.loc[first, second] = float("nan")
                continue
            if method == "pearson":
                statistic, pvalue = stats.pearsonr(pair[first], pair[second])
            elif method == "spearman":
                statistic, pvalue = stats.spearmanr(pair[first], pair[second])
            else:
                statistic, pvalue = stats.kendalltau(pair[first], pair[second])
            corr.loc[first, second] = statistic
            pvalues.loc[first, second] = pvalue
    adjusted = pvalues.copy()
    upper = [(first, second) for i, first in enumerate(columns) for second in columns[i + 1 :]]
    raw_p = [pvalues.loc[first, second] for first, second in upper if pd.notna(pvalues.loc[first, second])]
    if raw_p:
        corrected = multipletests(raw_p, method="fdr_bh")[1]
        iterator = iter(corrected)
        for first, second in upper:
            if pd.notna(pvalues.loc[first, second]):
                value = float(next(iterator))
                adjusted.loc[first, second] = value
                adjusted.loc[second, first] = value
    ci_low = pd.DataFrame(index=columns, columns=columns, dtype=float)
    ci_high = pd.DataFrame(index=columns, columns=columns, dtype=float)
    if method == "pearson":
        for i, first in enumerate(columns):
            for second in columns[i + 1 :]:
                value = corr.loc[first, second]
                n = counts.loc[first, second]
                if pd.isna(value) or n <= 3 or abs(value) >= 1:
                    continue
                z_value = stats.norm.ppf(0.975)
                center = math.atanh(float(value))
                se = 1 / math.sqrt(n - 3)
                low, high = math.tanh(center - z_value * se), math.tanh(center + z_value * se)
                ci_low.loc[first, second] = ci_low.loc[second, first] = low
                ci_high.loc[first, second] = ci_high.loc[second, first] = high
    result = AnalysisResult(
        title=f"{method.title()} Correlation",
        analysis_type="correlation",
        params={"columns": list(columns), "method": method, "covariance": bool(covariance)},
    )
    corr_table = corr.reset_index().rename(columns={"index": "Variable"})
    p_table = pvalues.reset_index().rename(columns={"index": "Variable"})
    adjusted_table = adjusted.reset_index().rename(columns={"index": "Variable"})
    count_table = counts.reset_index().rename(columns={"index": "Variable"})
    result.add_table("Correlation Matrix", corr_table)
    result.add_table("p-values", p_table)
    result.add_table("FDR-adjusted p-values", adjusted_table)
    if method == "pearson":
        result.add_table("Fisher 95% CI Low", ci_low.reset_index().rename(columns={"index": "Variable"}))
        result.add_table("Fisher 95% CI High", ci_high.reset_index().rename(columns={"index": "Variable"}))
    else:
        result.notes = "Fisher z confidence intervals are only reported for Pearson correlations."
    result.add_table("Pairwise N", count_table)
    result.add_plot("correlation_heatmap", {"columns": list(columns), "method": method}, title="Correlation Heatmap", data=numeric)
    if len(columns) <= 6:
        result.add_plot("pairplot", {"columns": list(columns)}, title="Scatterplot Matrix", data=numeric)
    strongest = _strongest_pair(corr, pvalues)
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


def _strongest_pair(corr: pd.DataFrame, pvalues: pd.DataFrame):
    best = None
    for i, first in enumerate(corr.index):
        for second in corr.columns[i + 1 :]:
            value = corr.loc[first, second]
            if pd.isna(value):
                continue
            if best is None or abs(value) > abs(best[2]):
                best = (first, second, value, pvalues.loc[first, second])
    return best


def covariance_matrix(df: pd.DataFrame, columns: Sequence[str] | None = None) -> AnalysisResult:
    if columns is None:
        columns = [str(c) for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    numeric = df.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    table = numeric.cov().reset_index().rename(columns={"index": "Variable"})
    result = AnalysisResult(title="Covariance Matrix", analysis_type="covariance", params={"columns": list(columns)})
    result.add_table("Covariance", table)
    return result
