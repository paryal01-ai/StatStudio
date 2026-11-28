from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from statstudio.stats.common import moment_kurtosis, moment_skewness, numeric_columns, numeric_frame, resolve_roles, weighted_mean, weighted_std
from statstudio.stats.results import AnalysisResult


def _summary_rows(series: pd.Series, label: str, group: str = "", weights: pd.Series | None = None) -> dict[str, object]:
    numeric_values = pd.to_numeric(series, errors="coerce")
    valid = numeric_values.notna()
    if weights is not None:
        valid = valid & pd.Series(weights, index=series.index).notna()
    values = numeric_values[valid]
    n = int(values.count())
    missing = int(numeric_values.isna().sum())
    if n == 0:
        return {
            "Variable": label,
            "Group": group,
            "N": 0,
            "Missing": missing,
            "Mean": np.nan,
            "Std Dev": np.nan,
            "Min": np.nan,
            "Q1": np.nan,
            "Median": np.nan,
            "Q3": np.nan,
            "Max": np.nan,
            "Skewness": np.nan,
            "Kurtosis": np.nan,
            "CI Low": np.nan,
            "CI High": np.nan,
        }
    weights_valid = weights[valid] if weights is not None else None
    mean = weighted_mean(values, weights_valid)
    std = weighted_std(values, weights_valid) if n > 1 else np.nan
    effective_n = float(n)
    if weights_valid is not None:
        weight_array = pd.to_numeric(weights_valid, errors="coerce").to_numpy(dtype=float)
        total_weight = float(weight_array.sum())
        squared_weight = float(np.sum(weight_array**2))
        if squared_weight > 0:
            effective_n = total_weight**2 / squared_weight
    if effective_n > 1 and std and np.isfinite(std):
        ci_low, ci_high = stats.t.interval(0.95, effective_n - 1, loc=mean, scale=std / np.sqrt(effective_n))
    else:
        ci_low = ci_high = np.nan
    if weights_valid is None:
        minimum = float(values.min())
        q1 = float(values.quantile(0.25))
        median = float(values.median())
        q3 = float(values.quantile(0.75))
        maximum = float(values.max())
        sum_squares = float(np.sum((values - mean) ** 2))
        trimmed_mean = float(stats.trim_mean(values, 0.1))
        mssd = float(np.mean(np.diff(values) ** 2)) if n > 1 else np.nan
        skewness = moment_skewness(values) if n > 2 else np.nan
        kurtosis = moment_kurtosis(values) if n > 3 else np.nan
    else:
        weight_array = pd.to_numeric(weights_valid, errors="coerce").to_numpy(dtype=float)
        valid_weight = np.isfinite(weight_array) & (weight_array > 0)
        weighted_values = values.to_numpy(dtype=float)[valid_weight]
        weighted = weight_array[valid_weight]
        order = np.argsort(weighted_values, kind="stable")
        sorted_values = weighted_values[order]
        sorted_weights = weighted[order]
        total_weight = float(sorted_weights.sum())

        def weighted_quantile(q: float) -> float:
            if total_weight <= 0 or not len(sorted_values):
                return np.nan
            positions = (np.cumsum(sorted_weights) - 0.5 * sorted_weights) / total_weight
            return float(np.interp(q, positions, sorted_values))

        minimum = float(sorted_values[0]) if len(sorted_values) else np.nan
        q1 = weighted_quantile(0.25)
        median = weighted_quantile(0.5)
        q3 = weighted_quantile(0.75)
        maximum = float(sorted_values[-1]) if len(sorted_values) else np.nan
        centered = sorted_values - mean
        sum_squares = float(np.sum(sorted_weights * centered**2)) if total_weight else np.nan
        variance = sum_squares / total_weight if total_weight else np.nan
        if variance and np.isfinite(variance) and variance > 0:
            skewness = float(np.sum(sorted_weights * centered**3) / total_weight / variance**1.5) if n > 2 else np.nan
            kurtosis = float(np.sum(sorted_weights * centered**4) / total_weight / variance**2 - 3.0) if n > 3 else np.nan
        else:
            skewness = kurtosis = np.nan
        trimmed_mean = np.nan
        mssd = np.nan
    return {
        "Variable": label,
        "Group": group,
        "N": n,
        "Missing": missing,
        "Mean": mean,
        "Std Dev": std,
        "Std Error": std / np.sqrt(effective_n) if effective_n and std and np.isfinite(std) else np.nan,
        "CV": std / mean if mean else np.nan,
        "Min": minimum,
        "Q1": q1,
        "Median": median,
        "Q3": q3,
        "Max": maximum,
        "Range": maximum - minimum,
        "Sum of Squares": sum_squares,
        "Trimmed Mean": trimmed_mean,
        "MSSD": mssd,
        "Skewness": skewness,
        "Kurtosis": kurtosis,
        "CI Low": float(ci_low),
        "CI High": float(ci_high),
    }


def describe(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    group: str | None = None,
    weight: str | None = None,
    freq: str | None = None,
) -> AnalysisResult:
    if columns is None:
        columns = numeric_columns(df)
    columns = [c for c in columns if c in df.columns]
    if not columns:
        raise ValueError("Choose at least one numeric column.")
    roles = resolve_roles(
        df,
        columns + ([group] if group else []),
        freq=freq,
        weight=weight,
        dropna=False,
    )
    frame = roles.frame
    rows: list[dict[str, object]] = []
    weights = roles.weight
    if group and group in frame.columns:
        for group_value, chunk in frame.groupby(group, dropna=False, sort=True):
            label = "Missing" if pd.isna(group_value) else str(group_value)
            for column in columns:
                chunk_weights = weights.reindex(chunk.index) if weights is not None else None
                rows.append(_summary_rows(chunk[column], column, label, chunk_weights))
    else:
        for column in columns:
            rows.append(_summary_rows(frame[column], column, weights=weights))
    summary_frame = pd.DataFrame(rows)
    result = AnalysisResult(
        title="Descriptive Statistics",
        analysis_type="descriptive",
        source_table="",
        params={"columns": list(columns), "group": group, "weight": weight, "freq": freq},
    )
    result.add_table("Summary Statistics", summary_frame)
    if group and group in frame.columns:
        for column in columns:
            result.add_plot(
                "box",
                {"column": column, "group": group},
                title=f"{column} by {group}",
                data=frame,
            )
    else:
        for column in columns:
            result.add_plot("histogram", {"column": column}, title=f"Distribution of {column}", data=frame)
    numeric = numeric_frame(frame, columns)
    correlation = numeric.corr(numeric_only=True)
    if len(columns) > 1:
        result.add_table("Correlations", correlation.reset_index().rename(columns={"index": "Variable"}))
        result.add_plot("correlation_heatmap", {"columns": list(columns)}, title="Correlation Heatmap", data=frame)
    result.summary = (
        f"Summary for {len(columns)} variable(s)"
        + (f" grouped by {group}" if group else "")
        + f". Total rows: {len(frame)}."
    )
    return result


def frequency_table(df: pd.DataFrame, column: str, max_levels: int = 50) -> AnalysisResult:
    if column not in df.columns:
        raise KeyError(column)
    series = df[column]
    missing_count = int(series.isna().sum())
    non_missing = series.dropna().astype(str)
    all_counts = non_missing.value_counts()
    if missing_count:
        missing_label = "(missing)"
        index = 2
        while missing_label in all_counts.index:
            missing_label = f"(missing {index})"
            index += 1
        all_counts.loc[missing_label] = missing_count
        all_counts = all_counts.sort_values(ascending=False, kind="stable")
    counts = all_counts.head(max_levels)
    frame = counts.rename_axis(column).reset_index(name="Count")
    frame["Percent"] = (frame["Count"] / len(df) * 100).round(3)
    if len(all_counts) > max_levels:
        omitted = int(all_counts.iloc[max_levels:].sum())
        other_percent = round(100.0 - float(frame["Percent"].sum()), 3)
        other = pd.DataFrame([{column: "(other levels)", "Count": omitted, "Percent": other_percent}])
        frame = pd.concat([frame, other], ignore_index=True)
    result = AnalysisResult(
        title=f"Distribution of {column}",
        analysis_type="frequency",
        params={"column": column, "max_levels": max_levels},
    )
    result.add_table("Frequency", frame)
    result.add_plot("bar", {"x": column, "y": "Count"}, title=f"Counts of {column}", data=frame)
    result.summary = f"{int(len(df) - missing_count)} non-missing values across {len(all_counts)} levels ({missing_count} missing)."
    if len(all_counts) > max_levels:
        result.notes = f"Showing the {max_levels} most frequent of {len(all_counts)} levels; {len(all_counts) - max_levels} level(s) are omitted."
    return result


def grouped_summary(
    df: pd.DataFrame,
    response: str,
    group: str,
    aggregate: str = "mean",
) -> AnalysisResult:
    if response not in df.columns or group not in df.columns:
        raise KeyError("Response or group column missing.")
    frame = df.copy()
    frame[response] = pd.to_numeric(frame[response], errors="coerce")
    grouped = frame.groupby(group, dropna=False)[response]
    aggregate = aggregate.lower()
    if aggregate not in {"mean", "median", "sum", "count", "std", "min", "max"}:
        raise ValueError(f"Unsupported aggregate: {aggregate}")
    if aggregate == "mean":
        table = grouped.agg(["count", "mean", "std", "min", "median", "max"]).reset_index()
        table.columns = [group, "N", "Mean", "Std Dev", "Min", "Median", "Max"]
        result = AnalysisResult(
            title=f"{response} by {group}",
            analysis_type="grouped_summary",
            params={"response": response, "group": group, "aggregate": aggregate},
        )
        result.add_table("Group Summary", table)
        result.add_plot("bar", {"x": group, "y": "Mean", "error": "Std Dev"}, title=f"Mean {response} by {group}", data=table)
        return result
    values = grouped.agg(aggregate).reset_index(name=aggregate.title())
    result = AnalysisResult(
        title=f"{response} by {group}",
        analysis_type="grouped_summary",
        params={"response": response, "group": group, "aggregate": aggregate},
    )
    result.add_table("Group Summary", values)
    result.add_plot("bar", {"x": group, "y": aggregate.title()}, title=f"{aggregate.title()} {response} by {group}", data=values)
    return result
