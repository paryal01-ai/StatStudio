from __future__ import annotations

from typing import Sequence

import numpy as np
import polars as pl
from scipy import stats

from statstudio.core import dtypes
from statstudio.stats.common import moment_kurtosis, moment_skewness, numeric_columns, resolve_roles, weighted_mean, weighted_std
from statstudio.stats.results import AnalysisResult, PlotSpec, ResultPanel, ResultTable


def _group_levels(frame: pl.DataFrame, column: str) -> list[object]:
    levels = frame[column].unique().to_list()
    non_missing = [value for value in levels if not dtypes.is_missing(value)]
    missing = [value for value in levels if dtypes.is_missing(value)]
    try:
        non_missing = sorted(non_missing)
    except TypeError:
        non_missing = sorted(non_missing, key=str)
    return non_missing + ([missing[0]] if missing else [])


def _group_chunk(frame: pl.DataFrame, column: str, level: object) -> pl.DataFrame:
    if dtypes.is_missing(level):
        mask = pl.col(column).is_null()
        if dtypes.is_float(frame.schema[column]):
            mask = mask | pl.col(column).is_nan()
        return frame.filter(mask)
    return frame.filter(pl.col(column) == level)


def _summary_rows(series: pl.Series, label: str, group: str = "", weights: pl.Series | None = None) -> dict[str, object]:
    numeric_values = series.cast(pl.Float64, strict=False).to_numpy()
    valid = ~np.isnan(numeric_values)
    if weights is not None:
        weight_array = weights.cast(pl.Float64, strict=False).to_numpy()
        valid = valid & ~np.isnan(weight_array)
    values = numeric_values[valid]
    n = int(values.size)
    missing = int(np.isnan(numeric_values).sum())
    if n == 0:
        return {
            "Variable": label,
            "Group": group,
            "N": 0,
            "Missing": missing,
            "Mean": np.nan,
            "Std Dev": np.nan,
            "Std Error": np.nan,
            "CV": np.nan,
            "Min": np.nan,
            "Q1": np.nan,
            "Median": np.nan,
            "Q3": np.nan,
            "Max": np.nan,
            "Range": np.nan,
            "Sum of Squares": np.nan,
            "Trimmed Mean": np.nan,
            "MSSD": np.nan,
            "Skewness": np.nan,
            "Kurtosis": np.nan,
            "CI Low": np.nan,
            "CI High": np.nan,
        }
    weights_valid = weight_array[valid] if weights is not None else None
    mean = weighted_mean(values, weights_valid)
    std = weighted_std(values, weights_valid) if n > 1 else np.nan
    effective_n = float(n)
    if weights_valid is not None:
        total_weight = float(weights_valid.sum())
        squared_weight = float(np.sum(weights_valid**2))
        if squared_weight > 0:
            effective_n = total_weight**2 / squared_weight
    if effective_n > 1 and std and np.isfinite(std):
        ci_low, ci_high = stats.t.interval(0.95, effective_n - 1, loc=mean, scale=std / np.sqrt(effective_n))
    else:
        ci_low = ci_high = np.nan
    if weights_valid is None:
        minimum = float(values.min())
        q1 = float(np.quantile(values, 0.25))
        median = float(np.median(values))
        q3 = float(np.quantile(values, 0.75))
        maximum = float(values.max())
        sum_squares = float(np.sum((values - mean) ** 2))
        trimmed_mean = float(stats.trim_mean(values, 0.1))
        mssd = float(np.mean(np.diff(values) ** 2)) if n > 1 else np.nan
        skewness = moment_skewness(values) if n > 2 else np.nan
        kurtosis = moment_kurtosis(values) if n > 3 else np.nan
    else:
        valid_weight = np.isfinite(weights_valid) & (weights_valid > 0)
        weighted_values = values[valid_weight]
        weighted = weights_valid[valid_weight]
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


def _statistic_names(row: dict[str, object]) -> list[str]:
    return [key for key in row if key not in {"Variable", "Group"}]


def _as_number(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _vertical_table(entries: list[tuple[str, dict[str, object]]]) -> pl.DataFrame:
    """Turn per-group summary dicts into a vertical statistic-by-group table."""
    if not entries:
        return pl.DataFrame()
    names = _statistic_names(entries[0][1])
    if len(entries) == 1 and entries[0][0] == "":
        row = entries[0][1]
        return pl.DataFrame({"Statistic": names, "Value": [_as_number(row[name]) for name in names]})
    data: dict[str, list[object]] = {"Statistic": names}
    for label, row in entries:
        data[label] = [_as_number(row[name]) for name in names]
    return pl.DataFrame(data)


def describe(
    df: pl.DataFrame,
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
    panels: list[ResultPanel] = []
    grouped = bool(group and group in frame.columns)
    if grouped:
        levels = _group_levels(frame, group)
        row_by_key: dict[tuple[str, int], dict[str, object]] = {}
        for column in columns:
            entries: list[tuple[str, dict[str, object]]] = []
            for level_index, group_value in enumerate(levels):
                label = "Missing" if dtypes.is_missing(group_value) else str(group_value)
                chunk = _group_chunk(frame, group, group_value)
                chunk_weights = chunk[weight] if weight else None
                row = _summary_rows(chunk[column], column, label, chunk_weights)
                row_by_key[(column, level_index)] = row
                entries.append((label, row))
            plot = PlotSpec(
                kind="box",
                params={"column": column, "group": group},
                title=f"{column} by {group}",
                data=frame,
            )
            table = ResultTable(title=column, frame=_vertical_table(entries))
            panels.append(ResultPanel(title=column, table=table, plot=plot))
        rows = [row_by_key[(column, index)] for index in range(len(levels)) for column in columns]
    else:
        weights = frame[weight] if weight else None
        for column in columns:
            row = _summary_rows(frame[column], column, weights=weights)
            rows.append(row)
            plot = PlotSpec(
                kind="histogram",
                params={"column": column},
                title=f"Distribution of {column}",
                data=frame,
            )
            table = ResultTable(title=column, frame=_vertical_table([("", row)]))
            panels.append(ResultPanel(title=column, table=table, plot=plot))
    summary_frame = pl.DataFrame(rows)
    result = AnalysisResult(
        title="Descriptive Statistics",
        analysis_type="descriptive",
        source_table="",
        params={"columns": list(columns), "group": group, "weight": weight, "freq": freq},
    )
    result.add_table("Summary Statistics", summary_frame, include_in_view=False)
    for panel in panels:
        result.panels.append(panel)
        if panel.plot is not None:
            result.plots.append(panel.plot)
    if len(columns) > 1:
        numeric = frame.select([pl.col(column).cast(pl.Float64, strict=False) for column in columns])
        correlation = numeric.corr()
        correlation_table = correlation.with_columns(
            pl.Series("Variable", correlation.columns)
        ).select(["Variable", *correlation.columns])
        result.add_table("Correlations", correlation_table)
        result.add_plot("correlation_heatmap", {"columns": list(columns)}, title="Correlation Heatmap", data=frame)
    result.summary = (
        f"Summary for {len(columns)} variable(s)"
        + (f" grouped by {group}" if group else "")
        + f". Total rows: {len(frame)}."
    )
    return result


def frequency_table(df: pl.DataFrame, column: str, max_levels: int = 50) -> AnalysisResult:
    if column not in df.columns:
        raise KeyError(column)
    series = df[column]
    if dtypes.is_float(series.dtype):
        raw_values = series.cast(pl.Float64, strict=False).to_numpy()
        missing_count = int(np.isnan(raw_values).sum())
        non_missing = pl.Series(column, raw_values[~np.isnan(raw_values)]).cast(pl.Utf8)
    else:
        missing_count = int(series.is_null().sum())
        non_missing = series.drop_nulls().cast(pl.Utf8)
    counts = non_missing.value_counts().rename({"count": "Count"})
    if missing_count:
        missing_label = "(missing)"
        existing = set(counts[column].to_list())
        index = 2
        while missing_label in existing:
            missing_label = f"(missing {index})"
            index += 1
        missing_row = pl.DataFrame({column: [missing_label], "Count": [missing_count]})
        counts = pl.concat([counts, missing_row], how="vertical_relaxed")
    counts = counts.sort("Count", descending=True, maintain_order=True)
    total_levels = counts.height
    frame = counts.head(max_levels)
    frame = frame.with_columns((pl.col("Count") / len(df) * 100).round(3).alias("Percent"))
    if total_levels > max_levels:
        omitted = int(counts.slice(max_levels)["Count"].sum())
        other_percent = round(100.0 - float(frame["Percent"].sum()), 3)
        other = pl.DataFrame({column: ["(other levels)"], "Count": [omitted], "Percent": [other_percent]})
        frame = pl.concat([frame, other], how="vertical_relaxed")
    result = AnalysisResult(
        title=f"Distribution of {column}",
        analysis_type="frequency",
        params={"column": column, "max_levels": max_levels},
    )
    result.add_table("Frequency", frame)
    result.add_plot("bar", {"x": column, "y": "Count"}, title=f"Counts of {column}", data=frame)
    result.summary = f"{int(len(df) - missing_count)} non-missing values across {total_levels} levels ({missing_count} missing)."
    if total_levels > max_levels:
        result.notes = f"Showing the {max_levels} most frequent of {total_levels} levels; {total_levels - max_levels} level(s) are omitted."
    return result


def grouped_summary(
    df: pl.DataFrame,
    response: str,
    group: str,
    aggregate: str = "mean",
) -> AnalysisResult:
    if response not in df.columns or group not in df.columns:
        raise KeyError("Response or group column missing.")
    frame = df.with_columns(pl.col(response).cast(pl.Float64, strict=False).alias(response))
    aggregate = aggregate.lower()
    if aggregate not in {"mean", "median", "sum", "count", "std", "min", "max"}:
        raise ValueError(f"Unsupported aggregate: {aggregate}")
    if aggregate == "mean":
        table = frame.group_by(group, maintain_order=True).agg(
            pl.col(response).count().alias("N"),
            pl.col(response).mean().alias("Mean"),
            pl.col(response).std().alias("Std Dev"),
            pl.col(response).min().alias("Min"),
            pl.col(response).median().alias("Median"),
            pl.col(response).max().alias("Max"),
        )
        table = table.sort(group, nulls_last=True)
        result = AnalysisResult(
            title=f"{response} by {group}",
            analysis_type="grouped_summary",
            params={"response": response, "group": group, "aggregate": aggregate},
        )
        result.add_table("Group Summary", table)
        result.add_plot("bar", {"x": group, "y": "Mean", "error": "Std Dev"}, title=f"Mean {response} by {group}", data=table)
        return result
    expressions = {
        "median": pl.col(response).median(),
        "sum": pl.col(response).sum(),
        "count": pl.col(response).count(),
        "std": pl.col(response).std(),
        "min": pl.col(response).min(),
        "max": pl.col(response).max(),
    }
    values = frame.group_by(group, maintain_order=True).agg(expressions[aggregate].alias(aggregate.title()))
    values = values.sort(group, nulls_last=True)
    result = AnalysisResult(
        title=f"{response} by {group}",
        analysis_type="grouped_summary",
        params={"response": response, "group": group, "aggregate": aggregate},
    )
    result.add_table("Group Summary", values)
    result.add_plot("bar", {"x": group, "y": aggregate.title()}, title=f"{aggregate.title()} {response} by {group}", data=values)
    return result
