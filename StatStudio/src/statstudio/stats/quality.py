from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl
import statsmodels.formula.api as _smf
from scipy import stats as _scipy_stats

from statstudio.core import dtypes
from statstudio.stats.results import AnalysisResult


def _nullify_float(series: pl.Series) -> pl.Series:
    return series.fill_nan(None) if dtypes.is_float(series.dtype) else series


def _drop_frame_missing(frame: pl.DataFrame, subset: Sequence[str] | None = None) -> pl.DataFrame:
    names = list(subset) if subset is not None else list(frame.columns)
    expressions = [
        pl.col(name).fill_nan(None).alias(name)
        for name in names
        if dtypes.is_float(frame.schema[name])
    ]
    if expressions:
        frame = frame.with_columns(expressions)
    return frame.drop_nulls(subset=subset)


def _missing_label(series: pl.Series) -> pl.Series:
    return _nullify_float(series).cast(pl.Utf8).fill_null("Missing")


def _metric_frame(rows: list[tuple[Any, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "Metric": [str(metric) for metric, _ in rows],
            "Value": pl.Series([value for _, value in rows], dtype=pl.Object),
        }
    )

_A2 = {
    2: 1.880, 3: 1.023, 4: 0.729, 5: 0.577, 6: 0.483, 7: 0.419, 8: 0.373, 9: 0.337,
    10: 0.308, 11: 0.285, 12: 0.266, 13: 0.249, 14: 0.235, 15: 0.223, 16: 0.212,
    17: 0.203, 18: 0.194, 19: 0.187, 20: 0.180, 21: 0.173, 22: 0.167, 23: 0.162,
    24: 0.157, 25: 0.153,
}
_D3 = {
    2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0, 7: 0.076, 8: 0.136, 9: 0.184, 10: 0.223,
    11: 0.256, 12: 0.283, 13: 0.307, 14: 0.328, 15: 0.347, 16: 0.363, 17: 0.378,
    18: 0.391, 19: 0.403, 20: 0.415, 21: 0.425, 22: 0.434, 23: 0.443, 24: 0.451, 25: 0.459,
}
_D4 = {
    2: 3.267, 3: 2.574, 4: 2.282, 5: 2.114, 6: 2.004, 7: 1.924, 8: 1.864, 9: 1.816,
    10: 1.777, 11: 1.744, 12: 1.717, 13: 1.693, 14: 1.672, 15: 1.653, 16: 1.637,
    17: 1.622, 18: 1.608, 19: 1.597, 20: 1.585, 21: 1.575, 22: 1.566, 23: 1.557,
    24: 1.548, 25: 1.541,
}
_D2 = {
    2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326, 6: 2.534, 7: 2.704, 8: 2.847, 9: 2.970,
    10: 3.078, 11: 3.173, 12: 3.258, 13: 3.336, 14: 3.407, 15: 3.472, 16: 3.532,
    17: 3.588, 18: 3.640, 19: 3.689, 20: 3.735, 21: 3.778, 22: 3.819, 23: 3.858,
    24: 3.895, 25: 3.931,
}


def control_chart(
    df: pl.DataFrame,
    column: str,
    subgroup: str | None = None,
    chart: str = "individuals",
    sample_size: int | None = None,
    sample_size_column: str | None = None,
    rules: int = 8,
    lsl: float | None = None,
    usl: float | None = None,
    x_columns: Sequence[str] | None = None,
) -> AnalysisResult:
    """Legacy control-chart entry point.

    All chart types are delegated to :func:`spc_chart` so the requested chart
    cannot silently fall back to an Individuals chart.
    """
    normalized = str(chart or "individuals").lower()
    aliases = {"individuals": "imr", "individual": "imr"}
    normalized = aliases.get(normalized, normalized)
    supported = {
        "imr",
        "xbar_r",
        "xbar_s",
        "p",
        "np",
        "c",
        "u",
        "cusum",
        "ewma",
        "laney_p",
        "laney_u",
    }
    if normalized not in supported:
        raise ValueError(f"Unsupported control chart type: {chart}")
    if normalized in {"xbar_r", "xbar_s"} and not subgroup:
        raise ValueError(f"{normalized} charts require a subgroup column.")
    return spc_chart(
        df,
        column,
        normalized,
        subgroup,
        sample_size=sample_size,
        sample_size_column=sample_size_column,
        rules=rules,
        lsl=lsl,
        usl=usl,
        x_columns=x_columns,
    )


def process_capability(
    df: pl.DataFrame,
    column: str,
    lsl: float | None = None,
    usl: float | None = None,
    target: float | None = None,
) -> AnalysisResult:
    if column not in df.columns:
        raise KeyError(column)
    raw_values = _nullify_float(df[column].cast(pl.Float64, strict=False))
    values = raw_values.drop_nulls()
    if len(values) < 2:
        raise ValueError("At least two observations are required.")
    value_array = values.to_numpy()
    mean = float(np.mean(value_array))
    std_overall = float(np.std(value_array, ddof=1))
    moving_range = raw_values.diff().abs().filter(raw_values.is_not_null()).drop_nulls().to_numpy()
    std_within = float(np.mean(moving_range) / _D2[2]) if len(moving_range) else std_overall
    cp = (usl - lsl) / (6 * std_within) if lsl is not None and usl is not None and std_within else np.nan
    cpu = (usl - mean) / (3 * std_within) if usl is not None and std_within else np.nan
    cpl = (mean - lsl) / (3 * std_within) if lsl is not None and std_within else np.nan
    cpk = min(cpu, cpl) if np.isfinite(cpu) and np.isfinite(cpl) else (cpu if np.isfinite(cpu) else (cpl if np.isfinite(cpl) else np.nan))
    pp = (usl - lsl) / (6 * std_overall) if lsl is not None and usl is not None and std_overall else np.nan
    ppu = (usl - mean) / (3 * std_overall) if usl is not None and std_overall else np.nan
    ppl = (mean - lsl) / (3 * std_overall) if lsl is not None and std_overall else np.nan
    ppk = min(ppu, ppl) if np.isfinite(ppu) and np.isfinite(ppl) else (ppu if np.isfinite(ppu) else (ppl if np.isfinite(ppl) else np.nan))
    if lsl is not None and usl is not None:
        observed = float(np.mean((value_array >= lsl) & (value_array <= usl)))
    else:
        observed = np.nan
    table = pl.DataFrame(
        [
            {
                "N": len(values),
                "Mean": mean,
                "Std Dev (Within)": std_within,
                "Std Dev (Overall)": std_overall,
                "LSL": lsl,
                "Target": target,
                "USL": usl,
                "Cp": cp,
                "Cpk": cpk,
                "Pp": pp,
                "Ppk": ppk,
                "Observed Within Spec": observed,
            }
        ]
    )
    result = AnalysisResult(title=f"Process Capability: {column}", analysis_type="capability", params={"column": column, "lsl": lsl, "usl": usl, "target": target})
    result.add_table("Capability Indices", table)
    result.add_plot("capability", {"column": column, "lsl": lsl, "usl": usl, "target": target}, title=f"Capability Histogram: {column}", data=df)
    result.summary = f"Cp = {cp:.3g}, Cpk = {cpk:.3g}, Ppk = {ppk:.3g}, N = {len(values)}."
    return result


def pareto_chart(df: pl.DataFrame, column: str, max_categories: int = 30) -> AnalysisResult:
    if column not in df.columns:
        raise KeyError(column)
    counts = (
        df.select(_nullify_float(df[column]).fill_null("(missing)").cast(pl.Utf8).alias("Category"))
        .group_by("Category")
        .len(name="Count")
        .sort("Count", descending=True)
    )
    total = float(counts["Count"].sum())
    table = counts.head(max_categories)
    if total:
        table = table.with_columns((pl.col("Count") / total * 100).alias("Percent"))
    else:
        table = table.with_columns(pl.lit(np.nan).alias("Percent"))
    table = table.with_columns(pl.col("Percent").cum_sum().alias("Cumulative Percent"))
    result = AnalysisResult(title=f"Pareto Chart: {column}", analysis_type="pareto", params={"column": column, "max_categories": max_categories})
    result.add_table("Pareto Data", table)
    result.add_plot("pareto", {"category": "Category", "count": "Count", "cumulative": "Cumulative Percent"}, title=f"Pareto: {column}", data=table)
    result.summary = f"{len(table)} categories; the top category accounts for {float(table['Percent'][0]):.1f}%."
    return result


# Extended SPC constants -----------------------------------------------------
_C4 = {
    2: 0.7979, 3: 0.8862, 4: 0.9213, 5: 0.9400, 6: 0.9515, 7: 0.9594, 8: 0.9650,
    9: 0.9693, 10: 0.9727, 11: 0.9754, 12: 0.9776, 13: 0.9794, 14: 0.9810,
    15: 0.9823, 16: 0.9835, 17: 0.9845, 18: 0.9854, 19: 0.9862, 20: 0.9869,
    21: 0.9876, 22: 0.9882, 23: 0.9887, 24: 0.9892, 25: 0.9896,
}
_A3 = {
    2: 2.659, 3: 1.954, 4: 1.628, 5: 1.427, 6: 1.287, 7: 1.182, 8: 1.099,
    9: 1.032, 10: 0.975, 11: 0.927, 12: 0.886, 13: 0.850, 14: 0.817, 15: 0.789,
    16: 0.763, 17: 0.739, 18: 0.718, 19: 0.698, 20: 0.680, 21: 0.663, 22: 0.647,
    23: 0.633, 24: 0.619, 25: 0.606,
}
_B3 = {
    2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.030, 7: 0.118, 8: 0.185, 9: 0.239, 10: 0.284,
    11: 0.321, 12: 0.354, 13: 0.382, 14: 0.406, 15: 0.428, 16: 0.448, 17: 0.466,
    18: 0.482, 19: 0.497, 20: 0.510, 21: 0.523, 22: 0.534, 23: 0.545, 24: 0.555, 25: 0.565,
}
_B4 = {
    2: 3.267, 3: 2.568, 4: 2.266, 5: 2.089, 6: 1.970, 7: 1.882, 8: 1.815, 9: 1.761,
    10: 1.716, 11: 1.679, 12: 1.646, 13: 1.618, 14: 1.594, 15: 1.572, 16: 1.553,
    17: 1.534, 18: 1.518, 19: 1.503, 20: 1.490, 21: 1.477, 22: 1.466, 23: 1.455,
    24: 1.445, 25: 1.435,
}




def _run_rules(
    values: np.ndarray,
    center: float,
    ucl: float,
    lcl: float,
    rules: int = 8,
) -> list[str]:
    centers = np.full(len(values), center, dtype=float)
    ucls = np.full(len(values), ucl, dtype=float)
    lcls = np.full(len(values), lcl, dtype=float)
    return _run_rules_arrays(values, centers, ucls, lcls, rules=rules)


def _run_rules_arrays(
    values: np.ndarray,
    centers: np.ndarray,
    ucls: np.ndarray,
    lcls: np.ndarray,
    rules: int = 8,
) -> list[str]:
    values = np.asarray(values, dtype=float)
    centers = np.asarray(centers, dtype=float)
    ucls = np.asarray(ucls, dtype=float)
    lcls = np.asarray(lcls, dtype=float)
    count = len(values)
    status = ["ok"] * count
    if count == 0:
        return status
    sigma = np.where(np.isfinite(ucls - centers), (ucls - centers) / 3.0, np.nan)
    sigma = np.where(sigma > 0, sigma, np.nan)

    def mark(indices: list[int], label: str) -> None:
        for index in indices:
            if 0 <= index < count and status[index] == "ok":
                status[index] = label

    for index, value in enumerate(values):
        if np.isfinite(value) and (value > ucls[index] or value < lcls[index]):
            status[index] = "out"
    if rules <= 1:
        return status

    def finite(window: np.ndarray) -> bool:
        return bool(np.all(np.isfinite(window)))

    for start in range(0, count - 8):
        window = values[start:start + 9]
        sides = window - centers[start:start + 9]
        if finite(window) and (np.all(sides > 0) or np.all(sides < 0)):
            mark(list(range(start, start + 9)), "rule2")
    if rules <= 2:
        return status

    for start in range(0, count - 5):
        window = values[start:start + 6]
        diffs = np.diff(window)
        if finite(window) and (np.all(diffs > 0) or np.all(diffs < 0)):
            mark(list(range(start, start + 6)), "rule3")
    if rules <= 3:
        return status

    for start in range(0, count - 13):
        window = values[start:start + 14]
        diffs = np.diff(window)
        if finite(window) and np.all(diffs[1:] * diffs[:-1] < 0):
            mark(list(range(start, start + 14)), "rule4")
    if rules <= 4:
        return status

    for start in range(0, count - 2):
        window = values[start:start + 3]
        side = window - centers[start:start + 3]
        threshold = 2.0 * sigma[start:start + 3]
        if finite(window) and finite(threshold):
            if np.sum(side > threshold) >= 2 or np.sum(side < -threshold) >= 2:
                mark(list(range(start, start + 3)), "rule5")
    if rules <= 5:
        return status

    for start in range(0, count - 4):
        window = values[start:start + 5]
        side = window - centers[start:start + 5]
        threshold = sigma[start:start + 5]
        if finite(window) and finite(threshold):
            if np.sum(side > threshold) >= 4 or np.sum(side < -threshold) >= 4:
                mark(list(range(start, start + 5)), "rule6")
    if rules <= 6:
        return status

    for start in range(0, count - 14):
        window = values[start:start + 15]
        side = window - centers[start:start + 15]
        threshold = sigma[start:start + 15]
        if finite(window) and finite(threshold) and np.all(np.abs(side) < threshold):
            mark(list(range(start, start + 15)), "rule7")
    if rules <= 7:
        return status

    for start in range(0, count - 7):
        window = values[start:start + 8]
        side = window - centers[start:start + 8]
        threshold = sigma[start:start + 8]
        if finite(window) and finite(threshold):
            if np.all(np.abs(side) > threshold) or np.all(side > threshold) or np.all(side < -threshold):
                mark(list(range(start, start + 8)), "rule8")
    return status


def spc_chart(
    df: pl.DataFrame,
    column: str,
    chart: str = "imr",
    subgroup: str | None = None,
    sample_size: int | None = None,
    sample_size_column: str | None = None,
    phase: str | None = None,
    rules: int = 8,
    process_target: float | None = None,
    cusum_k: float = 0.5,
    cusum_h: float = 4.0,
    ewma_lambda: float = 0.2,
    lsl: float | None = None,
    usl: float | None = None,
    x_columns: Sequence[str] | None = None,
) -> AnalysisResult:
    chart = chart.lower()
    supported = {
        "imr",
        "xbar_r",
        "xbar_s",
        "p",
        "np",
        "c",
        "u",
        "cusum",
        "ewma",
        "laney_p",
        "laney_u",
    }
    if chart not in supported:
        raise ValueError(f"Unsupported control chart type: {chart}")
    if chart in {"xbar_r", "xbar_s"}:
        if not subgroup:
            raise ValueError(f"{chart} charts require a subgroup column.")
        if subgroup not in df.columns:
            raise KeyError(subgroup)
    if phase and phase not in df.columns:
        raise KeyError(phase)
    if sample_size_column and sample_size_column not in df.columns:
        raise KeyError(sample_size_column)
    if column not in df.columns:
        raise KeyError(column)
    if isinstance(x_columns, str):
        x_columns = [x_columns]
    x_columns = list(dict.fromkeys(str(name) for name in (x_columns or []) if str(name)))
    missing_x = [name for name in x_columns if name not in df.columns]
    if missing_x:
        raise KeyError(missing_x[0])
    for label, limit in (("LSL", lsl), ("USL", usl)):
        if limit is not None and not np.isfinite(float(limit)):
            raise ValueError(f"{label} must be a finite number.")
    if lsl is not None and usl is not None and float(lsl) >= float(usl):
        raise ValueError("LSL must be less than USL.")
    columns = list(dict.fromkeys([column, *[c for c in (subgroup, phase, sample_size_column) if c], *x_columns]))
    raw = df.select(columns)
    raw = raw.with_columns(pl.col(column).cast(pl.Float64, strict=False))
    raw = raw.with_columns(_nullify_float(raw[column]).alias(column))
    raw_series = raw[column]
    frame = raw.drop_nulls(subset=[column])
    if len(frame) < 2:
        raise ValueError("At least two observations are required.")
    result = AnalysisResult(
        title=f"Control Chart ({chart.upper()}): {column}",
        analysis_type="control_chart",
        params={
            "column": column,
            "chart": chart,
            "subgroup": subgroup,
            "sample_size": sample_size,
            "sample_size_column": sample_size_column,
            "phase": phase,
            "rules": rules,
            "process_target": process_target,
            "lsl": lsl,
            "usl": usl,
            "x_columns": x_columns,
        },
    )
    plot_x_columns = list(x_columns)
    x_title = " / ".join(x_columns) if x_columns else "Observation"

    def attach_x_columns(table: pl.DataFrame) -> pl.DataFrame:
        plotted = []
        for name in x_columns:
            target = name
            while target in table.columns:
                target = f"X: {target}"
            table = table.with_columns(pl.Series(target, frame[name].to_numpy()))
            plotted.append(target)
        plot_x_columns[:] = plotted
        return table

    def add_control_plot(title: str, data: pl.DataFrame, params: dict, *, spec_limits: bool = True) -> None:
        plot_params = dict(params)
        plot_params["x_title"] = x_title
        if plot_x_columns:
            plot_params["x_columns"] = list(plot_x_columns)
        if spec_limits:
            plot_params["lsl"] = lsl
            plot_params["usl"] = usl
        result.add_plot("control_chart", plot_params, title=title, data=data)
    if chart in {"cusum", "ewma"}:
        values = frame[column].to_numpy()
        center = float(process_target if process_target is not None else np.mean(values))
        moving_range = np.abs(np.diff(values))
        sigma = float(np.mean(moving_range) / _D2[2]) if len(moving_range) else float(np.std(values, ddof=1))
        sigma = sigma or float(np.std(values, ddof=1)) or 1.0
        if chart == "cusum":
            k = max(0.0, float(cusum_k)) * sigma
            h = max(0.1, float(cusum_h)) * sigma
            cplus = np.zeros(len(values))
            cminus = np.zeros(len(values))
            for index, value in enumerate(values):
                previous_plus = cplus[index - 1] if index else 0.0
                previous_minus = cminus[index - 1] if index else 0.0
                cplus[index] = max(0.0, previous_plus + value - center - k)
                cminus[index] = max(0.0, previous_minus + center - k - value)
            table = pl.DataFrame({
                "Observation": np.arange(1, len(values) + 1),
                "Value": values,
                "C+": cplus,
                "C-": cminus,
                "Center": np.zeros(len(values)),
                "UCL": np.full(len(values), h),
                "LCL": np.full(len(values), -h),
            })
            result.add_table("CUSUM Data", attach_x_columns(table), include_in_report=False)
            add_control_plot("CUSUM C+", table, {"x": "Observation", "value": "C+", "center": "Center", "ucl": "UCL", "lcl": "LCL"}, spec_limits=False)
            add_control_plot("CUSUM C-", table, {"x": "Observation", "value": "C-", "center": "Center", "ucl": "UCL", "lcl": "LCL"}, spec_limits=False)
            result.summary = f"CUSUM target {center:.4g}, k = {cusum_k:.2f} sigma, h = {cusum_h:.2f} sigma."
            return result
        lam = min(max(float(ewma_lambda), 0.01), 1.0)
        z_values = np.zeros(len(values))
        for index, value in enumerate(values):
            previous = z_values[index - 1] if index else center
            z_values[index] = lam * value + (1 - lam) * previous
        ucl = []
        lcl = []
        for index in range(len(values)):
            scale = sigma * math.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * (index + 1))))
            ucl.append(center + 3 * scale)
            lcl.append(center - 3 * scale)
        table = pl.DataFrame({
            "Observation": np.arange(1, len(values) + 1),
            "Value": values,
            "EWMA": z_values,
            "Center": np.full(len(values), center),
            "UCL": np.asarray(ucl, dtype=float),
            "LCL": np.asarray(lcl, dtype=float),
        })
        status = _run_rules_arrays(table["EWMA"].to_numpy(), table["Center"].to_numpy(), table["UCL"].to_numpy(), table["LCL"].to_numpy(), rules=rules)
        table = table.with_columns(pl.Series("Status", status))
        result.add_table("EWMA Data", attach_x_columns(table), include_in_report=False)
        add_control_plot("EWMA Chart", table, {"x": "Observation", "value": "EWMA", "center": "Center", "ucl": "UCL", "lcl": "LCL", "status": "Status"})
        result.summary = f"EWMA target {center:.4g}, lambda = {lam:.2f}, sigma = {sigma:.4g}."
        return result
    if chart in {"laney_p", "laney_u"}:
        counts = frame[column].to_numpy()
        sizes = None
        if sample_size_column and sample_size_column in frame.columns:
            sizes = frame[sample_size_column].cast(pl.Float64, strict=False).to_numpy()
        if sizes is None:
            if sample_size is None:
                raise ValueError("Laney charts require a sample size or sample-size column.")
            sizes = np.full(len(counts), float(sample_size))
        sizes = np.asarray(sizes, dtype=float)
        if np.isnan(sizes).any() or (sizes <= 0).any():
            raise ValueError("Sample-size values must be positive and non-missing.")
        if not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError("Defect counts must be non-negative finite numbers.")
        if chart == "laney_p" and (counts > sizes).any():
            raise ValueError("Defect counts cannot exceed the sample size for a Laney P' chart.")
        rates = counts / sizes
        center = float(np.sum(counts) / np.sum(sizes)) if np.sum(sizes) else float("nan")
        if chart == "laney_p":
            base_sigma = np.sqrt(np.maximum(center * (1 - center), 0.0) / sizes)
            label = "Proportion"
        else:
            base_sigma = np.sqrt(np.maximum(center, 0.0) / sizes)
            label = "Defects per Unit"
        z_values = (rates - center) / base_sigma
        finite_z = z_values[np.isfinite(z_values)]
        moving_z = np.abs(np.diff(finite_z))
        sigma_z = float(np.mean(moving_z) / _D2[2]) if len(moving_z) else 1.0
        sigma_z = sigma_z if np.isfinite(sigma_z) and sigma_z > 0 else 1.0
        ucl = center + 3 * base_sigma * sigma_z
        lcl = np.maximum(0.0, center - 3 * base_sigma * sigma_z)
        table = pl.DataFrame({
            "Observation": np.arange(1, len(rates) + 1),
            "N": sizes,
            label: rates,
            "Center": np.full(len(rates), center),
            "UCL": ucl,
            "LCL": lcl,
        })
        status = _run_rules_arrays(table[label].to_numpy(), table["Center"].to_numpy(), table["UCL"].to_numpy(), table["LCL"].to_numpy(), rules=rules)
        table = table.with_columns(pl.Series("Status", status))
        result.add_table("Control Chart Data", attach_x_columns(table), include_in_report=False)
        laney_label = "P'" if chart == "laney_p" else "U'"
        add_control_plot(f"Laney {laney_label} Chart", table, {"x": "Observation", "value": label, "center": "Center", "ucl": "UCL", "lcl": "LCL", "status": "Status"})
        result.summary = f"Laney chart center {center:.4g}; sigma inflation {sigma_z:.3f}."
        return result
    if chart in {"xbar_r", "xbar_s"} and subgroup and subgroup in frame.columns:
        def phase_statistics(subset: pl.DataFrame) -> tuple[pl.DataFrame, float]:
            subset = _drop_frame_missing(subset, [subgroup])
            groups = subset.group_by(subgroup, maintain_order=True).agg(
                pl.col(column).mean().alias("__mean__"),
                pl.col(column).count().alias("__count__"),
                pl.col(column).max().alias("__max__"),
                pl.col(column).min().alias("__min__"),
                pl.col(column).std(ddof=1).alias("__std__"),
            )
            means = groups["__mean__"].to_numpy()
            sizes = groups["__count__"].cast(pl.Int64).to_numpy()
            if (sizes < 2).any() or (sizes > 25).any():
                raise ValueError("X-bar charts require subgroup sizes between 2 and 25.")
            total = float(np.sum(sizes))
            center = float(np.sum(means * sizes) / total) if total else float(np.mean(means))
            if chart == "xbar_r":
                spread = (groups["__max__"] - groups["__min__"]).to_numpy()
                spread_center = float(np.nanmean(spread)) if np.isfinite(spread).any() else float("nan")
                d2 = np.array([_D2[int(size)] for size in sizes], dtype=float)
                sigma = float(np.nanmean(spread / d2))
                x_ucl = center + 3 * sigma / np.sqrt(sizes)
                x_lcl = center - 3 * sigma / np.sqrt(sizes)
                second = {
                    "Range": spread,
                    "R Center": np.full(len(means), spread_center),
                    "R UCL": np.array([_D4[int(size)] for size in sizes], dtype=float) * spread_center,
                    "R LCL": np.array([_D3[int(size)] for size in sizes], dtype=float) * spread_center,
                }
            else:
                spread = groups["__std__"].to_numpy()
                spread_center = float(np.nanmean(spread)) if np.isfinite(spread).any() else float("nan")
                c4 = np.array([_C4[int(size)] for size in sizes], dtype=float)
                sigma = float(np.nanmean(spread / c4))
                x_ucl = center + 3 * sigma / np.sqrt(sizes)
                x_lcl = center - 3 * sigma / np.sqrt(sizes)
                second = {
                    "Std Dev": spread,
                    "S Center": np.full(len(means), spread_center),
                    "S UCL": np.array([_B4[int(size)] for size in sizes], dtype=float) * spread_center,
                    "S LCL": np.array([_B3[int(size)] for size in sizes], dtype=float) * spread_center,
                }
            table = pl.DataFrame({
                "Subgroup": [str(value) for value in groups[subgroup].to_list()],
                "Mean": means,
                "N": sizes,
                "Center": np.full(len(means), center),
                "UCL": x_ucl,
                "LCL": x_lcl,
            })
            for key, value in second.items():
                table = table.with_columns(pl.Series(key, value))
            return table, sigma

        pieces = []
        sigma_values = []
        if phase and phase in frame.columns:
            for phase_value in frame[phase].unique(maintain_order=True).to_list():
                subset = frame.filter(pl.col(phase) == phase_value)
                piece, sigma_value = phase_statistics(subset)
                piece = piece.with_columns(pl.lit(str(phase_value)).alias("Phase"))
                piece = piece.select(["Subgroup", "Phase"] + [name for name in piece.columns if name not in {"Subgroup", "Phase"}])
                pieces.append(piece)
                sigma_values.append(sigma_value)
        else:
            piece, sigma_value = phase_statistics(frame)
            pieces.append(piece)
            sigma_values.append(sigma_value)
        table = pl.concat(pieces, how="diagonal_relaxed")
        values = table["Mean"].to_numpy()
        status = _run_rules_arrays(
            values,
            table["Center"].to_numpy(),
            table["UCL"].to_numpy(),
            table["LCL"].to_numpy(),
            rules=rules,
        )
        table = table.with_columns(pl.Series("Status", status))
        center = float(table["Center"][0])
        ucl = float(table["UCL"][0])
        lcl = float(table["LCL"][0])
        sigma = float(np.nanmean(sigma_values)) if sigma_values else np.nan
        sizes = table["N"].cast(pl.Int64).to_numpy()
        plot_x_columns = []
        x_title = str(subgroup)
        result.add_table("Control Chart Data", table, include_in_report=False)
        add_control_plot(f"X-bar Chart ({chart.upper()})", table, {"x": "Subgroup", "value": "Mean", "center": "Center", "ucl": "UCL", "lcl": "LCL", "status": "Status"})
        second_col = "Range" if chart == "xbar_r" else "Std Dev"
        center_col = "R Center" if chart == "xbar_r" else "S Center"
        ucl_col = "R UCL" if chart == "xbar_r" else "S UCL"
        lcl_col = "R LCL" if chart == "xbar_r" else "S LCL"
        add_control_plot(f"{second_col} Chart", table, {"x": "Subgroup", "value": second_col, "center": center_col, "ucl": ucl_col, "lcl": lcl_col}, spec_limits=False)
        unique_sizes = set(int(size) for size in sizes)
        size_label = str(int(sizes[0])) if len(unique_sizes) == 1 else f"{int(np.min(sizes))}-{int(np.max(sizes))}"
        result.summary = f"Subgroup size {size_label}; center {center:.4g}, sigma {sigma:.4g}, UCL {ucl:.4g}, LCL {lcl:.4g}."
        return result

    values_series = frame[column]
    sizes = None
    if sample_size_column and sample_size_column in frame.columns:
        sizes = frame[sample_size_column].cast(pl.Float64, strict=False)
        size_values = sizes.to_numpy()
        if np.isnan(size_values).any() or (size_values <= 0).any():
            raise ValueError("Sample-size values must be positive and non-missing.")
    if chart in {"p", "np"}:
        defectives = values_series
        if sizes is None:
            if sample_size is None:
                raise ValueError("Attribute charts require a sample size or sample-size column.")
            sizes = pl.Series("__size__", np.full(len(defectives), float(sample_size)))
        defect_values = defectives.to_numpy()
        size_values = sizes.to_numpy()
        if not np.isfinite(defect_values).all() or not np.isfinite(size_values).all():
            raise ValueError("Defect counts and sample sizes must be finite numbers.")
        if (defect_values < 0).any() or (defect_values > size_values).any():
            raise ValueError("Defect counts must be non-negative and cannot exceed the sample size.")
        if not np.allclose(defect_values, np.round(defect_values)):
            raise ValueError("Defect counts must be whole numbers.")
        pbar = float(np.sum(defect_values) / np.sum(size_values))
        fractions = defect_values / size_values
        if chart == "p":
            center = pbar
            centers = np.full(len(fractions), pbar)
            sigmas = np.sqrt(pbar * (1 - pbar) / size_values)
        else:
            centers = pbar * size_values
            sigmas = np.sqrt(size_values * pbar * (1 - pbar))
        ucls, lcls = centers + 3 * sigmas, np.maximum(0.0, centers - 3 * sigmas)
        label = "Proportion" if chart == "p" else "Defectives"
        values = fractions if chart == "p" else defect_values
        table = pl.DataFrame({
            "Observation": np.arange(1, len(fractions) + 1),
            "N": size_values,
            label: values,
            "Center": centers,
            "UCL": ucls,
            "LCL": lcls,
        })
        status = _run_rules_arrays(values.astype(float), centers, ucls, lcls, rules=rules)
        table = table.with_columns(pl.Series("Status", status))
        result.add_table("Control Chart Data", attach_x_columns(table), include_in_report=False)
        add_control_plot(f"{chart.upper()} Chart", table, {"x": "Observation", "value": label, "center": "Center", "ucl": "UCL", "lcl": "LCL", "status": "Status"})
        result.summary = f"{chart.upper()} chart with p-bar {pbar:.4g} over {len(fractions)} samples."
        return result
    if chart in {"c", "u"}:
        counts = values_series
        count_values = counts.to_numpy()
        if not np.isfinite(count_values).all() or (count_values < 0).any():
            raise ValueError("Defect counts must be non-negative finite numbers.")
        if not np.allclose(count_values, np.round(count_values)):
            raise ValueError("Defect counts must be whole numbers.")
        if chart == "c":
            center = float(np.mean(count_values))
            centers = np.full(len(count_values), center)
            ucls, lcls = centers + 3 * np.sqrt(center), np.maximum(0.0, centers - 3 * np.sqrt(center))
            label = "Defects"
            display_counts = count_values
            size_column = sizes.to_numpy() if sizes is not None else np.full(len(count_values), np.nan)
        else:
            if sizes is None:
                if sample_size is None:
                    raise ValueError("u charts require a sample size or sample-size column.")
                sizes = pl.Series("__size__", np.full(len(count_values), float(sample_size)))
            size_values = sizes.to_numpy()
            if np.isnan(size_values).any() or (size_values <= 0).any():
                raise ValueError("Sample-size values must be positive and non-missing.")
            rates = count_values / size_values
            center = float(np.sum(count_values) / np.sum(size_values))
            centers = np.full(len(rates), center)
            sigmas = np.sqrt(center / size_values)
            ucls, lcls = centers + 3 * sigmas, np.maximum(0.0, centers - 3 * sigmas)
            label = "Defects per Unit"
            display_counts = rates
            size_column = size_values
        table = pl.DataFrame({
            "Observation": np.arange(1, len(display_counts) + 1),
            "N": size_column,
            label: display_counts,
            "Center": centers,
            "UCL": ucls,
            "LCL": lcls,
        })
        status = _run_rules_arrays(table[label].to_numpy(), centers, ucls, lcls, rules=rules)
        table = table.with_columns(pl.Series("Status", status))
        result.add_table("Control Chart Data", attach_x_columns(table), include_in_report=False)
        add_control_plot(f"{chart.upper()} Chart", table, {"x": "Observation", "value": label, "center": "Center", "ucl": "UCL", "lcl": "LCL", "status": "Status"})
        result.summary = f"{chart.upper()} chart center {center:.4g} over {len(display_counts)} samples."
        return result

    if chart != "imr":
        raise ValueError(f"Unsupported control chart type: {chart}")

    # Individuals / moving range (optionally with per-phase limits)
    values_series = frame[column]
    values = values_series.to_numpy()
    moving_range = raw_series.diff().abs().filter(raw_series.is_not_null()).to_numpy()
    if phase and phase in frame.columns:
        phase_series = _missing_label(frame[phase])
        phase_values = phase_series.to_numpy()
        same_phase = np.zeros(len(phase_values), dtype=bool)
        if len(phase_values) > 1:
            same_phase[1:] = phase_values[1:] == phase_values[:-1]
        moving_range = np.where(same_phase, moving_range, np.nan)
        centers, ucls, lcls, mr_centers, mr_ucls, mr_lcls = [], [], [], [], [], []
        for phase_value in phase_series.unique(maintain_order=True).to_list():
            mask = phase_values == phase_value
            subset = values[mask]
            subset_mr = moving_range[mask]
            subset_mr = subset_mr[~np.isnan(subset_mr)]
            phase_center = float(np.mean(subset))
            phase_mrbar = float(np.mean(subset_mr)) if len(subset_mr) else 0.0
            phase_std = float(np.std(subset, ddof=1)) if len(subset) > 1 else float("nan")
            phase_sigma = phase_mrbar / _D2[2] if phase_mrbar else phase_std
            count = int(mask.sum())
            centers.extend([phase_center] * count)
            ucls.extend([phase_center + 3 * phase_sigma] * count)
            lcls.extend([phase_center - 3 * phase_sigma] * count)
            mr_centers.extend([phase_mrbar] * count)
            mr_ucls.extend([_D4[2] * phase_mrbar] * count)
            mr_lcls.extend([0.0] * count)
        center_array = np.array(centers)
        ucl_array = np.array(ucls)
        lcl_array = np.array(lcls)
        table = pl.DataFrame({
            "Observation": np.arange(1, len(values_series) + 1),
            "Phase": phase_values.astype(str),
            "Value": values,
            "Moving Range": moving_range,
            "Center": center_array, "UCL": ucl_array, "LCL": lcl_array,
            "MR Center": np.array(mr_centers), "MR UCL": np.array(mr_ucls), "MR LCL": np.array(mr_lcls),
        })
        status = _run_rules_arrays(table["Value"].to_numpy(), center_array, ucl_array, lcl_array, rules=rules)
        table = table.with_columns(pl.Series("Status", status))
        center = float(center_array[0])
        ucl = float(ucl_array[0])
        lcl = float(lcl_array[0])
        sigma = (ucl - center) / 3
    else:
        finite_mr = moving_range[~np.isnan(moving_range)]
        mrbar = float(np.mean(finite_mr)) if len(finite_mr) else float("nan")
        center = float(np.mean(values))
        sigma = mrbar / _D2[2] if mrbar else float(np.std(values, ddof=1))
        ucl, lcl = center + 3 * sigma, center - 3 * sigma
        table = pl.DataFrame({
            "Observation": np.arange(1, len(values_series) + 1),
            "Value": values,
            "Moving Range": moving_range,
            "Center": np.full(len(values), center), "UCL": np.full(len(values), ucl), "LCL": np.full(len(values), lcl),
            "MR Center": np.full(len(values), mrbar), "MR UCL": np.full(len(values), _D4[2] * mrbar), "MR LCL": np.zeros(len(values)),
        })
        status = _run_rules(table["Value"].to_numpy(), center, ucl, lcl, rules=rules)
        table = table.with_columns(pl.Series("Status", status))
    result.add_table("Control Chart Data", attach_x_columns(table), include_in_report=False)
    add_control_plot("Individuals Chart", table, {"x": "Observation", "value": "Value", "center": "Center", "ucl": "UCL", "lcl": "LCL", "status": "Status"})
    add_control_plot("Moving Range Chart", table, {"x": "Observation", "value": "Moving Range", "center": "MR Center", "ucl": "MR UCL", "lcl": "MR LCL"}, spec_limits=False)
    result.summary = f"Center {center:.4g}, sigma {sigma:.4g}, UCL {ucl:.4g}, LCL {lcl:.4g}."
    return result


def capability(
    df: pl.DataFrame,
    column: str,
    lsl: float | None = None,
    usl: float | None = None,
    target: float | None = None,
    sigma_method: str = "moving_range",
    subgroup: str | None = None,
    historical_sigma: float | None = None,
    nonnormal: str | None = None,
    confidence: float = 0.95,
) -> AnalysisResult:
    if column not in df.columns:
        raise KeyError(column)
    method = str(sigma_method).lower()
    if method in {"rbar", "range", "sbar", "pooled"}:
        if not subgroup:
            raise ValueError("R-bar, S-bar, and pooled sigma methods require a subgroup column.")
        if subgroup not in df.columns:
            raise KeyError(subgroup)
    if subgroup and subgroup not in df.columns:
        raise KeyError(subgroup)
    raw_values = _nullify_float(df[column].cast(pl.Float64, strict=False))
    values = raw_values.drop_nulls()
    if len(values) < 2:
        raise ValueError("At least two observations are required.")
    if lsl is None and usl is None:
        raise ValueError("Specify at least one specification limit.")
    for label, limit in (("LSL", lsl), ("USL", usl), ("Target", target)):
        if limit is not None and not np.isfinite(float(limit)):
            raise ValueError(f"{label} must be a finite number.")
    if lsl is not None and usl is not None and float(lsl) >= float(usl):
        raise ValueError("LSL must be less than USL.")
    confidence = float(confidence)
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")
    distribution_name = str(nonnormal or "normal").lower()
    capability_aliases = {"weibull": "weibull_min", "lognormal": "lognorm"}
    distribution_name = capability_aliases.get(distribution_name, distribution_name)
    if distribution_name not in {"normal", "boxcox", "box-cox", "weibull_min", "lognorm", "gamma", "expon", "loglogistic", "logistic"}:
        raise ValueError(f"Unsupported capability distribution: {nonnormal}")
    values_array = values.to_numpy()
    transformed_lambda = None
    work_values = values_array.astype(float)
    work_lsl, work_usl, work_target = lsl, usl, target
    if nonnormal and str(nonnormal).lower() in {"boxcox", "box-cox"}:
        if (work_values <= 0).any():
            raise ValueError("Box-Cox capability requires positive response values.")
        transformed, transformed_lambda = _scipy_stats.boxcox(work_values)
        work_values = transformed

        def transform_limit(value: float | None) -> float | None:
            if value is None:
                return None
            if value > 0:
                return float(_scipy_stats.boxcox(np.array([value]), transformed_lambda)[0])
            if value == 0 and transformed_lambda > 0:
                return float(-1.0 / transformed_lambda)
            return float("-inf")

        work_lsl = transform_limit(work_lsl)
        work_usl = transform_limit(work_usl)
        work_target = transform_limit(work_target)
    mean = float(np.mean(work_values))
    std_overall = float(np.std(work_values, ddof=1))
    std_within = std_overall
    if subgroup:
        aligned = df.select([column, subgroup]).with_columns(pl.col(column).cast(pl.Float64, strict=False))
        aligned = aligned.with_columns(_nullify_float(aligned[column]).alias(column))
        aligned = aligned.filter(pl.col(column).is_not_null())
        aligned = aligned.with_columns(_nullify_float(aligned[subgroup]).alias(subgroup))
        if aligned[subgroup].null_count():
            raise ValueError("Subgroup values must be non-missing for capability analysis.")
        analysis_frame = pl.DataFrame({column: work_values, subgroup: aligned[subgroup].to_list()})
    else:
        analysis_frame = pl.DataFrame({column: work_values})
    if historical_sigma is not None:
        if transformed_lambda is not None:
            raise ValueError("Historical sigma is not supported with Box-Cox capability.")
        historical_sigma = float(historical_sigma)
        if not np.isfinite(historical_sigma) or historical_sigma <= 0:
            raise ValueError("Historical sigma must be a positive finite value.")
        std_within = historical_sigma
    elif method in {"rbar", "range", "sbar", "pooled"}:
        groups = analysis_frame.group_by(subgroup, maintain_order=True).agg(
            pl.col(column).count().alias("__count__"),
            pl.col(column).var(ddof=1).alias("__var__"),
            pl.col(column).std(ddof=1).alias("__std__"),
            pl.col(column).max().alias("__max__"),
            pl.col(column).min().alias("__min__"),
        )
        sizes = groups["__count__"].cast(pl.Int64).to_numpy()
        if (sizes < 2).any() or (sizes > 25).any():
            raise ValueError("Capability subgroups require sizes between 2 and 25.")
        if method == "pooled":
            variances = groups["__var__"].to_numpy()
            weights = np.clip(sizes - 1, 0, None)
            total_weight = float(np.sum(weights))
            pooled_var = float(np.nansum(variances * weights) / total_weight) if total_weight else std_overall**2
            std_within = math.sqrt(max(pooled_var, 0.0))
        elif method == "sbar":
            spread = groups["__std__"].to_numpy()
            c4 = np.array([_C4[int(size)] for size in sizes], dtype=float)
            std_within = float(np.nanmean(spread / c4)) if len(spread) else std_overall
        else:
            spread = (groups["__max__"] - groups["__min__"]).to_numpy()
            d2 = np.array([_D2[int(size)] for size in sizes], dtype=float)
            std_within = float(np.nanmean(spread / d2)) if len(spread) else std_overall
    elif method in {"median_mr", "median_moving_range"}:
        moving = np.abs(np.diff(work_values))
        std_within = float(np.median(moving) / 0.954) if len(moving) else std_overall
    elif method != "overall":
        moving = np.abs(np.diff(work_values))
        std_within = float(np.mean(moving) / _D2[2]) if len(moving) else std_overall

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else np.nan

    cp = ratio(work_usl - work_lsl, 6 * std_within) if work_lsl is not None and work_usl is not None else np.nan
    cpu = ratio(work_usl - mean, 3 * std_within) if work_usl is not None else np.nan
    cpl = ratio(mean - work_lsl, 3 * std_within) if work_lsl is not None else np.nan
    cpk = min(cpu, cpl) if np.isfinite(cpu) and np.isfinite(cpl) else (cpu if np.isfinite(cpu) else (cpl if np.isfinite(cpl) else np.nan))
    pp = ratio(work_usl - work_lsl, 6 * std_overall) if work_lsl is not None and work_usl is not None else np.nan
    ppu = ratio(work_usl - mean, 3 * std_overall) if work_usl is not None else np.nan
    ppl = ratio(mean - work_lsl, 3 * std_overall) if work_lsl is not None else np.nan
    ppk = min(ppu, ppl) if np.isfinite(ppu) and np.isfinite(ppl) else (ppu if np.isfinite(ppu) else (ppl if np.isfinite(ppl) else np.nan))
    cpm = np.nan
    if work_lsl is not None and work_usl is not None and work_target is not None and std_within:
        cpm = (work_usl - work_lsl) / (6 * math.sqrt(std_within**2 + (mean - work_target) ** 2))
    fitted_distribution = None
    fitted_parameters = None
    capability_scipy_name = None
    if distribution_name not in {"normal", "boxcox", "box-cox"}:
        from statstudio.stats.distributions import DISTRIBUTIONS, POSITIVE, SCIPY_ALIASES, SCIPY_NAMES

        if distribution_name in POSITIVE and (values_array <= 0).any():
            raise ValueError(f"{DISTRIBUTIONS[distribution_name]} requires positive values.")
        scipy_name = SCIPY_NAMES.get(distribution_name, SCIPY_ALIASES.get(distribution_name, distribution_name))
        capability_scipy_name = scipy_name
        fitted_distribution = getattr(_scipy_stats, scipy_name)
        fitted_parameters = fitted_distribution.fit(values_array)
        ppm_below = float(fitted_distribution.cdf(work_lsl, *fitted_parameters) * 1e6) if work_lsl is not None else np.nan
        ppm_above = float((1 - fitted_distribution.cdf(work_usl, *fitted_parameters)) * 1e6) if work_usl is not None else np.nan
    else:
        ppm_below = float(_scipy_stats.norm.cdf((work_lsl - mean) / std_overall) * 1e6) if work_lsl is not None and std_overall else np.nan
        ppm_above = float((1 - _scipy_stats.norm.cdf((work_usl - mean) / std_overall)) * 1e6) if work_usl is not None and std_overall else np.nan
    ppm_total = np.nansum([ppm_below, ppm_above]) if not (np.isnan(ppm_below) and np.isnan(ppm_above)) else np.nan
    sigma_level = (
        float(_scipy_stats.norm.ppf(1 - ppm_total / 1e6))
        if np.isfinite(ppm_total) and 0 < ppm_total < 1e6
        else np.nan
    )
    alpha = 1 - confidence
    if historical_sigma is not None:
        df_value = max(1, len(values) - 1)
    elif method in {"rbar", "range", "sbar", "pooled"} and subgroup and subgroup in df.columns:
        count_groups = analysis_frame.group_by(subgroup, maintain_order=True).agg(pl.col(column).count().alias("__count__"))
        count_sizes = count_groups["__count__"].cast(pl.Int64).to_numpy()
        if method == "pooled":
            df_value = max(1, int(np.sum(np.clip(count_sizes - 1, 0, None))))
        else:
            df_value = max(1, len(count_sizes))
    elif method != "overall":
        df_value = max(1, len(work_values) - 2)
    else:
        df_value = max(1, len(values) - 1)
    cp_low = cp_high = cpk_low = cpk_high = ppk_low = ppk_high = np.nan
    if np.isfinite(cp):
        cp_low = cp * math.sqrt(_scipy_stats.chi2.ppf(alpha / 2, df_value) / df_value)
        cp_high = cp * math.sqrt(_scipy_stats.chi2.ppf(1 - alpha / 2, df_value) / df_value)
    if np.isfinite(cpk):
        se_cpk = math.sqrt(1 / (9 * len(values)) + cpk**2 / (2 * max(1, len(values) - 1)))
        z_value = _scipy_stats.norm.ppf(1 - alpha / 2)
        cpk_low, cpk_high = cpk - z_value * se_cpk, cpk + z_value * se_cpk
    if np.isfinite(ppk):
        se_ppk = math.sqrt(1 / (9 * len(values)) + ppk**2 / (2 * max(1, len(values) - 1)))
        z_value = _scipy_stats.norm.ppf(1 - alpha / 2)
        ppk_low, ppk_high = ppk - z_value * se_ppk, ppk + z_value * se_ppk
    table = pl.DataFrame([{
        "N": len(values), "Mean": mean, "Std Dev (Within)": std_within, "Std Dev (Overall)": std_overall,
        "LSL": lsl, "Target": target, "USL": usl, "Cp": cp, "Cpl": cpl, "Cpu": cpu, "Cpk": cpk,
        "Cp Lower": cp_low, "Cp Upper": cp_high, "Cpk Lower": cpk_low, "Cpk Upper": cpk_high,
        "Pp": pp, "Ppl": ppl, "Ppu": ppu, "Ppk": ppk, "Ppk Lower": ppk_low, "Ppk Upper": ppk_high, "Cpm": cpm,
        "PPM Below": ppm_below, "PPM Above": ppm_above, "PPM Total": ppm_total,
        "Sigma Level": sigma_level,
        "Sigma Method": sigma_method,
        "Box-Cox Lambda": transformed_lambda if transformed_lambda is not None else np.nan,
        "Distribution": distribution_name,
        "Confidence": confidence,
    }])
    result = AnalysisResult(
        title=f"Process Capability: {column}",
        analysis_type="capability",
        params={
            "column": column,
            "lsl": lsl,
            "usl": usl,
            "target": target,
            "sigma_method": sigma_method,
            "subgroup": subgroup,
            "historical_sigma": historical_sigma,
            "nonnormal": nonnormal,
            "confidence": confidence,
        },
    )
    result.add_table("Capability Indices", table)
    capability_plot_params = {
        "column": column,
        "lsl": lsl,
        "usl": usl,
        "target": target,
        "mean": mean,
        "std_within": std_within,
        "std_overall": std_overall,
        "cp": cp,
        "cpk": cpk,
        "ppk": ppk,
        "distribution": distribution_name,
    }
    if fitted_parameters is not None and capability_scipy_name is not None:
        capability_plot_params["scipy_distribution"] = capability_scipy_name
        capability_plot_params["fit_args"] = list(fitted_parameters)
    if transformed_lambda is not None:
        capability_plot_params["boxcox_lambda"] = transformed_lambda
        capability_plot_params["lsl"] = work_lsl if work_lsl is not None and np.isfinite(work_lsl) else None
        capability_plot_params["usl"] = work_usl if work_usl is not None and np.isfinite(work_usl) else None
        capability_plot_params["target"] = work_target if work_target is not None and np.isfinite(work_target) else None
    result.add_plot("capability", dict(capability_plot_params), title=f"Capability Histogram: {column}", data=df)
    result.add_plot("sixpack", dict(capability_plot_params), title=f"Six-Pack: {column}", data=df)
    notes = []
    if transformed_lambda is not None:
        notes.append(f"Box-Cox transformation applied with lambda = {transformed_lambda:.4f}; limits were transformed for the analysis.")
    if fitted_distribution is not None:
        notes.append("Nonnormal capability uses fitted-distribution tail probabilities; Cp/Cpk remain normal-scale indices.")
    notes.append("Cpm uses within-subgroup sigma and Sigma Level is the Z Bench: Phi^-1(1 - total PPM/1e6).")
    if notes:
        result.notes = " ".join(notes)
    result.summary = f"Cp = {cp:.3g}, Cpk = {cpk:.3g}, Ppk = {ppk:.3g}, N = {len(values)}."
    return result


def _factorize_within(frame: pl.DataFrame, group: str, value: str) -> pl.Series:
    indexed = frame.with_row_index("__factor_row__")
    first = (
        indexed.group_by([group, value], maintain_order=True)
        .agg(pl.col("__factor_row__").min().alias("__first__"))
        .with_columns(pl.col("__first__").rank("ordinal").over(group).cast(pl.Int64).alias("__code__"))
    )
    mapping = first.select([group, value, "__code__"])
    joined = indexed.join(mapping, on=[group, value], how="left").sort("__factor_row__")
    return joined["__code__"]


def _anova_lookup(frame: pl.DataFrame) -> dict[str, dict[str, Any]]:
    return {str(row["Source"]): row for row in frame.to_dicts()}


def _anova_value(lookup: dict[str, dict[str, Any]], source: str, column: str) -> float:
    row = lookup.get(source)
    if row is None:
        return float("nan")
    value = row.get(column)
    if value is None:
        return float("nan")
    return float(value)


def gage_rr(
    df: pl.DataFrame,
    measurement: str,
    part: str,
    operator: str,
    design: str = "crossed",
    interaction: bool = True,
    batch: str | None = None,
    tolerance: float | None = None,
) -> AnalysisResult:
    for column in [measurement, part, operator]:
        if column not in df.columns:
            raise KeyError(column)
    columns = list(dict.fromkeys([measurement, part, operator] + ([batch] if batch and batch in df.columns else [])))
    frame = df.select(columns)
    frame = frame.with_columns(pl.col(measurement).cast(pl.Float64, strict=False))
    frame = _drop_frame_missing(frame)
    if frame[part].n_unique() < 2 or frame[operator].n_unique() < 2:
        raise ValueError("Gage R&R requires at least two parts and two operators.")
    if design == "nested":
        return _gage_nested(frame, measurement, part, operator, tolerance=tolerance)
    if design == "expanded" and batch and batch in frame.columns and frame[batch].n_unique() > 1:
        return _gage_expanded(frame, measurement, part, operator, batch, tolerance=tolerance)
    cell_counts = frame.group_by([part, operator]).len(name="__count__")
    if cell_counts["__count__"].n_unique() != 1:
        raise ValueError(
            "Crossed Gage R&R requires the same number of replicates for every part/operator combination."
        )
    if interaction and int(cell_counts["__count__"][0]) < 2:
        raise ValueError("Crossed Gage R&R with interaction requires at least two replicates per cell.")
    formula = f'Q("{measurement}") ~ C(Q("{part}")) * C(Q("{operator}"))' if interaction else f'Q("{measurement}") ~ C(Q("{part}")) + C(Q("{operator}"))'
    try:
        model = _smf.ols(formula, data=frame.to_pandas()).fit()
        anova = _scipy_stats_anova(model)
    except Exception as exc:
        raise ValueError(f"Gage R&R model failed: {exc}") from exc
    mse = float(model.mse_resid)
    components = {}
    try:
        lookup = _anova_lookup(anova)
        n_operators = frame[operator].n_unique()
        n_parts = frame[part].n_unique()
        n_reps = len(frame) / (n_parts * n_operators)
        ms_part = _anova_value(lookup, f'C(Q("{part}"))', "mean_sq")
        ms_oper = _anova_value(lookup, f'C(Q("{operator}"))', "mean_sq")
        interaction_name = f'C(Q("{part}")):C(Q("{operator}"))'
        ms_inter = _anova_value(lookup, interaction_name, "mean_sq")
        components["Repeatability"] = mse
        if interaction and not np.isnan(ms_inter):
            components["Interaction"] = max(0.0, (ms_inter - mse) / n_reps)
        else:
            components["Interaction"] = 0.0
        components["Operator"] = max(0.0, (ms_oper - (ms_inter if interaction else mse)) / (n_parts * n_reps))
        components["Part"] = max(0.0, (ms_part - (ms_inter if interaction else mse)) / (n_operators * n_reps))
    except Exception:
        part_means = frame.group_by(part, maintain_order=True).agg(pl.col(measurement).mean())
        components = {"Repeatability": mse, "Interaction": 0.0, "Operator": 0.0, "Part": max(0.0, float(part_means[measurement].var()))}
    grr = components.get("Repeatability", 0.0) + components.get("Interaction", 0.0) + components.get("Operator", 0.0)
    total = grr + components.get("Part", 0.0)
    rows = []
    for name, variance in [("Repeatability", components.get("Repeatability", 0.0)), ("Operator", components.get("Operator", 0.0)), ("Interaction", components.get("Interaction", 0.0)), ("Part", components.get("Part", 0.0)), ("Total", total)]:
        rows.append({"Component": name, "Variance": variance, "Contribution %": (variance / total * 100) if total else np.nan, "Std Dev": math.sqrt(max(variance, 0.0)), "Study Var (6SD)": 6 * math.sqrt(max(variance, 0.0)), "%Study Var": (6 * math.sqrt(max(variance, 0.0)) / (6 * math.sqrt(total)) * 100) if total else np.nan})
    components_table = pl.DataFrame(rows)
    ndc = int(1.41 * math.sqrt(components.get("Part", 0.0)) / math.sqrt(grr)) if grr > 0 else np.nan
    summary = pl.DataFrame([{
        "Gage R&R %Contribution": grr / total * 100 if total else np.nan,
        "Gage R&R %Study Var": (6 * math.sqrt(grr)) / (6 * math.sqrt(total)) * 100 if total else np.nan,
        "%Tolerance": (6 * math.sqrt(grr) / tolerance * 100) if tolerance and tolerance > 0 else np.nan,
        "ndc": ndc,
    }])
    result = AnalysisResult(title=f"Gage R&R: {measurement}", analysis_type="gage_rr", params={"measurement": measurement, "part": part, "operator": operator, "design": design, "interaction": interaction, "tolerance": tolerance})
    result.add_table("ANOVA", anova)
    result.add_table("Variance Components", components_table)
    result.add_table("Gage R&R Summary", summary)
    result.add_plot("box", {"column": measurement, "group": part}, title=f"{measurement} by Part", data=frame)
    result.summary = f"%GRR (study var) = {float(summary['Gage R&R %Study Var'][0]):.2f}%, ndc = {ndc}."
    return result


def _scipy_stats_anova(model):
    from statsmodels.stats.anova import anova_lm

    frame = anova_lm(model, typ=2).reset_index()
    result = pl.from_pandas(frame)
    result = result.rename({result.columns[0]: "Source"})
    if "mean_sq" not in result.columns and "sum_sq" in result.columns and "df" in result.columns:
        result = result.with_columns((pl.col("sum_sq") / pl.col("df")).alias("mean_sq"))
    return result


def _gage_nested(frame: pl.DataFrame, measurement: str, part: str, operator: str, tolerance: float | None = None) -> AnalysisResult:
    parts_per_operator_check = frame.group_by(part).agg(pl.col(operator).n_unique().alias("__n__"))
    if bool((parts_per_operator_check["__n__"] > 1).any()):
        raise ValueError("Nested Gage R&R requires each part to be measured by exactly one operator.")
    counts = frame.group_by([operator, part], maintain_order=True).len(name="__count__")
    if counts.height == 0 or int(counts["__count__"].min()) < 2:
        raise ValueError("Nested Gage R&R requires at least two replicates per part.")
    if counts["__count__"].n_unique() != 1:
        raise ValueError("Nested Gage R&R requires equal replicates for every part.")
    parts_per_operator = frame.group_by(operator, maintain_order=True).agg(pl.col(part).n_unique().alias("__n__"))
    if parts_per_operator["__n__"].n_unique() != 1 or int(parts_per_operator["__n__"].min()) < 2:
        raise ValueError("Nested Gage R&R requires the same number of parts for every operator.")
    replicates = int(counts["__count__"][0])
    parts = int(parts_per_operator["__n__"][0])

    working = frame.with_columns(_factorize_within(frame, operator, part).alias("_gage_part_index"))
    model = _smf.ols(
        f'Q("{measurement}") ~ C(Q("{operator}")) * C(Q("_gage_part_index"))',
        data=working.to_pandas(),
    ).fit()
    lookup = _anova_lookup(_scipy_stats_anova(model))
    operator_name = f'C(Q("{operator}"))'
    part_name = 'C(Q("_gage_part_index"))'
    interaction_name = f'C(Q("{operator}")):C(Q("_gage_part_index"))'

    def mean_square(source: str) -> float:
        if source not in lookup:
            return float("nan")
        return _anova_value(lookup, source, "sum_sq") / _anova_value(lookup, source, "df")

    ms_operator = mean_square(operator_name)
    ss_part = _anova_value(lookup, part_name, "sum_sq") + _anova_value(lookup, interaction_name, "sum_sq")
    df_part = _anova_value(lookup, part_name, "df") + _anova_value(lookup, interaction_name, "df")
    ms_part = ss_part / df_part
    ss_residual = _anova_value(lookup, "Residual", "sum_sq")
    df_residual = _anova_value(lookup, "Residual", "df")
    mse = ss_residual / df_residual

    repeatability = mse
    part_operator = max(0.0, (ms_part - mse) / replicates)
    operator_component = max(0.0, (ms_operator - ms_part) / (parts * replicates))
    grr = repeatability + operator_component
    total = grr + part_operator

    anova_rows = [
        {
            "Source": operator,
            "sum_sq": _anova_value(lookup, operator_name, "sum_sq"),
            "df": _anova_value(lookup, operator_name, "df"),
            "mean_sq": ms_operator,
            "F": ms_operator / ms_part if ms_part else np.nan,
            "p-value": float(_scipy_stats.f.sf(ms_operator / ms_part, _anova_value(lookup, operator_name, "df"), df_part)) if ms_part else np.nan,
        },
        {
            "Source": f"Part ({operator})",
            "sum_sq": ss_part,
            "df": df_part,
            "mean_sq": ms_part,
            "F": ms_part / mse if mse else np.nan,
            "p-value": float(_scipy_stats.f.sf(ms_part / mse, df_part, df_residual)) if mse else np.nan,
        },
        {
            "Source": "Residual",
            "sum_sq": ss_residual,
            "df": df_residual,
            "mean_sq": mse,
            "F": np.nan,
            "p-value": np.nan,
        },
    ]

    rows = []
    for name, variance in [("Repeatability", repeatability), ("Operator", operator_component), ("Part (Operator)", part_operator), ("Total", total)]:
        rows.append({
            "Component": name,
            "Variance": variance,
            "Contribution %": (variance / total * 100) if total else np.nan,
            "Std Dev": math.sqrt(max(variance, 0.0)),
            "Study Var (6SD)": 6 * math.sqrt(max(variance, 0.0)),
            "%Study Var": (math.sqrt(max(variance, 0.0)) / math.sqrt(total) * 100) if total else np.nan,
        })
    ndc = int(1.41 * math.sqrt(part_operator) / math.sqrt(grr)) if grr > 0 else np.nan
    summary = pl.DataFrame([{
        "Gage R&R %Contribution": grr / total * 100 if total else np.nan,
        "Gage R&R %Study Var": math.sqrt(grr / total) * 100 if total else np.nan,
        "%Tolerance": (6 * math.sqrt(grr) / tolerance * 100) if tolerance and tolerance > 0 else np.nan,
        "ndc": ndc,
    }])
    result = AnalysisResult(title=f"Gage R&R (Nested): {measurement}", analysis_type="gage_rr", params={"measurement": measurement, "part": part, "operator": operator, "design": "nested", "tolerance": tolerance})
    result.add_table("ANOVA", pl.DataFrame(anova_rows))
    result.add_table("Variance Components", pl.DataFrame(rows))
    result.add_table("Gage R&R Summary", summary)
    result.add_plot("box", {"column": measurement, "group": part}, title=f"{measurement} by Part", data=frame)
    result.summary = f"Nested %GRR (study var) = {float(summary['Gage R&R %Study Var'][0]):.2f}%, ndc = {ndc}."
    return result


def _gage_expanded(frame: pl.DataFrame, measurement: str, part: str, operator: str, batch: str, tolerance: float | None = None) -> AnalysisResult:
    part_batch_check = frame.group_by(part).agg(pl.col(batch).n_unique().alias("__n__"))
    if bool((part_batch_check["__n__"] > 1).any()):
        raise ValueError("Expanded Gage R&R requires each part to belong to exactly one batch.")
    parts_per_batch = frame.group_by(batch, maintain_order=True).agg(pl.col(part).n_unique().alias("__n__"))
    if parts_per_batch["__n__"].n_unique() != 1 or int(parts_per_batch["__n__"].min()) < 2:
        raise ValueError("Expanded Gage R&R requires the same number of parts in every batch.")
    counts = frame.group_by([part, operator], maintain_order=True).len(name="__count__")
    if counts.height == 0 or int(counts["__count__"].min()) < 2:
        raise ValueError("Expanded Gage R&R requires at least two replicates per part and operator.")
    if counts["__count__"].n_unique() != 1:
        raise ValueError("Expanded Gage R&R requires equal replicates for every part and operator.")
    replicates = int(counts["__count__"][0])
    parts = int(parts_per_batch["__n__"][0])
    operators = int(frame[operator].n_unique())
    batches = int(frame[batch].n_unique())

    working = frame.with_columns(_factorize_within(frame, batch, part).alias("_gage_part_index"))
    model = _smf.ols(
        f'Q("{measurement}") ~ C(Q("{operator}")) * C(Q("{batch}")) * C(Q("_gage_part_index"))',
        data=working.to_pandas(),
    ).fit()
    lookup = _anova_lookup(_scipy_stats_anova(model))
    operator_name = f'C(Q("{operator}"))'
    batch_name = f'C(Q("{batch}"))'
    operator_batch_name = f'C(Q("{operator}")):C(Q("{batch}"))'
    index_name = 'C(Q("_gage_part_index"))'
    batch_index_name = f'C(Q("{batch}")):C(Q("_gage_part_index"))'
    operator_index_name = f'C(Q("{operator}")):C(Q("_gage_part_index"))'
    operator_batch_index_name = f'C(Q("{operator}")):C(Q("{batch}")):C(Q("_gage_part_index"))'

    def mean_square(source: str) -> float:
        if source not in lookup:
            return float("nan")
        return _anova_value(lookup, source, "sum_sq") / _anova_value(lookup, source, "df")

    def pooled(names: list[str]) -> tuple[float, float, float]:
        sources = [name for name in names if name in lookup]
        ss = float(sum(_anova_value(lookup, name, "sum_sq") for name in sources))
        df = float(sum(_anova_value(lookup, name, "df") for name in sources))
        return ss, df, ss / df if df else float("nan")

    ms_operator = mean_square(operator_name)
    ms_batch = mean_square(batch_name)
    ms_operator_batch = mean_square(operator_batch_name)
    ss_part, df_part, ms_part = pooled([index_name, batch_index_name])
    ss_operator_part, df_operator_part, ms_operator_part = pooled([operator_index_name, operator_batch_index_name])
    ss_residual = _anova_value(lookup, "Residual", "sum_sq")
    df_residual = _anova_value(lookup, "Residual", "df")
    mse = ss_residual / df_residual

    repeatability = mse
    interaction = max(0.0, (ms_operator_part - mse) / replicates)
    part_component = max(0.0, (ms_part - ms_operator_part) / (operators * replicates))
    operator_batch = max(0.0, (ms_operator_batch - ms_operator_part) / (parts * replicates))
    batch_component = max(0.0, (ms_batch - ms_part - ms_operator_batch + ms_operator_part) / (operators * parts * replicates))
    operator_component = max(0.0, (ms_operator - ms_operator_batch) / (batches * parts * replicates))
    grr = repeatability + interaction + operator_batch + operator_component
    total = grr + part_component + batch_component

    anova_rows = [
        {"Source": operator, "sum_sq": _anova_value(lookup, operator_name, "sum_sq"), "df": _anova_value(lookup, operator_name, "df"), "mean_sq": ms_operator, "F": ms_operator / ms_operator_batch if ms_operator_batch else np.nan, "p-value": float(_scipy_stats.f.sf(ms_operator / ms_operator_batch, _anova_value(lookup, operator_name, "df"), _anova_value(lookup, operator_batch_name, "df"))) if ms_operator_batch else np.nan},
        {"Source": batch, "sum_sq": _anova_value(lookup, batch_name, "sum_sq"), "df": _anova_value(lookup, batch_name, "df"), "mean_sq": ms_batch, "F": ms_batch / ms_part if ms_part else np.nan, "p-value": float(_scipy_stats.f.sf(ms_batch / ms_part, _anova_value(lookup, batch_name, "df"), df_part)) if ms_part else np.nan},
        {"Source": f"{operator} x {batch}", "sum_sq": _anova_value(lookup, operator_batch_name, "sum_sq"), "df": _anova_value(lookup, operator_batch_name, "df"), "mean_sq": ms_operator_batch, "F": ms_operator_batch / ms_operator_part if ms_operator_part else np.nan, "p-value": float(_scipy_stats.f.sf(ms_operator_batch / ms_operator_part, _anova_value(lookup, operator_batch_name, "df"), df_operator_part)) if ms_operator_part else np.nan},
        {"Source": f"Part ({batch})", "sum_sq": ss_part, "df": df_part, "mean_sq": ms_part, "F": ms_part / ms_operator_part if ms_operator_part else np.nan, "p-value": float(_scipy_stats.f.sf(ms_part / ms_operator_part, df_part, df_operator_part)) if ms_operator_part else np.nan},
        {"Source": f"{operator} x Part ({batch})", "sum_sq": ss_operator_part, "df": df_operator_part, "mean_sq": ms_operator_part, "F": ms_operator_part / mse if mse else np.nan, "p-value": float(_scipy_stats.f.sf(ms_operator_part / mse, df_operator_part, df_residual)) if mse else np.nan},
        {"Source": "Residual", "sum_sq": ss_residual, "df": df_residual, "mean_sq": mse, "F": np.nan, "p-value": np.nan},
    ]

    rows = []
    for name, variance in [
        ("Repeatability", repeatability),
        ("Operator", operator_component),
        ("Operator x Batch", operator_batch),
        ("Interaction (3-way)", interaction),
        ("Batch", batch_component),
        ("Part (Batch)", part_component),
        ("Total", total),
    ]:
        rows.append({
            "Component": name,
            "Variance": variance,
            "Contribution %": (variance / total * 100) if total else np.nan,
            "Std Dev": math.sqrt(max(variance, 0.0)),
            "Study Var (6SD)": 6 * math.sqrt(max(variance, 0.0)),
            "%Study Var": (math.sqrt(max(variance, 0.0)) / math.sqrt(total) * 100) if total else np.nan,
        })
    ndc = int(1.41 * math.sqrt(part_component) / math.sqrt(grr)) if grr > 0 else np.nan
    summary = pl.DataFrame([{
        "Gage R&R %Contribution": grr / total * 100 if total else np.nan,
        "Gage R&R %Study Var": math.sqrt(grr / total) * 100 if total else np.nan,
        "%Tolerance": (6 * math.sqrt(grr) / tolerance * 100) if tolerance and tolerance > 0 else np.nan,
        "ndc": ndc,
    }])
    result = AnalysisResult(title=f"Gage R&R (Expanded): {measurement}", analysis_type="gage_rr", params={"measurement": measurement, "part": part, "operator": operator, "batch": batch, "design": "expanded", "tolerance": tolerance})
    result.add_table("ANOVA", pl.DataFrame(anova_rows))
    result.add_table("Variance Components", pl.DataFrame(rows))
    result.add_table("Gage R&R Summary", summary)
    result.add_plot("box", {"column": measurement, "group": part}, title=f"{measurement} by Part", data=frame)
    result.summary = f"Expanded %GRR (study var) = {float(summary['Gage R&R %Study Var'][0]):.2f}%, ndc = {ndc}."
    return result


def process_screening(
    df: pl.DataFrame,
    columns: list[str] | None = None,
    lsl: float | None = None,
    usl: float | None = None,
    subgroup: str | None = None,
) -> AnalysisResult:
    columns = [column for column in (columns or df.columns) if column in df.columns]
    rows = []
    for column in columns:
        values = _nullify_float(df[column].cast(pl.Float64, strict=False)).drop_nulls()
        if len(values) < 5:
            continue
        value_array = values.to_numpy()
        mean = float(np.mean(value_array))
        std = float(np.std(value_array, ddof=1))
        moving = np.abs(np.diff(value_array))
        within = float(np.mean(moving) / _D2[2]) if len(moving) else std
        if subgroup and subgroup in df.columns:
            grouped = df.select([column, subgroup]).with_columns(pl.col(column).cast(pl.Float64, strict=False))
            grouped = _drop_frame_missing(grouped)
            groups = grouped.group_by(subgroup, maintain_order=True).agg(
                pl.col(column).count().alias("__count__"),
                pl.col(column).var(ddof=1).alias("__var__"),
            )
            sizes = groups["__count__"].cast(pl.Int64).to_numpy()
            variances = groups["__var__"].to_numpy()
            weights = np.clip(sizes - 1, 0, None)
            total_weight = float(np.sum(weights))
            if total_weight:
                within = math.sqrt(max(float(np.nansum(variances * weights) / total_weight), 0.0))
        cpk = np.nan
        if lsl is not None and usl is not None and within:
            cpk = min((usl - mean) / (3 * within), (mean - lsl) / (3 * within))
        elif usl is not None and within:
            cpk = (usl - mean) / (3 * within)
        elif lsl is not None and within:
            cpk = (mean - lsl) / (3 * within)
        rows.append({
            "Column": column,
            "N": len(values),
            "Mean": mean,
            "Std Dev": std,
            "Within Sigma": within,
            "Cpk": cpk,
            "Stable": bool(not any(status != "ok" for status in _run_rules(value_array, mean, mean + 3 * within, mean - 3 * within))),
        })
    if not rows:
        raise ValueError("No numeric columns with at least five observations.")
    table = pl.DataFrame(rows).sort(pl.col("Cpk").fill_nan(None), descending=True, nulls_last=True)
    result = AnalysisResult(
        title="Process Screening",
        analysis_type="process_screening",
        params={"columns": columns, "lsl": lsl, "usl": usl, "subgroup": subgroup},
    )
    result.add_table("Process Screening", table)
    result.add_plot("bar", {"x": "Column", "y": "Cpk"}, title="Capability by Process", data=table)
    stable_count = int(table.select((pl.col("Cpk").is_finite() & (pl.col("Cpk") >= 1.33)).sum()).item())
    result.summary = f"Screened {len(table)} processes; {stable_count} meet Cpk >= 1.33."
    return result


def _shares(series: pl.Series) -> dict[str, float]:
    labels = series.cast(pl.Utf8)
    total = len(labels)
    if total == 0:
        return {}
    counts = labels.value_counts()
    value_column = counts.columns[0]
    return {str(row[value_column]): row["count"] / total for row in counts.iter_rows(named=True)}


def attribute_agreement(
    df: pl.DataFrame,
    part: str,
    appraiser: str,
    rating: str,
) -> AnalysisResult:
    for column in (part, appraiser, rating):
        if column not in df.columns:
            raise KeyError(column)
    frame = _drop_frame_missing(df.select([part, appraiser, rating]))
    appraisers = list(dict.fromkeys(frame[appraiser].cast(pl.Utf8).to_list()))
    parts = list(dict.fromkeys(frame[part].to_list()))
    if len(appraisers) < 2 or len(parts) < 2:
        raise ValueError("Attribute agreement requires at least two parts and two appraisers.")
    present = frame.group_by(part).agg(pl.col(appraiser).n_unique().alias("__n__"))
    present_map = {row[part]: row["__n__"] for row in present.iter_rows(named=True)}
    complete_parts = [value for value in parts if int(present_map.get(value, 0)) == len(appraisers)]
    if not complete_parts:
        raise ValueError("No parts were rated by every appraiser.")
    complete = frame.filter(pl.col(part).is_in(complete_parts))

    def agreement(values: Any) -> float:
        labels = values.cast(pl.Utf8) if isinstance(values, pl.Series) else pl.Series(list(values)).cast(pl.Utf8)
        count = len(labels)
        if count < 2:
            return np.nan
        frequencies = labels.value_counts()["count"].to_numpy()
        matches = float(np.sum(frequencies * (frequencies - 1)))
        return matches / (count * (count - 1))

    part_agreements = [agreement(chunk[rating]) for chunk in complete.partition_by(part, maintain_order=True)]
    observed = float(np.nanmean(part_agreements)) if part_agreements else np.nan
    marginal = _shares(complete[rating])
    expected = float(sum(share**2 for share in marginal.values()))
    kappa = (observed - expected) / (1 - expected) if expected < 1 else np.nan

    pair_rows = []
    for first, second in itertools.combinations(appraisers, 2):
        pair_parts = []
        for part_value in complete_parts:
            first_values = complete.filter((pl.col(part) == part_value) & (pl.col(appraiser).cast(pl.Utf8) == first))[rating]
            second_values = complete.filter((pl.col(part) == part_value) & (pl.col(appraiser).cast(pl.Utf8) == second))[rating]
            if first_values.len() == 0 or second_values.len() == 0:
                continue
            pair_parts.append(float(np.mean(first_values.to_numpy()[:, None] == second_values.to_numpy()[None, :])))
        if not pair_parts:
            continue
        pair_observed = float(np.mean(pair_parts))
        first_all = complete.filter(pl.col(appraiser).cast(pl.Utf8) == first)[rating]
        second_all = complete.filter(pl.col(appraiser).cast(pl.Utf8) == second)[rating]
        first_share = _shares(first_all)
        second_share = _shares(second_all)
        pair_expected = float(sum(first_share.get(label, 0.0) * second_share.get(label, 0.0) for label in set(first_share) | set(second_share)))
        pair_kappa = (pair_observed - pair_expected) / (1 - pair_expected) if pair_expected < 1 else np.nan
        pair_rows.append({
            "Appraiser 1": first,
            "Appraiser 2": second,
            "Agreement": pair_observed,
            "Kappa": pair_kappa,
            "N Comparisons": len(pair_parts),
        })

    within_rows = []
    for appraiser_name in appraisers:
        values = []
        for part_value in complete_parts:
            ratings = complete.filter((pl.col(part) == part_value) & (pl.col(appraiser).cast(pl.Utf8) == appraiser_name))[rating]
            if ratings.len() >= 2:
                values.append(agreement(ratings))
        if values:
            within_rows.append({
                "Appraiser": appraiser_name,
                "Within-Appraiser Agreement": float(np.nanmean(values)),
                "Parts": len(values),
            })

    matrix = complete.with_columns((pl.int_range(pl.len()).over([part, appraiser]) + 1).alias("Trial"))
    matrix = matrix.select([part, appraiser, "Trial", rating]).rename({part: "Part", appraiser: "Appraiser", rating: "Rating"})
    result = AnalysisResult(
        title="Attribute Agreement Analysis",
        analysis_type="attribute_agreement",
        params={"part": part, "appraiser": appraiser, "rating": rating},
    )
    result.add_table("Agreement Summary", pl.DataFrame([{
        "Parts": len(complete_parts),
        "Appraisers": len(appraisers),
        "Overall Agreement": observed,
        "Expected Agreement": expected,
        "Fleiss Kappa (approx.)": kappa,
        "Ratings": len(complete),
    }]))
    result.add_table("Pairwise Agreement", pl.DataFrame(pair_rows))
    if within_rows:
        result.add_table("Within-Appraiser Agreement", pl.DataFrame(within_rows))
    result.add_table("Rating Matrix", matrix)
    result.summary = f"Overall agreement {observed:.1%}; kappa {kappa:.3f} across {len(complete_parts)} parts, {len(appraisers)} appraisers, and {len(complete)} ratings."
    return result
