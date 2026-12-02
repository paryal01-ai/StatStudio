from __future__ import annotations

from typing import Any
import math

import numpy as np
import polars as pl
from scipy import stats

from statstudio.core import dtypes
from statstudio.stats.common import p_stars
from statstudio.stats.results import AnalysisResult
def _predictor_design(frame: pl.DataFrame, predictors: list[str]) -> pl.DataFrame:
    frames = []
    for column in predictors:
        series = frame[column]
        if dtypes.is_numeric(series.dtype) and not dtypes.is_boolean(series.dtype):
            frames.append(series.cast(pl.Float64, strict=False).alias(column).to_frame())
        else:
            frames.append(series.cast(pl.Utf8).to_dummies(drop_first=True, separator="_"))
    return pl.concat(frames, how="horizontal") if frames else pl.DataFrame()


def _metric_frame(rows: list[tuple[Any, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "Metric": [str(metric) for metric, _ in rows],
            "Value": pl.Series([value for _, value in rows], dtype=pl.Object),
        }
    )


def _nullify_float(series: pl.Series) -> pl.Series:
    return series.fill_nan(None) if dtypes.is_float(series.dtype) else series


def _drop_frame_missing(frame: pl.DataFrame, subset: list[str] | None = None) -> pl.DataFrame:
    names = list(subset) if subset is not None else list(frame.columns)
    expressions = [
        pl.col(name).fill_nan(None).alias(name)
        for name in names
        if dtypes.is_float(frame.schema[name])
    ]
    if expressions:
        frame = frame.with_columns(expressions)
    return frame.drop_nulls(subset=subset)


def _matches(values: pl.Series, target: Any) -> pl.Series:
    if target is None:
        return pl.Series("__matches__", [False] * len(values), dtype=pl.Boolean)
    if dtypes.is_numeric(values.dtype) and not isinstance(target, bool):
        try:
            numeric_target = float(target)
        except (TypeError, ValueError):
            numeric_target = None
        if numeric_target is not None and not dtypes.is_missing(numeric_target):
            return (values.cast(pl.Float64, strict=False) == numeric_target).fill_null(False)
    return (values.cast(pl.Utf8) == str(target)).fill_null(False)


def _event_indicator(values: pl.Series, event_value: Any | None = None) -> pl.Series:
    values = _nullify_float(values)
    result = np.full(len(values), np.nan, dtype=float)
    valid = values.is_not_null().to_numpy()
    if not valid.any():
        return pl.Series("__event__", result, dtype=pl.Float64)
    subset = values.filter(values.is_not_null())
    if event_value is not None:
        codes = _matches(subset, event_value).cast(pl.Float64).to_numpy()
    elif dtypes.is_boolean(subset.dtype):
        codes = subset.cast(pl.Float64).to_numpy()
    elif dtypes.is_numeric(subset.dtype):
        codes = (subset.cast(pl.Float64, strict=False) != 0).cast(pl.Float64).to_numpy()
    else:
        truthy = {"1", "true", "yes", "event", "dead", "death", "failed", "failure"}
        codes = (
            subset.cast(pl.Utf8)
            .str.to_lowercase()
            .is_in(truthy)
            .cast(pl.Float64)
            .to_numpy()
        )
    result[valid] = codes
    return pl.Series("__event__", result, dtype=pl.Float64)


def _km_table(time: np.ndarray, event: np.ndarray, confidence: float = 0.95) -> pl.DataFrame:
    time_values = np.asarray(time, dtype=float)
    event_values = np.asarray(event, dtype=float)
    valid = np.isfinite(time_values) & np.isfinite(event_values)
    time_values = time_values[valid]
    event_values = event_values[valid]
    keep = time_values >= 0
    time_values = time_values[keep]
    event_values = event_values[keep]
    unique_times = np.sort(np.unique(time_values))
    survival = 1.0
    cumulative = 0.0
    rows = []
    z_value = float(stats.norm.ppf(1 - (1 - confidence) / 2))
    for value in unique_times:
        at_risk = int(np.sum(time_values >= value))
        at_time_events = event_values[time_values == value]
        events = int(np.sum(at_time_events))
        censored = int(len(at_time_events) - events)
        if at_risk > 0:
            survival *= 1 - events / at_risk
            if at_risk - events > 0 and events > 0:
                cumulative += events / (at_risk * (at_risk - events))
        se = survival * np.sqrt(cumulative) if survival > 0 else 0.0
        if 0 < survival < 1 and se > 0:
            log_survival = np.log(survival)
            transform = np.log(-log_survival)
            transform_se = se / abs(survival * log_survival)
            ci_low = float(np.exp(-np.exp(transform + z_value * transform_se)))
            ci_high = float(np.exp(-np.exp(transform - z_value * transform_se)))
        else:
            ci_low = max(0.0, survival - z_value * se)
            ci_high = min(1.0, survival + z_value * se)
        rows.append(
            {
                "Time": value,
                "At Risk": at_risk,
                "Events": events,
                "Censored": censored,
                "Survival": survival,
                "Std Error": se,
                "CI Low": ci_low,
                "CI High": ci_high,
            }
        )
    if not rows:
        return pl.DataFrame(
            {
                "Time": pl.Series("Time", [], dtype=pl.Float64),
                "At Risk": pl.Series("At Risk", [], dtype=pl.Int64),
                "Events": pl.Series("Events", [], dtype=pl.Int64),
                "Censored": pl.Series("Censored", [], dtype=pl.Int64),
                "Survival": pl.Series("Survival", [], dtype=pl.Float64),
                "Std Error": pl.Series("Std Error", [], dtype=pl.Float64),
                "CI Low": pl.Series("CI Low", [], dtype=pl.Float64),
                "CI High": pl.Series("CI High", [], dtype=pl.Float64),
            }
        )
    return pl.DataFrame(rows)


def _with_leading_column(table: pl.DataFrame, name: str, values: Any) -> pl.DataFrame:
    if not isinstance(values, pl.Series):
        values = pl.Series(name, values)
    else:
        values = values.alias(name)
    result = table.with_columns(values)
    return result.select([name] + [column for column in result.columns if column != name])


def kaplan_meier(
    df: pl.DataFrame,
    time: str,
    event: str,
    group: str | None = None,
    event_value: Any | None = None,
    confidence: float = 0.95,
) -> AnalysisResult:
    if not (0 < confidence < 1):
        raise ValueError("Confidence must be between 0 and 1.")
    for column in [time, event] + ([group] if group else []):
        if column not in df.columns:
            raise KeyError(column)
    frame = df.select([time, event] + ([group] if group else []))
    frame = frame.with_columns(pl.col(time).cast(pl.Float64, strict=False))
    frame = frame.with_columns(_event_indicator(frame[event], event_value).alias("__event__"))
    frame = _drop_frame_missing(frame, [time, "__event__"])
    frame = frame.filter(pl.col(time) >= 0)
    if frame.height == 0:
        raise ValueError("No valid survival times.")
    frames = []
    if group and group in frame.columns:
        ordered = frame.sort(group, nulls_last=True)
        for chunk in ordered.partition_by(group, maintain_order=True):
            label = chunk[group][0]
            table = _km_table(chunk[time].to_numpy(), chunk["__event__"].to_numpy(), confidence)
            table = _with_leading_column(table, "Group", ["Missing" if dtypes.is_missing(label) else str(label)] * table.height)
            frames.append(table)
        combined = pl.concat(frames, how="vertical_relaxed")
    else:
        combined = _km_table(frame[time].to_numpy(), frame["__event__"].to_numpy(), confidence)
    result = AnalysisResult(
        title="Kaplan-Meier Survival",
        analysis_type="kaplan_meier",
        params={"time": time, "event": event, "group": group, "event_value": event_value, "confidence": confidence},
    )
    result.add_table("Survival Estimates", combined)
    plot_frame = combined.clone()
    if "Group" not in plot_frame.columns:
        plot_frame = plot_frame.with_columns(pl.lit("All").alias("Group"))
    result.add_plot("survival", {"time": "Time", "survival": "Survival", "group": "Group", "lower": "CI Low", "upper": "CI High"}, title="Kaplan-Meier Curve", data=plot_frame)
    events = int(frame["__event__"].sum())
    result.summary = f"{len(frame)} subjects, {events} events, {len(frame) - events} censored."
    if group and frame[group].n_unique() == 2:
        logrank = logrank_test(df, time, event, group, event_value)
        result.tables.extend(logrank.tables)
        result.summary += " " + logrank.summary
    return result


def logrank_test(
    df: pl.DataFrame,
    time: str,
    event: str,
    group: str,
    event_value: Any | None = None,
) -> AnalysisResult:
    frame = df.select([time, event, group])
    frame = frame.with_columns(pl.col(time).cast(pl.Float64, strict=False))
    frame = frame.with_columns(_event_indicator(frame[event], event_value).alias("__event__"))
    frame = _drop_frame_missing(frame, [time, group, "__event__"])
    frame = frame.filter(pl.col(time) >= 0)
    levels = frame[group].unique(maintain_order=True).to_list()
    if len(levels) != 2:
        raise ValueError("Log-rank test requires exactly two groups.")
    expected = observed = variance = 0.0
    for value in np.sort(frame[time].unique().to_numpy()):
        at_time = frame.filter(pl.col(time) == value)
        total_at_risk = int((frame[time] >= value).sum())
        total_events = int(at_time["__event__"].sum())
        if total_at_risk <= 1:
            continue
        group_at_risk = int(((frame[group] == levels[0]) & (frame[time] >= value)).sum())
        group_events = int(((at_time[group] == levels[0]) & (at_time["__event__"] == 1)).sum())
        observed += group_events
        expected += total_events * group_at_risk / total_at_risk
        if total_at_risk > 1:
            variance += (
                total_events
                * (group_at_risk / total_at_risk)
                * (1 - group_at_risk / total_at_risk)
                * (total_at_risk - total_events)
                / (total_at_risk - 1)
            )
    chi2 = (observed - expected) ** 2 / variance if variance > 0 else np.nan
    pvalue = stats.chi2.sf(chi2, 1) if variance > 0 else np.nan
    result = AnalysisResult(
        title="Log-Rank Test",
        analysis_type="logrank",
        params={"time": time, "event": event, "group": group, "event_value": event_value},
    )
    result.add_table(
        "Log-Rank Test",
        pl.DataFrame(
            [
                {
                    "Group 1": str(levels[0]),
                    "Group 2": str(levels[1]),
                    "Observed": observed,
                    "Expected": expected,
                    "Chi-Square": chi2,
                    "df": 1,
                    "p-value": pvalue,
                    "Significance": p_stars(pvalue),
                }
            ]
        ),
    )
    result.summary = f"Log-rank chi-square = {chi2:.4g}, p = {pvalue:.4g}."
    return result


def cox_regression(
    df: pl.DataFrame,
    time: str,
    event: str,
    predictors: list[str],
    event_value: Any | None = None,
    ties: str = "efron",
    cluster: str | None = None,
) -> AnalysisResult:
    try:
        from statsmodels.duration.hazard_regression import PHReg
    except Exception as exc:
        raise ValueError(f"Cox regression is unavailable: {exc}") from exc
    if not predictors:
        raise ValueError("Choose at least one predictor.")
    frame = df.select([time, event] + predictors + ([cluster] if cluster and cluster in df.columns else []))
    frame = frame.with_columns(pl.col(time).cast(pl.Float64, strict=False))
    frame = frame.with_columns(_event_indicator(frame[event], event_value).alias("__event__"))
    frame = _drop_frame_missing(frame)
    frame = frame.filter(pl.col(time) >= 0)
    if frame.height == 0:
        raise ValueError("No valid non-negative survival times.")
    if len(frame) < len(predictors) + 2:
        raise ValueError("Not enough complete observations.")
    design = _predictor_design(frame, predictors).cast(pl.Float64)
    design = design.select([column for column in design.columns if design[column].n_unique() > 1])
    if design.width == 0:
        raise ValueError("Predictors have no variation.")
    try:
        model = PHReg(frame[time].to_numpy(), design.to_numpy(), status=frame["__event__"].to_numpy(), ties=ties)
        fit = model.fit(groups=frame[cluster].to_numpy() if cluster and cluster in frame.columns else None)
    except Exception as exc:
        raise ValueError(f"Cox model failed: {exc}") from exc
    names = list(design.columns)
    conf = np.asarray(fit.conf_int())
    params = np.asarray(fit.params)
    bse = np.asarray(fit.bse)
    tvalues = np.asarray(fit.tvalues)
    pvalues = np.asarray(fit.pvalues)
    frame_result = pl.DataFrame(
        {
            "Term": names,
            "Coefficient": params,
            "Hazard Ratio": np.exp(params),
            "Std Error": bse,
            "z": tvalues,
            "p-value": pvalues,
            "HR CI Low": np.exp(conf[:, 0]),
            "HR CI High": np.exp(conf[:, 1]),
        }
    )
    frame_result = frame_result.with_columns(pl.Series("Significance", [p_stars(value) for value in pvalues]))
    result = AnalysisResult(
        title="Cox Proportional Hazards",
        analysis_type="cox_regression",
        params={"time": time, "event": event, "predictors": predictors, "event_value": event_value, "ties": ties, "cluster": cluster},
    )
    result.add_table("Coefficients", frame_result)
    try:
        residuals = np.asarray(fit.schoenfeld_residuals, dtype=float)
        event_mask = frame["__event__"].to_numpy() == 1
        times = frame[time].cast(pl.Float64, strict=False).to_numpy()
        ph_rows = []
        for index, name in enumerate(names):
            if residuals.shape[0] != len(frame) or event_mask.sum() < 3:
                continue
            corr, pvalue = stats.pearsonr(residuals[event_mask, index], times[event_mask])
            ph_rows.append({"Term": name, "Schoenfeld/time correlation": float(corr), "p-value": float(pvalue)})
        if ph_rows:
            result.add_table("Proportional Hazards Check", pl.DataFrame(ph_rows))
            result.notes = "Proportional-hazards check uses event-time correlations of scaled Schoenfeld residuals; interpret as a diagnostic screen."
    except Exception:
        pass
    number_parameters = len(fit.params)
    aic = getattr(fit, "aic", -2 * fit.llf + 2 * number_parameters)
    bic = getattr(fit, "bic", -2 * fit.llf + number_parameters * np.log(len(frame)))
    result.add_table(
        "Model Metrics",
        _metric_frame(
            [
                ("N", len(frame)),
                ("Events", int(frame["__event__"].sum())),
                ("Log likelihood", fit.llf),
                ("AIC", aic),
                ("BIC", bic),
            ]
        ),
    )
    result.summary = f"Cox model with {len(names)} terms over {len(frame)} subjects and {int(frame['__event__'].sum())} events."
    return result


# ---------------------------------------------------------------------------
# Competing risks
# ---------------------------------------------------------------------------

def cumulative_incidence(
    df: pl.DataFrame,
    time: str,
    event: str,
    event_value: Any | None = None,
    competing_value: Any | None = None,
    group: str | None = None,
) -> AnalysisResult:
    frame = df.select([time, event] + ([group] if group else []))
    frame = frame.with_columns(pl.col(time).cast(pl.Float64, strict=False))
    frame = frame.with_columns(_cause_code(frame[event], event_value, competing_value).alias("__code__"))
    frame = _drop_frame_missing(frame, [time, "__code__"])
    frame = frame.filter(pl.col(time) >= 0)
    if frame.height == 0:
        raise ValueError("No valid survival times.")
    frames = []
    if group and group in frame.columns:
        ordered = frame.sort(group, nulls_last=True)
        groups = ordered.partition_by(group, maintain_order=True)
    else:
        groups = [frame]
    for chunk in groups:
        table = _aalen_johansen(chunk[time].to_numpy(), chunk["__code__"].to_numpy())
        if group:
            label = chunk[group][0]
            table = _with_leading_column(table, "Group", ["Missing" if dtypes.is_missing(label) else str(label)] * table.height)
        frames.append(table)
    combined = pl.concat(frames, how="vertical_relaxed")
    result = AnalysisResult(
        title="Cumulative Incidence (Competing Risks)",
        analysis_type="cumulative_incidence",
        params={"time": time, "event": event, "event_value": event_value, "competing_value": competing_value, "group": group},
    )
    result.add_table("Cumulative Incidence", combined)
    plot_frame = combined.clone()
    if "Group" not in plot_frame.columns:
        plot_frame = plot_frame.with_columns(pl.lit("All").alias("Group"))
    result.add_plot(
        "survival",
        {"time": "Time", "survival": "CIF Event", "group": "Group", "ylabel": "Cumulative Incidence"},
        title="Cumulative Incidence of the Event of Interest",
        data=plot_frame,
    )
    result.summary = f"Cumulative incidence across {frame[time].n_unique()} distinct failure times."
    if group and frame[group].n_unique() == 2:
        try:
            result.tables.extend(_cause_specific_logrank(df, time, event, group, event_value, competing_value).tables)
        except Exception:
            pass
    return result


def _cause_code(values: pl.Series, event_value: Any | None, competing_value: Any | None) -> pl.Series:
    values = _nullify_float(values)
    if competing_value is not None:
        competing_mask = _matches(values, competing_value).fill_null(False)
    else:
        competing_mask = pl.Series([False] * len(values), dtype=pl.Boolean)
    if event_value is not None:
        event_mask = _matches(values, event_value).fill_null(False)
    else:
        event_mask = _event_indicator(values, None) == 1
        if competing_value is not None:
            event_mask = event_mask & ~competing_mask
    code = np.zeros(len(values), dtype=float)
    event_values = event_mask.to_numpy()
    competing_values = competing_mask.to_numpy()
    code[event_values] = 1.0
    code[competing_values & ~event_values] = 2.0
    code[values.is_null().to_numpy()] = np.nan
    return pl.Series("__code__", code, dtype=pl.Float64)


def _aalen_johansen(time: np.ndarray, code: np.ndarray) -> pl.DataFrame:
    time_values = np.asarray(time, dtype=float)
    code_values = np.asarray(code, dtype=float)
    valid = np.isfinite(time_values) & np.isfinite(code_values)
    time_values = time_values[valid]
    code_values = code_values[valid]
    keep = time_values >= 0
    time_values = time_values[keep]
    code_values = code_values[keep]
    unique_times = np.sort(np.unique(time_values))
    survival = 1.0
    cif1 = 0.0
    cif2 = 0.0
    rows = []
    for value in unique_times:
        at_risk = int(np.sum(time_values >= value))
        at_time_codes = code_values[time_values == value]
        d1 = int(np.sum(at_time_codes == 1))
        d2 = int(np.sum(at_time_codes == 2))
        if at_risk > 0:
            cif1 += survival * d1 / at_risk
            cif2 += survival * d2 / at_risk
            survival *= 1 - (d1 + d2) / at_risk
        rows.append({"Time": value, "At Risk": at_risk, "Events": d1, "Competing": d2, "Overall Survival": survival, "CIF Event": cif1, "CIF Competing": cif2})
    if not rows:
        return pl.DataFrame(
            {
                "Time": pl.Series("Time", [], dtype=pl.Float64),
                "At Risk": pl.Series("At Risk", [], dtype=pl.Int64),
                "Events": pl.Series("Events", [], dtype=pl.Int64),
                "Competing": pl.Series("Competing", [], dtype=pl.Int64),
                "Overall Survival": pl.Series("Overall Survival", [], dtype=pl.Float64),
                "CIF Event": pl.Series("CIF Event", [], dtype=pl.Float64),
                "CIF Competing": pl.Series("CIF Competing", [], dtype=pl.Float64),
            }
        )
    return pl.DataFrame(rows)


def _cause_specific_logrank(df, time, event, group, event_value, competing_value) -> AnalysisResult:
    frame = df.select([time, event, group])
    frame = frame.with_columns(pl.col(time).cast(pl.Float64, strict=False))
    frame = frame.with_columns(_cause_code(frame[event], event_value, competing_value).alias("__code__"))
    frame = _drop_frame_missing(frame, [time, group, "__code__"])
    frame = frame.filter(pl.col(time) >= 0)
    levels = frame[group].unique(maintain_order=True).to_list()
    if len(levels) != 2:
        raise ValueError("The test requires exactly two groups.")
    observed = expected = variance = 0.0
    for value in np.sort(frame[time].unique().to_numpy()):
        at_time = frame.filter(pl.col(time) == value)
        at_risk = int((frame[time] >= value).sum())
        total_events = int((at_time["__code__"] == 1).sum())
        if at_risk <= 1:
            continue
        group_at_risk = int(((frame[group] == levels[0]) & (frame[time] >= value)).sum())
        group_events = int(((at_time[group] == levels[0]) & (at_time["__code__"] == 1)).sum())
        observed += group_events
        expected += total_events * group_at_risk / at_risk
        variance += total_events * (group_at_risk / at_risk) * (1 - group_at_risk / at_risk) * (at_risk - total_events) / (at_risk - 1)
    chi2 = (observed - expected) ** 2 / variance if variance > 0 else np.nan
    pvalue = float(stats.chi2.sf(chi2, 1)) if variance > 0 else np.nan
    result = AnalysisResult(
        title="Cause-Specific Log-Rank Test",
        analysis_type="cause_specific_logrank",
        params={
            "time": time,
            "event": event,
            "group": group,
            "event_value": event_value,
            "competing_value": competing_value,
        },
    )
    result.add_table("Cause-Specific Log-Rank", pl.DataFrame([{"Group 1": str(levels[0]), "Group 2": str(levels[1]), "Observed": observed, "Expected": expected, "Chi-Square": chi2, "df": 1, "p-value": pvalue, "Significance": p_stars(pvalue)}]))
    result.summary = f"Cause-specific log-rank chi-square = {chi2:.4g}, p = {pvalue:.4g}."
    return result


# ---------------------------------------------------------------------------
# Weibull / accelerated failure time reliability
# ---------------------------------------------------------------------------

def weibull_aft(
    df: pl.DataFrame,
    time: str,
    event: str,
    predictors: list[str] | None = None,
    distribution: str = "weibull",
    event_value: Any | None = None,
) -> AnalysisResult:
    from scipy.optimize import minimize

    predictors = predictors or []
    frame = df.select([time, event] + predictors)
    frame = frame.with_columns(pl.col(time).cast(pl.Float64, strict=False))
    frame = frame.with_columns(_event_indicator(frame[event], event_value).alias("__event__"))
    frame = _drop_frame_missing(frame)
    frame = frame.filter(pl.col(time) > 0)
    if len(frame) < 5:
        raise ValueError("At least five positive failure times are required.")
    if predictors:
        dummies = _predictor_design(frame, predictors).cast(pl.Float64)
        design = pl.DataFrame({"Intercept": np.ones(len(frame), dtype=float)}).hstack(dummies)
    else:
        design = pl.DataFrame({"Intercept": np.ones(len(frame), dtype=float)})
    X = design.to_numpy()
    t = frame[time].cast(pl.Float64, strict=False).to_numpy()
    censored = (frame["__event__"] == 0).to_numpy()
    distribution = distribution.lower()
    if distribution not in {"weibull", "exponential", "lognormal", "loglogistic"}:
        raise ValueError(f"Unsupported AFT distribution: {distribution}.")

    def unpack(theta):
        if distribution == "exponential":
            return 0.0, theta
        return theta[0], theta[1:]

    def negative_loglik(theta):
        log_shape, beta = unpack(theta)
        shape = np.exp(log_shape)
        log_scale = X @ beta
        scale = np.exp(np.clip(log_scale, -50, 50))
        if distribution == "exponential":
            shape = 1.0
        if distribution in {"lognormal", "loglogistic"}:
            log_t = np.log(np.clip(t, 1e-12, None))
            if distribution == "lognormal":
                sigma = np.exp(log_shape)
                log_pdf = stats.norm.logpdf(log_t, loc=log_scale, scale=sigma) - log_t
                log_survival = stats.norm.logsf(log_t, loc=log_scale, scale=sigma)
            else:
                ratio = np.clip(t / scale, 1e-12, None)
                power = np.power(ratio, shape)
                log_pdf = np.log(shape) - log_scale + (shape - 1) * np.log(ratio) - 2 * np.log1p(power)
                log_survival = -np.log1p(power)
            ll = np.where(censored, log_survival, log_pdf)
            return -float(np.sum(ll))
        ratio = t / scale
        log_hazard = np.log(shape) - np.log(scale) + (shape - 1) * np.log(np.clip(ratio, 1e-12, None))
        log_survival = -np.power(np.clip(ratio, 1e-12, None), shape)
        ll = np.where(censored, log_survival, log_hazard + log_survival)
        return -float(np.sum(ll))

    theta0 = np.zeros(X.shape[1] if distribution == "exponential" else 1 + X.shape[1])
    try:
        outcome = minimize(negative_loglik, theta0, method="BFGS", options={"maxiter": 2000})
        if not outcome.success:
            outcome = minimize(negative_loglik, theta0, method="Nelder-Mead", options={"maxiter": 5000})
    except Exception as exc:
        raise ValueError(f"Weibull fit failed: {exc}") from exc
    if not outcome.success or not np.isfinite(np.asarray(outcome.x, dtype=float)).all():
        raise ValueError(f"{distribution.title()} AFT fit did not converge: {getattr(outcome, 'message', 'unknown error')}")
    log_shape, beta = unpack(outcome.x)
    shape = float(np.exp(log_shape))
    if distribution == "exponential":
        shape = 1.0
    loglik = -float(outcome.fun)
    params_count = X.shape[1] if distribution == "exponential" else 1 + X.shape[1]
    aic = 2 * params_count - 2 * loglik
    bic = params_count * np.log(len(t)) - 2 * loglik
    reference = np.zeros(design.width)
    for index, name in enumerate(design.columns):
        values = design[name].cast(pl.Float64).to_numpy()
        if name == "Intercept":
            reference[index] = 1.0
        elif np.isin(np.unique(values), [0, 1]).all():
            reference[index] = 0.0
        else:
            reference[index] = float(values.mean())
    scale_reference = float(np.exp(reference @ beta))
    import math as _math

    if distribution == "lognormal":
        sigma = shape
        mean_life = scale_reference * math.exp(sigma**2 / 2)
        median_life = scale_reference
        b10 = scale_reference * math.exp(-1.2815515655446004 * sigma)
        shape_label = "Sigma (lognormal)"
    elif distribution == "loglogistic":
        median_life = scale_reference
        mean_life = scale_reference * math.pi / shape / math.sin(math.pi / shape) if shape > 1 else np.inf
        b10 = scale_reference * (1 / 9) ** (1 / shape)
        shape_label = "Shape (loglogistic)"
    else:
        mean_life = scale_reference * float(_math.gamma(1 + 1 / shape))
        median_life = scale_reference * (_math.log(2)) ** (1 / shape)
        b10 = scale_reference * (_math.log(1 / 0.9)) ** (1 / shape)
        shape_label = "Shape (Weibull)"
    param_rows = [{"Parameter": shape_label, "Estimate": shape}]
    names = list(design.columns)
    for index, name in enumerate(names):
        if name == "Intercept":
            param_rows.append({"Parameter": "Intercept (log-scale)", "Estimate": float(beta[index])})
        else:
            param_rows.append({"Parameter": name, "Estimate": float(beta[index]), "Time Ratio": float(np.exp(beta[index]))})
    result = AnalysisResult(
        title=f"{distribution.title()} Reliability / AFT: {time}",
        analysis_type="weibull_aft",
        params={"time": time, "event": event, "predictors": predictors, "distribution": distribution, "event_value": event_value},
    )
    result.add_table("Parameters", pl.DataFrame(param_rows))
    result.add_table(
        "Model Metrics",
        _metric_frame(
            [
                ("Distribution", distribution.title()),
                ("N", len(t)),
                ("Events", int((~censored).sum())),
                ("Log likelihood", loglik),
                ("AIC", aic),
                ("BIC", bic),
                ("Shape", shape),
                ("Scale (reference)", scale_reference),
            ]
        ),
    )
    result.add_table("Life Estimates", pl.DataFrame([{"Profile": "Reference", "Mean Life": mean_life, "Median Life": median_life, "B10 Life": b10}]))
    try:
        result.add_plot(
            "weibull_plot",
            {"time": t.tolist(), "censored": censored.tolist(), "shape": shape, "scale": scale_reference},
            title="Weibull Probability Plot",
        )
    except Exception:
        pass
    result.summary = f"{distribution.title()} fit: shape = {shape:.4g}, AIC = {aic:.4g}, N = {len(t)}."
    return result


def reliability_zero_failures(
    test_time: float,
    units: int = 1,
    confidence: float = 0.95,
    shape: float = 1.0,
) -> AnalysisResult:
    try:
        test_time = float(test_time)
        units_value = float(units)
        confidence = float(confidence)
        shape = float(shape)
    except (TypeError, ValueError) as exc:
        raise ValueError("Test time, units, confidence, and shape must be numeric.") from exc
    if not np.isfinite(test_time) or test_time <= 0:
        raise ValueError("Test time and units must be positive.")
    if not np.isfinite(units_value) or units_value < 1 or not units_value.is_integer():
        raise ValueError("Units must be a positive whole number.")
    units = int(units_value)
    if not np.isfinite(confidence) or not (0 < confidence < 1):
        raise ValueError("Confidence must be between 0 and 1.")
    if not np.isfinite(shape) or shape <= 0:
        raise ValueError("Shape must be positive.")
    total_time = float(test_time) * int(units)
    alpha = 1.0 - confidence
    reliability_at_test = float(alpha ** (1 / int(units)))
    failure_probability = 1.0 - reliability_at_test
    scale_lower = test_time / ((-math.log(alpha) / int(units)) ** (1 / shape))
    mtbf_lower = scale_lower * math.gamma(1 + 1 / shape)
    mean_failure_rate_upper = 1 / mtbf_lower if mtbf_lower else np.inf
    failure_rate_upper = shape * (-math.log(alpha) / int(units)) / float(test_time)
    result = AnalysisResult(
        title="Reliability with Zero Failures",
        analysis_type="reliability_zero_failures",
        params={"test_time": test_time, "units": units, "confidence": confidence, "shape": shape},
    )
    result.add_table(
        "Reliability Demonstration",
        pl.DataFrame([{
            "Units": units,
            "Test Time per Unit": test_time,
            "Total Time": total_time,
            "Confidence": confidence,
            "Weibull Shape": shape,
            "Failure Probability Upper Bound": failure_probability,
            "Failure Rate Upper Bound": failure_rate_upper,
            "Mean Failure Rate Upper Bound": mean_failure_rate_upper,
            "Weibull Scale Lower Bound": scale_lower,
            "MTBF Lower Bound": mtbf_lower,
            "Reliability at Test Time": reliability_at_test,
        }]),
    )
    result.summary = f"With zero failures over {total_time:g} unit-hours, reliability at test time >= {reliability_at_test:.4g} at {confidence:.0%} confidence (Weibull shape {shape:g})."
    return result


def interval_censored_weibull(
    df: pl.DataFrame,
    lower: str,
    upper: str,
    distribution: str = "weibull",
) -> AnalysisResult:
    from scipy.optimize import minimize

    if lower not in df.columns or upper not in df.columns:
        raise KeyError("Lower and upper time columns are required.")
    frame = df.select([lower, upper])
    frame = frame.with_columns(
        pl.col(lower).cast(pl.Float64, strict=False),
        pl.col(upper).cast(pl.Float64, strict=False),
    )
    frame = frame.with_columns(
        _nullify_float(frame[lower]).alias(lower),
        _nullify_float(frame[upper]).alias(upper),
    )
    frame = frame.drop_nulls(subset=[lower])
    if frame.height == 0:
        raise ValueError("No valid interval-censored observations.")
    if bool((frame[lower] < 0).any()) or bool((frame[upper].drop_nulls() < 0).any()):
        raise ValueError("Interval-censored times cannot be negative.")
    low = frame[lower].cast(pl.Float64, strict=False).to_numpy()
    high = frame[upper].cast(pl.Float64, strict=False).to_numpy()
    exact_zero = np.isfinite(high) & np.isclose(low, high) & (low <= 0)
    if exact_zero.any():
        raise ValueError("Exact interval-censored times must be positive.")
    distribution = distribution.lower()
    if distribution not in {"weibull", "lognormal"}:
        raise ValueError("Interval-censored fitting supports Weibull and lognormal distributions.")
    finite_high = np.isfinite(high)
    if np.any(finite_high & (high < low)):
        raise ValueError("Upper interval times must be greater than or equal to lower times.")
    if not np.any(np.isfinite(high)) and not np.any(low >= 0):
        raise ValueError("No valid interval-censored observations.")

    def survival(time: np.ndarray, shape: float, scale: float) -> np.ndarray:
        if distribution == "lognormal":
            return stats.norm.sf(np.log(np.clip(time, 1e-12, None)), loc=np.log(scale), scale=shape)
        ratio = np.clip(time / scale, 1e-12, None)
        return np.exp(-np.power(ratio, shape))

    def negative_loglik(theta: np.ndarray) -> float:
        shape = float(np.exp(theta[0]))
        scale = float(np.exp(theta[1]))
        exact = np.isfinite(high) & np.isclose(low, high)
        right = ~np.isfinite(high)
        interval = np.isfinite(high) & (high > low) & ~exact
        left = (low <= 0) & np.isfinite(high) & ~exact
        ll = np.zeros(len(low))
        if exact.any():
            t = low[exact]
            if distribution == "lognormal":
                ll[exact] = stats.norm.logpdf(np.log(np.clip(t, 1e-12, None)), loc=np.log(scale), scale=shape) - np.log(np.clip(t, 1e-12, None))
            else:
                ratio = np.clip(t / scale, 1e-12, None)
                ll[exact] = np.log(shape) - np.log(scale) + (shape - 1) * np.log(ratio) - np.power(ratio, shape)
        if right.any():
            ll[right] = np.log(np.clip(survival(low[right], shape, scale), 1e-12, None))
        if interval.any():
            ll[interval] = np.log(np.clip(survival(low[interval], shape, scale) - survival(high[interval], shape, scale), 1e-12, None))
        if left.any():
            ll[left] = np.log(np.clip(1 - survival(high[left], shape, scale), 1e-12, None))
        return -float(np.sum(ll))

    outcome = minimize(negative_loglik, np.array([0.0, 0.0]), method="Nelder-Mead", options={"maxiter": 10000})
    if not outcome.success:
        outcome = minimize(negative_loglik, outcome.x, method="BFGS", options={"maxiter": 10000})
    if not outcome.success or not np.all(np.isfinite(outcome.x)):
        raise ValueError("Interval-censored fitting failed to converge.")
    shape = float(np.exp(outcome.x[0]))
    scale = float(np.exp(outcome.x[1]))
    if not np.isfinite(shape) or not np.isfinite(scale) or shape <= 0 or scale <= 0:
        raise ValueError("Interval-censored fitting produced invalid parameters.")
    loglik = -float(outcome.fun)
    aic = 4 - 2 * loglik
    bic = 2 * np.log(len(low)) - 2 * loglik
    result = AnalysisResult(
        title=f"Interval-Censored {distribution.title()} Fit",
        analysis_type="interval_censored_weibull",
        params={"lower": lower, "upper": upper, "distribution": distribution},
    )
    result.add_table("Parameters", pl.DataFrame([{"Parameter": "Shape / Sigma", "Estimate": shape}, {"Parameter": "Scale", "Estimate": scale}]))
    result.add_table("Model Metrics", pl.DataFrame([{"Distribution": distribution.title(), "N": len(low), "Log likelihood": loglik, "AIC": aic, "BIC": bic}]))
    result.summary = f"Interval-censored {distribution} fit: shape = {shape:.4g}, scale = {scale:.4g}, N = {len(low)}."
    return result
