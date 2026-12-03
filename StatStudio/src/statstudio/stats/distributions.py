from __future__ import annotations

from typing import Sequence

import numpy as np
import polars as pl
from scipy import stats

from statstudio.core import dtypes
from statstudio.stats.common import moment_kurtosis, moment_skewness
from statstudio.stats.results import AnalysisResult

SCIPY_NAMES = {"normal": "norm"}

DISTRIBUTIONS = {
    "normal": "Normal",
    "lognorm": "Lognormal (3-parameter)",
    "expon": "Exponential (2-parameter)",
    "gamma": "Gamma (3-parameter)",
    "weibull_min": "Weibull (3-parameter)",
    "loglogistic": "Loglogistic",
    "beta": "Beta",
    "uniform": "Uniform",
    "logistic": "Logistic",
    "loggamma": "Loggamma",
    "invgauss": "Inverse Gaussian",
    "genpareto": "Generalized Pareto",
    "rayleigh": "Rayleigh",
    "johnsonsu": "Johnson SU",
    "johnsonsb": "Johnson SB",
}

SCIPY_ALIASES = {"loglogistic": "fisk"}
POSITIVE = {"lognorm", "gamma", "weibull_min", "loglogistic", "invgauss", "genpareto", "rayleigh"}
UNIT_INTERVAL = {"beta"}


def _values(series: pl.Series) -> np.ndarray:
    raw = series.cast(pl.Float64, strict=False).to_numpy()
    return raw[~np.isnan(raw)]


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


def fit_distribution(
    df: pl.DataFrame,
    column: str,
    distribution: str = "normal",
    bootstrap_ks: bool = True,
    seed: int = 20240101,
) -> AnalysisResult:
    if column not in df.columns:
        raise KeyError(column)
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"Unsupported distribution: {distribution}")
    values = _values(df[column])
    if len(values) < 5:
        raise ValueError("At least five observations are required.")
    if distribution in POSITIVE and np.any(values <= 0):
        raise ValueError(f"{DISTRIBUTIONS[distribution]} requires positive values.")
    if distribution in UNIT_INTERVAL and (np.any(values <= 0) or np.any(values >= 1)):
        raise ValueError(f"{DISTRIBUTIONS[distribution]} requires values between 0 and 1.")
    scipy_name = SCIPY_NAMES.get(distribution, SCIPY_ALIASES.get(distribution, distribution))
    scipy_distribution = getattr(stats, scipy_name)
    try:
        parameters = scipy_distribution.fit(values)
    except Exception as exc:
        raise ValueError(f"Could not fit {DISTRIBUTIONS[distribution]}: {exc}") from exc
    log_likelihood = float(np.sum(scipy_distribution.logpdf(values, *parameters)))
    parameter_count = len(parameters)
    aic = 2 * parameter_count - 2 * log_likelihood
    bic = parameter_count * np.log(len(values)) - 2 * log_likelihood
    aicc_denominator = len(values) - parameter_count - 1
    aicc = (
        aic + (2 * parameter_count * (parameter_count + 1) / aicc_denominator)
        if aicc_denominator > 0
        else np.nan
    )
    ks_statistic, ks_pvalue = stats.kstest(values, scipy_distribution.cdf, args=parameters)
    ad_statistic = _anderson_darling(values, scipy_distribution, parameters)
    ks_label = "KS p-value"
    if distribution == "normal":
        try:
            from statsmodels.stats.diagnostic import lilliefors

            ks_statistic, ks_pvalue = lilliefors(values, dist="norm")
            ks_label = "KS p-value (Lilliefors)"
        except Exception:
            ks_label = "KS p-value (approx.)"
    elif bootstrap_ks:
        ks_statistic, ks_pvalue = _parametric_bootstrap_ks(values, scipy_distribution, parameters, seed=seed)
        ks_label = "KS p-value (parametric bootstrap)"
    else:
        ks_pvalue = np.nan
        ks_label = "KS p-value (bootstrap not computed)"
    names = _parameter_names(distribution, parameter_count)
    parameters_frame = pl.DataFrame(
        {
            "Parameter": names,
            "Estimate": [float(value) for value in parameters],
        }
    )
    metrics = pl.DataFrame(
        {
            "Metric": [
                "Distribution",
                "N",
                "Mean",
                "Std Dev",
                "Log likelihood",
                "AIC",
                "AICc",
                "BIC",
                "Anderson-Darling",
                "KS statistic",
                ks_label,
            ],
            "Value": [
                DISTRIBUTIONS[distribution],
                len(values),
                float(np.mean(values)),
                float(np.std(values, ddof=1)),
                log_likelihood,
                aic,
                aicc,
                bic,
                ad_statistic,
                ks_statistic,
                ks_pvalue,
            ],
        },
        schema={"Metric": pl.Utf8, "Value": pl.Object},
    )
    result = AnalysisResult(
        title=f"Distribution Fit: {column} ({DISTRIBUTIONS[distribution]})",
        analysis_type="distribution_fit",
        params={"column": column, "distribution": distribution},
    )
    result.add_table("Parameters", parameters_frame)
    result.add_table("Fit Statistics", metrics)
    result.add_plot(
        "histogram",
        {
            "column": column,
            "distribution": distribution,
            "scipy_distribution": scipy_name,
            "fit_args": list(parameters),
        },
        title=f"Fitted {DISTRIBUTIONS[distribution]}: {column}",
        data=df,
    )
    result.summary = (
        f"{DISTRIBUTIONS[distribution]} fit to {len(values)} observations; "
        f"AICc = {aicc:.4g}, KS p = {ks_pvalue:.4g}."
    )
    return result


def _parametric_bootstrap_ks(
    values: np.ndarray,
    distribution,
    parameters: tuple,
    *,
    replicates: int | None = None,
    seed: int = 20240101,
) -> tuple[float, float]:
    """KS goodness-of-fit p-value that accounts for parameters estimated from the data.

    The null distribution is generated by repeatedly resampling from the fitted
    distribution, refitting the parameters, and recomputing the KS statistic.
    This avoids the anti-conservative p-values produced by comparing an
    estimated-parameter fit against the fixed-parameter KS distribution.
    """
    statistic = float(stats.kstest(values, distribution.cdf, args=parameters).statistic)
    n = len(values)
    if replicates is None:
        if n <= 200:
            replicates = 199
        elif n <= 2000:
            replicates = 99
        elif n <= 10000:
            replicates = 49
        else:
            replicates = 19
    rng = np.random.default_rng(seed)
    exceedances = 0
    successful = 0
    for _ in range(replicates):
        sample = distribution.rvs(*parameters, size=n, random_state=rng)
        try:
            fitted = distribution.fit(sample)
        except Exception:
            continue
        simulated = float(stats.kstest(sample, distribution.cdf, args=fitted).statistic)
        successful += 1
        if simulated >= statistic:
            exceedances += 1
    if successful == 0:
        return statistic, float("nan")
    pvalue = (exceedances + 1.0) / (successful + 1.0)
    return statistic, float(pvalue)


def _anderson_darling(values: np.ndarray, distribution, parameters: tuple) -> float:
    ordered = np.sort(values)
    cdf = np.clip(distribution.cdf(ordered, *parameters), 1e-12, 1 - 1e-12)
    n = len(ordered)
    index = np.arange(1, n + 1)
    return float(-n - np.sum((2 * index - 1) * (np.log(cdf) + np.log(1 - cdf[::-1]))) / n)


def distribution_id(df: pl.DataFrame, column: str, candidates: Sequence[str] | None = None) -> AnalysisResult:
    if column not in df.columns:
        raise KeyError(column)
    values = _values(df[column])
    if len(values) < 5:
        raise ValueError("At least five observations are required.")
    keys = list(candidates or DISTRIBUTIONS.keys())
    rows = []
    fit_parameters: dict[str, list[float]] = {}

    def fit_one(key: str):
        if key not in DISTRIBUTIONS:
            return None
        if key in POSITIVE and np.any(values <= 0):
            return None
        if key in UNIT_INTERVAL and (np.any(values <= 0) or np.any(values >= 1)):
            return None
        try:
            result = fit_distribution(df, column, key, bootstrap_ks=False)
            metrics_frame = result.tables[1].frame
            metrics = dict(zip(metrics_frame["Metric"].to_list(), metrics_frame["Value"].to_list()))
            parameters = [float(value) for value in result.tables[0].frame["Estimate"].to_list()]
            row = {
                "Distribution": DISTRIBUTIONS[key],
                "Key": key,
                "AIC": metrics.get("AIC"),
                "AICc": metrics.get("AICc"),
                "BIC": metrics.get("BIC"),
                "Anderson-Darling": metrics.get("Anderson-Darling"),
            }
            return key, row, parameters
        except Exception:
            return None

    for key in keys:
        outcome = fit_one(key)
        if outcome is None:
            continue
        key, row, parameters = outcome
        fit_parameters[key] = parameters
        rows.append(row)
    if not rows:
        raise ValueError("No distribution could be fitted to these values.")
    table = pl.DataFrame(rows).sort(["AICc", "Anderson-Darling"], nulls_last=True)
    table = table.with_columns(pl.Series("Rank", np.arange(1, table.height + 1)))
    table = table.select(["Rank", *[column_name for column_name in table.columns if column_name != "Rank"]])
    best = table.row(0, named=True)
    best_key = str(best["Key"])
    best_parameters = fit_parameters.get(best_key, [])
    try:
        best_aicc = float(best["AICc"])
    except (TypeError, ValueError):
        best_aicc = float("nan")
    result = AnalysisResult(
        title=f"Distribution Identification: {column}",
        analysis_type="distribution_id",
        params={"column": column, "candidates": keys},
    )
    result.add_table("Distribution Ranking", table)
    best_plot_params = {
        "column": column,
        "distribution": best_key,
        "scipy_distribution": SCIPY_ALIASES.get(best_key, SCIPY_NAMES.get(best_key, best_key)),
    }
    if best_parameters:
        best_plot_params["fit_args"] = best_parameters
    result.add_plot(
        "histogram",
        best_plot_params,
        title=f"Best Fit: {best['Distribution']}",
        data=df,
    )
    result.summary = f"Best fitting distribution: {best['Distribution']} (AICc = {best_aicc:.6g})."
    result.notes = (
        "Ranking is by AICc. Anderson-Darling statistics are provided for comparison; "
        "KS p-values are omitted because they require a separate bootstrap for each candidate."
    )
    return result


def _parameter_names(distribution: str, count: int) -> list[str]:
    if count == 2:
        return ["Location", "Scale"]
    if count == 3:
        return ["Shape", "Location", "Scale"]
    if count == 4:
        return ["Shape 1", "Shape 2", "Location", "Scale"]
    return [f"Parameter {i + 1}" for i in range(count)]


def distribution_summary(
    df: pl.DataFrame,
    columns: Sequence[str],
    group: str | None = None,
    ci_width: float = 95.0,
) -> AnalysisResult:
    """Summary + normality (Shapiro-Wilk) with optional grouping and Q-Q plots."""
    from scipy import stats as scipy_stats

    columns = [c for c in columns if c in df.columns]
    if not columns:
        raise ValueError("Choose at least one numeric column.")
    if group and group not in df.columns:
        raise KeyError(group)
    rows = []
    normality_rows = []
    alpha = 1 - ci_width / 100.0

    def summarize(series: pl.Series, label: str, group_label: str = "") -> None:
        raw = series.cast(pl.Float64, strict=False).to_numpy()
        missing = int(np.isnan(raw).sum())
        values = raw[~np.isnan(raw)]
        n = int(values.size)
        if n == 0:
            rows.append({
                "Variable": label,
                "Group": group_label,
                "N": 0,
                "Missing": missing,
                "Mean": np.nan,
                "Std Dev": np.nan,
                "Std Error": np.nan,
                "CI Low": np.nan,
                "CI High": np.nan,
                "Min": np.nan,
                "Q1": np.nan,
                "Median": np.nan,
                "Q3": np.nan,
                "Max": np.nan,
                "Skewness": np.nan,
                "Kurtosis": np.nan,
            })
            return
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if n > 1 else 0.0
        se = std / np.sqrt(n) if n else np.nan
        if n > 1 and std > 0:
            crit = scipy_stats.t.ppf(1 - alpha / 2, n - 1)
            ci_low, ci_high = mean - crit * se, mean + crit * se
        else:
            ci_low = ci_high = mean
        rows.append(
            {
                "Variable": label,
                "Group": group_label,
                "N": n,
                "Missing": missing,
                "Mean": mean,
                "Std Dev": std,
                "Std Error": se,
                "CI Low": ci_low,
                "CI High": ci_high,
                "Min": float(values.min()),
                "Q1": float(np.quantile(values, 0.25)),
                "Median": float(np.median(values)),
                "Q3": float(np.quantile(values, 0.75)),
                "Max": float(values.max()),
                "Skewness": moment_skewness(values) if n > 2 else np.nan,
                "Kurtosis": moment_kurtosis(values) if n > 3 else np.nan,
            }
        )
        if 3 <= n <= 5000:
            try:
                statistic, pvalue = scipy_stats.shapiro(values)
                ad_result = scipy_stats.anderson(values, dist="norm")
                ordered = np.sort(values)
                normal_scores = scipy_stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
                ryan_joiner = float(np.corrcoef(ordered, normal_scores)[0, 1])
                normality_rows.append(
                    {
                        "Variable": label,
                        "Group": group_label,
                        "Test": "Shapiro-Wilk",
                        "W": statistic,
                        "p-value": pvalue,
                        "Anderson-Darling": float(ad_result.statistic),
                        "Ryan-Joiner": ryan_joiner,
                    }
                )
            except Exception:
                pass

    if group:
        for group_value in _group_levels(df, group):
            group_label = "Missing" if dtypes.is_missing(group_value) else str(group_value)
            chunk = _group_chunk(df, group, group_value)
            for column in columns:
                summarize(chunk[column], column, group_label)
    else:
        for column in columns:
            summarize(df[column], column)
    result = AnalysisResult(
        title="Distribution",
        analysis_type="distribution_summary",
        params={"columns": list(columns), "group": group, "ci_width": ci_width},
    )
    result.add_table("Summary Statistics", pl.DataFrame(rows))
    if normality_rows:
        normality = pl.DataFrame(normality_rows)
        normality = normality.with_columns(
            pl.when(pl.col("p-value") < 0.001)
            .then(pl.lit("***"))
            .when(pl.col("p-value") < 0.01)
            .then(pl.lit("**"))
            .when(pl.col("p-value") < 0.05)
            .then(pl.lit("*"))
            .otherwise(pl.lit(""))
            .alias("Significance")
        )
        result.add_table("Normality (Shapiro-Wilk)", normality)
    for column in columns:
        result.add_plot("histogram", {"column": column, "group": group}, title=f"Distribution of {column}", data=df)
        if not group:
            result.add_plot("qq", {"column": column}, title=f"Q-Q Plot: {column}", data=df)
        result.add_plot("box", {"column": column, "group": group}, title=f"Box Plot: {column}", data=df)
    result.summary = f"Distribution summary for {', '.join(columns)}" + (f" grouped by {group}" if group else "") + "."
    return result
