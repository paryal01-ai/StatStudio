from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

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


def fit_distribution(
    df: pd.DataFrame,
    column: str,
    distribution: str = "normal",
    bootstrap_ks: bool = True,
) -> AnalysisResult:
    if column not in df.columns:
        raise KeyError(column)
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"Unsupported distribution: {distribution}")
    values = pd.to_numeric(df[column], errors="coerce").dropna().to_numpy(dtype=float)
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
    if distribution in {"normal", "expon"}:
        try:
            from statsmodels.stats.diagnostic import lilliefors

            ks_statistic, ks_pvalue = lilliefors(values, dist="norm" if distribution == "normal" else "expon")
            ks_label = "KS p-value (Lilliefors)"
        except Exception:
            ks_label = "KS p-value (approx.)"
    elif bootstrap_ks:
        ks_statistic, ks_pvalue = _parametric_bootstrap_ks(values, scipy_distribution, parameters)
        ks_label = "KS p-value (parametric bootstrap)"
    else:
        ks_pvalue = np.nan
        ks_label = "KS p-value (bootstrap not computed)"
    names = _parameter_names(distribution, parameter_count)
    parameters_frame = pd.DataFrame(
        [{"Parameter": name, "Estimate": value} for name, value in zip(names, parameters)]
    )
    metrics = pd.DataFrame(
        [
            ("Distribution", DISTRIBUTIONS[distribution]),
            ("N", len(values)),
            ("Mean", float(np.mean(values))),
            ("Std Dev", float(np.std(values, ddof=1))),
            ("Log likelihood", log_likelihood),
            ("AIC", aic),
            ("AICc", aicc),
            ("BIC", bic),
            ("Anderson-Darling", ad_statistic),
            ("KS statistic", ks_statistic),
            (ks_label, ks_pvalue),
        ],
        columns=["Metric", "Value"],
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


def distribution_id(df: pd.DataFrame, column: str, candidates: Sequence[str] | None = None) -> AnalysisResult:
    if column not in df.columns:
        raise KeyError(column)
    values = pd.to_numeric(df[column], errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) < 5:
        raise ValueError("At least five observations are required.")
    keys = list(candidates or DISTRIBUTIONS.keys())
    rows = []
    fit_parameters: dict[str, list[float]] = {}
    for key in keys:
        if key not in DISTRIBUTIONS:
            continue
        if key in POSITIVE and np.any(values <= 0):
            continue
        if key in UNIT_INTERVAL and (np.any(values <= 0) or np.any(values >= 1)):
            continue
        try:
            result = fit_distribution(df, column, key, bootstrap_ks=False)
            metrics = result.tables[1].frame.set_index("Metric")["Value"]
            fit_parameters[key] = [
                float(value) for value in result.tables[0].frame["Estimate"].tolist()
            ]
            rows.append({
                "Distribution": DISTRIBUTIONS[key],
                "Key": key,
                "AIC": metrics.get("AIC"),
                "AICc": metrics.get("AICc"),
                "BIC": metrics.get("BIC"),
                "Anderson-Darling": metrics.get("Anderson-Darling"),
            })
        except Exception:
            continue
    if not rows:
        raise ValueError("No distribution could be fitted to these values.")
    table = pd.DataFrame(rows).sort_values(["AICc", "Anderson-Darling"], na_position="last").reset_index(drop=True)
    table.insert(0, "Rank", np.arange(1, len(table) + 1))
    best = table.iloc[0]
    best_key = str(best["Key"])
    best_parameters = fit_parameters.get(best_key, [])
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
    result.summary = f"Best fitting distribution: {best['Distribution']} (AICc = {best['AICc']:.6g})."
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
    df: pd.DataFrame,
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

    def summarize(series: pd.Series, label: str, group_label: str = "") -> None:
        values = pd.to_numeric(series, errors="coerce").dropna()
        n = int(values.count())
        if n == 0:
            rows.append({"Variable": label, "Group": group_label, "N": 0})
            return
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if n > 1 else 0.0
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
                "Missing": int(series.isna().sum()),
                "Mean": mean,
                "Std Dev": std,
                "Std Error": se,
                "CI Low": ci_low,
                "CI High": ci_high,
                "Min": float(values.min()),
                "Q1": float(values.quantile(0.25)),
                "Median": float(values.median()),
                "Q3": float(values.quantile(0.75)),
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
        for group_value, chunk in df.groupby(group, dropna=False, sort=True):
            group_label = "Missing" if pd.isna(group_value) else str(group_value)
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
    result.add_table("Summary Statistics", pd.DataFrame(rows))
    if normality_rows:
        normality = pd.DataFrame(normality_rows)
        normality["Significance"] = normality["p-value"].map(
            lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        )
        result.add_table("Normality (Shapiro-Wilk)", normality)
    for column in columns:
        result.add_plot("histogram", {"column": column, "group": group}, title=f"Distribution of {column}", data=df)
        if not group:
            result.add_plot("qq", {"column": column}, title=f"Q-Q Plot: {column}", data=df)
        result.add_plot("box", {"column": column, "group": group}, title=f"Box Plot: {column}", data=df)
    result.summary = f"Distribution summary for {', '.join(columns)}" + (f" grouped by {group}" if group else "") + "."
    return result
