from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import polars as pl

from statstudio.core import dtypes
from statstudio.stats.results import AnalysisResult


def _backend():
    try:
        import arviz as az
        import pymc as pm
    except Exception as exc:
        raise ValueError(
            "Bayesian analyses require PyMC and ArviZ. Install the optional 'bayesian' extra, e.g. "
            "pip install 'statstudio[bayesian]'."
        ) from exc
    return pm, az


def _complete_frame(frame: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    expressions = []
    for column in columns:
        dtype = frame.schema[column]
        if dtypes.is_float(dtype):
            expressions.append(pl.col(column).is_finite().fill_null(False))
        else:
            expressions.append(pl.col(column).is_not_null())
    if not expressions:
        return frame
    return frame.filter(pl.all_horizontal(expressions))


def _clean_numeric(df: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")
    columns = list(columns)
    frame = df.select(columns).with_columns(
        [pl.col(column).cast(pl.Float64, strict=False) for column in columns]
    )
    frame = _complete_frame(frame, columns)
    if len(frame) < 8:
        raise ValueError("At least eight complete observations are required for a Bayesian model.")
    return frame


def _clean_regression(frame: pl.DataFrame, response: str, predictors: Sequence[str]) -> tuple[pl.DataFrame, list[str]]:
    predictors = [predictor for predictor in dict.fromkeys(predictors) if predictor != response]
    if not predictors:
        raise ValueError("Select at least one predictor.")
    cleaned = _clean_numeric(frame, [response, *predictors])
    if cleaned[response].std(ddof=0) == 0:
        raise ValueError("The response column must vary.")
    constant = [column for column in predictors if cleaned[column].std(ddof=0) == 0]
    if constant:
        raise ValueError(f"Predictors must vary: {', '.join(constant)}")
    return cleaned, predictors


def _clean_binary(
    frame: pl.DataFrame,
    response: str,
    predictors: Sequence[str] = (),
    event_level: str | None = None,
) -> tuple[pl.DataFrame, np.ndarray, list[str]]:
    if response not in frame.columns:
        raise KeyError(response)
    columns = [response, *[str(predictor) for predictor in predictors if str(predictor) != response]]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")
    work = frame.select(list(dict.fromkeys(columns)))
    numeric = work[response].cast(pl.Float64, strict=False)
    values = numeric.drop_nulls()
    unique_values = set(values.unique().to_list())
    if len(values) and unique_values.issubset({0.0, 1.0}):
        if unique_values != {0.0, 1.0}:
            raise ValueError("Logistic regression requires both response classes 0 and 1.")
        levels = ["0", "1"]
        if event_level is not None:
            selected = str(event_level).strip()
            aliases = {"0": "0", "0.0": "0", "1": "1", "1.0": "1"}
            if selected not in aliases:
                raise ValueError(f"Event level {event_level!r} is not present in {response!r}.")
            selected = aliases[selected]
            if selected != "1":
                levels = ["1", "0"]
        event_value = float(levels[1])
        converted = (numeric == event_value).cast(pl.Float64)
        work = work.with_columns(converted.alias(response))
    else:
        text = work[response].cast(pl.Utf8)
        keep = text.is_not_null()
        work = work.filter(keep)
        text = text.filter(keep)
        levels = sorted(set(text.to_list()))
        if len(levels) != 2:
            raise ValueError(f"Logistic regression requires exactly two response levels; found {len(levels)}.")
        if event_level is not None:
            selected = str(event_level)
            if selected not in levels:
                raise ValueError(f"Event level {selected!r} is not present in {response!r}.")
            levels = [level for level in levels if level != selected] + [selected]
        work = work.with_columns((text == levels[1]).cast(pl.Int64).alias(response))
    work = _complete_frame(work, list(work.columns))
    if len(work) < 8:
        raise ValueError("At least eight complete observations are required for a Bayesian model.")
    return work, work[response].cast(pl.Int64).to_numpy(), [str(level) for level in levels]


def _clean_group(frame: pl.DataFrame, response: str, group: str, minimum: int = 2) -> tuple[pl.DataFrame, np.ndarray, list[str]]:
    if response not in frame.columns:
        raise KeyError(response)
    if group not in frame.columns:
        raise KeyError(group)
    if group == response:
        raise ValueError("The grouping column must be different from the response.")
    cleaned = frame.select(list(dict.fromkeys([response, group])))
    cleaned = cleaned.with_columns(pl.col(response).cast(pl.Float64, strict=False))
    cleaned = _complete_frame(cleaned, [response, group])
    levels = sorted(cleaned[group].cast(pl.Utf8).unique().to_list())
    if len(levels) < minimum:
        raise ValueError(f"The grouping column needs at least {minimum} levels.")
    mapping = {level: index for index, level in enumerate(levels)}
    cleaned = cleaned.with_columns(
        pl.col(group).cast(pl.Utf8).replace_strict(mapping, return_dtype=pl.Int64).alias("__group_index__")
    )
    if len(cleaned) < 8:
        raise ValueError("At least eight complete observations are required for a Bayesian model.")
    if cleaned[response].std(ddof=0) == 0:
        raise ValueError("The response column must vary.")
    return cleaned, cleaned["__group_index__"].to_numpy(), levels


def _check_sampling(draws: int, tune: int, chains: int, target_accept: float) -> None:
    if draws < 100:
        raise ValueError("At least 100 posterior draws are required.")
    if tune < 0:
        raise ValueError("Tuning steps cannot be negative.")
    if chains < 1:
        raise ValueError("At least one chain is required.")
    if not 0 < target_accept < 1:
        raise ValueError("Target acceptance must be between 0 and 1.")


def _check_hdi(value: float) -> float:
    if not 0 < value < 1:
        raise ValueError("Credible-interval mass must be between 0 and 1.")
    return value


def _check_positive(value: float, name: str) -> float:
    value = float(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _check_improvement_pct(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Improvement threshold must be zero or a positive percentage.")
    return value


def _check_improvement_direction(value: str) -> str:
    key = str(value or "group2").strip().lower().replace("_", " ")
    if key in {"group2", "group 2", "second", "2", "group 2 over group 1"}:
        return "group2"
    if key in {"group1", "group 1", "first", "1", "group 1 over group 2"}:
        return "group1"
    raise ValueError("Improvement direction must be 'group1' or 'group2'.")


def _sample(pm, model, draws: int, tune: int, chains: int, target_accept: float, seed: int):
    with model:
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=min(2, chains),
            target_accept=target_accept,
            random_seed=seed,
            progressbar=False,
            return_inferencedata=True,
            compute_convergence_checks=False,
        )
    try:
        if "log_likelihood" not in idata.groups():
            pm.compute_log_likelihood(idata)
    except Exception:
        pass
    return idata


def _flat(idata, name: str) -> np.ndarray:
    values = np.asarray(idata.posterior[name].values, dtype=float)
    if values.ndim <= 2:
        return values.reshape(-1)
    return values.reshape(-1, values.shape[-1])


def _flat_nd(idata, name: str) -> np.ndarray:
    values = np.asarray(idata.posterior[name].values, dtype=float)
    return values.reshape((-1, *values.shape[2:]))


def _hdi(values: Sequence[float], probability: float) -> tuple[float, float]:
    array = np.asarray(values, dtype=float).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return math.nan, math.nan
    array = np.sort(array)
    count = min(max(int(math.floor(probability * array.size)), 0), array.size - 1)
    if count == 0:
        return float(array[0]), float(array[0])
    widths = array[count:] - array[: array.size - count]
    start = int(np.argmin(widths))
    return float(array[start]), float(array[start + count])




def _interval_labels(probability: float) -> tuple[str, str]:
    tail = (1.0 - probability) / 2.0 * 100.0
    return f"HDI {tail:.1f}%", f"HDI {100.0 - tail:.1f}%"


def _summary(az, idata, variables: Sequence[str], hdi_prob: float):
    try:
        return az.summary(idata, var_names=list(variables), hdi_prob=hdi_prob, round_to=None)
    except Exception:
        return None


def _summary_row(summary, name: str):
    if summary is None:
        return None
    try:
        if name in summary.index:
            return summary.loc[name]
    except Exception:
        pass
    for index in summary.index:
        if str(index) == name:
            return summary.loc[index]
    return None


def _summary_stat(summary, name: str, column: str) -> float:
    row = _summary_row(summary, name)
    if row is None:
        return math.nan
    try:
        return float(row[column])
    except Exception:
        return math.nan


def _convergence(summary, variables: Sequence[str]) -> tuple[float, float, float, float]:
    rhats: list[float] = []
    ess_bulk: list[float] = []
    ess_tail: list[float] = []
    mcse: list[float] = []
    if summary is not None:
        for index in summary.index:
            name = str(index)
            if not any(name == variable or name.startswith(f"{variable}[") for variable in variables):
                continue
            row = summary.loc[index]
            for target, column in (
                (rhats, "r_hat"),
                (ess_bulk, "ess_bulk"),
                (ess_tail, "ess_tail"),
                (mcse, "mcse_mean"),
            ):
                try:
                    value = float(row[column])
                    if np.isfinite(value):
                        target.append(value)
                except Exception:
                    pass
    return (
        max(rhats) if rhats else math.nan,
        min(ess_bulk) if ess_bulk else math.nan,
        min(ess_tail) if ess_tail else math.nan,
        max(mcse) if mcse else math.nan,
    )


def _diagnostics_table(idata, summary, variables: Sequence[str]) -> pl.DataFrame:
    max_rhat, min_ess_bulk, min_ess_tail, max_mcse = _convergence(summary, variables)
    try:
        diverging = int(idata.sample_stats["diverging"].sum().item())
    except Exception:
        diverging = 0
    chains = int(idata.posterior.sizes.get("chain", 1))
    draws = int(idata.posterior.sizes.get("draw", 0))
    warnings: list[str] = []
    if diverging:
        warnings.append(f"{diverging} divergent transition(s)")
    if np.isfinite(max_rhat) and max_rhat > 1.01:
        warnings.append(f"maximum R-hat {max_rhat:.3f} > 1.01")
    if np.isfinite(min_ess_bulk) and min_ess_bulk < 100:
        warnings.append(f"minimum bulk ESS {min_ess_bulk:.1f} < 100")
    if chains < 2:
        warnings.append("only one chain; R-hat is not informative")
    rows = [
        ("Chains", chains),
        ("Draws per chain", draws),
        ("Total posterior draws", chains * draws),
        ("Divergent transitions", diverging),
        ("Maximum R-hat", max_rhat),
        ("Minimum ESS (bulk)", min_ess_bulk),
        ("Minimum ESS (tail)", min_ess_tail),
        ("Maximum MCSE", max_mcse),
        ("Convergence warning", "; ".join(warnings) if warnings else "None"),
    ]
    return pl.DataFrame(
        {
            "Diagnostic": [row[0] for row in rows],
            "Value": pl.Series([row[1] for row in rows], dtype=pl.Object),
        }
    )


def _fit_table(
    az,
    idata,
    n_observations: int,
    terms: int,
    draws: int,
    chains: int,
    hdi_prob: float,
    extra: Sequence[tuple[str, Any]] = (),
    term_label: str = "Predictors",
) -> pl.DataFrame:
    rows: list[tuple[str, Any]] = [
        ("N", n_observations),
        (term_label, terms),
        ("Chains", chains),
        ("Draws per chain", draws),
        ("Credible interval", f"{hdi_prob:.0%}"),
    ]
    rows.extend(extra)
    try:
        loo = az.loo(idata)
        rows.extend(
            [
                ("LOO ELPD", float(getattr(loo, "elpd_loo", math.nan))),
                ("LOO SE", float(getattr(loo, "se", math.nan))),
                ("LOO p", float(getattr(loo, "p_loo", math.nan))),
            ]
        )
    except Exception:
        pass
    try:
        waic = az.waic(idata)
        rows.extend(
            [
                ("WAIC", float(getattr(waic, "elpd_waic", math.nan))),
                ("WAIC SE", float(getattr(waic, "se", math.nan))),
            ]
        )
    except Exception:
        pass
    return pl.DataFrame(
        {
            "Metric": [row[0] for row in rows],
            "Value": pl.Series([row[1] for row in rows], dtype=pl.Object),
        }
    )


def _specification_table(likelihood: str, priors: Sequence[str]) -> pl.DataFrame:
    rows = [("Likelihood", likelihood)]
    rows.extend((f"Prior {index + 1}", prior) for index, prior in enumerate(priors))
    return pl.DataFrame(rows, schema=["Model Component", "Specification"], orient="row")


def _coefficient_row(
    term: str,
    samples: np.ndarray,
    summary,
    summary_name: str,
    hdi_prob: float,
    exponential: bool = False,
) -> dict[str, Any]:
    low, high = _hdi(samples, hdi_prob)
    row: dict[str, Any] = {
        "Term": term,
        "Mean": float(np.mean(samples)),
        "SD": float(np.std(samples, ddof=1)),
        "HDI Low": low,
        "HDI High": high,
        "R-hat": _summary_stat(summary, summary_name, "r_hat"),
        "ESS Bulk": _summary_stat(summary, summary_name, "ess_bulk"),
    }
    if exponential:
        row["Odds Ratio"] = math.exp(row["Mean"])
        row["OR HDI Low"] = math.exp(low)
        row["OR HDI High"] = math.exp(high)
    return row


def _posterior_long(idata, arrays: Sequence[tuple[str, np.ndarray]]) -> pl.DataFrame:
    chains = int(idata.posterior.sizes.get("chain", 1))
    draws = int(idata.posterior.sizes.get("draw", 0))
    chain_values = np.repeat(np.arange(chains), draws)
    draw_values = np.tile(np.arange(draws), chains)
    frames = []
    for label, values in arrays:
        values = np.asarray(values, dtype=float)
        columns = [values] if values.ndim == 1 else [values[:, index] for index in range(values.shape[1])]
        for column in columns:
            frames.append(
                pl.DataFrame(
                    {
                        "Parameter": [label] * len(chain_values),
                        "Chain": chain_values,
                        "Draw": draw_values,
                        "Value": column.reshape(-1),
                    }
                )
            )
    if frames:
        return pl.concat(frames)
    return pl.DataFrame(
        schema={"Parameter": pl.Utf8, "Chain": pl.Int64, "Draw": pl.Int64, "Value": pl.Float64}
    )


def _forest_frame(rows: Sequence[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        [{"Term": row["Term"], "Mean": row["Mean"], "HDI Low": row["HDI Low"], "HDI High": row["HDI High"]} for row in rows]
    )


def _ppc_frame(observed: np.ndarray, predicted: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "Index": np.arange(1, len(observed) + 1),
            "Observed": np.asarray(observed, dtype=float),
            "Predicted": np.asarray(predicted, dtype=float),
            "Lower": np.asarray(lower, dtype=float),
            "Upper": np.asarray(upper, dtype=float),
        }
    )


def _interval(values: np.ndarray, probability: float) -> tuple[np.ndarray, np.ndarray]:
    tail = (1.0 - probability) / 2.0 * 100.0
    return np.percentile(values, tail, axis=0), np.percentile(values, 100.0 - tail, axis=0)


def bayesian_linear_regression(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    *,
    prior_scale: float = 2.5,
    sigma_prior: float = 1.0,
    hdi_prob: float = 0.95,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    target_accept: float = 0.9,
    seed: int = 42,
) -> AnalysisResult:
    pm, az = _backend()
    prior_scale = _check_positive(prior_scale, "Prior scale")
    sigma_prior = _check_positive(sigma_prior, "Sigma prior")
    hdi_prob = _check_hdi(hdi_prob)
    _check_sampling(draws, tune, chains, target_accept)
    frame, predictors = _clean_regression(df, response, predictors)

    x = frame.select(predictors).to_numpy().astype(float)
    y = frame[response].to_numpy().astype(float)
    x_mean = x.mean(axis=0)
    x_sd = x.std(axis=0, ddof=0)
    x_sd[x_sd == 0] = 1.0
    y_mean = float(y.mean())
    y_sd = float(y.std(ddof=0)) or 1.0
    xs = (x - x_mean) / x_sd
    ys = (y - y_mean) / y_sd

    with pm.Model() as model:
        alpha = pm.Normal("alpha", mu=0.0, sigma=2.5)
        beta = pm.Normal("beta", mu=0.0, sigma=prior_scale, shape=len(predictors))
        sigma = pm.HalfNormal("sigma", sigma=sigma_prior)
        mu = pm.Deterministic("mu", alpha + pm.math.dot(xs, beta))
        pm.Normal("y", mu=mu, sigma=sigma, observed=ys)

    idata = _sample(pm, model, draws, tune, chains, target_accept, seed)
    summary = _summary(az, idata, ["alpha", "beta", "sigma"], hdi_prob)

    alpha_std = _flat(idata, "alpha")
    beta_std = _flat(idata, "beta")
    sigma_std = _flat(idata, "sigma")
    beta_raw = beta_std * (y_sd / x_sd)
    alpha_raw = y_mean + y_sd * (alpha_std - np.sum(beta_std * x_mean / x_sd, axis=1))
    sigma_raw = sigma_std * y_sd

    rows = [
        _coefficient_row("Intercept", alpha_raw, summary, "alpha", hdi_prob),
    ]
    rows.extend(
        _coefficient_row(predictor, beta_raw[:, index], summary, f"beta[{index}]", hdi_prob)
        for index, predictor in enumerate(predictors)
    )
    coefficient_frame = pl.DataFrame(rows)
    low_label, high_label = _interval_labels(hdi_prob)
    coefficient_frame = coefficient_frame.rename({"HDI Low": low_label, "HDI High": high_label})

    y_hat = alpha_raw[:, None] + beta_raw @ x.T
    residual = y[None, :] - y_hat
    r2 = 1.0 - np.var(residual, axis=1) / max(float(np.var(y)), 1e-12)
    fit_frame = _fit_table(
        az,
        idata,
        len(frame),
        len(predictors),
        draws,
        chains,
        hdi_prob,
        (
            ("Posterior mean R-squared", float(np.mean(r2))),
            ("Posterior mean residual SD", float(np.mean(sigma_raw))),
        ),
    )
    diagnostics = _diagnostics_table(idata, summary, ["alpha", "beta", "sigma"])
    specification = _specification_table(
        "Normal(alpha + X_std beta, sigma); X and y standardized",
        (
            "alpha ~ Normal(0, 2.5)",
            f"beta ~ Normal(0, {prior_scale:g})",
            f"sigma ~ HalfNormal({sigma_prior:g})",
            "Coefficient and sigma priors apply on the standardized scale",
        ),
    )

    rng = np.random.default_rng(seed)
    sample_index = rng.choice(len(alpha_raw), size=min(200, len(alpha_raw)), replace=False)
    y_rep = rng.normal(y_hat[sample_index], sigma_raw[sample_index, None])
    lower, upper = _interval(y_rep, hdi_prob)
    ppc = _ppc_frame(y, np.mean(y_hat[sample_index], axis=0), lower, upper)
    trace = _posterior_long(
        idata,
        [("Intercept", alpha_raw), *[(predictor, beta_raw[:, index]) for index, predictor in enumerate(predictors)], ("Sigma", sigma_raw)],
    )

    result = AnalysisResult(
        title=f"Bayesian Linear Regression: {response}",
        analysis_type="bayesian_linear_regression",
        params={
            "response": response,
            "predictors": predictors,
            "prior_scale": prior_scale,
            "sigma_prior": sigma_prior,
            "hdi_prob": hdi_prob,
            "draws": draws,
            "tune": tune,
            "chains": chains,
            "target_accept": target_accept,
            "seed": seed,
        },
    )
    result.add_table("Posterior Coefficients", coefficient_frame)
    result.add_table("Model Fit", fit_frame)
    result.add_table("MCMC Diagnostics", diagnostics)
    result.add_table("Model Specification", specification)
    result.add_plot("bayes_trace", {"parameters": ["Intercept", *predictors, "Sigma"]}, title="Posterior Trace", data=trace)
    result.add_plot("bayes_forest", {}, title="Coefficient Intervals", data=_forest_frame(rows))
    result.add_plot("bayes_posterior", {"parameters": ["Intercept", *predictors, "Sigma"]}, title="Posterior Densities", data=trace)
    result.add_plot("bayes_ppc", {}, title="Posterior Predictive Check", data=ppc)
    result.add_model("idata", idata)
    result.summary = (
        f"Bayesian linear regression for {response} with {len(predictors)} predictor(s), "
        f"{chains} chains and {draws} draws per chain."
    )
    result.notes = (
        "Predictors and the response are standardized for fitting; coefficients are transformed back to the "
        "original scales. Posterior intervals are highest-density intervals. LOO/WAIC are shown when available."
    )
    return result


def bayesian_logistic_regression(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    *,
    prior_scale: float = 2.5,
    hdi_prob: float = 0.95,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    target_accept: float = 0.9,
    seed: int = 42,
    event_level: str | None = None,
) -> AnalysisResult:
    from scipy.special import expit
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    pm, az = _backend()
    prior_scale = _check_positive(prior_scale, "Prior scale")
    hdi_prob = _check_hdi(hdi_prob)
    _check_sampling(draws, tune, chains, target_accept)

    predictors = [predictor for predictor in dict.fromkeys(predictors) if predictor != response]
    if not predictors:
        raise ValueError("Select at least one predictor.")
    frame, _, levels = _clean_binary(df, response, predictors, event_level)
    frame = _clean_numeric(frame, [response, *predictors])
    constant = [column for column in predictors if frame[column].std(ddof=0) == 0]
    if constant:
        raise ValueError(f"Predictors must vary: {', '.join(constant)}")
    y = frame[response].cast(pl.Int64).to_numpy()
    x = frame.select(predictors).to_numpy().astype(float)
    x_mean = x.mean(axis=0)
    x_sd = x.std(axis=0, ddof=0)
    x_sd[x_sd == 0] = 1.0
    xs = (x - x_mean) / x_sd

    with pm.Model() as model:
        alpha = pm.Normal("alpha", mu=0.0, sigma=2.5)
        beta = pm.Normal("beta", mu=0.0, sigma=prior_scale, shape=len(predictors))
        mu = pm.Deterministic("mu", alpha + pm.math.dot(xs, beta))
        pm.Bernoulli("y", logit_p=mu, observed=y)

    idata = _sample(pm, model, draws, tune, chains, target_accept, seed)
    summary = _summary(az, idata, ["alpha", "beta"], hdi_prob)

    alpha_std = _flat(idata, "alpha")
    beta_std = _flat(idata, "beta")
    beta_raw = beta_std / x_sd
    alpha_raw = alpha_std - np.sum(beta_std * x_mean / x_sd, axis=1)

    rows = [_coefficient_row("Intercept", alpha_raw, summary, "alpha", hdi_prob)]
    rows.extend(
        _coefficient_row(predictor, beta_raw[:, index], summary, f"beta[{index}]", hdi_prob, exponential=True)
        for index, predictor in enumerate(predictors)
    )
    coefficient_frame = pl.DataFrame(rows)
    low_label, high_label = _interval_labels(hdi_prob)
    coefficient_frame = coefficient_frame.rename({"HDI Low": low_label, "HDI High": high_label})

    logits = alpha_raw[:, None] + beta_raw @ x.T
    probabilities = expit(logits)
    mean_probability = probabilities.mean(axis=0)
    predicted = (mean_probability >= 0.5).astype(int)
    metrics: list[tuple[str, Any]] = [
        ("Accuracy", float(accuracy_score(y, predicted))),
        ("Log loss", float(log_loss(y, np.clip(mean_probability, 1e-9, 1 - 1e-9)))),
    ]
    try:
        metrics.append(("ROC AUC", float(roc_auc_score(y, mean_probability))))
    except Exception:
        pass
    fit_frame = _fit_table(az, idata, len(frame), len(predictors), draws, chains, hdi_prob, tuple(metrics))
    diagnostics = _diagnostics_table(idata, summary, ["alpha", "beta"])
    specification = _specification_table(
        "Bernoulli(logit(alpha + X_std beta)); X standardized",
        (
            "alpha ~ Normal(0, 2.5)",
            f"beta ~ Normal(0, {prior_scale:g})",
            f"Event level: {levels[1]}",
            "Coefficient priors apply on the standardized predictor scale",
        ),
    )

    rng = np.random.default_rng(seed)
    sample_index = rng.choice(len(alpha_raw), size=min(200, len(alpha_raw)), replace=False)
    y_rep = rng.binomial(1, probabilities[sample_index])
    lower, upper = _interval(y_rep, hdi_prob)
    ppc = _ppc_frame(y, np.mean(probabilities[sample_index], axis=0), lower, upper)
    trace = _posterior_long(
        idata,
        [("Intercept", alpha_raw), *[(predictor, beta_raw[:, index]) for index, predictor in enumerate(predictors)]],
    )

    result = AnalysisResult(
        title=f"Bayesian Logistic Regression: {response}",
        analysis_type="bayesian_logistic_regression",
        params={
            "response": response,
            "predictors": predictors,
            "prior_scale": prior_scale,
            "hdi_prob": hdi_prob,
            "draws": draws,
            "tune": tune,
            "chains": chains,
            "target_accept": target_accept,
            "seed": seed,
            "levels": levels,
            "event_level": levels[1],
        },
    )
    result.add_table("Posterior Coefficients", coefficient_frame)
    result.add_table("Model Fit", fit_frame)
    result.add_table("MCMC Diagnostics", diagnostics)
    result.add_table("Model Specification", specification)
    result.add_plot("bayes_trace", {"parameters": ["Intercept", *predictors]}, title="Posterior Trace", data=trace)
    forest = pl.DataFrame(
        [
            {
                "Term": row["Term"],
                "Mean": row["Odds Ratio"],
                "HDI Low": row["OR HDI Low"],
                "HDI High": row["OR HDI High"],
            }
            for row in rows
            if "Odds Ratio" in row
        ]
    )
    result.add_plot("bayes_forest", {"reference": 1.0}, title="Odds-Ratio Intervals", data=forest)
    result.add_plot("bayes_posterior", {"parameters": ["Intercept", *predictors]}, title="Posterior Densities", data=trace)
    result.add_plot("bayes_ppc", {}, title="Posterior Predictive Check", data=ppc)
    result.add_model("idata", idata)
    result.summary = (
        f"Bayesian logistic regression for {response}; event level {levels[1]} versus {levels[0]}, "
        f"{chains} chains and {draws} draws per chain."
    )
    result.notes = (
        "Coefficient means and odds ratios are on the log-odds / odds scale, with predictors standardized. "
        "Posterior intervals are highest-density intervals."
    )
    return result


def bayesian_two_sample(
    df: pl.DataFrame,
    response: str,
    group: str,
    *,
    prior_scale: float = 1.0,
    sigma_prior: float = 1.0,
    hdi_prob: float = 0.95,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    target_accept: float = 0.9,
    seed: int = 42,
    improvement_pct: float | None = None,
    improvement_direction: str = "group2",
) -> AnalysisResult:
    pm, az = _backend()
    prior_scale = _check_positive(prior_scale, "Difference prior scale")
    sigma_prior = _check_positive(sigma_prior, "Sigma prior")
    hdi_prob = _check_hdi(hdi_prob)
    improvement_pct = _check_improvement_pct(improvement_pct)
    improvement_direction = _check_improvement_direction(improvement_direction)
    _check_sampling(draws, tune, chains, target_accept)
    frame, group_index, levels = _clean_group(df, response, group, minimum=2)
    if len(levels) != 2:
        raise ValueError("The Bayesian two-sample comparison requires exactly two groups.")
    y = frame[response].to_numpy().astype(float)
    scale = float(y.std(ddof=0)) or 1.0
    center = float(y.mean())

    with pm.Model() as model:
        mean = pm.Normal("center", mu=center, sigma=2.5 * scale)
        difference = pm.Normal("difference", mu=0.0, sigma=prior_scale * scale)
        sigma = pm.HalfNormal("sigma", sigma=sigma_prior * scale)
        group_mu = pm.Deterministic("group_mu", mean + difference * np.asarray([0.0, 1.0]))
        pm.Normal("y", mu=group_mu[group_index], sigma=sigma, observed=y)

    idata = _sample(pm, model, draws, tune, chains, target_accept, seed)
    summary = _summary(az, idata, ["center", "difference", "sigma", "group_mu"], hdi_prob)
    group_mu = _flat(idata, "group_mu")
    difference = _flat(idata, "difference")
    sigma = _flat(idata, "sigma")
    effect = difference / sigma
    low_label, high_label = _interval_labels(hdi_prob)

    group_rows = []
    for index, level in enumerate(levels):
        low, high = _hdi(group_mu[:, index], hdi_prob)
        group_rows.append(
            {
                "Group": level,
                "Mean": float(np.mean(group_mu[:, index])),
                "SD": float(np.std(group_mu[:, index], ddof=1)),
                low_label: low,
                high_label: high,
                "R-hat": _summary_stat(summary, f"group_mu[{index}]", "r_hat"),
                "ESS Bulk": _summary_stat(summary, f"group_mu[{index}]", "ess_bulk"),
            }
        )
    diff_low, diff_high = _hdi(difference, hdi_prob)
    effect_low, effect_high = _hdi(effect, hdi_prob)
    difference_row = {
        "Difference": f"{levels[1]} - {levels[0]}",
        "Mean": float(np.mean(difference)),
        "SD": float(np.std(difference, ddof=1)),
        low_label: diff_low,
        high_label: diff_high,
        "P(Difference > 0)": float(np.mean(difference > 0)),
        "Effect Size": float(np.mean(effect)),
        "Effect HDI Low": effect_low,
        "Effect HDI High": effect_high,
        "R-hat": _summary_stat(summary, "difference", "r_hat"),
        "ESS Bulk": _summary_stat(summary, "difference", "ess_bulk"),
    }
    fit_frame = _fit_table(
        az,
        idata,
        len(frame),
        len(levels),
        draws,
        chains,
        hdi_prob,
        (
            ("Posterior mean sigma", float(np.mean(sigma))),
            ("Scale", scale),
        ),
        term_label="Groups",
    )
    diagnostics = _diagnostics_table(idata, summary, ["center", "difference", "sigma", "group_mu"])
    specification = _specification_table(
        "Normal(group mean, sigma)",
        (
            f"center ~ Normal({center:.6g}, {2.5 * scale:.6g})",
            f"difference ~ Normal(0, {prior_scale * scale:.6g})",
            f"sigma ~ HalfNormal({sigma_prior * scale:.6g})",
        ),
    )

    rng = np.random.default_rng(seed)
    sample_index = rng.choice(len(difference), size=min(200, len(difference)), replace=False)
    y_hat = group_mu[sample_index][:, group_index]
    y_rep = rng.normal(y_hat, sigma[sample_index, None])
    lower, upper = _interval(y_rep, hdi_prob)
    ppc = _ppc_frame(y, np.mean(y_hat, axis=0), lower, upper)
    trace = _posterior_long(
        idata,
        [*[(level, group_mu[:, index]) for index, level in enumerate(levels)], ("Difference", difference), ("Sigma", sigma)],
    )
    forest_rows = [
        {"Term": level, "Mean": float(np.mean(group_mu[:, index])), "HDI Low": _hdi(group_mu[:, index], hdi_prob)[0], "HDI High": _hdi(group_mu[:, index], hdi_prob)[1]}
        for index, level in enumerate(levels)
    ]
    forest_rows.append({"Term": "Difference", "Mean": difference_row["Mean"], "HDI Low": diff_low, "HDI High": diff_high})

    improvement_frame = None
    improvement_probability = None
    comparison_label = ""
    baseline_label = ""
    if improvement_pct is not None:
        if improvement_direction == "group1":
            improvement = -difference
            baseline = group_mu[:, 1]
            comparison_label = f"{levels[0]} over {levels[1]}"
            baseline_label = levels[1]
        else:
            improvement = difference
            baseline = group_mu[:, 0]
            comparison_label = f"{levels[1]} over {levels[0]}"
            baseline_label = levels[0]
        threshold = baseline * improvement_pct / 100.0
        improvement_probability = float(np.mean(improvement > threshold))
        relative = np.divide(
            improvement,
            baseline,
            out=np.full_like(improvement, np.nan),
            where=np.abs(baseline) > 1e-12,
        )
        relative_mean = float(np.nanmean(relative)) if np.isfinite(relative).any() else math.nan
        relative_low, relative_high = _hdi(relative, hdi_prob)
        baseline_low, baseline_high = _hdi(baseline, hdi_prob)
        warning = ""
        if not np.isfinite(relative_mean):
            warning = "Baseline is zero or too close to zero for a relative comparison."
        elif baseline_low <= 0 <= baseline_high:
            warning = "Baseline interval includes zero; relative improvement is unstable."
        improvement_frame = pl.DataFrame(
            [
                {
                    "Comparison": comparison_label,
                    "Baseline Group": baseline_label,
                    "Baseline Mean": float(np.mean(baseline)),
                    f"{low_label} Baseline": baseline_low,
                    f"{high_label} Baseline": baseline_high,
                    "Threshold (%)": improvement_pct,
                    "Threshold (Response Units)": float(np.mean(threshold)),
                    "P(Improvement > Threshold)": improvement_probability,
                    "Mean Improvement": float(np.mean(improvement)),
                    "Mean Improvement (%)": 100.0 * relative_mean,
                    f"{low_label} Improvement (%)": 100.0 * relative_low,
                    f"{high_label} Improvement (%)": 100.0 * relative_high,
                    "Warning": warning,
                }
            ]
        )

    result = AnalysisResult(
        title=f"Bayesian Two-Sample Comparison: {response} by {group}",
        analysis_type="bayesian_two_sample",
        params={
            "response": response,
            "group": group,
            "prior_scale": prior_scale,
            "sigma_prior": sigma_prior,
            "hdi_prob": hdi_prob,
            "draws": draws,
            "tune": tune,
            "chains": chains,
            "target_accept": target_accept,
            "seed": seed,
            "levels": levels,
            "improvement_pct": improvement_pct,
            "improvement_direction": improvement_direction,
        },
    )
    result.add_table("Group Means", pl.DataFrame(group_rows))
    result.add_table("Difference", pl.DataFrame([difference_row]))
    if improvement_frame is not None:
        result.add_table("Probability of Improvement", improvement_frame)
    result.add_table("Model Fit", fit_frame)
    result.add_table("MCMC Diagnostics", diagnostics)
    result.add_table("Model Specification", specification)
    result.add_plot("bayes_trace", {"parameters": [*levels, "Difference", "Sigma"]}, title="Posterior Trace", data=trace)
    result.add_plot("bayes_forest", {}, title="Group and Difference Intervals", data=_forest_frame(forest_rows))
    result.add_plot("bayes_posterior", {"parameters": [*levels, "Difference", "Sigma"]}, title="Posterior Densities", data=trace)
    result.add_plot("bayes_ppc", {}, title="Posterior Predictive Check", data=ppc)
    result.add_model("idata", idata)
    summary = (
        f"Bayesian comparison of {levels[1]} versus {levels[0]} for {response}; "
        f"posterior P(difference > 0) = {difference_row['P(Difference > 0)']:.3f}."
    )
    if improvement_probability is not None:
        summary += (
            f" Posterior P({comparison_label} > {improvement_pct:g}% of the {baseline_label} mean)"
            f" = {improvement_probability:.3f}."
        )
    result.summary = summary
    notes = (
        "Group levels are sorted alphabetically; the difference is group 2 minus group 1. "
        "Intervals are highest-density intervals."
    )
    if improvement_probability is not None:
        notes += (
            " Improvement is relative to the baseline group's posterior mean;"
            " each posterior draw is compared with its own baseline."
        )
    result.notes = notes
    return result


def bayesian_oneway_anova(
    df: pl.DataFrame,
    response: str,
    factor: str,
    *,
    prior_scale: float = 1.0,
    sigma_prior: float = 1.0,
    hdi_prob: float = 0.95,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    target_accept: float = 0.9,
    seed: int = 42,
) -> AnalysisResult:
    pm, az = _backend()
    prior_scale = _check_positive(prior_scale, "Group prior scale")
    sigma_prior = _check_positive(sigma_prior, "Sigma prior")
    hdi_prob = _check_hdi(hdi_prob)
    _check_sampling(draws, tune, chains, target_accept)
    frame, group_index, levels = _clean_group(df, response, factor, minimum=2)
    y = frame[response].to_numpy().astype(float)
    scale = float(y.std(ddof=0)) or 1.0
    center = float(y.mean())

    with pm.Model() as model:
        global_mean = pm.Normal("global_mean", mu=center, sigma=2.5 * scale)
        between_sd = pm.HalfNormal("group_sd", sigma=prior_scale * scale)
        raw_effects = pm.Normal("raw_effects", mu=0.0, sigma=between_sd, shape=len(levels))
        group_effects = pm.Deterministic("group_effects", raw_effects - pm.math.mean(raw_effects))
        sigma = pm.HalfNormal("sigma", sigma=sigma_prior * scale)
        group_mu = pm.Deterministic("group_mu", global_mean + group_effects)
        pm.Normal("y", mu=group_mu[group_index], sigma=sigma, observed=y)

    idata = _sample(pm, model, draws, tune, chains, target_accept, seed)
    summary = _summary(az, idata, ["global_mean", "group_effects", "group_sd", "sigma", "group_mu"], hdi_prob)
    group_mu = _flat(idata, "group_mu")
    effects = _flat(idata, "group_effects")
    group_sd = _flat(idata, "group_sd")
    sigma = _flat(idata, "sigma")
    # The modeled effects are centered, which reduces their variance by (G - 1) / G.
    center_scale = math.sqrt(max(len(levels) - 1, 0) / len(levels))
    between_sd = group_sd * center_scale
    icc = between_sd**2 / np.maximum(between_sd**2 + sigma**2, 1e-12)
    low_label, high_label = _interval_labels(hdi_prob)

    group_rows = []
    for index, level in enumerate(levels):
        low, high = _hdi(group_mu[:, index], hdi_prob)
        group_rows.append(
            {
                "Group": level,
                "Mean": float(np.mean(group_mu[:, index])),
                "SD": float(np.std(group_mu[:, index], ddof=1)),
                low_label: low,
                high_label: high,
                "R-hat": _summary_stat(summary, f"group_mu[{index}]", "r_hat"),
                "ESS Bulk": _summary_stat(summary, f"group_mu[{index}]", "ess_bulk"),
            }
        )

    pairwise_rows = []
    for first in range(len(levels)):
        for second in range(first + 1, len(levels)):
            difference = group_mu[:, second] - group_mu[:, first]
            low, high = _hdi(difference, hdi_prob)
            pairwise_rows.append(
                {
                    "Comparison": f"{levels[second]} - {levels[first]}",
                    "Mean": float(np.mean(difference)),
                    "SD": float(np.std(difference, ddof=1)),
                    low_label: low,
                    high_label: high,
                    "P(Difference > 0)": float(np.mean(difference > 0)),
                }
            )

    group_sd_low, group_sd_high = _hdi(between_sd, hdi_prob)
    icc_low, icc_high = _hdi(icc, hdi_prob)
    variance_frame = pl.DataFrame(
        [
            {
                "Component": "Between-group SD",
                "Mean": float(np.mean(between_sd)),
                "SD": float(np.std(between_sd, ddof=1)),
                low_label: group_sd_low,
                high_label: group_sd_high,
            },
            {
                "Component": "Within-group sigma",
                "Mean": float(np.mean(sigma)),
                "SD": float(np.std(sigma, ddof=1)),
                low_label: _hdi(sigma, hdi_prob)[0],
                high_label: _hdi(sigma, hdi_prob)[1],
            },
            {
                "Component": "Intraclass correlation",
                "Mean": float(np.mean(icc)),
                "SD": float(np.std(icc, ddof=1)),
                low_label: icc_low,
                high_label: icc_high,
            },
        ]
    )
    fit_frame = _fit_table(
        az,
        idata,
        len(frame),
        len(levels),
        draws,
        chains,
        hdi_prob,
        (
            ("Posterior mean between-group SD", float(np.mean(between_sd))),
            ("Posterior mean ICC", float(np.mean(icc))),
        ),
        term_label="Groups",
    )
    diagnostics = _diagnostics_table(
        idata,
        summary,
        ["global_mean", "group_effects", "group_sd", "sigma", "group_mu"],
    )
    specification = _specification_table(
        "Normal(global mean + group effect, sigma)",
        (
            f"global mean ~ Normal({center:.6g}, {2.5 * scale:.6g})",
            f"group SD ~ HalfNormal({prior_scale * scale:.6g})",
            "group effect ~ Normal(0, group SD), centered to zero mean",
            f"sigma ~ HalfNormal({sigma_prior * scale:.6g})",
        ),
    )

    rng = np.random.default_rng(seed)
    sample_index = rng.choice(len(sigma), size=min(200, len(sigma)), replace=False)
    y_hat = group_mu[sample_index][:, group_index]
    y_rep = rng.normal(y_hat, sigma[sample_index, None])
    lower, upper = _interval(y_rep, hdi_prob)
    ppc = _ppc_frame(y, np.mean(y_hat, axis=0), lower, upper)
    trace = _posterior_long(
        idata,
        [
            ("Global mean", _flat(idata, "global_mean")),
            *[(level, group_mu[:, index]) for index, level in enumerate(levels)],
            *[(f"{level} effect", effects[:, index]) for index, level in enumerate(levels)],
            ("Between-group SD", between_sd),
            ("Sigma", sigma),
        ],
    )
    forest_rows = [
        {"Term": level, "Mean": float(np.mean(group_mu[:, index])), "HDI Low": _hdi(group_mu[:, index], hdi_prob)[0], "HDI High": _hdi(group_mu[:, index], hdi_prob)[1]}
        for index, level in enumerate(levels)
    ]

    result = AnalysisResult(
        title=f"Bayesian One-Way ANOVA: {response} by {factor}",
        analysis_type="bayesian_anova",
        params={
            "response": response,
            "factor": factor,
            "prior_scale": prior_scale,
            "sigma_prior": sigma_prior,
            "hdi_prob": hdi_prob,
            "draws": draws,
            "tune": tune,
            "chains": chains,
            "target_accept": target_accept,
            "seed": seed,
            "levels": levels,
        },
    )
    result.add_table("Group Means", pl.DataFrame(group_rows))
    result.add_table("Pairwise Differences", pl.DataFrame(pairwise_rows))
    result.add_table("Variance Components", variance_frame)
    result.add_table("Model Fit", fit_frame)
    result.add_table("MCMC Diagnostics", diagnostics)
    result.add_table("Model Specification", specification)
    parameters = ["Global mean", *levels, *[f"{level} effect" for level in levels], "Between-group SD", "Sigma"]
    result.add_plot("bayes_trace", {"parameters": parameters}, title="Posterior Trace", data=trace)
    result.add_plot("bayes_forest", {}, title="Group Intervals", data=_forest_frame(forest_rows))
    result.add_plot("bayes_posterior", {"parameters": parameters}, title="Posterior Densities", data=trace)
    result.add_plot("bayes_ppc", {}, title="Posterior Predictive Check", data=ppc)
    result.add_model("idata", idata)
    result.summary = (
        f"Bayesian one-way ANOVA for {response} across {len(levels)} levels of {factor}; "
        f"posterior mean between-group SD = {float(np.mean(between_sd)):.3f}, "
        f"ICC = {float(np.mean(icc)):.3f}."
    )
    result.notes = (
        "Group effects are deviations from the overall mean. Intervals are highest-density intervals. "
        "Group levels are sorted alphabetically; pairwise probabilities are unadjusted for multiple comparisons."
    )
    return result


def bayesian_hierarchical_regression(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    group: str,
    *,
    random_slope: bool = False,
    prior_scale: float = 2.5,
    group_prior_scale: float = 1.0,
    sigma_prior: float = 1.0,
    hdi_prob: float = 0.95,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    target_accept: float = 0.9,
    seed: int = 42,
) -> AnalysisResult:
    pm, az = _backend()
    prior_scale = _check_positive(prior_scale, "Coefficient prior SD")
    group_prior_scale = _check_positive(group_prior_scale, "Group prior scale")
    sigma_prior = _check_positive(sigma_prior, "Sigma prior")
    hdi_prob = _check_hdi(hdi_prob)
    _check_sampling(draws, tune, chains, target_accept)

    if group == response:
        raise ValueError("The grouping column must be different from the response.")
    predictors = [predictor for predictor in dict.fromkeys(predictors) if predictor not in {response, group}]
    if not predictors:
        raise ValueError("Select at least one predictor.")
    columns = list(dict.fromkeys([response, *predictors, group]))
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")

    work = df.select(columns)
    work = work.with_columns(
        [pl.col(column).cast(pl.Float64, strict=False) for column in [response, *predictors]]
    )
    work = work.with_columns(pl.col(group).cast(pl.Utf8).alias(group))
    work = _complete_frame(work, columns)
    if len(work) < 8:
        raise ValueError("At least eight complete observations are required for a Bayesian model.")
    levels = sorted(work[group].unique().to_list())
    if len(levels) < 2:
        raise ValueError("The grouping column needs at least two levels.")
    counts = work[group].value_counts()
    if int(counts["count"].min()) < 2:
        raise ValueError("Each group needs at least two complete observations.")
    if work[response].std(ddof=0) == 0:
        raise ValueError("The response column must vary.")
    constant = [column for column in predictors if work[column].std(ddof=0) == 0]
    if constant:
        raise ValueError(f"Predictors must vary: {', '.join(constant)}")
    mapping = {level: index for index, level in enumerate(levels)}
    work = work.with_columns(
        work[group].replace_strict(mapping, return_dtype=pl.Int64).alias("__group_index__")
    )

    x = work.select(predictors).to_numpy().astype(float)
    y = work[response].to_numpy().astype(float)
    group_index = work["__group_index__"].to_numpy()
    x_mean = x.mean(axis=0)
    x_sd = x.std(axis=0, ddof=0)
    x_sd[x_sd == 0] = 1.0
    y_mean = float(y.mean())
    y_sd = float(y.std(ddof=0)) or 1.0
    xs = (x - x_mean) / x_sd
    ys = (y - y_mean) / y_sd
    n_groups = len(levels)

    with pm.Model() as model:
        alpha = pm.Normal("alpha", mu=0.0, sigma=2.5)
        beta = pm.Normal("beta", mu=0.0, sigma=prior_scale, shape=len(predictors))
        group_sd = pm.HalfNormal("group_sd", sigma=group_prior_scale)
        sigma = pm.HalfNormal("sigma", sigma=sigma_prior)
        u_offset = pm.Normal("u_offset", mu=0.0, sigma=1.0, shape=n_groups)
        u = pm.Deterministic("u", u_offset * group_sd)
        mu = alpha + pm.math.dot(xs, beta) + u[group_index]
        if random_slope:
            slope_sd = pm.HalfNormal("slope_sd", sigma=group_prior_scale)
            b_offset = pm.Normal("b_offset", mu=0.0, sigma=1.0, shape=(n_groups, len(predictors)))
            b = pm.Deterministic("b", b_offset * slope_sd)
            mu = mu + pm.math.sum(xs * b[group_index], axis=1)
        pm.Normal("y", mu=mu, sigma=sigma, observed=ys)

    idata = _sample(pm, model, draws, tune, chains, target_accept, seed)
    variables = ["alpha", "beta", "group_sd", "sigma", "u"]
    if random_slope:
        variables += ["slope_sd", "b"]
    summary = _summary(az, idata, variables, hdi_prob)

    alpha_std = _flat(idata, "alpha")
    beta_std = _flat(idata, "beta")
    u_std = _flat(idata, "u")
    group_sd_std = _flat(idata, "group_sd")
    sigma_std = _flat(idata, "sigma")
    beta_raw = beta_std * (y_sd / x_sd)
    alpha_raw = y_mean + y_sd * (alpha_std - np.sum(beta_std * x_mean / x_sd, axis=1))
    u_raw = u_std * y_sd
    group_sd_raw = group_sd_std * y_sd
    sigma_raw = sigma_std * y_sd
    group_mu = alpha_raw[:, None] + u_raw
    if random_slope:
        slope_std = _flat_nd(idata, "b")
        slope_sd_raw = _flat(idata, "slope_sd") * y_sd
        slope_raw = slope_std * (y_sd / x_sd)
    else:
        slope_raw = None

    y_hat = alpha_raw[:, None] + beta_raw @ x.T + u_raw[:, group_index]
    if random_slope:
        y_hat = y_hat + np.sum(slope_raw[:, group_index, :] * x[None, :, :], axis=2)
    residual = y[None, :] - y_hat
    r2 = 1.0 - np.var(residual, axis=1) / max(float(np.var(y)), 1e-12)
    icc = group_sd_raw**2 / np.maximum(group_sd_raw**2 + sigma_raw**2, 1e-12)
    low_label, high_label = _interval_labels(hdi_prob)

    rows = [_coefficient_row("Intercept", alpha_raw, summary, "alpha", hdi_prob)]
    rows.extend(
        _coefficient_row(predictor, beta_raw[:, index], summary, f"beta[{index}]", hdi_prob)
        for index, predictor in enumerate(predictors)
    )
    coefficient_frame = pl.DataFrame(rows).rename({"HDI Low": low_label, "HDI High": high_label})

    group_rows = []
    for index, level in enumerate(levels):
        low, high = _hdi(group_mu[:, index], hdi_prob)
        group_rows.append(
            {
                "Group": level,
                "Mean": float(np.mean(group_mu[:, index])),
                "SD": float(np.std(group_mu[:, index], ddof=1)),
                low_label: low,
                high_label: high,
                "R-hat": _summary_stat(summary, f"u[{index}]", "r_hat"),
                "ESS Bulk": _summary_stat(summary, f"u[{index}]", "ess_bulk"),
            }
        )
    group_frame = pl.DataFrame(group_rows)

    pairwise_rows = []
    for first in range(n_groups):
        for second in range(first + 1, n_groups):
            difference = group_mu[:, second] - group_mu[:, first]
            low, high = _hdi(difference, hdi_prob)
            pairwise_rows.append(
                {
                    "Comparison": f"{levels[second]} - {levels[first]}",
                    "Mean": float(np.mean(difference)),
                    "SD": float(np.std(difference, ddof=1)),
                    low_label: low,
                    high_label: high,
                    "P(Difference > 0)": float(np.mean(difference > 0)),
                }
            )

    variance_rows = [
        {
            "Component": "Between-group SD",
            "Mean": float(np.mean(group_sd_raw)),
            "SD": float(np.std(group_sd_raw, ddof=1)),
            low_label: _hdi(group_sd_raw, hdi_prob)[0],
            high_label: _hdi(group_sd_raw, hdi_prob)[1],
        },
        {
            "Component": "Within-group sigma",
            "Mean": float(np.mean(sigma_raw)),
            "SD": float(np.std(sigma_raw, ddof=1)),
            low_label: _hdi(sigma_raw, hdi_prob)[0],
            high_label: _hdi(sigma_raw, hdi_prob)[1],
        },
        {
            "Component": "Intraclass correlation",
            "Mean": float(np.mean(icc)),
            "SD": float(np.std(icc, ddof=1)),
            low_label: _hdi(icc, hdi_prob)[0],
            high_label: _hdi(icc, hdi_prob)[1],
        },
    ]
    if random_slope:
        variance_rows.append(
            {
                "Component": "Random-slope SD",
                "Mean": float(np.mean(slope_sd_raw)),
                "SD": float(np.std(slope_sd_raw, ddof=1)),
                low_label: _hdi(slope_sd_raw, hdi_prob)[0],
                high_label: _hdi(slope_sd_raw, hdi_prob)[1],
            }
        )
    variance_frame = pl.DataFrame(variance_rows)

    fit_frame = _fit_table(
        az,
        idata,
        len(work),
        len(predictors),
        draws,
        chains,
        hdi_prob,
        (
            ("Posterior mean R-squared", float(np.mean(r2))),
            ("Posterior mean sigma", float(np.mean(sigma_raw))),
            ("Posterior mean between-group SD", float(np.mean(group_sd_raw))),
            ("Posterior mean ICC", float(np.mean(icc))),
            ("Groups", n_groups),
            ("Random slope", "Yes" if random_slope else "No"),
        ),
    )
    diagnostics = _diagnostics_table(idata, summary, variables)
    specification_rows = [
        "Normal(alpha + X_std beta + u_group" + (" + slope_group X_std" if random_slope else "") + ", sigma)",
        "alpha ~ Normal(0, 2.5)",
        f"beta ~ Normal(0, {prior_scale:g})",
        f"group intercept ~ Normal(0, {group_prior_scale:g}), non-centered",
        f"sigma ~ HalfNormal({sigma_prior:g})",
        "X and y standardized; coefficients and SDs transformed back to original scales",
    ]
    if random_slope:
        specification_rows.insert(4, f"group slope ~ Normal(0, {group_prior_scale:g}), non-centered")
    specification = _specification_table(
        specification_rows[0],
        specification_rows[1:],
    )

    rng = np.random.default_rng(seed)
    sample_index = rng.choice(len(alpha_raw), size=min(200, len(alpha_raw)), replace=False)
    y_rep = rng.normal(y_hat[sample_index], sigma_raw[sample_index, None])
    lower, upper = _interval(y_rep, hdi_prob)
    ppc = _ppc_frame(y, np.mean(y_hat[sample_index], axis=0), lower, upper)

    trace_arrays: list[tuple[str, np.ndarray]] = [
        ("Intercept", alpha_raw),
        *[(predictor, beta_raw[:, index]) for index, predictor in enumerate(predictors)],
        *[(level, group_mu[:, index]) for index, level in enumerate(levels)],
        ("Between-group SD", group_sd_raw),
        ("Sigma", sigma_raw),
    ]
    if random_slope:
        trace_arrays.append(("Slope SD", slope_sd_raw))
    trace = _posterior_long(idata, trace_arrays)
    trace_parameters = [label for label, _values in trace_arrays]
    caterpillar = group_frame.rename({low_label: "HDI Low", high_label: "HDI High"})

    result = AnalysisResult(
        title=f"Bayesian Hierarchical Regression: {response}",
        analysis_type="bayesian_hierarchical_regression",
        params={
            "response": response,
            "predictors": predictors,
            "group": group,
            "random_slope": random_slope,
            "prior_scale": prior_scale,
            "group_prior_scale": group_prior_scale,
            "sigma_prior": sigma_prior,
            "hdi_prob": hdi_prob,
            "draws": draws,
            "tune": tune,
            "chains": chains,
            "target_accept": target_accept,
            "seed": seed,
            "levels": levels,
        },
    )
    result.add_table("Fixed Coefficients", coefficient_frame)
    result.add_table("Group Estimates", group_frame)
    result.add_table("Pairwise Differences", pl.DataFrame(pairwise_rows))
    result.add_table("Variance Components", variance_frame)
    result.add_table("Model Fit", fit_frame)
    result.add_table("MCMC Diagnostics", diagnostics)
    result.add_table("Model Specification", specification)
    result.add_plot("bayes_trace", {"parameters": trace_parameters}, title="Posterior Trace", data=trace)
    result.add_plot("bayes_forest", {}, title="Fixed Coefficient Intervals", data=_forest_frame(rows))
    result.add_plot(
        "bayes_caterpillar",
        {"reference": float(np.mean(alpha_raw))},
        title="Group Estimates (Partial Pooling)",
        data=caterpillar,
    )
    result.add_plot("bayes_posterior", {"parameters": trace_parameters}, title="Posterior Densities", data=trace)
    result.add_plot("bayes_ppc", {}, title="Posterior Predictive Check", data=ppc)
    result.add_model("idata", idata)
    result.summary = (
        f"Bayesian hierarchical regression for {response} with {len(predictors)} predictor(s) "
        f"and {n_groups} levels of {group}; posterior mean between-group SD = "
        f"{float(np.mean(group_sd_raw)):.3f}, ICC = {float(np.mean(icc)):.3f}."
    )
    result.notes = (
        "Random intercepts use a non-centered parameterization, so group estimates are partially pooled "
        "toward the overall mean. Coefficients and variance components are transformed back to the "
        "original scales. Intervals are highest-density intervals. ICC uses the between-group intercept "
        "variance and is approximate when random slopes are included."
    )
    return result
