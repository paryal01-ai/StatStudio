from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Sequence

import numpy as np
import polars as pl
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.optimize import minimize
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from statstudio.core import dtypes
from statstudio.stats.common import display_formula, p_stars
from statstudio.stats.desirability import desirability_score, overall_desirability
from statstudio.stats.profiler import ProfilerFactor, ProfilerSession
from statstudio.stats.results import AnalysisResult


@dataclass
class FittedRegression:
    model: Any
    frame: pl.DataFrame
    response: str
    predictors: list[str]
    kind: str = "linear"
    label: str = "Predicted"
    extra: dict[str, Any] = field(default_factory=dict)


def _metric_frame(rows: list[tuple[Any, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "Metric": [row[0] for row in rows],
            "Value": pl.Series([row[1] for row in rows], dtype=pl.Object),
        }
    )


def _term(name: str, frame: pl.DataFrame) -> str:
    if name not in frame.columns:
        raise KeyError(name)
    if dtypes.is_numeric(frame.schema[name]) and not dtypes.is_boolean(frame.schema[name]):
        return f'Q("{name}")'
    return f'C(Q("{name}"))'


def _formula(response: str, predictors: Sequence[str], frame: pl.DataFrame, interactions: bool) -> str:
    terms = [_term(p, frame) for p in predictors]
    if interactions and len(terms) > 1:
        for first, second in combinations(terms, 2):
            terms.append(f"{first}:{second}")
    right = " + ".join(terms) if terms else "1"
    return f'{_term(response, frame)} ~ {right}' 


def _clean(df: pl.DataFrame, response: str, predictors: Sequence[str]) -> pl.DataFrame:
    columns = list(dict.fromkeys([response] + [p for p in predictors if p != response]))
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")
    frame = df.select(columns).with_columns(
        [
            pl.col(column).cast(pl.Float64, strict=False)
            if dtypes.is_numeric(df.schema[column])
            else pl.col(column).alias(column)
            for column in columns
        ]
    )
    frame = frame.with_columns(
        [pl.col(column).fill_nan(None) for column in columns if dtypes.is_float(frame.schema[column])]
    )
    return frame.drop_nulls()


def _constant_predictors(frame: pl.DataFrame, predictors: Sequence[str]) -> list[str]:
    return [name for name in predictors if frame[name].drop_nulls().n_unique() <= 1]


def _select_complete(df: pl.DataFrame, response: str, predictors: Sequence[str]) -> pl.DataFrame:
    columns = list(dict.fromkeys([response] + [p for p in predictors if p != response]))
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")
    frame = df.select(columns)
    frame = frame.with_columns(
        [pl.col(column).fill_nan(None) for column in columns if dtypes.is_float(frame.schema[column])]
    )
    return frame.drop_nulls()


def _coerce_positive_candidates(value: str) -> list[Any]:
    candidates: list[Any] = []
    lowered = value.strip().lower()
    if lowered in {"true", "false"}:
        candidates.append(lowered == "true")
    try:
        candidates.append(int(value))
    except (TypeError, ValueError):
        pass
    try:
        candidates.append(float(value))
    except (TypeError, ValueError):
        pass
    return candidates


def _resolve_positive(values: Sequence[Any], positive: Any | None) -> Any:
    if isinstance(values, pl.Series):
        unique = values.drop_nulls().unique(maintain_order=True).to_list()
    else:
        unique = list(dict.fromkeys(values))
    if positive is not None:
        if positive in unique:
            return positive
        if isinstance(positive, str):
            for candidate in _coerce_positive_candidates(positive):
                if candidate in unique:
                    return candidate
        raise ValueError(f"Positive value {positive!r} is not present in the response.")
    if all(isinstance(value, (bool, np.bool_)) for value in unique):
        return True
    if set(unique) == {0, 1}:
        return 1
    try:
        return max(unique)
    except TypeError:
        return sorted(unique, key=str)[-1]


def _check_convergence(result: Any, label: str) -> None:
    retvals = getattr(result, "mle_retvals", None)
    converged = None
    if isinstance(retvals, dict) and "converged" in retvals:
        converged = bool(retvals["converged"])
    elif hasattr(result, "converged"):
        converged = bool(result.converged)
    if converged is False:
        raise ValueError(
            f"{label} did not converge. The data may be separated, collinear, or poorly scaled."
        )
    parameters = np.asarray(getattr(result, "params", []), dtype=float)
    if parameters.size and not np.isfinite(parameters).all():
        raise ValueError(
            f"{label} produced non-finite coefficients. The data may be separated, collinear, or poorly scaled."
        )


def _coefficient_table(result, exponential: bool = False, exponential_label: str = "Odds Ratio") -> pl.DataFrame:
    conf = np.asarray(result.conf_int())
    parameters = np.asarray(result.params)
    names = list(getattr(result.params, "index", getattr(result.model, "exog_names", range(len(parameters)))))
    frame = pl.DataFrame(
        {
            "Term": [display_formula(name) for name in names],
            "Estimate": parameters,
            "Std Error": np.asarray(result.bse),
            "Statistic": np.asarray(result.tvalues),
            "p-value": np.asarray(result.pvalues),
            "CI Low": conf[:, 0],
            "CI High": conf[:, 1],
        }
    )
    frame = frame.with_columns(
        pl.Series("Significance", [p_stars(value) for value in frame["p-value"].to_list()])
    )
    if exponential:
        frame = frame.with_columns(
            pl.Series(exponential_label, np.exp(frame["Estimate"].to_numpy())),
            pl.Series(f"{exponential_label} CI Low", np.exp(frame["CI Low"].to_numpy())),
            pl.Series(f"{exponential_label} CI High", np.exp(frame["CI High"].to_numpy())),
        )
        frame = frame.rename({"Statistic": "z"})
    else:
        frame = frame.rename({"Statistic": "t"})
    return frame


def _metrics(result, response: str, frame: pl.DataFrame, model_name: str) -> pl.DataFrame:
    n = int(getattr(result, "nobs", len(frame)))
    aic = float(getattr(result, "aic", np.nan))
    bic = float(getattr(result, "bic", np.nan))
    aicc = np.nan
    if model_name.startswith(("OLS", "Polynomial")):
        parameters = len(np.asarray(result.params))
        denominator = n - parameters - 1
        if denominator > 0:
            aicc = aic + (2.0 * parameters * (parameters + 1) / denominator)
    rows = [
        ("Model", model_name),
        ("N", n),
        ("R-squared", getattr(result, "rsquared", np.nan)),
        ("Adjusted R-squared", getattr(result, "rsquared_adj", np.nan)),
        ("F statistic", getattr(result, "fvalue", np.nan)),
        ("Model p-value", getattr(result, "f_pvalue", np.nan)),
        ("AIC", aic),
        ("AICc", aicc),
        ("BIC", bic),
        ("Log likelihood", getattr(result, "llf", np.nan)),
    ]
    if hasattr(result, "mse_resid"):
        rows.append(("Residual std error", float(np.sqrt(result.mse_resid))))
    return _metric_frame(rows)


def _diagnostics(result, frame: pl.DataFrame, response: str) -> pl.DataFrame:
    residuals = np.asarray(result.resid)
    rows = [
        ("Mean residual", float(np.mean(residuals))),
        ("Residual std dev", float(np.std(residuals, ddof=1))),
        ("Min residual", float(np.min(residuals))),
        ("Max residual", float(np.max(residuals))),
    ]
    if len(residuals) >= 3:
        rows.append(("Shapiro-Wilk p", float(stats.shapiro(residuals).pvalue)))
    try:
        bp = het_breuschpagan(residuals, result.model.exog)
        rows.append(("Breusch-Pagan p", float(bp[1])))
    except Exception:
        pass
    if len(residuals) >= 8:
        rows.append(("Durbin-Watson", float(sm.stats.stattools.durbin_watson(residuals))))
    return pl.DataFrame(rows, schema=["Diagnostic", "Value"], orient="row")


def _vif_table(result, predictors: Sequence[str]) -> pl.DataFrame:
    try:
        exog = result.model.exog
        names = result.model.exog_names
        rows = []
        for index, name in enumerate(names):
            if name == "Intercept":
                continue
            try:
                value = variance_inflation_factor(exog, index)
            except Exception:
                value = np.nan
            rows.append({"Term": display_formula(name), "VIF": value})
        return pl.DataFrame(rows)
    except Exception:
        return pl.DataFrame()


def _add_regression_plots(result: AnalysisResult, result_fit, frame: pl.DataFrame, response: str) -> None:
    fitted = np.asarray(result_fit.fittedvalues)
    actual = frame[response].cast(pl.Float64, strict=False).to_numpy()
    residuals = np.asarray(result_fit.resid)
    observations = np.arange(1, len(frame) + 1)
    plot_frame = pl.DataFrame({"Fitted": fitted, "Actual": actual, "Residual": residuals, "Observation": observations})
    try:
        influence = result_fit.get_influence()
        leverage_values = np.asarray(influence.hat_matrix_diag)
        cooks = np.asarray(influence.cooks_distance[0])
        studentized = np.asarray(influence.resid_studentized_internal)
        plot_frame = plot_frame.with_columns(
            pl.Series("Leverage", leverage_values),
            pl.Series("Cooks", cooks),
            pl.Series("StdResidual", studentized),
            pl.Series("SqrtAbsStdResidual", np.sqrt(np.abs(studentized))),
        )
        threshold = 4 / max(1, len(frame))
        influential = plot_frame.sort("Cooks", descending=True).head(10)
        result.add_table(
            "Influence Diagnostics",
            influential.select(["Observation", "Leverage", "Cooks", "StdResidual"]),
            notes=f"Cook's distance threshold 4/n = {threshold:.4g}. Rows above the threshold may be influential.",
        )
        result.add_plot("residual_order", {}, title="Residuals vs Observation Order", data=plot_frame)
        result.add_plot("scale_location", {}, title="Scale-Location", data=plot_frame)
        result.add_plot("leverage", {"cook_threshold": threshold}, title="Leverage vs Standardized Residuals", data=plot_frame)
        result.add_plot("cooks_distance", {"cook_threshold": threshold}, title="Cook's Distance", data=plot_frame)
    except Exception:
        pass
    result.add_plot("actual_predicted", {"actual": "Actual", "predicted": "Fitted", "identity": True}, title="Actual vs Predicted", data=plot_frame)
    result.add_plot("residual_fitted", {"fitted": "Fitted", "residual": "Residual", "zero": True}, title="Residuals vs Fitted", data=plot_frame)
    result.add_plot("qq", {"column": "Residual"}, title="Normal Q-Q Plot of Residuals", data=plot_frame)


def _is_numeric(series: pl.Series) -> bool:
    return dtypes.is_numeric(series.dtype) and not dtypes.is_boolean(series.dtype)


def _baseline_value(series: pl.Series) -> Any:
    if _is_numeric(series):
        values = series.cast(pl.Float64, strict=False).drop_nulls()
        return float(values.median()) if len(values) else 0.0
    values = series.drop_nulls()
    if len(values) == 0:
        return None
    modes = values.mode()
    if len(modes):
        try:
            modes = modes.sort()
        except Exception:
            pass
        return modes[0]
    return values[0]


def _profiler_session(fitted: FittedRegression, points: int = 9) -> ProfilerSession:
    frame = fitted.frame
    predictors = [name for name in fitted.predictors if name in frame.columns]
    if not predictors:
        raise ValueError("No predictors are available for profiling.")
    base: dict[str, Any] = {}
    factors: list[ProfilerFactor] = []
    for column in frame.columns:
        series = frame[column]
        if column in predictors:
            if _is_numeric(series):
                values = series.cast(pl.Float64, strict=False).drop_nulls()
                if len(values) == 0:
                    continue
                low = float(values.min())
                high = float(values.max())
                initial = float(values.median())
                factors.append(
                    ProfilerFactor(
                        column,
                        "continuous",
                        low=low,
                        high=high,
                        current=initial,
                        initial=initial,
                    )
                )
                base[column] = initial
            else:
                values = series.drop_nulls()
                if len(values) == 0:
                    continue
                unique = values.unique(maintain_order=True).to_list()
                try:
                    levels = sorted(str(value) for value in unique)
                except TypeError:
                    levels = sorted((str(value) for value in unique), key=str)
                initial = str(_baseline_value(series))
                if levels and initial not in levels:
                    initial = levels[0]
                factors.append(
                    ProfilerFactor(
                        column,
                        "categorical",
                        levels=levels,
                        current=initial,
                        initial=initial,
                    )
                )
                base[column] = initial
        else:
            values = series.drop_nulls()
            base[column] = values[0] if len(values) else None

    def predict(settings: dict[str, Any]) -> float:
        row = dict(base)
        row.update(settings)
        predicted = np.asarray(fitted.model.predict(pl.DataFrame([row]).to_pandas()), dtype=float).reshape(-1)
        return float(predicted[0])

    return ProfilerSession(
        response=fitted.response,
        factors=factors,
        predict=predict,
        response_label=fitted.label,
        points=points,
    )


def _profile_frame(fitted: FittedRegression, points: int = 9) -> pl.DataFrame:
    frame = fitted.frame
    predictors = [name for name in fitted.predictors if name in frame.columns]
    if not predictors:
        raise ValueError("No predictors are available for profiling.")
    base: dict[str, Any] = {}
    for column in frame.columns:
        series = frame[column]
        if column in predictors:
            base[column] = _baseline_value(series)
        else:
            values = series.drop_nulls()
            base[column] = values[0] if len(values) else None
    rows: list[dict[str, Any]] = []
    settings_rows: list[dict[str, Any]] = []
    for factor in predictors:
        series = frame[factor]
        if _is_numeric(series):
            values = series.cast(pl.Float64, strict=False).drop_nulls()
            if len(values) == 0:
                continue
            low = float(values.min())
            high = float(values.max())
            grid = np.linspace(low, high, max(3, int(points))) if low != high else np.array([low])
            for value in grid:
                settings = dict(base)
                settings[factor] = float(value)
                settings_rows.append(settings)
                rows.append(
                    {
                        "Factor": factor,
                        "Level": float(value),
                        "Level Label": f"{float(value):.6g}",
                        "Categorical": False,
                        "Predicted": np.nan,
                    }
                )
        else:
            levels = series.drop_nulls().unique(maintain_order=True).to_list()
            if len(levels) == 0:
                continue
            try:
                levels = sorted(levels)
            except TypeError:
                levels = sorted(levels, key=str)
            for index, value in enumerate(levels):
                settings = dict(base)
                settings[factor] = value
                settings_rows.append(settings)
                rows.append(
                    {
                        "Factor": factor,
                        "Level": float(index),
                        "Level Label": str(value),
                        "Categorical": True,
                        "Predicted": np.nan,
                    }
                )
    columns = ["Factor", "Level", "Level Label", "Categorical", "Predicted"]
    if not rows:
        return pl.DataFrame({column: [] for column in columns})
    profiler = pl.DataFrame(rows)
    settings_frame = pl.DataFrame(settings_rows).to_pandas()
    try:
        predicted = np.asarray(fitted.model.predict(settings_frame), dtype=float).reshape(-1)
    except Exception as exc:
        raise ValueError(f"Prediction failed: {exc}") from exc
    profiler = profiler.with_columns(pl.Series("Predicted", predicted[: len(profiler)]))
    return profiler.select(columns)


def _attach_prediction_profiler(result: AnalysisResult, fitted: FittedRegression, points: int = 9) -> None:
    result.add_model("regression", fitted)
    if any(plot.kind == "profiler" for plot in result.plots):
        return
    try:
        profiler = _profile_frame(fitted, points)
    except Exception as exc:
        message = f"Prediction profiler unavailable: {exc}"
        result.notes = f"{result.notes} {message}".strip()
        return
    if profiler.height == 0:
        return
    result.add_table("Profiler Grid", profiler)
    result.add_plot(
        "profiler",
        {
            "factor": "Factor",
            "level": "Level",
            "label": "Level Label",
            "categorical": "Categorical",
            "predicted": "Predicted",
            "y_label": fitted.label,
            "x_label": "",
        },
        title="Prediction Profiler",
        data=profiler,
    )
    try:
        result.profiler_session = _profiler_session(fitted, points)
    except Exception:
        result.profiler_session = None


def profile_result(fitted: FittedRegression, points: int = 9, params: dict[str, Any] | None = None) -> AnalysisResult:
    profiler = _profile_frame(fitted, points)
    result = AnalysisResult(
        title=f"Prediction Profiler: {fitted.response}",
        analysis_type="regression_prediction_profiler",
        params=dict(params or {}),
    )
    result.params.setdefault("response", fitted.response)
    result.params["points"] = int(points)
    result.add_table("Profiler Grid", profiler)
    result.add_plot(
        "profiler",
        {
            "factor": "Factor",
            "level": "Level",
            "label": "Level Label",
            "categorical": "Categorical",
            "predicted": "Predicted",
            "y_label": fitted.label,
            "x_label": "",
        },
        title="Prediction Profiler",
        data=profiler,
    )
    result.add_model("regression", fitted)
    try:
        result.profiler_session = _profiler_session(fitted, points)
    except Exception:
        result.profiler_session = None
    result.summary = (
        f"Prediction profiler for {fitted.response} across {len(fitted.predictors)} predictor(s), "
        "holding other predictors at their baseline."
    )
    return result


def linear_regression(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    interactions: bool = False,
    robust: bool = False,
    weight: str | None = None,
    test_size: float = 0.0,
) -> AnalysisResult:
    if not predictors:
        raise ValueError("Choose at least one predictor.")
    columns = [response] + [p for p in predictors if p != response] + ([weight] if weight else [])
    frame = _clean(df, response, columns)
    if len(frame) <= len(predictors) + 1:
        raise ValueError("Not enough complete observations for the model.")
    if weight:
        frame = frame.with_columns(pl.col(weight).cast(pl.Float64, strict=False)).drop_nulls(subset=[weight])
        if bool((frame[weight] < 0).any()):
            raise ValueError("Weights cannot be negative.")
    dropped_constant = _constant_predictors(frame, predictors)
    if dropped_constant:
        predictors = [name for name in predictors if name not in dropped_constant]
        if not predictors:
            raise ValueError("All predictors are constant; there is nothing to estimate.")
    formula = _formula(response, predictors, frame, interactions)
    data = frame.to_pandas()
    model = smf.wls(formula, data=data, weights=data[weight]).fit() if weight else smf.ols(formula, data=data).fit()
    design = np.asarray(model.model.exog, dtype=float)
    if design.shape[0] <= design.shape[1]:
        raise ValueError(
            "Not enough complete observations for the expanded model. "
            f"The design matrix has {design.shape[0]} rows and {design.shape[1]} parameters."
        )
    result_fit = model.get_robustcov_results(cov_type="HC3") if robust else model
    result = AnalysisResult(
        title=f"Linear Regression: {response}",
        analysis_type="linear_regression",
        params={"response": response, "predictors": list(predictors), "interactions": interactions, "robust": robust, "formula": formula, "weight": weight, "test_size": test_size, "dropped_constant": dropped_constant},
    )
    result.add_table("Coefficients", _coefficient_table(result_fit))
    result.add_table("Model Metrics", _metrics(result_fit, response, frame, "OLS" + (" (robust HC3)" if robust else "")))
    try:
        anova = anova_lm(model, typ=2).reset_index().rename(columns={"index": "Source"})
        anova["Source"] = anova["Source"].map(display_formula)
        result.add_table("ANOVA", pl.from_pandas(anova))
    except Exception:
        pass
    diagnostics = _diagnostics(model, frame, response)
    try:
        influence = model.get_influence()
        press_residuals = np.asarray(influence.resid_press)
        diagnostics = pl.concat(
            [
                diagnostics,
                pl.DataFrame({"Diagnostic": ["PRESS"], "Value": [float(np.sum(press_residuals**2))]}),
            ],
            how="vertical_relaxed",
        )
    except Exception:
        pass
    result.add_table("Diagnostics", diagnostics)
    if test_size and 0 < test_size < 1 and len(frame) >= 12:
        split = max(2, min(len(frame) - 2, int(round(len(frame) * (1 - test_size)))))
        train = frame.head(split)
        test = frame.tail(frame.height - split)
        try:
            train_data = train.to_pandas()
            test_data = test.to_pandas()
            holdout = smf.wls(formula, data=train_data, weights=train_data[weight]).fit() if weight else smf.ols(formula, data=train_data).fit()
            predicted = np.asarray(holdout.predict(test_data))
            actual = test[response].cast(pl.Float64, strict=False).to_numpy()
            ss_res = float(np.sum((actual - predicted) ** 2))
            ss_tot = float(np.sum((actual - actual.mean()) ** 2))
            result.add_table("Holdout Validation", pl.DataFrame([{
                "Train N": len(train), "Test N": len(test), "Holdout R-squared": 1 - ss_res / ss_tot if ss_tot else np.nan,
                "Holdout RMSE": math.sqrt(ss_res / max(1, len(test))), "Holdout MAE": float(np.mean(np.abs(actual - predicted))),
            }]))
        except Exception:
            pass
    vif = _vif_table(model, predictors)
    if vif.height > 0:
        result.add_table("Variance Inflation Factors", vif)
    _add_regression_plots(result, model, frame, response)
    result.summary = (
        f"R² = {model.rsquared:.4f}, adjusted R² = {model.rsquared_adj:.4f}, "
        f"F = {model.fvalue:.4g}, p = {model.f_pvalue:.4g}, N = {int(model.nobs)}. Formula: {display_formula(formula)}"
    )
    if dropped_constant:
        result.summary += f" Constant predictor(s) dropped: {', '.join(dropped_constant)}."
    _attach_prediction_profiler(
        result,
        FittedRegression(model=model, frame=frame, response=response, predictors=list(predictors), kind="linear"),
    )
    return result


def polynomial_regression(df: pl.DataFrame, response: str, predictor: str, degree: int = 2) -> AnalysisResult:
    if degree < 1 or degree > 8:
        raise ValueError("Degree must be between 1 and 8.")
    frame = _clean(df, response, [predictor])
    if frame[predictor].drop_nulls().n_unique() <= 1:
        raise ValueError(f"Predictor {predictor!r} is constant; polynomial regression cannot be estimated.")
    terms = [f'Q("{predictor}")'] + [f'I(Q("{predictor}")**{power})' for power in range(2, degree + 1)]
    formula = f'Q("{response}") ~ ' + " + ".join(terms)
    model = smf.ols(formula, data=frame.to_pandas()).fit()
    result = AnalysisResult(
        title=f"Polynomial Regression: {response} vs {predictor}",
        analysis_type="polynomial_regression",
        params={"response": response, "predictor": predictor, "degree": degree, "formula": formula},
    )
    result.add_table("Coefficients", _coefficient_table(model))
    result.add_table("Model Metrics", _metrics(model, response, frame, f"Polynomial degree {degree}"))
    _add_regression_plots(result, model, frame, response)
    result.summary = f"Degree {degree}; R² = {model.rsquared:.4f}, p = {model.f_pvalue:.4g}, N = {int(model.nobs)}."
    _attach_prediction_profiler(
        result,
        FittedRegression(
            model=model,
            frame=frame,
            response=response,
            predictors=[predictor],
            kind="polynomial",
            extra={"degree": degree},
        ),
    )
    return result


def logistic_regression(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    interactions: bool = False,
    positive: Any | None = None,
) -> AnalysisResult:
    if not predictors:
        raise ValueError("Choose at least one predictor.")
    frame = _select_complete(df, response, predictors)
    values = frame[response].unique(maintain_order=True).to_list()
    if len(values) != 2:
        raise ValueError("Logistic regression requires a binary response with exactly two observed values.")
    positive = _resolve_positive(values, positive)
    frame = frame.with_columns((pl.col(response) == positive).cast(pl.Int64).alias(response))
    formula = _formula(response, predictors, frame, interactions)
    data = frame.to_pandas()
    try:
        model = smf.logit(formula, data=data).fit(disp=0)
    except Exception as exc:
        raise ValueError(f"Logistic model failed: {exc}") from exc
    _check_convergence(model, "Logistic model")
    result = AnalysisResult(
        title=f"Logistic Regression: {response}",
        analysis_type="logistic_regression",
        params={"response": response, "predictors": list(predictors), "interactions": interactions, "positive": positive, "formula": formula},
    )
    result.add_table("Coefficients", _coefficient_table(model, exponential=True))
    predicted = np.asarray(model.predict(data))
    actual = frame[response].to_numpy()
    threshold = 0.5
    classification = (
        pl.DataFrame(
            {
                "Actual": pl.Series(actual),
                "Predicted": pl.Series((predicted >= threshold).astype(int)),
            }
        )
        .group_by(["Actual", "Predicted"])
        .len()
        .pivot(values="len", index="Actual", on="Predicted", aggregate_function="sum")
        .fill_null(0)
        .sort("Actual")
    )
    classification = classification.select(
        ["Actual"] + sorted((c for c in classification.columns if c != "Actual"), key=str)
    )
    result.add_table("Classification (threshold 0.5)", classification)
    accuracy = float(np.mean((predicted >= threshold) == actual))
    pseudo = 1 - (model.llf / model.llnull) if model.llnull else np.nan
    result.add_table(
        "Model Metrics",
        _metric_frame(
            [
                ("N", int(model.nobs)),
                ("Positive value", positive),
                ("Pseudo R-squared (McFadden)", pseudo),
                ("Log likelihood", model.llf),
                ("AIC", model.aic),
                ("BIC", model.bic),
                ("Accuracy", accuracy),
            ]
        ),
    )
    try:
        from sklearn.metrics import roc_auc_score, roc_curve

        fpr, tpr, _ = roc_curve(actual, predicted)
        auc = roc_auc_score(actual, predicted)
        result.add_plot("roc", {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": auc}, title="ROC Curve")
        result.summary = f"McFadden R² = {pseudo:.4f}, AUC = {auc:.4f}, accuracy = {accuracy:.3f}, N = {int(model.nobs)}."
    except Exception:
        result.summary = f"McFadden R² = {pseudo:.4f}, accuracy = {accuracy:.3f}, N = {int(model.nobs)}."
    _attach_prediction_profiler(
        result,
        FittedRegression(
            model=model,
            frame=frame,
            response=response,
            predictors=list(predictors),
            kind="logistic",
            label=f"Predicted probability ({positive})",
            extra={"positive": positive},
        ),
    )
    return result


def glm_regression(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    family: str = "gaussian",
    interactions: bool = False,
    link: str | None = None,
    test_size: float = 0.0,
    positive: Any | None = None,
) -> AnalysisResult:
    if not predictors:
        raise ValueError("Choose at least one predictor.")
    if family == "binomial":
        frame = _select_complete(df, response, predictors)
    else:
        frame = _clean(df, response, predictors)
    families = {
        "gaussian": sm.families.Gaussian,
        "binomial": sm.families.Binomial,
        "poisson": sm.families.Poisson,
        "gamma": sm.families.Gamma,
        "inverse_gaussian": sm.families.InverseGaussian,
        "negative_binomial": sm.families.NegativeBinomial,
    }
    links = {
        "identity": sm.families.links.Identity,
        "log": sm.families.links.Log,
        "logit": sm.families.links.Logit,
        "probit": sm.families.links.Probit,
        "inverse": sm.families.links.InversePower,
        "sqrt": sm.families.links.Sqrt,
        "cloglog": sm.families.links.CLogLog,
    }
    if family not in families:
        raise ValueError(f"Unknown family: {family}")
    if link and link not in links:
        raise ValueError(f"Unknown link: {link}")
    chosen_positive = None
    if family == "binomial":
        values = frame[response].unique(maintain_order=True).to_list()
        if len(values) == 2:
            chosen_positive = _resolve_positive(values, positive)
            frame = frame.with_columns((pl.col(response) == chosen_positive).cast(pl.Int64).alias(response))
    formula = _formula(response, predictors, frame, interactions)
    data = frame.to_pandas()
    try:
        family_instance = families[family](link=links[link]()) if link else families[family]()
        model = smf.glm(formula, data=data, family=family_instance).fit()
    except Exception as exc:
        raise ValueError(f"GLM failed: {exc}") from exc
    _check_convergence(model, f"GLM {family}")
    result = AnalysisResult(
        title=f"GLM ({family}{' / ' + link if link else ''}): {response}",
        analysis_type="glm",
        params={"response": response, "predictors": list(predictors), "family": family, "interactions": interactions, "formula": formula, "link": link, "test_size": test_size, "positive": chosen_positive},
    )
    link_name = link or ("logit" if family == "binomial" else "log" if family in {"poisson", "negative_binomial"} else "inverse" if family in {"gamma", "inverse_gaussian"} else "identity")
    exponential_label = None
    if link_name == "logit":
        exponential_label = "Odds Ratio"
    elif link_name == "log" and family == "binomial":
        exponential_label = "Risk Ratio"
    elif link_name == "log" and family in {"poisson", "negative_binomial"}:
        exponential_label = "Rate Ratio"
    elif link_name == "log":
        exponential_label = "Ratio"
    result.add_table(
        "Coefficients",
        _coefficient_table(
            model,
            exponential=exponential_label is not None,
            exponential_label=exponential_label or "Odds Ratio",
        ),
    )
    result.add_table("Model Metrics", _metrics(model, response, frame, f"GLM {family}"))
    try:
        lr_statistic = float(2 * (model.llf - model.llnull))
        lr_df = max(1, int(model.df_model))
        from scipy import stats as scipy_stats
        result.add_table("Likelihood Ratio Test", pl.DataFrame([{"Statistic": lr_statistic, "df": lr_df, "p-value": float(scipy_stats.chi2.sf(lr_statistic, lr_df))}]))
    except Exception:
        pass
    if test_size and 0 < test_size < 1 and len(frame) >= 12:
        split = max(2, min(len(frame) - 2, int(round(len(frame) * (1 - test_size)))))
        train, test = frame.head(split), frame.tail(frame.height - split)
        try:
            train_data = train.to_pandas()
            test_data = test.to_pandas()
            holdout = smf.glm(formula, data=train_data, family=family_instance).fit()
            predicted = np.asarray(holdout.predict(test_data))
            actual = test[response].cast(pl.Float64, strict=False).to_numpy()
            result.add_table("Holdout Validation", pl.DataFrame([{
                "Train N": len(train), "Test N": len(test),
                "Holdout RMSE": float(np.sqrt(np.mean((actual - predicted) ** 2))),
                "Holdout MAE": float(np.mean(np.abs(actual - predicted))),
            }]))
        except Exception:
            pass
    result.add_model("glm", model)
    result.summary = f"Family: {family}{' / ' + link if link else ''}; deviance = {model.deviance:.4g}, AIC = {model.aic:.4g}, N = {int(model.nobs)}."
    label = "Predicted probability" if family in {"binomial"} else "Predicted mean"
    _attach_prediction_profiler(
        result,
        FittedRegression(
            model=model,
            frame=frame,
            response=response,
            predictors=list(predictors),
            kind="glm",
            label=label,
            extra={"family": family, "link": link},
        ),
    )
    return result


def mixed_model(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    group: str,
    random_slope: str | None = None,
) -> AnalysisResult:
    if not predictors:
        raise ValueError("Choose at least one predictor.")
    if group not in df.columns:
        raise KeyError(group)
    frame = _clean(df, response, [p for p in predictors if p != group] + [group])
    fixed_predictors = [p for p in predictors if p != group]
    terms = [
        f'Q("{name}")'
        if dtypes.is_numeric(frame.schema[name]) and not dtypes.is_boolean(frame.schema[name])
        else f'C(Q("{name}"), Sum)'
        for name in fixed_predictors
    ]
    formula = f'{_term(response, frame)} ~ ' + (" + ".join(terms) if terms else "1")
    data = frame.to_pandas()
    try:
        if random_slope:
            model = smf.mixedlm(formula, data, groups=data[group], re_formula=f'~Q("{random_slope}")')
        else:
            model = smf.mixedlm(formula, data, groups=data[group])
        try:
            fit = model.fit(reml=True, method="cg", maxiter=2000)
        except Exception:
            fit = model.fit(reml=True)
    except Exception as exc:
        raise ValueError(f"Mixed model failed: {exc}") from exc
    result = AnalysisResult(
        title=f"Mixed Model: {response}",
        analysis_type="mixed_model",
        params={"response": response, "predictors": list(predictors), "group": group, "random_slope": random_slope, "formula": formula},
    )
    fe_params = getattr(fit, "fe_params", None)
    fixed_names = list(fe_params.index) if fe_params is not None else []
    if not fixed_names:
        fixed_names = list(fit.params.index)
    params = fit.params.reindex(fixed_names)
    coef = pl.DataFrame(
        {
            "Term": [display_formula(name) for name in fixed_names],
            "Estimate": params.to_numpy(),
            "Std Error": fit.bse.reindex(fixed_names).to_numpy(),
            "z": fit.tvalues.reindex(fixed_names).to_numpy(),
            "p-value": fit.pvalues.reindex(fixed_names).to_numpy(),
        }
    )
    coef = coef.with_columns(
        pl.Series("Significance", [p_stars(value) for value in coef["p-value"].to_list()])
    )
    result.add_table("Fixed Effects", coef)
    result.add_table(
        "Model Metrics",
        _metric_frame(
            [
                ("Groups", frame[group].n_unique()),
                ("Observations", len(frame)),
                ("Log likelihood", fit.llf),
                ("AIC", fit.aic),
                ("BIC", fit.bic),
                ("Converged", fit.converged),
            ]
        ),
    )
    _add_mixed_extras(result, fit, model, frame, response, list(predictors))
    result.notes = "Fixed-effect p-values use Wald z inference; EMM comparisons use residual-df t approximations."
    result.summary = f"Grouping: {group}, {frame[group].n_unique()} groups, N = {len(frame)}. Formula: {display_formula(formula)}"
    _attach_prediction_profiler(
        result,
        FittedRegression(
            model=fit,
            frame=frame,
            response=response,
            predictors=fixed_predictors,
            kind="mixed",
            label="Predicted fixed-effect mean",
            extra={"group": group, "random_slope": random_slope},
        ),
    )
    return result


def _add_mixed_extras(result: AnalysisResult, fit, model, frame: pl.DataFrame, response: str, predictors: list[str]) -> None:
    # Fixed-effect Wald tests
    try:
        tests = fit.wald_test_terms(skip_single=False).table
        tests = tests.reset_index().rename(columns={"index": "Effect"})
        for column in ("statistic", "pvalue"):
            if column in tests:
                tests[column] = tests[column].map(
                    lambda value: float(np.asarray(value).ravel()[0]) if np.size(value) else np.nan
                )
        tests["Effect"] = tests["Effect"].map(display_formula)
        tests["Significance"] = tests["pvalue"].map(p_stars) if "pvalue" in tests else ""
        result.add_table("Fixed Effects Tests (Wald)", pl.from_pandas(tests))
    except Exception:
        pass
    # Random-effects variance components, BLUPs, and approximate R-squared.
    try:
        rows = []
        cov_re = np.asarray(fit.cov_re)
        names = list(getattr(fit.cov_re, "index", range(cov_re.shape[0])))
        for index, name in enumerate(names):
            rows.append({"Effect": str(name), "Variance": float(cov_re[index, index]), "Std Dev": float(np.sqrt(cov_re[index, index]))})
        rows.append({"Effect": "Residual", "Variance": float(fit.scale), "Std Dev": float(np.sqrt(fit.scale))})
        result.add_table("Random Effects", pl.DataFrame(rows))
        blup_rows = []
        for group_value, effects in (fit.random_effects or {}).items():
            row = {"Group": str(group_value)}
            for name, value in effects.items():
                row[f"BLUP {name}"] = float(value)
            blup_rows.append(row)
        if blup_rows:
            result.add_table("Random Effects BLUPs", pl.DataFrame(blup_rows))
        exog_re = getattr(model, "exog_re", None)
        if exog_re is not None and np.asarray(exog_re).shape[1] == cov_re.shape[0]:
            random_design = np.asarray(exog_re, dtype=float)
            random_variances = np.einsum("ij,jk,ik->i", random_design, cov_re, random_design)
            random_variance = float(np.nanmean(random_variances))
        else:
            weights = np.ones(cov_re.shape[0])
            random_variance = float(weights @ cov_re @ weights)
        fixed = np.asarray(model.exog @ fit.fe_params, dtype=float)
        var_fixed = float(np.var(fixed, ddof=1)) if fixed.size > 1 else 0.0
        total_variance = var_fixed + random_variance + float(fit.scale)
        icc = random_variance / (random_variance + float(fit.scale)) if random_variance + float(fit.scale) > 0 else np.nan
        marginal = var_fixed / total_variance if total_variance > 0 else np.nan
        conditional = (var_fixed + random_variance) / total_variance if total_variance > 0 else np.nan
        result.add_table(
            "Variance Components",
            pl.DataFrame(
                [{
                    "Random Variance": random_variance,
                    "Residual Variance": float(fit.scale),
                    "ICC": icc,
                    "Marginal R2": marginal,
                    "Conditional R2": conditional,
                }]
            ),
        )
    except Exception:
        pass
    # Estimated marginal means and pairwise comparisons for categorical predictors
    try:
        from patsy import dmatrix

        design_info = model.model.data.design_info
        params = fit.params
        cov = np.asarray(fit.cov_params())
        names = list(params.index)
        numeric_means = {}
        for p in predictors:
            if dtypes.is_numeric(frame.schema[p]):
                values = frame[p].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
                numeric_means[p] = float(np.mean(values)) if len(values) else np.nan
        degrees = float(getattr(fit, "df_resid", np.inf))
        critical = float(stats.t.ppf(0.975, degrees)) if np.isfinite(degrees) and degrees > 0 else 1.96
        categorical = [p for p in predictors if not dtypes.is_numeric(frame.schema[p])]
        emm_rows = []
        comparison_rows = []
        for factor in categorical:
            levels = frame[factor].drop_nulls().unique(maintain_order=True).to_list()
            predictions = []
            for level in levels:
                grid_dict = {
                    **numeric_means,
                    **{p: frame[p].drop_nulls()[0] for p in categorical if p != factor},
                    factor: level,
                }
                grid = pl.DataFrame([grid_dict]).to_pandas()
                X = dmatrix(design_info, grid, return_type="dataframe").reindex(columns=names, fill_value=0.0)
                estimate = float(np.asarray(X.to_numpy() @ params.to_numpy())[0])
                var = float(np.asarray(X.to_numpy() @ cov @ X.to_numpy().T)[0, 0])
                se = np.sqrt(max(var, 0.0))
                emm_rows.append({"Factor": factor, "Level": str(level), "EMM": estimate, "Std Error": se, "CI Low": estimate - critical * se, "CI High": estimate + critical * se})
                predictions.append((level, X.to_numpy(), estimate, se))
            for i in range(len(predictions)):
                for j in range(i + 1, len(predictions)):
                    level_i, X_i, est_i, _ = predictions[i]
                    level_j, X_j, est_j, _ = predictions[j]
                    diff = est_i - est_j
                    var = float(np.asarray((X_i - X_j) @ cov @ (X_i - X_j).T)[0, 0])
                    se = np.sqrt(max(var, 0.0))
                    if se > 0:
                        t_value = diff / se
                        pvalue = float(2 * stats.t.sf(abs(t_value), degrees)) if np.isfinite(degrees) and degrees > 0 else float(2 * stats.norm.sf(abs(t_value)))
                    else:
                        t_value = np.nan
                        pvalue = np.nan
                    comparison_rows.append({"Factor": factor, "Level 1": str(level_i), "Level 2": str(level_j), "Difference": diff, "Std Error": se, "t": t_value, "p-value": pvalue, "Significance": p_stars(pvalue)})
        if emm_rows:
            result.add_table("Estimated Marginal Means", pl.DataFrame(emm_rows))
        if comparison_rows:
            result.add_table("Pairwise Comparisons", pl.DataFrame(comparison_rows))
    except Exception:
        pass


def stepwise_regression(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    criterion: str = "pvalue",
    threshold: float = 0.05,
) -> AnalysisResult:
    frame = _clean(df, response, predictors)
    data = frame.to_pandas()
    remaining = list(predictors)
    selected: list[str] = []
    history: list[dict[str, object]] = []
    current_score = np.inf
    while remaining:
        best = None
        try:
            reduced = smf.ols(_formula(response, selected, frame, False), data=data).fit()
        except Exception:
            break
        for candidate in remaining:
            try:
                model = smf.ols(_formula(response, selected + [candidate], frame, False), data=data).fit()
                pvalue = float(model.compare_f_test(reduced)[1])
            except Exception:
                continue
            if criterion == "aic":
                score = model.aic
            elif criterion == "bic":
                score = model.bic
            else:
                score = pvalue
                if pvalue > threshold:
                    continue
            if best is None or score < best[0]:
                best = (score, candidate, model, pvalue)
        if best is None:
            break
        if criterion in {"aic", "bic"}:
            if best[0] >= current_score:
                break
            current_score = best[0]
        selected.append(best[1])
        remaining.remove(best[1])
        history.append(
            {
                "Step": len(selected),
                "Added": best[1],
                "AIC": best[2].aic,
                "BIC": best[2].bic,
                "R-squared": best[2].rsquared,
                "p-value": best[3],
            }
        )
    while len(selected) > 1:
        full = smf.ols(_formula(response, selected, frame, False), data=data).fit()
        removal = None
        if criterion in {"aic", "bic"}:
            current = float(full.aic if criterion == "aic" else full.bic)
            for candidate in selected:
                reduced_terms = [term for term in selected if term != candidate]
                reduced = smf.ols(_formula(response, reduced_terms, frame, False), data=data).fit()
                score = float(reduced.aic if criterion == "aic" else reduced.bic)
                if score < current and (removal is None or score < removal[0]):
                    removal = (score, candidate, reduced)
        else:
            worst = None
            for candidate in selected:
                reduced_terms = [term for term in selected if term != candidate]
                reduced = smf.ols(_formula(response, reduced_terms, frame, False), data=data).fit()
                pvalue = float(full.compare_f_test(reduced)[1])
                if worst is None or pvalue > worst[0]:
                    worst = (pvalue, candidate, reduced)
            if worst is not None and worst[0] > threshold:
                removal = worst
        if removal is None:
            break
        selected.remove(removal[1])
        remaining.append(removal[1])
        history.append(
            {
                "Step": len(history) + 1,
                "Removed": removal[1],
                "AIC": removal[2].aic,
                "BIC": removal[2].bic,
                "R-squared": removal[2].rsquared,
                "p-value": removal[0] if criterion not in {"aic", "bic"} else np.nan,
            }
        )
    if not selected:
        raise ValueError("No predictors met the selection criterion.")
    final = linear_regression(frame, response, selected)
    final.title = f"Stepwise Regression: {response}"
    final.analysis_type = "stepwise_regression"
    final.params = {
        "response": response,
        "predictors": list(predictors),
        "criterion": criterion,
        "threshold": threshold,
    }
    fitted = final.models.get("regression")
    if isinstance(fitted, FittedRegression):
        fitted.kind = "stepwise"
        fitted.label = "Predicted"
        fitted.extra = {"criterion": criterion, "threshold": threshold, "selected": list(selected)}
    final.tables.insert(0, result_table("Selection History", pl.DataFrame(history)))
    final.summary = f"Selected {len(selected)} predictor(s): {', '.join(selected)}. " + final.summary
    return final


def _gee_qic(fit) -> float:
    try:
        value = fit.qic()
    except Exception:
        return float("nan")
    try:
        return float(value[0])
    except (TypeError, IndexError):
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")


def result_table(title: str, frame: pl.DataFrame):
    from statstudio.stats.results import ResultTable

    return ResultTable(title=title, frame=frame)


def gee_regression(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    group: str,
    correlation: str = "exchangeable",
    family: str = "gaussian",
    compare_structures: bool = False,
) -> AnalysisResult:
    if not predictors:
        raise ValueError("Choose at least one predictor.")
    frame = _clean(df, response, [p for p in predictors if p != group] + [group])
    fixed_predictors = [p for p in predictors if p != group]
    terms = [
        f'Q("{name}")'
        if dtypes.is_numeric(frame.schema[name]) and not dtypes.is_boolean(frame.schema[name])
        else f'C(Q("{name}"), Sum)'
        for name in fixed_predictors
    ]
    formula = f'{_term(response, frame)} ~ ' + (" + ".join(terms) if terms else "1")
    families = {"gaussian": sm.families.Gaussian(), "binomial": sm.families.Binomial(), "poisson": sm.families.Poisson()}
    if family not in families:
        raise ValueError(f"Unknown GEE family: {family}")
    structures = {
        "independence": sm.cov_struct.Independence,
        "exchangeable": sm.cov_struct.Exchangeable,
        "ar": sm.cov_struct.Autoregressive,
        "autoregressive": sm.cov_struct.Autoregressive,
        "stationary": sm.cov_struct.Stationary,
    }
    if correlation.lower() not in structures:
        raise ValueError(f"Unknown correlation structure: {correlation}")
    data = frame.to_pandas()
    try:
        model = smf.gee(
            formula,
            groups=data[group],
            data=data,
            family=families[family],
            cov_struct=structures[correlation.lower()](),
        )
        fit = model.fit()
    except Exception as exc:
        raise ValueError(f"GEE model failed: {exc}") from exc
    conf = np.asarray(fit.conf_int())
    table = pl.DataFrame({
        "Term": [display_formula(name) for name in fit.params.index],
        "Estimate": fit.params.to_numpy(),
        "Std Error": fit.bse.to_numpy(),
        "z": fit.tvalues.to_numpy(),
        "p-value": fit.pvalues.to_numpy(),
        "CI Low": conf[:, 0],
        "CI High": conf[:, 1],
    })
    table = table.with_columns(
        pl.Series("Significance", [p_stars(value) for value in table["p-value"].to_list()])
    )
    result = AnalysisResult(
        title=f"GEE ({family}, {correlation}): {response}",
        analysis_type="gee",
        params={
            "response": response,
            "predictors": list(predictors),
            "group": group,
            "correlation": correlation,
            "family": family,
            "formula": formula,
            "compare_structures": bool(compare_structures),
        },
    )
    result.add_table("Coefficients", table)
    result.add_table("Model Metrics", pl.DataFrame([{"Groups": frame[group].n_unique(), "Observations": len(frame), "QIC": _gee_qic(fit), "Scale": getattr(fit, "scale", np.nan)}]))
    if compare_structures:
        rows = []
        seen = set()
        for name, structure in structures.items():
            if name in {"autoregressive"} or name in seen:
                continue
            seen.add(name)
            try:
                candidate = smf.gee(formula, groups=data[group], data=data, family=families[family], cov_struct=structure()).fit()
                rows.append({"Correlation": name, "QIC": _gee_qic(candidate), "Scale": float(getattr(candidate, "scale", np.nan))})
            except Exception as exc:
                rows.append({"Correlation": name, "QIC": np.nan, "Scale": np.nan, "Note": str(exc)})
        if rows:
            result.add_table("Correlation Structure Comparison", pl.DataFrame(rows).sort("QIC", nulls_last=True))
    result.add_model("gee", fit)
    result.summary = f"GEE with {correlation} working correlation over {frame[group].n_unique()} groups and {len(frame)} observations."
    label = "Predicted probability" if family == "binomial" else "Predicted mean"
    _attach_prediction_profiler(
        result,
        FittedRegression(
            model=fit,
            frame=frame,
            response=response,
            predictors=fixed_predictors,
            kind="gee",
            label=label,
            extra={"group": group, "correlation": correlation, "family": family},
        ),
    )
    return result


def fit_regression(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    model_type: str = "Linear",
    interactions: bool = False,
    robust: bool = False,
    weight: str | None = None,
    test_size: float = 0.0,
    degree: int = 2,
    family: str = "gaussian",
    link: str | None = None,
    group: str | None = None,
    random_slope: str | None = None,
    correlation: str = "exchangeable",
    compare_structures: bool = False,
    criterion: str = "pvalue",
    threshold: float = 0.05,
) -> FittedRegression:
    kind = str(model_type or "Linear").strip().lower()
    predictors = [predictor for predictor in predictors if predictor != response]
    if kind in {"linear", "regression"}:
        result = linear_regression(df, response, predictors, interactions, robust, weight, test_size)
    elif kind == "logistic":
        result = logistic_regression(df, response, predictors, interactions)
    elif kind == "glm":
        result = glm_regression(df, response, predictors, family, interactions, link, test_size)
    elif kind == "polynomial":
        if len(predictors) != 1:
            raise ValueError("Polynomial regression uses exactly one predictor.")
        result = polynomial_regression(df, response, predictors[0], degree)
    elif kind == "mixed":
        if not group:
            raise ValueError("Choose a group column for a mixed model.")
        result = mixed_model(df, response, predictors, group, random_slope)
    elif kind == "gee":
        if not group:
            raise ValueError("Choose a group column for GEE.")
        result = gee_regression(df, response, predictors, group, correlation, family, compare_structures)
    elif kind == "stepwise":
        result = stepwise_regression(df, response, predictors, criterion, threshold)
    else:
        raise ValueError(f"Unknown regression model: {model_type}")
    fitted = result.models.get("regression")
    if not isinstance(fitted, FittedRegression):
        raise ValueError("The fitted regression model is not available.")
    return fitted


def prediction_profiler(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    model_type: str = "Linear",
    points: int = 9,
    interactions: bool = False,
    robust: bool = False,
    weight: str | None = None,
    test_size: float = 0.0,
    degree: int = 2,
    family: str = "gaussian",
    link: str | None = None,
    group: str | None = None,
    random_slope: str | None = None,
    correlation: str = "exchangeable",
    compare_structures: bool = False,
    criterion: str = "pvalue",
    threshold: float = 0.05,
    **_: Any,
) -> AnalysisResult:
    fitted = fit_regression(
        df,
        response,
        predictors,
        model_type,
        interactions,
        robust,
        weight,
        test_size,
        degree,
        family,
        link,
        group,
        random_slope,
        correlation,
        compare_structures,
        criterion,
        threshold,
    )
    params = {
        "response": fitted.response,
        "predictors": list(fitted.predictors),
        "model_type": model_type,
        "points": int(points),
        "interactions": interactions,
        "robust": robust,
        "weight": weight,
        "test_size": test_size,
        "degree": degree,
        "family": family,
        "link": link,
        "group": group,
        "random_slope": random_slope,
        "correlation": correlation,
        "compare_structures": compare_structures,
        "criterion": criterion,
        "threshold": threshold,
    }
    return profile_result(fitted, points, params)


def _goal_value(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid goal bound: {value!r}") from exc
    return parsed if math.isfinite(parsed) else None


def _goal_name(value: Any) -> str:
    key = str(value or "none").strip().lower()
    aliases = {
        "none": "none",
        "": "none",
        "max": "maximize",
        "maximize": "maximize",
        "maximum": "maximize",
        "min": "minimize",
        "minimize": "minimize",
        "minimum": "minimize",
        "target": "target",
        "nominal": "target",
        "within": "within",
        "range": "within",
        "within range": "within",
    }
    if key not in aliases:
        raise ValueError(f"Unknown desirability goal: {value}")
    return aliases[key]


def _normalize_goals(
    fitted_models: dict[str, FittedRegression],
    goals: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    goals = goals or {}
    normalized: dict[str, dict[str, Any]] = {}
    for response, fitted in fitted_models.items():
        raw = dict(goals.get(response) or {})
        goal = _goal_name(raw.get("goal", "none"))
        values = fitted.frame[fitted.response].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
        values = values[np.isfinite(values)]
        observed_low = float(values.min()) if values.size else None
        observed_high = float(values.max()) if values.size else None
        low = _goal_value(raw.get("low"))
        high = _goal_value(raw.get("high"))
        target = _goal_value(raw.get("target"))
        weight = _goal_value(raw.get("weight"))
        importance = _goal_value(raw.get("importance"))
        weight = 1.0 if weight is None else max(weight, 1e-9)
        importance = 1.0 if importance is None else max(importance, 0.0)
        if goal == "none":
            normalized[response] = {
                "goal": goal,
                "low": low,
                "high": high,
                "target": target,
                "weight": weight,
                "importance": importance,
            }
            continue
        if low is None:
            low = observed_low
        if high is None:
            high = observed_high
        if low is None or high is None:
            raise ValueError(f"{response}: enter lower and upper goal bounds.")
        if low > high:
            raise ValueError(f"{response}: lower goal bound must not exceed the upper bound.")
        if goal == "target":
            if target is None:
                target = (low + high) / 2
            if target < low or target > high:
                raise ValueError(f"{response}: target must be within the lower and upper bounds.")
        else:
            target = None
        normalized[response] = {
            "goal": goal,
            "low": low,
            "high": high,
            "target": target,
            "weight": weight,
            "importance": importance,
        }
    if not any(goal["goal"] != "none" for goal in normalized.values()):
        raise ValueError("Choose a desirability goal for at least one response.")
    return normalized


def _optimization_variables(
    fitted_models: dict[str, FittedRegression],
    predictors: Sequence[str],
) -> list[dict[str, Any]]:
    variables = []
    for name in dict.fromkeys(str(predictor) for predictor in predictors):
        series = [fitted.frame[name] for fitted in fitted_models.values() if name in fitted.frame.columns]
        if not series:
            continue
        if all(_is_numeric(item) for item in series):
            values = pl.concat([item.cast(pl.Float64, strict=False) for item in series]).drop_nulls().to_numpy()
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            low = float(values.min())
            high = float(values.max())
            variables.append(
                {
                    "name": name,
                    "numeric": True,
                    "low": low,
                    "high": high,
                    "center": float(np.median(values)),
                    "levels": [],
                }
            )
        else:
            levels = []
            for item in series:
                for value in item.drop_nulls().unique(maintain_order=True).to_list():
                    if value not in levels:
                        levels.append(value)
            if not levels:
                continue
            try:
                levels = sorted(levels)
            except TypeError:
                levels = sorted(levels, key=str)
            variables.append(
                {
                    "name": name,
                    "numeric": False,
                    "low": None,
                    "high": None,
                    "center": None,
                    "levels": levels,
                }
            )
    if not variables:
        raise ValueError("No predictors are available for optimization.")
    return variables


def _categorical_combinations(variables: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    categorical = [variable for variable in variables if not variable["numeric"]]
    count = 1
    for variable in categorical:
        count *= max(1, len(variable["levels"]))
    if count > max(1, int(limit)):
        raise ValueError(
            f"Too many categorical predictor combinations ({count}). "
            "Reduce categorical predictors or increase the combination limit."
        )
    combinations: list[dict[str, Any]] = [{}]
    for variable in categorical:
        combinations = [
            {**combination, variable["name"]: level}
            for combination in combinations
            for level in variable["levels"]
        ]
    return combinations or [{}]


def _optimization_settings(fitted: FittedRegression, base: dict[str, Any], values: dict[str, Any]) -> Any:
    settings = dict(base)
    for name, value in values.items():
        if name in fitted.frame.columns:
            settings[name] = value
    return pl.DataFrame([settings]).to_pandas()


def _optimization_base(fitted: FittedRegression) -> dict[str, Any]:
    base: dict[str, Any] = {}
    for column in fitted.frame.columns:
        series = fitted.frame[column]
        if column in fitted.predictors:
            base[column] = _baseline_value(series)
        else:
            values = series.drop_nulls()
            base[column] = values[0] if len(values) else None
    return base


def _evaluate_optimization(
    values: dict[str, Any],
    fitted_models: dict[str, FittedRegression],
    bases: dict[str, dict[str, Any]],
    goals: dict[str, dict[str, Any]],
) -> tuple[float, dict[str, float], dict[str, float]] | None:
    predictions: dict[str, float] = {}
    scores: dict[str, float] = {}
    for response, fitted in fitted_models.items():
        settings = _optimization_settings(fitted, bases[response], values)
        try:
            predicted = np.asarray(fitted.model.predict(settings), dtype=float).reshape(-1)
        except Exception:
            return None
        if predicted.size == 0 or not np.isfinite(predicted[0]):
            return None
        prediction = float(predicted[0])
        predictions[response] = prediction
        goal = goals[response]
        if goal["goal"] == "none":
            continue
        score = desirability_score(
            prediction,
            goal["low"],
            goal["high"],
            goal["target"],
            goal["weight"],
            goal["goal"],
        )
        if not np.isfinite(score):
            return None
        scores[response] = float(score)
    importance = [goals[response]["importance"] for response in scores]
    return overall_desirability(list(scores.values()), importance), scores, predictions


def _model_metric(fitted: FittedRegression, name: str) -> float:
    model = fitted.model
    if name == "rsquared":
        value = getattr(model, "rsquared", None)
        if value is None:
            value = getattr(model, "prsquared", None)
        return float(value) if value is not None else float("nan")
    return float(getattr(model, name, float("nan")))


def multi_response_optimize(
    df: pl.DataFrame,
    responses: Sequence[str],
    predictors: Sequence[str],
    model_type: str = "Linear",
    goals: dict[str, dict[str, Any]] | None = None,
    starts: int = 20,
    seed: int = 42,
    interactions: bool = False,
    robust: bool = False,
    weight: str | None = None,
    test_size: float = 0.0,
    degree: int = 2,
    family: str = "gaussian",
    link: str | None = None,
    group: str | None = None,
    random_slope: str | None = None,
    correlation: str = "exchangeable",
    compare_structures: bool = False,
    criterion: str = "pvalue",
    threshold: float = 0.05,
    max_categorical_combinations: int = 256,
    **_: Any,
) -> AnalysisResult:
    response_names = list(dict.fromkeys(str(response) for response in responses if str(response)))
    predictor_names = list(
        dict.fromkeys(
            str(predictor)
            for predictor in predictors
            if str(predictor) and str(predictor) not in response_names
        )
    )
    if not response_names:
        raise ValueError("Choose at least one response.")
    if not predictor_names:
        raise ValueError("Choose at least one predictor.")
    fitted_models: dict[str, FittedRegression] = {}
    for response in response_names:
        try:
            fitted_models[response] = fit_regression(
                df,
                response,
                predictor_names,
                model_type,
                interactions,
                robust,
                weight,
                test_size,
                degree,
                family,
                link,
                group,
                random_slope,
                correlation,
                compare_structures,
                criterion,
                threshold,
            )
        except Exception as exc:
            raise ValueError(f"{response}: {exc}") from exc
    normalized_goals = _normalize_goals(fitted_models, goals)
    optimization_predictors = list(
        dict.fromkeys(
            predictor
            for fitted in fitted_models.values()
            for predictor in fitted.predictors
            if predictor in predictor_names
        )
    )
    variables = _optimization_variables(fitted_models, optimization_predictors)
    combinations = _categorical_combinations(variables, max_categorical_combinations)
    numeric = [variable for variable in variables if variable["numeric"]]
    bases = {response: _optimization_base(fitted) for response, fitted in fitted_models.items()}
    rng = np.random.default_rng(seed)
    per_combination = max(1, int(starts) // max(1, len(combinations)))
    best: dict[str, Any] | None = None

    def consider(values: dict[str, Any]) -> None:
        nonlocal best
        evaluation = _evaluate_optimization(values, fitted_models, bases, normalized_goals)
        if evaluation is None:
            return
        score, individual, predictions = evaluation
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "individual": individual,
                "predictions": predictions,
                "values": dict(values),
            }

    for combination in combinations:
        if not numeric:
            consider(combination)
            continue
        bounds = [(variable["low"], variable["high"]) for variable in numeric]
        start_values = [np.asarray([variable["center"] for variable in numeric], dtype=float)]
        for _ in range(per_combination - 1):
            start_values.append(
                np.asarray(
                    [rng.uniform(variable["low"], variable["high"]) for variable in numeric],
                    dtype=float,
                )
            )

        def objective(vector: np.ndarray) -> float:
            values = dict(combination)
            values.update({variable["name"]: float(value) for variable, value in zip(numeric, vector)})
            evaluation = _evaluate_optimization(values, fitted_models, bases, normalized_goals)
            return 1e6 if evaluation is None else -evaluation[0]

        for start in start_values:
            start_settings = dict(combination)
            start_settings.update({variable["name"]: float(value) for variable, value in zip(numeric, start)})
            consider(start_settings)
            try:
                outcome = minimize(objective, start, bounds=bounds, method="L-BFGS-B")
            except Exception:
                continue
            values = dict(combination)
            values.update({variable["name"]: float(value) for variable, value in zip(numeric, outcome.x)})
            consider(values)
    if best is None:
        raise ValueError("Optimization failed. Try different goals or goal bounds.")

    score = float(best["score"])
    individual = best["individual"]
    predictions = best["predictions"]
    values = best["values"]
    row: dict[str, Any] = {"Overall Desirability": score}
    for variable in variables:
        value = values.get(variable["name"])
        row[variable["name"]] = float(value) if variable["numeric"] else str(value)
    for response in response_names:
        row[f"Predicted {response}"] = predictions[response]
        if response in individual:
            row[f"Desirability {response}"] = individual[response]
    detail_rows = []
    for response in response_names:
        goal = normalized_goals[response]
        detail_rows.append(
            {
                "Response": response,
                "Goal": goal["goal"].title(),
                "Lower": goal["low"],
                "Upper": goal["high"],
                "Target": goal["target"],
                "Weight": goal["weight"],
                "Importance": goal["importance"],
                "Prediction": predictions[response],
                "Desirability": individual.get(response, np.nan),
            }
        )
    detail = pl.DataFrame(detail_rows)
    model_rows = []
    for response, fitted in fitted_models.items():
        model_rows.append(
            {
                "Response": response,
                "Model": fitted.kind.title(),
                "N": int(getattr(fitted.model, "nobs", len(fitted.frame))),
                "Predictors": ", ".join(fitted.predictors),
                "R-squared": _model_metric(fitted, "rsquared"),
                "AIC": _model_metric(fitted, "aic"),
            }
        )
    result = AnalysisResult(
        title=f"Multi-Response Optimization: {', '.join(response_names)}",
        analysis_type="regression_multi_response_optimization",
        params={
            "responses": response_names,
            "predictors": predictor_names,
            "model_type": model_type,
            "goals": normalized_goals,
            "starts": int(starts),
            "seed": int(seed),
            "interactions": interactions,
            "robust": robust,
            "weight": weight,
            "test_size": test_size,
            "degree": degree,
            "family": family,
            "link": link,
            "group": group,
            "random_slope": random_slope,
            "correlation": correlation,
            "compare_structures": compare_structures,
            "criterion": criterion,
            "threshold": threshold,
            "max_categorical_combinations": int(max_categorical_combinations),
        },
    )
    result.add_table("Optimal Settings", pl.DataFrame([row]))
    result.add_table("Response Desirability", detail)
    result.add_table("Response Models", pl.DataFrame(model_rows))
    plot_detail = detail.filter(pl.col("Desirability").is_not_null())
    result.add_plot("bar", {"x": "Response", "y": "Desirability"}, title="Desirability by Response", data=plot_detail)
    result.add_model("regression_models", fitted_models)
    result.summary = f"Overall desirability = {score:.4f} across {len(individual)} active response(s)."
    result.notes = (
        "Numeric predictors are optimized within their observed ranges; categorical predictors use "
        "observed levels in the desirability plot and optimal settings. Search is local and may depend "
        "on the number of starts."
    )
    return result
