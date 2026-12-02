from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import polars as pl
from scipy.optimize import differential_evolution
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from statstudio.core import dtypes
from statstudio.stats.results import AnalysisResult


@dataclass
class _FactorSpec:
    name: str
    kind: str
    low: float | None = None
    high: float | None = None
    levels: list[str] = field(default_factory=list)


def _label(value: Any) -> str | None:
    if dtypes.is_missing(value):
        return None
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def _goal(value: str | None) -> str:
    key = str(value or "maximize").strip().lower()
    if key in {"max", "maximize", "maximum", "higher"}:
        return "maximize"
    if key in {"min", "minimize", "minimum", "lower"}:
        return "minimize"
    raise ValueError("Optimization goal must be maximize or minimize.")


def _acquisition(value: str | None) -> str:
    key = str(value or "ei").strip().lower().replace("-", "_").replace(" ", "_")
    if key in {"ei", "expected_improvement", "expectedimprovement"}:
        return "expected_improvement"
    if key in {"pi", "probability_improvement", "probability_of_improvement"}:
        return "probability_improvement"
    if key in {"ucb", "upper_confidence_bound"}:
        return "upper_confidence_bound"
    raise ValueError("Acquisition must be expected_improvement, probability_improvement, or upper_confidence_bound.")


def _prepare(
    df: pl.DataFrame,
    response: str,
    factors: Sequence[str],
    factor_types: dict[str, str] | None,
    bounds: dict[str, Sequence[float]] | None,
    levels: dict[str, Sequence[Any]] | None,
) -> tuple[pl.DataFrame, list[_FactorSpec]]:
    if response not in df.columns:
        raise KeyError(response)
    names = [str(name) for name in dict.fromkeys(factors) if str(name)]
    if not names:
        raise ValueError("Choose at least one factor.")
    if response in names:
        raise ValueError("The response cannot also be a factor.")
    reserved = {
        "Run",
        "Predicted",
        "Predicted SD",
        "Predicted Response",
        "Projected Improvement",
        "Expected Improvement",
        "Probability Improvement",
        "Acquisition",
        "Observed",
        "Observed Response",
        "Residual",
    }
    conflicts = [name for name in names if name in reserved]
    if conflicts:
        raise ValueError(f"Factor names conflict with result columns: {', '.join(conflicts)}.")
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise KeyError(f"Missing factor columns: {', '.join(missing)}")

    frame = df.select(list(dict.fromkeys([response, *names])))
    frame = frame.with_columns(pl.col(response).cast(pl.Float64, strict=False))
    factor_types = factor_types or {}
    bounds = bounds or {}
    levels = levels or {}
    specs: list[_FactorSpec] = []

    for name in names:
        requested = str(factor_types.get(name, "")).strip().lower()
        numeric = dtypes.is_numeric(frame.schema[name]) or dtypes.is_boolean(frame.schema[name])
        if requested in {"categorical", "nominal", "ordinal", "cat"}:
            kind = "categorical"
        elif requested in {"continuous", "numeric", "cont"}:
            kind = "continuous"
        else:
            kind = "continuous" if numeric else "categorical"

        if kind == "continuous":
            values = frame[name].cast(pl.Float64, strict=False)
            finite = values.filter(values.is_finite().fill_null(False))
            if finite.len() == 0:
                raise ValueError(f"Factor {name!r} has no numeric values.")
            observed_low = float(finite.min())
            observed_high = float(finite.max())
            if name in bounds:
                low, high = (float(value) for value in bounds[name])
            else:
                low, high = observed_low, observed_high
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError(f"Factor {name!r} needs finite lower and upper bounds with lower < upper.")
            frame = frame.with_columns(values.alias(name))
            specs.append(_FactorSpec(name, "continuous", low, high))
        else:
            labels = frame[name].map_elements(_label, return_dtype=pl.Utf8)
            provided = [str(value) for value in (levels.get(name) or []) if str(value).strip()]
            if provided:
                all_levels = list(dict.fromkeys(provided))
                keep = labels.is_in(all_levels)
                frame = frame.filter(keep)
                labels = labels.filter(keep)
            else:
                all_levels = sorted(set(labels.drop_nulls().to_list()))
            if len(all_levels) < 2:
                raise ValueError(f"Categorical factor {name!r} needs at least two levels.")
            frame = frame.with_columns(labels.alias(name))
            specs.append(_FactorSpec(name, "categorical", levels=all_levels))

    expressions = []
    for name in [response, *names]:
        dtype = frame.schema[name]
        if dtypes.is_float(dtype) or dtypes.is_integer(dtype):
            expressions.append(pl.col(name).is_finite().fill_null(False))
        else:
            expressions.append(pl.col(name).is_not_null())
    frame = frame.filter(pl.all_horizontal(expressions))
    if len(frame) < 5:
        raise ValueError("At least five complete observations are required for Bayesian optimization.")
    if float(frame[response].std(ddof=0) or 0.0) == 0:
        raise ValueError("The response column must vary.")
    return frame, specs


def _encode_frame(frame: pl.DataFrame, specs: Sequence[_FactorSpec]) -> np.ndarray:
    columns: list[np.ndarray] = []
    for spec in specs:
        if spec.kind == "continuous":
            values = frame[spec.name].cast(pl.Float64, strict=False).to_numpy()
            columns.append((values - float(spec.low)) / (float(spec.high) - float(spec.low)))
        else:
            labels = frame[spec.name].map_elements(_label, return_dtype=pl.Utf8)
            for level in spec.levels:
                columns.append((labels == level).cast(pl.Float64).to_numpy())
    return np.column_stack(columns)


def _encode_settings(settings: dict[str, Any], specs: Sequence[_FactorSpec]) -> np.ndarray:
    values: list[float] = []
    for spec in specs:
        if spec.kind == "continuous":
            low = float(spec.low)
            high = float(spec.high)
            values.append((float(settings[spec.name]) - low) / (high - low))
        else:
            label = _label(settings[spec.name])
            values.extend(1.0 if label == level else 0.0 for level in spec.levels)
    return np.asarray(values, dtype=float)


def _settings_from_vector(
    continuous: Sequence[_FactorSpec],
    categorical: Sequence[_FactorSpec],
    vector: Sequence[float],
    levels: dict[str, str],
) -> dict[str, Any]:
    settings: dict[str, Any] = {}
    for spec, value in zip(continuous, vector):
        low = float(spec.low)
        high = float(spec.high)
        settings[spec.name] = low + float(np.clip(value, 0.0, 1.0)) * (high - low)
    for spec in categorical:
        settings[spec.name] = levels[spec.name]
    return settings


def _categorical_combinations(
    specs: Sequence[_FactorSpec],
    maximum: int,
) -> list[dict[str, str]]:
    if not specs:
        return [{}]
    count = math.prod(len(spec.levels) for spec in specs)
    if count > maximum:
        raise ValueError(
            f"The selected categorical factors create {count} combinations, above the limit of {maximum}. "
            "Reduce the factors or raise the maximum in Advanced."
        )
    keys = [spec.name for spec in specs]
    return [dict(zip(keys, values)) for values in itertools.product(*(spec.levels for spec in specs))]


def _fit_surrogate(frame: pl.DataFrame, specs: Sequence[_FactorSpec], restarts: int, seed: int):
    x = _encode_frame(frame, specs)
    y = frame[frame.columns[0]].cast(pl.Float64, strict=False).to_numpy()
    dimensions = x.shape[1]
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.ones(dimensions), length_scale_bounds=(1e-3, 1e3), nu=2.5)
        + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-10, 1e0))
    )
    model = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=max(0, int(restarts)),
        random_state=int(seed),
        alpha=1e-10,
    )
    model.fit(x, y)
    return model, x, y


def _acquisition_values(
    model: GaussianProcessRegressor,
    x: np.ndarray,
    *,
    sign: float,
    y_center: float,
    y_scale: float,
    best_scaled: float,
    acquisition: str,
    xi: float,
    kappa: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean, standard_deviation = model.predict(np.atleast_2d(x), return_std=True)
    mean = np.asarray(mean, dtype=float).reshape(-1)
    standard_deviation = np.maximum(np.asarray(standard_deviation, dtype=float).reshape(-1) / y_scale, 1e-12)
    signed_mean = sign * (mean - y_center) / y_scale
    improvement = signed_mean - best_scaled - xi
    z = improvement / standard_deviation
    expected_improvement = np.maximum(
        improvement * norm.cdf(z) + standard_deviation * norm.pdf(z),
        0.0,
    )
    probability_improvement = norm.cdf(z)
    upper_confidence = signed_mean + kappa * standard_deviation
    if acquisition == "expected_improvement":
        score = expected_improvement
    elif acquisition == "probability_improvement":
        score = probability_improvement
    else:
        score = upper_confidence
    return mean, standard_deviation * y_scale, expected_improvement, probability_improvement, score


def _candidate_distance(first: dict[str, Any], second: dict[str, Any], specs: Sequence[_FactorSpec]) -> float:
    total = 0.0
    for spec in specs:
        if spec.kind == "continuous":
            value = (float(first[spec.name]) - float(second[spec.name])) / (float(spec.high) - float(spec.low))
            total += value**2
        elif _label(first[spec.name]) != _label(second[spec.name]):
            total += 1.0
    return math.sqrt(total / max(1, len(specs)))


def _select_candidates(
    candidates: Sequence[dict[str, Any]],
    proposals: int,
    specs: Sequence[_FactorSpec],
) -> list[dict[str, Any]]:
    ordered = sorted(candidates, key=lambda item: item["score"], reverse=True)
    selected: list[dict[str, Any]] = []
    for candidate in ordered:
        if all(_candidate_distance(candidate["settings"], item["settings"], specs) >= 0.05 for item in selected):
            selected.append(candidate)
        if len(selected) >= proposals:
            return selected
    for candidate in ordered:
        if candidate in selected:
            continue
        selected.append(candidate)
        if len(selected) >= proposals:
            break
    return selected


def _surface_frame(
    model: GaussianProcessRegressor,
    specs: Sequence[_FactorSpec],
    base_settings: dict[str, Any],
    *,
    sign: float,
    y_center: float,
    y_scale: float,
    best_scaled: float,
    acquisition: str,
    xi: float,
    kappa: float,
    points: int = 25,
) -> pl.DataFrame | None:
    continuous = [spec for spec in specs if spec.kind == "continuous"]
    if len(continuous) < 2:
        return None
    first, second = continuous[:2]
    first_values = np.linspace(float(first.low), float(first.high), points)
    second_values = np.linspace(float(second.low), float(second.high), points)
    rows: list[dict[str, Any]] = []
    for first_value in first_values:
        for second_value in second_values:
            settings = dict(base_settings)
            settings[first.name] = float(first_value)
            settings[second.name] = float(second_value)
            encoded = _encode_settings(settings, specs)
            mean, standard_deviation, expected_improvement, probability_improvement, score = _acquisition_values(
                model,
                encoded,
                sign=sign,
                y_center=y_center,
                y_scale=y_scale,
                best_scaled=best_scaled,
                acquisition=acquisition,
                xi=xi,
                kappa=kappa,
            )
            rows.append(
                {
                    first.name: float(first_value),
                    second.name: float(second_value),
                    "Predicted": float(mean[0]),
                    "Predicted SD": float(standard_deviation[0]),
                    "Expected Improvement": float(expected_improvement[0] * y_scale),
                    "Probability Improvement": float(probability_improvement[0]),
                    "Acquisition": float(score[0]),
                }
            )
    return pl.DataFrame(rows)


def bayesian_optimize(
    df: pl.DataFrame,
    response: str,
    factors: Sequence[str],
    *,
    goal: str = "maximize",
    acquisition: str = "expected_improvement",
    proposals: int = 1,
    xi: float = 0.01,
    kappa: float = 2.0,
    factor_types: dict[str, str] | None = None,
    bounds: dict[str, Sequence[float]] | None = None,
    levels: dict[str, Sequence[Any]] | None = None,
    restarts: int = 5,
    max_categorical_combinations: int = 512,
    seed: int = 42,
) -> AnalysisResult:
    goal = _goal(goal)
    acquisition = _acquisition(acquisition)
    proposals = int(proposals)
    if proposals < 1:
        raise ValueError("At least one proposal is required.")
    if proposals > 20:
        raise ValueError("At most 20 proposals can be requested.")
    xi = float(xi)
    kappa = float(kappa)
    if not math.isfinite(xi) or xi < 0:
        raise ValueError("xi must be finite and non-negative.")
    if not math.isfinite(kappa) or kappa <= 0:
        raise ValueError("kappa must be finite and positive.")
    if int(restarts) < 0:
        raise ValueError("Restarts cannot be negative.")
    if int(max_categorical_combinations) < 1:
        raise ValueError("The categorical-combination limit must be positive.")

    frame, specs = _prepare(df, response, factors, factor_types, bounds, levels)
    continuous = [spec for spec in specs if spec.kind == "continuous"]
    categorical = [spec for spec in specs if spec.kind == "categorical"]
    combinations = _categorical_combinations(categorical, int(max_categorical_combinations))
    model, encoded, y = _fit_surrogate(frame, specs, int(restarts), int(seed))

    sign = 1.0 if goal == "maximize" else -1.0
    y_center = float(np.mean(y))
    y_scale = float(np.std(y, ddof=0)) or 1.0
    best_scaled = float(np.max(sign * (y - y_center) / y_scale))
    best_index = int(np.argmax(sign * (y - y_center) / y_scale))
    best_observed = float(y[best_index])

    def evaluate(settings: dict[str, Any]) -> dict[str, Any]:
        encoded_settings = _encode_settings(settings, specs)
        mean, standard_deviation, expected_improvement, probability_improvement, score = _acquisition_values(
            model,
            encoded_settings,
            sign=sign,
            y_center=y_center,
            y_scale=y_scale,
            best_scaled=best_scaled,
            acquisition=acquisition,
            xi=xi,
            kappa=kappa,
        )
        return {
            "settings": settings,
            "predicted": float(mean[0]),
            "predicted_sd": float(standard_deviation[0]),
            "expected_improvement": float(expected_improvement[0] * y_scale),
            "probability_improvement": float(probability_improvement[0]),
            "score": float(score[0]),
        }

    candidates: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(seed))
    random_count = max(8, min(64, 2048 // max(1, len(combinations))))
    for combination_index, combination in enumerate(combinations):
        if continuous:
            def objective(vector: np.ndarray, levels_for_combination=combination) -> float:
                settings = _settings_from_vector(continuous, categorical, vector, levels_for_combination)
                return -evaluate(settings)["score"]

            try:
                outcome = differential_evolution(
                    objective,
                    [(0.0, 1.0)] * len(continuous),
                    seed=int(seed) + combination_index,
                    maxiter=100,
                    popsize=8,
                    tol=1e-6,
                    polish=True,
                    workers=1,
                )
                candidates.append(
                    evaluate(_settings_from_vector(continuous, categorical, outcome.x, combination))
                )
            except Exception:
                pass
            for _ in range(random_count):
                vector = rng.random(len(continuous))
                candidates.append(evaluate(_settings_from_vector(continuous, categorical, vector, combination)))
        else:
            candidates.append(evaluate(dict(combination)))

    if not candidates:
        raise ValueError("Bayesian optimization could not generate any candidates.")
    selected = _select_candidates(candidates, proposals, specs)

    factor_names = [spec.name for spec in specs]
    best_settings = {
        spec.name: (
            float(frame[spec.name][best_index])
            if spec.kind == "continuous"
            else _label(frame[spec.name][best_index])
        )
        for spec in specs
    }
    observed_mean, observed_sd, _, _, _ = _acquisition_values(
        model,
        encoded,
        sign=sign,
        y_center=y_center,
        y_scale=y_scale,
        best_scaled=best_scaled,
        acquisition=acquisition,
        xi=xi,
        kappa=kappa,
    )
    observed_frame = frame.select([*factor_names, response])
    observed_frame = observed_frame.with_columns(
        [
            pl.Series("Predicted", observed_mean),
            pl.Series("Predicted SD", observed_sd),
        ]
    )
    observed_frame = observed_frame.with_columns(
        (pl.col(response).cast(pl.Float64, strict=False) - pl.col("Predicted")).alias("Residual")
    )
    observed_plot = observed_frame.rename({response: "Observed"})

    recommendation_rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(selected, start=1):
        row: dict[str, Any] = {"Run": index}
        for spec in specs:
            value = candidate["settings"][spec.name]
            row[spec.name] = float(value) if spec.kind == "continuous" else str(value)
        projected = sign * (candidate["predicted"] - best_observed)
        row["Predicted Response"] = candidate["predicted"]
        row["Predicted SD"] = candidate["predicted_sd"]
        row["Projected Improvement"] = projected
        row["Expected Improvement"] = candidate["expected_improvement"]
        row["Probability Improvement"] = candidate["probability_improvement"]
        row["Acquisition"] = candidate["score"]
        recommendation_rows.append(row)
    recommendation_frame = pl.DataFrame(recommendation_rows)

    best_row: dict[str, Any] = {"Response": response}
    for spec in specs:
        best_row[spec.name] = best_settings[spec.name]
    best_row["Observed Response"] = best_observed
    best_row["Predicted Response"] = float(observed_mean[best_index])
    best_row["Predicted SD"] = float(observed_sd[best_index])

    kernel = model.kernel_
    model_rows = [
        ("Observations", len(frame)),
        ("Factors", len(specs)),
        ("Continuous factors", len(continuous)),
        ("Categorical factors", len(categorical)),
        ("Goal", goal.title()),
        ("Acquisition", acquisition.replace("_", " ").title()),
        ("xi", xi),
        ("kappa", kappa),
        ("Kernel", str(kernel)),
        ("Log marginal likelihood", float(model.log_marginal_likelihood_value_)),
        ("Random seed", int(seed)),
    ]
    model_frame = pl.DataFrame(
        {
            "Metric": [row[0] for row in model_rows],
            "Value": pl.Series([row[1] for row in model_rows], dtype=pl.Object),
        }
    )

    result = AnalysisResult(
        title=f"Bayesian Optimization: {response}",
        analysis_type="bayesian_optimization",
        params={
            "response": response,
            "factors": factor_names,
            "factor_types": {spec.name: spec.kind for spec in specs},
            "bounds": {spec.name: [float(spec.low), float(spec.high)] for spec in continuous},
            "levels": {spec.name: list(spec.levels) for spec in categorical},
            "goal": goal,
            "acquisition": acquisition,
            "proposals": proposals,
            "xi": xi,
            "kappa": kappa,
            "restarts": int(restarts),
            "max_categorical_combinations": int(max_categorical_combinations),
            "seed": int(seed),
        },
    )
    if len(recommendation_frame) < int(proposals):
        result.notes = (
            f"Requested {int(proposals)} distinct proposed runs, but only "
            f"{len(recommendation_frame)} distinct settings were available."
        )
    result.add_table("Recommended Runs", recommendation_frame)
    result.add_table("Current Best", pl.DataFrame([best_row]))
    result.add_table("Surrogate Model", model_frame)
    result.add_table("Observed Data", observed_frame.head(200), include_in_report=False)
    result.add_plot(
        "actual_predicted",
        {"actual": "Observed", "predicted": "Predicted", "identity": True},
        title="Observed vs Predicted",
        data=observed_plot,
    )
    if len(recommendation_frame) > 1:
        result.add_plot(
            "bar",
            {"x": "Run", "y": "Predicted Response"},
            title="Recommended Runs",
            data=recommendation_frame,
        )
    surface = _surface_frame(
        model,
        specs,
        selected[0]["settings"],
        sign=sign,
        y_center=y_center,
        y_scale=y_scale,
        best_scaled=best_scaled,
        acquisition=acquisition,
        xi=xi,
        kappa=kappa,
    )
    if surface is not None:
        continuous_names = [spec.name for spec in continuous]
        result.add_plot(
            "contour",
            {"x": continuous_names[0], "y": continuous_names[1], "z": "Predicted"},
            title="Predicted Response Surface",
            data=surface,
        )
        result.add_plot(
            "contour",
            {"x": continuous_names[0], "y": continuous_names[1], "z": "Acquisition"},
            title="Acquisition Surface",
            data=surface,
        )
    result.add_model("gp", model)
    first = selected[0]
    result.summary = (
        f"Recommended next run predicts {first['predicted']:.6g} for {response} "
        f"with expected improvement {first['expected_improvement']:.6g} and "
        f"P(improvement) = {first['probability_improvement']:.3f}."
    )
    result.notes = (
        "Bayesian optimization uses a Gaussian-process surrogate and an acquisition function. "
        "Recommendations are restricted to the stated factor bounds and observed categorical levels. "
        "Add the new run to the table and re-run the analysis to update the recommendation. "
        "The surrogate is a local approximation and does not guarantee a global optimum."
    )
    return result
