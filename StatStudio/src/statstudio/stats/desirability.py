from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import polars as pl
from scipy.optimize import minimize

from statstudio.stats.results import AnalysisResult


def desirability_score(value: float, low: float | None = None, high: float | None = None, target: float | None = None, weight: float = 1.0, goal: str = "maximize") -> float:
    weight = max(float(weight), 1e-9)
    goal = goal.lower()
    if goal in {"max", "maximize"}:
        if low is None or high is None:
            return float("nan")
        if value <= low:
            return 0.0
        if value >= high:
            return 1.0
        return float(((value - low) / (high - low)) ** weight)
    if goal in {"min", "minimize"}:
        if low is None or high is None:
            return float("nan")
        if value <= low:
            return 1.0
        if value >= high:
            return 0.0
        return float(((high - value) / (high - low)) ** weight)
    if goal in {"target", "nominal"}:
        if low is None or high is None or target is None:
            return float("nan")
        if value < low or value > high:
            return 0.0
        if value == target:
            return 1.0
        denominator = target - low if value < target else high - target
        if denominator <= 0:
            return 1.0
        return float((1 - abs(value - target) / denominator) ** weight)
    if goal in {"within", "range", "within range"}:
        if low is None or high is None:
            return float("nan")
        return 1.0 if low <= value <= high else 0.0
    raise ValueError(f"Unknown desirability goal: {goal}")


def overall_desirability(scores: Sequence[float], importance: Sequence[float] | None = None) -> float:
    raw_values = np.asarray(scores, dtype=float)
    raw_weights = np.asarray(importance, dtype=float) if importance is not None else np.ones(len(raw_values))
    if len(raw_weights) != len(raw_values):
        raw_weights = np.resize(raw_weights, len(raw_values))
    finite = np.isfinite(raw_values)
    values = raw_values[finite]
    weights = raw_weights[finite]
    positive = weights > 0
    values = values[positive]
    weights = weights[positive]
    if len(values) == 0:
        return float("nan")
    if np.any(values <= 0):
        return 0.0
    return float(np.exp(np.sum(weights * np.log(values)) / np.sum(weights)))


def multi_response_optimize(
    models: dict[str, Any],
    factors: Sequence[Any],
    goals: dict[str, dict[str, Any]],
    response: str = "Overall",
    starts: int = 20,
    seed: int = 42,
    order: int = 2,
) -> AnalysisResult:
    if not models or not factors:
        raise ValueError("At least one model and one factor are required.")
    rng = np.random.default_rng(seed)

    def settings_frame(values: Sequence[float]) -> pl.DataFrame:
        return pl.DataFrame([{factor.name: float(value) for factor, value in zip(factors, values)}])

    def desirability(values: Sequence[float]) -> tuple[float, dict[str, float], dict[str, float]]:
        encoded = settings_frame(values)
        scores = {}
        predictions = {}
        for model_name, model in models.items():
            goal = goals.get(model_name, {"goal": "maximize"})
            try:
                predicted = model.predict(encoded.to_dict(as_series=False))
            except Exception:
                predicted = model.predict(encoded.to_numpy())
            prediction = float(np.asarray(predicted).reshape(-1)[0])
            predictions[model_name] = prediction
            scores[model_name] = desirability_score(
                prediction,
                goal.get("low"),
                goal.get("high"),
                goal.get("target"),
                goal.get("weight", 1.0),
                goal.get("goal", "maximize"),
            )
        importance = [goals.get(name, {}).get("importance", 1.0) for name in scores]
        return overall_desirability(list(scores.values()), importance), scores, predictions

    def objective(values: np.ndarray) -> float:
        return -desirability(values)[0]

    starts_values = [np.zeros(len(factors))]
    starts_values.extend(rng.uniform(-1, 1, size=len(factors)) for _ in range(max(1, starts)))
    best = None
    for start in starts_values:
        try:
            outcome = minimize(objective, start, bounds=[(-1, 1)] * len(factors), method="L-BFGS-B")
        except Exception:
            continue
        if best is None or outcome.fun < best.fun:
            best = outcome
    if best is None:
        raise ValueError("Optimization failed.")
    score, individual, predictions = desirability(best.x)
    row: dict[str, Any] = {"Overall Desirability": score}
    for factor, value in zip(factors, best.x):
        row[f"{factor.name} (coded)"] = float(value)
        row[f"{factor.name} (actual)"] = factor.actual(float(value))
    for name, value in predictions.items():
        row[f"Predicted {name}"] = value
        row[f"Desirability {name}"] = individual.get(name)
    table = pl.DataFrame([row])
    result = AnalysisResult(
        title=f"Multi-Response Optimization: {response}",
        analysis_type="multi_response_optimization",
        params={"responses": list(models.keys()), "goals": goals, "starts": starts, "seed": seed, "order": int(order), "response": response},
    )
    result.add_table("Optimal Settings", table)
    detail = pl.DataFrame([{"Response": name, "Prediction": predictions[name], "Desirability": individual[name], "Importance": goals.get(name, {}).get("importance", 1.0)} for name in models])
    result.add_table("Response Desirability", detail)
    result.add_plot("bar", {"x": "Response", "y": "Desirability"}, title="Desirability by Response", data=detail)
    result.summary = f"Overall desirability = {score:.4f} across {len(models)} responses."
    return result
