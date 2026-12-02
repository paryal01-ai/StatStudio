from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable

import numpy as np
import polars as pl
from scipy.optimize import differential_evolution


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _normalize_goal(value: Any) -> str:
    goal = str(value or "maximize").strip().lower()
    if goal in {"max", "maximum", "maximize"}:
        return "maximize"
    if goal in {"min", "minimum", "minimize"}:
        return "minimize"
    if goal in {"target", "nominal", "match target"}:
        return "target"
    if goal in {"within", "range", "within range"}:
        return "within"
    return "maximize"


@dataclass
class ProfilerGoal:
    goal: str = "maximize"
    low: float | None = None
    high: float | None = None
    target: float | None = None

    def __post_init__(self) -> None:
        self.goal = _normalize_goal(self.goal)
        self.low = _optional_float(self.low)
        self.high = _optional_float(self.high)
        self.target = _optional_float(self.target)


@dataclass
class ProfilerOptimization:
    prediction: float
    settings: dict[str, Any]


@dataclass
class ProfilerFactor:
    name: str
    kind: str = "continuous"
    low: float = 0.0
    high: float = 1.0
    levels: list[str] = field(default_factory=list)
    current: Any = None
    initial: Any = None
    locked: bool = False
    units: str = ""

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.kind = "categorical" if str(self.kind).lower().startswith("cat") else "continuous"
        self.units = str(self.units or "")
        if self.kind == "continuous":
            self.low = float(self.low)
            self.high = float(self.high)
            if self.high < self.low:
                self.low, self.high = self.high, self.low
            if self.current is None:
                self.current = self.low + (self.high - self.low) / 2.0
            if self.initial is None:
                self.initial = self.current
            self.current = self.clamp(self.current)
            self.initial = self.clamp(self.initial)
        else:
            self.levels = [str(level) for level in self.levels]
            if self.initial is None:
                self.initial = self.levels[0] if self.levels else ""
            self.initial = str(self.initial)
            if self.levels and self.initial not in self.levels:
                self.initial = self.levels[0]
            if self.current is None:
                self.current = self.initial
            self.current = str(self.current)
            if self.levels and self.current not in self.levels:
                self.current = self.initial

    def clamp(self, value: Any) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = self.low
        return float(min(self.high, max(self.low, number)))

    def coerce(self, value: Any) -> Any:
        if self.kind == "continuous":
            return self.clamp(value)
        text = str(value)
        if self.levels and text not in self.levels:
            return self.initial
        return text

    def level_index(self) -> int:
        try:
            return self.levels.index(str(self.current))
        except ValueError:
            return 0

    def display_value(self) -> str:
        if self.kind == "continuous":
            return f"{float(self.current):.6g}"
        return str(self.current)


@dataclass
class ProfilerSession:
    response: str
    factors: list[ProfilerFactor]
    predict: Callable[[dict[str, Any]], float]
    response_label: str = ""
    points: int = 9
    response_goal: ProfilerGoal | None = None

    def __post_init__(self) -> None:
        self.response = str(self.response)
        self.response_label = str(self.response_label or self.response)
        self.points = max(3, int(self.points))

    def factor(self, name: str) -> ProfilerFactor:
        for factor in self.factors:
            if factor.name == name:
                return factor
        raise KeyError(name)

    def settings(self) -> dict[str, Any]:
        return {factor.name: factor.current for factor in self.factors}

    def set_value(self, name: str, value: Any) -> bool:
        factor = self.factor(name)
        if factor.locked:
            return False
        coerced = factor.coerce(value)
        if coerced == factor.current:
            return False
        factor.current = coerced
        return True

    def reset(self) -> None:
        for factor in self.factors:
            factor.current = factor.initial

    def current_prediction(self) -> float:
        try:
            return float(self.predict(self.settings()))
        except Exception:
            return float("nan")

    def prediction_bounds(self, points: int | None = None) -> tuple[float, float]:
        values: list[float] = []
        for factor in self.factors:
            try:
                profile = self.profile(factor.name, points)
            except Exception:
                continue
            values.extend(float(value) for value in profile["y"] if np.isfinite(value))
        current = self.current_prediction()
        if np.isfinite(current):
            values.append(float(current))
        if not values:
            return 0.0, 1.0
        low = min(values)
        high = max(values)
        if high <= low:
            padding = max(abs(low) * 0.05, 1e-9)
            low -= padding
            high += padding
        return float(low), float(high)

    def resolved_goal(self, goal: ProfilerGoal | None = None) -> ProfilerGoal:
        selected = goal or self.response_goal or ProfilerGoal()
        if selected.goal == "within":
            low, high = self.prediction_bounds()
            if selected.low is not None:
                low = selected.low
            if selected.high is not None:
                high = selected.high
            if high <= low:
                padding = max(abs(low) * 0.05, 1e-9)
                low -= padding
                high += padding
            return ProfilerGoal("within", low, high, None)
        if selected.goal == "target":
            return ProfilerGoal("target", None, None, selected.target)
        return ProfilerGoal(selected.goal)

    def _response_objective(self, prediction: float, goal: ProfilerGoal) -> float:
        if not np.isfinite(prediction):
            return float("nan")
        if goal.goal == "maximize":
            return -float(prediction)
        if goal.goal == "minimize":
            return float(prediction)
        if goal.goal == "target" and goal.target is not None:
            return abs(float(prediction) - goal.target)
        if goal.goal == "within" and goal.low is not None and goal.high is not None:
            if goal.low <= prediction <= goal.high:
                return 0.0
            return min(abs(prediction - goal.low), abs(prediction - goal.high))
        return float("nan")

    def optimize_response(
        self,
        goal: ProfilerGoal | None = None,
        maxiter: int = 60,
        popsize: int = 8,
        seed: int = 42,
        max_categorical_combinations: int = 5000,
    ) -> ProfilerOptimization:
        selected = self.resolved_goal(goal)
        if selected.goal == "target" and selected.target is None:
            raise ValueError("A target value is required for a target goal.")
        active = [factor for factor in self.factors if not factor.locked]
        continuous = [
            factor
            for factor in active
            if factor.kind == "continuous" and factor.high > factor.low
        ]
        categorical = [
            factor
            for factor in active
            if factor.kind == "categorical" and factor.levels
        ]
        base = {factor.name: factor.current for factor in self.factors}
        combination_count = math.prod(len(factor.levels) for factor in categorical) if categorical else 1
        if combination_count > max(1, int(max_categorical_combinations)):
            raise ValueError(
                f"Too many categorical factor combinations ({combination_count}). "
                "Reduce categorical factors or increase the combination limit."
            )
        combinations = (
            list(product(*(tuple(factor.levels) for factor in categorical)))
            if categorical
            else [()]
        )
        best: tuple[float, float, dict[str, Any]] | None = None

        def consider(settings: dict[str, Any]) -> None:
            nonlocal best
            try:
                prediction = float(self.predict(settings))
            except Exception:
                return
            objective_value = self._response_objective(prediction, selected)
            if not np.isfinite(objective_value):
                return
            if best is None or objective_value < best[0]:
                best = (float(objective_value), prediction, dict(settings))

        for index, combination in enumerate(combinations):
            fixed_values = {
                factor.name: str(value)
                for factor, value in zip(categorical, combination)
            }
            baseline = dict(base)
            baseline.update(fixed_values)
            consider(baseline)

            def objective(values: np.ndarray) -> float:
                settings = dict(base)
                settings.update(fixed_values)
                for factor, value in zip(continuous, values):
                    settings[factor.name] = float(value)
                try:
                    prediction = float(self.predict(settings))
                except Exception:
                    return 1e12
                value = self._response_objective(prediction, selected)
                return 1e12 if not np.isfinite(value) else float(value)

            if not continuous:
                continue
            try:
                outcome = differential_evolution(
                    objective,
                    [(factor.low, factor.high) for factor in continuous],
                    seed=int(seed) + index,
                    maxiter=max(1, int(maxiter)),
                    popsize=max(1, int(popsize)),
                    tol=1e-6,
                    polish=True,
                    workers=1,
                )
            except Exception:
                continue
            if not np.isfinite(outcome.fun):
                continue
            settings = dict(base)
            settings.update(fixed_values)
            for factor, value in zip(continuous, outcome.x):
                settings[factor.name] = float(value)
            consider(settings)

        if best is None:
            raise ValueError("Global response optimization could not find valid settings.")
        _, prediction, settings = best
        for factor in self.factors:
            if factor.name in settings:
                factor.current = factor.coerce(settings[factor.name])
        self.response_goal = selected
        return ProfilerOptimization(prediction=float(prediction), settings=self.settings())

    def profile(self, name: str, points: int | None = None) -> dict[str, Any]:
        factor = self.factor(name)
        base = self.settings()
        count = max(3, int(points or self.points))
        if factor.kind == "continuous":
            grid = np.linspace(factor.low, factor.high, count) if factor.high != factor.low else np.array([factor.low])
            predicted = []
            for value in grid:
                settings = dict(base)
                settings[factor.name] = float(value)
                predicted.append(float(self.predict(settings)))
            return {
                "x": [float(value) for value in grid],
                "y": predicted,
                "labels": None,
                "current": float(factor.current),
            }
        levels = list(factor.levels)
        predicted = []
        for level in levels:
            settings = dict(base)
            settings[factor.name] = level
            predicted.append(float(self.predict(settings)))
        return {
            "x": list(range(len(levels))),
            "y": predicted,
            "labels": levels,
            "current": float(factor.level_index()),
        }

    def snapshot_frame(self, points: int | None = None) -> pl.DataFrame:
        rows: list[dict[str, Any]] = []
        for factor in self.factors:
            profile = self.profile(factor.name, points)
            labels = profile["labels"]
            for index, (level, predicted) in enumerate(zip(profile["x"], profile["y"])):
                if factor.kind == "categorical":
                    rows.append(
                        {
                            "Factor": factor.name,
                            "Level": float(index),
                            "Level Label": labels[index] if labels else "",
                            "Categorical": True,
                            "Predicted": predicted,
                        }
                    )
                else:
                    rows.append(
                        {
                            "Factor": factor.name,
                            "Level": float(level),
                            "Level Label": f"{float(level):.6g}",
                            "Categorical": False,
                            "Predicted": predicted,
                        }
                    )
        schema = {
            "Factor": pl.Utf8,
            "Level": pl.Float64,
            "Level Label": pl.Utf8,
            "Categorical": pl.Boolean,
            "Predicted": pl.Float64,
        }
        return pl.DataFrame(rows, schema=schema, orient="row")
