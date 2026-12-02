from __future__ import annotations

import numpy as np
import polars as pl

from statstudio.plots.registry import build_figure
from statstudio.stats import custom_doe, doe, regression
from statstudio.stats.profiler import ProfilerFactor, ProfilerGoal, ProfilerSession
def _put(table, name, values):
    if name in table.columns:
        table.replace_column(name, values)
    else:
        table.add_column(name, values)


def _regression_frame() -> pl.DataFrame:
    rng = np.random.default_rng(19)
    n = 48
    frame = pl.DataFrame(
        {
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "group": np.tile(["A", "B", "C"], n // 3),
        }
    )
    frame["y"] = 2 + 1.4 * frame["x"] - 0.8 * frame["z"] + (frame["group"] == "B") * 1.5
    frame["y"] = frame["y"] + rng.normal(scale=0.15, size=n)
    return frame


def _profiler_grid(result) -> pl.DataFrame:
    return next(table.frame for table in result.tables if "Profiler" in table.title)


def test_regression_profiler_session_matches_static_grid():
    frame = _regression_frame()
    result = regression.prediction_profiler(
        frame,
        "y",
        ["x", "group"],
        model_type="Linear",
        points=5,
        interactions=True,
    )
    session = result.profiler_session
    assert session is not None
    snapshot = session.snapshot_frame()
    grid = _profiler_grid(result)
    assert list(snapshot["Factor"]) == list(grid["Factor"])
    assert np.allclose(snapshot["Predicted"], grid["Predicted"])
    assert session.factor("group").kind == "categorical"
    assert session.factor("group").levels == ["A", "B", "C"]


def test_regression_profiler_session_updates_predictions():
    frame = _regression_frame()
    result = regression.prediction_profiler(
        frame,
        "y",
        ["x", "group"],
        model_type="Linear",
        points=5,
        interactions=True,
    )
    session = result.profiler_session
    initial = session.current_prediction()
    assert session.set_value("x", 2.0)
    changed = session.current_prediction()
    assert changed != initial
    assert session.set_value("group", "B")
    assert session.factor("group").current == "B"
    assert session.snapshot_frame().loc[lambda data: data["Factor"] == "group", "Predicted"].notna().all()


def test_standard_doe_profiler_session_matches_static_grid():
    factors = [doe.Factor("A", 0, 10), doe.Factor("B", 0, 10)]
    table = doe.full_factorial(factors, replicates=2, randomize=False)
    _put(table, "Y", 3 + 2 * table.data["A"] - table.data["B"] + 0.1 * table.data["A"] * table.data["B"])
    result = doe.prediction_profiler(table, "Y", points=5)
    session = result.profiler_session
    assert session is not None
    snapshot = session.snapshot_frame()
    grid = _profiler_grid(result)
    assert np.allclose(snapshot["Predicted"], grid["Predicted"])
    initial = session.current_prediction()
    assert session.set_value("A", 10.0)
    assert session.current_prediction() != initial


def test_custom_doe_profiler_session_supports_categorical_factors():
    factors = [
        custom_doe.CustomFactor("A", role="continuous", low=0, high=10),
        custom_doe.CustomFactor("B", role="categorical", levels=["x", "y"]),
    ]
    spec = custom_doe.CustomDesignSpec(
        factors=factors,
        responses=[custom_doe.ResponseSpec("Y")],
        terms=["A", "B", "A*B"],
        runs=8,
        seed=3,
        starts=2,
    )
    table = custom_doe.build_custom_design(spec)
    _put(table, "Y", 2 + 3 * table.data["A"] + (table.data["B"] == "y").cast(pl.Int64) * 4)
    result = custom_doe.prediction_profiler(table, "Y", points=5)
    session = result.profiler_session
    assert session is not None
    snapshot = session.snapshot_frame()
    grid = _profiler_grid(result)
    assert np.allclose(snapshot["Predicted"], grid["Predicted"])
    factor = session.factor("B")
    assert factor.kind == "categorical"
    assert factor.levels == ["x", "y"]
    initial = session.current_prediction()
    assert session.set_value("B", "y")
    assert session.current_prediction() != initial
    assert snapshot["Categorical"].any()
    figure = build_figure(next(plot for plot in result.plots if plot.kind == "profiler"))
    assert [axis.get_title() for axis in figure.axes] == ["A", "B"]



def test_regression_profiler_globally_optimizes_response_goals():
    frame = _regression_frame()
    result = regression.prediction_profiler(
        frame,
        "y",
        ["x"],
        model_type="Linear",
        points=5,
    )
    session = result.profiler_session
    initial = session.current_prediction()

    maximum = session.optimize_response(ProfilerGoal("maximize"))
    assert maximum.prediction > initial
    assert session.current_prediction() == maximum.prediction

    session.reset()
    minimum = session.optimize_response(ProfilerGoal("minimize"))
    assert minimum.prediction < initial

    session.reset()
    low, high = session.prediction_bounds()
    target = low + (high - low) * 0.35
    targeted = session.optimize_response(ProfilerGoal("target", target=target))
    assert abs(targeted.prediction - target) < 1e-2


def test_global_optimization_varies_all_factors_and_finds_better_optimum():
    factors = [
        ProfilerFactor("x", "continuous", low=-2, high=2, current=0, initial=0),
        ProfilerFactor("y", "continuous", low=-2, high=2, current=0, initial=0),
    ]

    def predict(settings):
        x = float(settings["x"])
        y = float(settings["y"])
        global_peak = 10.0 - ((x - 1.4) ** 2 + (y - 1.4) ** 2)
        local_peak = 9.8 - 8.0 * ((x + 1.4) ** 2 + (y + 1.4) ** 2)
        return max(global_peak, local_peak)

    session = ProfilerSession("y", factors, predict)
    result = session.optimize_response(ProfilerGoal("maximize"), maxiter=80, popsize=10, seed=7)
    assert result.prediction > 9.5
    assert session.factor("x").current > 0.8
    assert session.factor("y").current > 0.8


def test_global_optimization_respects_locked_factors():
    frame = _regression_frame()
    result = regression.prediction_profiler(
        frame,
        "y",
        ["x", "z"],
        model_type="Linear",
        points=5,
    )
    session = result.profiler_session
    locked = session.factor("x")
    locked.locked = True
    before = locked.current
    other_before = session.factor("z").current
    session.optimize_response(ProfilerGoal("maximize"))
    assert locked.current == before
    assert session.factor("z").current != other_before


def test_response_optimization_within_range():
    factors = [
        ProfilerFactor("x", "continuous", low=0, high=10, current=0, initial=0),
    ]
    session = ProfilerSession("y", factors, lambda settings: float(settings["x"]))
    result = session.optimize_response(ProfilerGoal("within", low=4, high=6), maxiter=30)
    assert 4 <= result.prediction <= 6


def test_custom_profiler_uses_saved_goal_and_optimizes_categorical_level():
    factors = [
        custom_doe.CustomFactor("A", role="continuous", low=0, high=10),
        custom_doe.CustomFactor("B", role="categorical", levels=["x", "y"]),
    ]
    spec = custom_doe.CustomDesignSpec(
        factors=factors,
        responses=[
            custom_doe.ResponseSpec(
                "Y",
                goal="Match Target",
                lower=2,
                upper=36,
                target=34,
            )
        ],
        terms=["A", "B", "A*B"],
        runs=8,
        seed=3,
        starts=2,
    )
    table = custom_doe.build_custom_design(spec)
    _put(table, "Y", 2 + 3 * table.data["A"] + (table.data["B"] == "y").cast(pl.Int64) * 4)
    result = custom_doe.prediction_profiler(table, "Y", points=5)
    session = result.profiler_session
    assert session.response_goal is not None
    assert session.response_goal.goal == "target"
    assert session.response_goal.target == 34
    optimization = session.optimize_response()
    assert session.factor("B").current == "y"
    assert abs(optimization.prediction - 34) < 1e-2
