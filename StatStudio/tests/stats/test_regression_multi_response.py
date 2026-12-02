from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from statstudio.core import scripting
from statstudio.stats import regression


@pytest.fixture
def response_frame() -> pl.DataFrame:
    rng = np.random.default_rng(23)
    n = 60
    frame = pl.DataFrame(
        {
            "x": rng.normal(10, 2, n),
            "z": rng.normal(size=n),
            "group": np.tile(["A", "B", "C"], n // 3),
            "subject": np.repeat(np.arange(20), 3),
        }
    )
    c = (pl.col("group") == "C").cast(pl.Float64)
    a = (pl.col("group") == "A").cast(pl.Float64)
    frame = frame.with_columns(
        (2.0 * pl.col("x") + c * 4.0 + pl.Series(rng.normal(scale=0.1, size=n))).alias("y1"),
        (30.0 - pl.col("x") + a * 2.0 + pl.Series(rng.normal(scale=0.1, size=n))).alias("y2"),
        (
            pl.Series(rng.random(n))
            < 1.0 / (1.0 + (-(0.4 * (pl.col("x") - 10.0) + c)).exp())
        ).cast(pl.Int64).alias("binary1"),
        (
            pl.Series(rng.random(n))
            < 1.0 / (1.0 + (-(-0.3 * (pl.col("x") - 10.0) + a)).exp())
        ).cast(pl.Int64).alias("binary2"),
        pl.Series(rng.poisson(np.exp(0.5 + 0.05 * frame["x"].to_numpy()))).alias("count1"),
        pl.Series(rng.poisson(np.exp(0.8 + 0.03 * frame["x"].to_numpy()))).alias("count2"),
    )
    return frame


def _goals(frame: pl.DataFrame, responses: list[str], goal: str = "maximize") -> dict:
    result = {}
    for response in responses:
        values = frame[response]
        result[response] = {
            "goal": goal,
            "low": float(values.min()),
            "high": float(values.max()),
            "target": float(values.median()),
            "weight": 1.0,
            "importance": 1.0,
        }
    return result


def test_linear_multi_response_optimization_and_replay(response_frame):
    result = regression.multi_response_optimize(
        response_frame,
        ["y1", "y2"],
        ["x", "group"],
        goals=_goals(response_frame, ["y1", "y2"]),
        starts=6,
        seed=3,
    )
    assert result.analysis_type == "regression_multi_response_optimization"
    settings = next(table.frame for table in result.tables if table.title == "Optimal Settings").iloc[0]
    assert 0 <= settings["Overall Desirability"] <= 1
    assert response_frame["x"].min() <= settings["x"] <= response_frame["x"].max()
    assert settings["group"] in set(response_frame["group"])
    assert np.isfinite(settings["Predicted y1"])
    assert np.isfinite(settings["Predicted y2"])
    detail = next(table.frame for table in result.tables if table.title == "Response Desirability")
    assert list(detail["Response"]) == ["y1", "y2"]
    assert detail["Desirability"].notna().all()
    assert any(table.title == "Response Models" for table in result.tables)
    code = scripting.analysis_code(result, "table")
    assert "stats.regression.multi_response_optimize" in code
    assert "formula=" not in code


def test_categorical_predictors_are_enumerated(response_frame):
    frame = response_frame.copy()
    frame = frame.with_columns(frame["group"].replace_strict({"A": 1.0, "B": 2.0, "C": 3.0}).alias("y1"))
    frame = frame.with_columns(frame["group"].replace_strict({"A": 3.0, "B": 2.0, "C": 1.0}).alias("y2"))
    result = regression.multi_response_optimize(
        frame,
        ["y1", "y2"],
        ["group"],
        goals={
            "y1": {"goal": "maximize", "low": 1.0, "high": 3.0},
            "y2": {"goal": "minimize", "low": 1.0, "high": 3.0},
        },
        starts=2,
    )
    settings = next(table.frame for table in result.tables if table.title == "Optimal Settings").iloc[0]
    assert settings["group"] == "C"
    assert settings["Predicted y1"] == pytest.approx(3.0)
    assert settings["Predicted y2"] == pytest.approx(1.0)


def test_none_goal_is_reported_without_affecting_desirability(response_frame):
    goals = _goals(response_frame, ["y1", "y2"])
    goals["y2"]["goal"] = "none"
    result = regression.multi_response_optimize(
        response_frame,
        ["y1", "y2"],
        ["x"],
        goals=goals,
        starts=3,
    )
    detail = next(table.frame for table in result.tables if table.title == "Response Desirability").set_index("Response")
    assert detail.loc["y2", "Goal"] == "None"
    assert np.isnan(detail.loc["y2", "Desirability"])
    assert np.isfinite(detail.loc["y2", "Prediction"])


def test_too_many_categorical_combinations_are_rejected(response_frame):
    frame = response_frame.copy()
    frame["c1"] = np.tile(["a", "b", "c"], 20)
    frame["c2"] = np.tile(["x", "y", "z"], 20)
    with pytest.raises(ValueError, match="Too many categorical"):
        regression.multi_response_optimize(
            frame,
            ["y1", "y2"],
            ["c1", "c2"],
            goals=_goals(frame, ["y1", "y2"]),
            starts=2,
            max_categorical_combinations=4,
        )


@pytest.mark.parametrize(
    ("responses", "predictors", "model_type", "options"),
    [
        (["binary1", "binary2"], ["x", "group"], "Logistic", {}),
        (["count1", "count2"], ["x", "group"], "GLM", {"family": "poisson"}),
        (["y1", "y2"], ["x"], "Polynomial", {"degree": 2}),
        (["y1", "y2"], ["x", "group"], "Mixed", {"group": "subject"}),
        (["y1", "y2"], ["x", "group"], "GEE", {"group": "subject"}),
        (["y1", "y2"], ["x", "z", "group"], "Stepwise", {}),
    ],
)
def test_regression_model_types_optimize(response_frame, responses, predictors, model_type, options):
    result = regression.multi_response_optimize(
        response_frame,
        responses,
        predictors,
        model_type=model_type,
        goals=_goals(response_frame, responses),
        starts=2,
        seed=5,
        **options,
    )
    settings = next(table.frame for table in result.tables if table.title == "Optimal Settings").iloc[0]
    assert 0 <= settings["Overall Desirability"] <= 1
    assert len(result.models["regression_models"]) == 2
