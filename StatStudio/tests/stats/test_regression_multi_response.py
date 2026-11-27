from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from statstudio.core import scripting
from statstudio.stats import regression


@pytest.fixture
def response_frame() -> pd.DataFrame:
    rng = np.random.default_rng(23)
    n = 60
    frame = pd.DataFrame(
        {
            "x": rng.normal(10, 2, n),
            "z": rng.normal(size=n),
            "group": np.tile(["A", "B", "C"], n // 3),
            "subject": np.repeat(np.arange(20), 3),
        }
    )
    frame["y1"] = 2.0 * frame["x"] + (frame["group"] == "C") * 4.0 + rng.normal(scale=0.1, size=n)
    frame["y2"] = 30.0 - frame["x"] + (frame["group"] == "A") * 2.0 + rng.normal(scale=0.1, size=n)
    frame["binary1"] = (
        rng.random(n) < 1 / (1 + np.exp(-(0.4 * (frame["x"] - 10) + (frame["group"] == "C"))))
    ).astype(int)
    frame["binary2"] = (
        rng.random(n) < 1 / (1 + np.exp(-(-0.3 * (frame["x"] - 10) + (frame["group"] == "A"))))
    ).astype(int)
    frame["count1"] = rng.poisson(np.exp(0.5 + 0.05 * frame["x"]))
    frame["count2"] = rng.poisson(np.exp(0.8 + 0.03 * frame["x"]))
    return frame


def _goals(frame: pd.DataFrame, responses: list[str], goal: str = "maximize") -> dict:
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
    frame["y1"] = frame["group"].map({"A": 1.0, "B": 2.0, "C": 3.0})
    frame["y2"] = frame["group"].map({"A": 3.0, "B": 2.0, "C": 1.0})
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
