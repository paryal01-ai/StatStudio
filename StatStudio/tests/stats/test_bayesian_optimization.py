from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from statstudio.plots.registry import build_figure
from statstudio.stats import bayesian_optimization


def _continuous_frame(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, 18)
    y = -((x - 2.5) ** 2) + rng.normal(0.0, 0.01, len(x))
    return pd.DataFrame({"x": x, "y": y})


def test_bayesian_optimization_continuous_maximize():
    frame = _continuous_frame()
    result = bayesian_optimization.bayesian_optimize(
        frame,
        "y",
        ["x"],
        goal="maximize",
        proposals=2,
        restarts=0,
        seed=42,
    )
    assert result.analysis_type == "bayesian_optimization"
    assert "gp" in result.models
    recommended = result.tables[0].frame
    assert len(recommended) == 2
    assert abs(float(recommended.iloc[0]["x"]) - 2.5) < 2.0
    assert recommended.iloc[0]["Expected Improvement"] >= 0
    assert 0 <= recommended.iloc[0]["Probability Improvement"] <= 1
    assert result.params["factors"] == ["x"]
    assert result.params["goal"] == "maximize"
    for plot in result.plots:
        assert build_figure(plot).axes


def test_bayesian_optimization_categorical_and_minimize():
    rng = np.random.default_rng(11)
    x = rng.uniform(0.0, 10.0, 24)
    category = rng.choice(["A", "B", "C"], len(x))
    y = ((x - 7.0) ** 2) - np.where(category == "B", 2.0, 0.0) + rng.normal(0.0, 0.01, len(x))
    frame = pd.DataFrame({"x": x, "category": category, "y": y})
    result = bayesian_optimization.bayesian_optimize(
        frame,
        "y",
        ["x", "category"],
        goal="minimize",
        factor_types={"x": "continuous", "category": "categorical"},
        restarts=0,
        seed=5,
    )
    recommended = result.tables[0].frame
    assert abs(float(recommended.iloc[0]["x"]) - 7.0) < 2.0
    assert recommended.iloc[0]["category"] == "B"
    assert recommended.iloc[0]["Projected Improvement"] >= -1e-6
    assert result.params["levels"]["category"] == ["A", "B", "C"]


def test_bayesian_optimization_is_reproducible():
    frame = _continuous_frame(seed=19)
    first = bayesian_optimization.bayesian_optimize(frame, "y", ["x"], restarts=0, seed=9)
    second = bayesian_optimization.bayesian_optimize(frame, "y", ["x"], restarts=0, seed=9)
    left = first.tables[0].frame.iloc[0]
    right = second.tables[0].frame.iloc[0]
    assert left["x"] == pytest.approx(right["x"])
    assert left["Predicted Response"] == pytest.approx(right["Predicted Response"])


def test_bayesian_optimization_validation():
    frame = _continuous_frame().head(4)
    with pytest.raises(ValueError, match="At least five"):
        bayesian_optimization.bayesian_optimize(frame, "y", ["x"])
    with pytest.raises(ValueError, match="lower < upper"):
        bayesian_optimization.bayesian_optimize(
            _continuous_frame(),
            "y",
            ["x"],
            bounds={"x": [1.0, 1.0]},
        )
    with pytest.raises(ValueError, match="combinations"):
        wide = pd.DataFrame(
            {
                "a": np.tile(np.arange(10), 10),
                "b": np.repeat(np.arange(10), 10),
                "y": np.arange(100, dtype=float),
            }
        )
        bayesian_optimization.bayesian_optimize(
            wide,
            "y",
            ["a", "b"],
            factor_types={"a": "categorical", "b": "categorical"},
            max_categorical_combinations=10,
        )


def test_bayesian_optimization_allows_search_bounds_inside_training_range():
    frame = _continuous_frame()
    result = bayesian_optimization.bayesian_optimize(
        frame,
        "y",
        ["x"],
        bounds={"x": [2.0, 3.0]},
        restarts=0,
        seed=43,
    )
    recommended = result.tables[0].frame.iloc[0]
    assert 2.0 <= float(recommended["x"]) <= 3.0
    assert result.params["bounds"]["x"] == [2.0, 3.0]


def test_bayesian_optimization_explicit_levels_filter_training_rows():
    rng = np.random.default_rng(21)
    frame = pd.DataFrame(
        {
            "category": rng.choice(["A", "B", "C"], 18),
            "y": rng.normal(size=18),
        }
    )
    result = bayesian_optimization.bayesian_optimize(
        frame,
        "y",
        ["category"],
        factor_types={"category": "categorical"},
        levels={"category": ["A", "B"]},
        restarts=0,
        seed=3,
    )
    assert result.params["levels"]["category"] == ["A", "B"]
    assert set(result.tables[0].frame["category"]).issubset({"A", "B"})
