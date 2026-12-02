from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from statstudio.core import scripting
from statstudio.plots.registry import build_figure
from statstudio.stats import regression


@pytest.fixture
def profile_frame() -> pl.DataFrame:
    rng = np.random.default_rng(11)
    n = 72
    frame = pl.DataFrame(
        {
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "group": np.tile(["A", "B", "C"], n // 3),
            "subject": np.repeat(np.arange(24), 3),
        }
    )
    b = (pl.col("group") == "B").cast(pl.Float64)
    frame = frame.with_columns(
        (
            1.5 + 2.0 * pl.col("x") - 0.7 * pl.col("z") + b * 1.8
            + pl.Series(rng.normal(scale=0.2, size=n))
        ).alias("y"),
        (
            pl.Series(rng.random(n))
            < 1.0 / (1.0 + (-(0.3 + 0.8 * pl.col("x"))).exp())
        ).cast(pl.Int64).alias("binary"),
        pl.Series(rng.poisson(np.exp(0.4 + 0.3 * frame["x"].to_numpy()))).alias("count"),
    )
    return frame


def profiler_grid(result):
    return next(table.frame for table in result.tables if table.title == "Profiler Grid")


def profiler_plot(result):
    return next(plot for plot in result.plots if plot.kind == "profiler")


def test_linear_regression_embeds_numeric_and_categorical_profiler(profile_frame):
    result = regression.linear_regression(profile_frame, "y", ["x", "group"], interactions=True)
    assert isinstance(result.models["regression"], regression.FittedRegression)
    grid = profiler_grid(result)
    assert set(grid["Factor"]) == {"x", "group"}
    assert grid["Predicted"].notna().all()
    assert bool(grid.loc[grid["Factor"] == "group", "Categorical"].iloc[0])


def test_standalone_profiler_result_and_replay(profile_frame):
    result = regression.prediction_profiler(
        profile_frame,
        "y",
        ["x", "group"],
        model_type="Linear",
        points=5,
        interactions=True,
    )
    assert result.analysis_type == "regression_prediction_profiler"
    assert result.params["points"] == 5
    assert len(profiler_grid(result)) == 5 + 3
    code = scripting.analysis_code(result, "table")
    assert "stats.regression.prediction_profiler" in code
    assert "formula=" not in code


def test_logistic_profiler_predicts_probabilities(profile_frame):
    result = regression.logistic_regression(profile_frame, "binary", ["x", "group"], interactions=True)
    values = profiler_grid(result)["Predicted"]
    assert values.notna().all()
    assert values.is_between(0, 1).all()


def test_glm_and_polynomial_profilers(profile_frame):
    glm = regression.glm_regression(profile_frame, "count", ["x", "group"], "poisson")
    assert profiler_grid(glm)["Predicted"].notna().all()
    polynomial = regression.polynomial_regression(profile_frame, "y", "x", degree=2)
    assert set(profiler_grid(polynomial)["Factor"]) == {"x"}


def test_mixed_gee_and_stepwise_profilers(profile_frame):
    mixed = regression.mixed_model(profile_frame, "y", ["x", "group"], "subject")
    assert profiler_grid(mixed)["Predicted"].notna().all()
    gee = regression.gee_regression(profile_frame, "y", ["x", "group"], "subject")
    assert profiler_grid(gee)["Predicted"].notna().all()
    stepwise = regression.stepwise_regression(profile_frame, "y", ["x", "z", "group"])
    fitted = stepwise.models["regression"]
    assert fitted.kind == "stepwise"
    assert set(fitted.predictors).issubset({"x", "z", "group"})


def test_profiler_plot_handles_categorical_levels(profile_frame):
    result = regression.linear_regression(profile_frame, "y", ["group"])
    figure = build_figure(profiler_plot(result))
    labels = [label.get_text() for label in figure.axes[0].get_xticklabels()]
    assert labels == ["A", "B", "C"]
