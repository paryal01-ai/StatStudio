from __future__ import annotations

import numpy as np
import polars as pl
import pytest

pytest.importorskip("pymc")
pytest.importorskip("arviz")

from statstudio.plots.registry import build_figure
from statstudio.stats import bayesian


DRAWS = {"draws": 100, "tune": 100, "chains": 1, "target_accept": 0.9, "seed": 7}


def _grouped_frame(seed: int = 0, groups: int = 4, per_group: int = 12) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(groups):
        base = 10.0 + 3.0 * index
        for _ in range(per_group):
            x = rng.normal(0.0, 1.0)
            rows.append((f"G{index}", x, base + 2.0 * x + rng.normal(0.0, 0.5)))
    return pl.DataFrame(rows, schema=["group", "x", "y"], orient="row")


def test_bayesian_hierarchical_regression_recovers_group_means():
    frame = _grouped_frame()
    result = bayesian.bayesian_hierarchical_regression(frame, "y", ["x"], "group", **DRAWS)
    assert result.analysis_type == "bayesian_hierarchical_regression"
    assert "idata" in result.models
    titles = [table.title for table in result.tables]
    assert "Fixed Coefficients" in titles
    assert "Group Estimates" in titles
    assert "Variance Components" in titles
    assert {plot.kind for plot in result.plots} >= {
        "bayes_trace",
        "bayes_forest",
        "bayes_caterpillar",
        "bayes_posterior",
        "bayes_ppc",
    }
    for plot in result.plots:
        assert build_figure(plot).axes

    group_frame = next(table.frame for table in result.tables if table.title == "Group Estimates")
    expected = {f"G{index}": 10.0 + 3.0 * index for index in range(4)}
    for row in group_frame.iter_rows(named=True):
        assert row["Mean"] == pytest.approx(expected[row["Group"]], abs=3.0)
    assert group_frame["Group"].tolist() == ["G0", "G1", "G2", "G3"]

    variance = next(table.frame for table in result.tables if table.title == "Variance Components").set_index("Component")
    icc = float(variance.filter(pl.col("Component") == "Intraclass correlation")["Mean"][0])
    assert 0.0 < icc < 1.0
    assert icc > 0.5

    coefficients = next(table.frame for table in result.tables if table.title == "Fixed Coefficients")
    slope = coefficients.filter(pl.col("Term") == "x").row(0, named=True)
    assert slope["Mean"] == pytest.approx(2.0, abs=0.75)


def test_bayesian_hierarchical_regression_random_slope():
    frame = _grouped_frame(seed=3)
    result = bayesian.bayesian_hierarchical_regression(
        frame, "y", ["x"], "group", random_slope=True, **DRAWS
    )
    assert result.params["random_slope"] is True
    variance = next(table.frame for table in result.tables if table.title == "Variance Components")
    assert "Random-slope SD" in variance["Component"].tolist()
    assert "bayes_caterpillar" in {plot.kind for plot in result.plots}


def test_bayesian_hierarchical_regression_matches_direct_pymc():
    import pymc as pm

    frame = _grouped_frame(seed=11)
    result = bayesian.bayesian_hierarchical_regression(
        frame, "y", ["x"], "group", draws=200, tune=200, chains=1, seed=11
    )
    coefficients = next(table.frame for table in result.tables if table.title == "Fixed Coefficients")
    ours = float(coefficients.filter(pl.col("Term") == "x")["Mean"][0])

    levels = sorted(frame["group"].cast(pl.Utf8).unique().to_list())
    mapping = {level: index for index, level in enumerate(levels)}
    codes = np.array([mapping[value] for value in frame["group"].cast(pl.Utf8).to_list()])
    x = frame["x"].to_numpy(dtype=float)
    y = frame["y"].to_numpy(dtype=float)
    with pm.Model():
        alpha = pm.Normal("alpha", mu=float(y.mean()), sigma=float(y.std()))
        beta = pm.Normal("beta", mu=0.0, sigma=float(2.5 * x.std()))
        group_sd = pm.HalfNormal("group_sd", sigma=float(y.std()))
        sigma = pm.HalfNormal("sigma", sigma=float(y.std()))
        offsets = pm.Normal("offsets", mu=0.0, sigma=group_sd, shape=len(levels))
        mu = alpha + beta * x + offsets[codes]
        pm.Normal("y", mu=mu, sigma=sigma, observed=y)
        idata = pm.sample(
            200,
            tune=200,
            chains=1,
            target_accept=0.9,
            random_seed=11,
            progressbar=False,
        )
    direct = float(idata.posterior["beta"].values.mean())
    assert ours == pytest.approx(direct, abs=1.0)


def test_bayesian_hierarchical_regression_rejects_invalid_inputs():
    frame = _grouped_frame()
    with pytest.raises(ValueError, match="different from the response"):
        bayesian.bayesian_hierarchical_regression(frame, "y", ["x"], "y", **DRAWS)
    with pytest.raises(ValueError, match="at least one predictor"):
        bayesian.bayesian_hierarchical_regression(frame, "y", [], "group", **DRAWS)
    with pytest.raises(ValueError, match="at least two levels"):
        bayesian.bayesian_hierarchical_regression(frame.with_columns(pl.lit("A").alias("group")), "y", ["x"], "group", **DRAWS)

    thin = pl.concat(
        [frame.filter(frame["group"] == "G0").head(7), frame.filter(frame["group"] == "G1").head(1)]
    )
    with pytest.raises(ValueError, match="at least two complete observations"):
        bayesian.bayesian_hierarchical_regression(thin, "y", ["x"], "group", **DRAWS)

    with pytest.raises(ValueError, match="must vary"):
        bayesian.bayesian_hierarchical_regression(frame.assign(x=1.0), "y", ["x"], "group", **DRAWS)
