from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from statstudio.stats import descriptive, doe, hypothesis, power, predictive, quality, survival, timeseries


def test_anova_sample_size_reports_per_group():
    result = power.sample_size_anova(effect_size=0.25, groups=3, power=0.8)
    table = result.tables[0].frame
    per_group = int(table.loc[0, "N per Group"])
    total = int(table.loc[0, "Total N"])
    assert total == per_group * 3
    assert per_group < 60
    from statsmodels.stats.power import FTestAnovaPower

    assert FTestAnovaPower().power(effect_size=0.25, nobs=total, alpha=0.05, k_groups=3) >= 0.8


def test_stepwise_adds_strongest_predictor_first():
    from statstudio.stats import regression

    rng = np.random.default_rng(5)
    n = 80
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    frame = pl.DataFrame({"y": 5 * x + rng.normal(0, 0.1, n), "x": x, "z": z})
    result = regression.stepwise_regression(frame, "y", ["z", "x"])
    history = next(table.frame for table in result.tables if table.title == "Selection History")
    assert history.loc[0, "Added"] == "x"


def test_partial_eta_squared_uses_residual(sample_frame):
    result = hypothesis.two_way_anova(sample_frame, "x", "group", "flag")
    table = next(table.frame for table in result.tables if table.title == "ANOVA")
    residual_mask = table["Source"].astype(str).str.contains("(?i)Residual")
    residual_ss = float(table.loc[residual_mask, "sum_sq"].sum())
    effects = table.loc[~residual_mask]
    expected = effects["sum_sq"] / (effects["sum_sq"] + residual_ss)
    assert np.allclose(effects["Partial Eta Squared"], expected)
    assert table.loc[residual_mask, "Partial Eta Squared"].isna().all()


def test_manova_builds_structured_table(sample_frame):
    from statstudio.stats import multivariate

    result = multivariate.manova(sample_frame, ["x", "y", "z"], "group")
    table = next(table.frame for table in result.tables if table.title == "MANOVA Tests")
    assert {"Term", "Test"}.issubset(table.columns)
    assert len(table) > 1


def test_describe_single_observation_has_nan_spread():
    frame = pl.DataFrame({"x": [3.0]})
    result = descriptive.describe(frame, ["x"])
    row = result.tables[0].frame.iloc[0]
    assert row["Mean"] == 3.0
    assert np.isnan(row["Std Dev"]) and np.isnan(row["CI Low"]) and np.isnan(row["CI High"])


def test_spc_limits_for_larger_subgroups():
    rng = np.random.default_rng(1)
    frame = pl.DataFrame({"x": rng.normal(10, 1, 15 * 5), "sg": np.repeat(np.arange(5), 15)})
    s_table = quality.spc_chart(frame, "x", "xbar_s", "sg").tables[0].frame
    s_center = float(s_table.loc[0, "S Center"])
    assert np.isclose(float(s_table.loc[0, "S UCL"]), 1.572 * s_center)
    assert np.isclose(float(s_table.loc[0, "S LCL"]), 0.428 * s_center)
    r_table = quality.spc_chart(frame, "x", "xbar_r", "sg").tables[0].frame
    r_center = float(r_table.loc[0, "R Center"])
    assert np.isclose(float(r_table.loc[0, "R UCL"]), 1.653 * r_center)
    assert np.isclose(float(r_table.loc[0, "R LCL"]), 0.347 * r_center)


def test_imr_does_not_bridge_missing_values():
    frame = pl.DataFrame({"x": [1.0, np.nan, 3.0, 5.0]})
    table = quality.spc_chart(frame, "x", "imr").tables[0].frame
    assert np.isnan(float(table.loc[1, "Moving Range"]))
    assert np.isclose(float(table.loc[2, "Moving Range"]), 2.0)


def test_assign_blocks_balances_factors():
    design = doe.full_factorial([doe.Factor("A"), doe.Factor("B")], randomize=False)
    blocked = doe.assign_blocks(design, 2)
    for factor in ("A", "B"):
        counts = blocked.data.group_by([factor, "Block"]).len()
        assert counts.height == blocked.data[factor].n_unique() * blocked.data["Block"].n_unique()
        assert (counts["len"] > 0).all()


def test_analyze_design_rejects_saturated_model():
    design = doe.full_factorial([doe.Factor("A"), doe.Factor("B")], randomize=False)
    design.add_column("Response", [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        doe.analyze_design(design, "Response", order=2)


def test_survival_matches_numeric_event_codes():
    frame = pl.DataFrame({"t": [1, 2, 3, 4, 5, 6, 7, 8], "e": [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]})
    result = survival.kaplan_meier(frame, "t", "e", event_value=1)
    table = result.tables[0].frame
    assert int(table["Events"].sum()) == 5


def test_predictive_holdout_metrics():
    rng = np.random.default_rng(4)
    frame = pl.DataFrame({"x": rng.normal(size=100), "z": rng.normal(size=100)})
    frame["y"] = 2 * frame["x"] + rng.normal(size=100)
    result = predictive.cart(frame, "y", ["x", "z"], validation=20)
    metrics = result.tables[0].frame.set_index("Metric")["Value"]
    assert int(metrics["Test N"]) == 20
    assert "Test RMSE" in metrics
    no_split = predictive.cart(frame, "y", ["x"], validation=0)
    no_split_metrics = no_split.tables[0].frame.set_index("Metric")["Value"]
    assert "Test RMSE" not in no_split_metrics


def test_backtest_uses_configured_horizon():
    rng = np.random.default_rng(0)
    frame = pl.DataFrame({"v": np.cumsum(rng.normal(size=120)) + 100})
    result = timeseries.forecast(frame, "v", method="arima", horizon=12, backtest=3)
    table = next(table.frame for table in result.tables if table.title == "Backtest")
    assert table["Test N"].tolist() == [12, 12, 12]


def test_fractional_resolution_considers_generator_products():
    factors = [doe.Factor(name) for name in "ABCDEFG"]
    design = doe.fractional_factorial(factors, generators=[[0, 1, 2, 3, 4], [0, 1, 2, 3]], randomize=False)
    assert design.metadata["design"]["resolution"] == "III"
