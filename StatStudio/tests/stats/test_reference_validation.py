from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from statstudio.stats import doe, optimal_doe, regression, survival, timeseries


def _metric(result, name):
    for table in result.tables:
        if "Metric" in table.frame.columns and name in table.frame["Metric"].tolist():
            row = table.frame.loc[table.frame["Metric"] == name].iloc[0]
            return row["Value"]
    raise AssertionError(name)


def test_exponential_aft_reference_scale_matches_mle():
    rng = np.random.default_rng(11)
    values = rng.exponential(scale=5.0, size=5000)
    frame = pl.DataFrame({"duration": values, "event": 1})
    result = survival.weibull_aft(frame, "duration", "event", distribution="exponential")
    observed = float(_metric(result, "Scale (reference)"))
    expected = float(values.mean())
    assert observed == pytest.approx(expected, rel=0.02)
    life = result.tables[-1].frame.iloc[0]
    assert float(life["Mean Life"]) == pytest.approx(expected, rel=0.03)


def test_fractional_catalog_resolution_and_orthogonality():
    factors = [doe.Factor(name) for name in "ABCDEFGH"[:8]]
    design = doe.fractional_factorial(factors, resolution="V", randomize=False)
    assert design.metadata["design"]["resolution"] == "V"
    assert len(design) == 64
    matrix = design.data[[factor.name for factor in factors]].to_numpy(dtype=float)
    coded = (matrix - matrix.mean(axis=0)) / ((matrix.max(axis=0) - matrix.min(axis=0)) / 2)
    gram = np.column_stack([np.ones(len(coded)), coded]).T @ np.column_stack([np.ones(len(coded)), coded])
    assert np.allclose(gram, np.diag(np.diag(gram)), atol=1e-8)


def test_impossible_fractional_resolution_raises():
    factors = [doe.Factor(name) for name in "ABC"]
    with pytest.raises(ValueError):
        doe.fractional_factorial(factors, resolution="IV")


def test_optimal_doe_honors_criterion_and_full_rank():
    factors = [doe.Factor("A"), doe.Factor("B")]
    designs = {}
    for criterion in ("D", "A", "I"):
        table = optimal_doe.optimal_design(factors, runs=6, criterion=criterion, starts=8, seed=7)
        info = table.metadata["design"]
        assert info["criterion"] == criterion
        assert info["rank"] == 4
        assert len(table) == 6
        designs[criterion] = info
    assert designs["D"]["d_efficiency"] > 0
    assert designs["A"]["a_criterion"] > 0
    assert designs["I"]["i_criterion"] > 0


def test_mixed_model_reports_icc_and_blups():
    rng = np.random.default_rng(5)
    rows = []
    for group in range(20):
        effect = rng.normal(0, 2)
        for _ in range(8):
            x = rng.normal()
            rows.append({"group": f"g{group}", "x": x, "y": 1 + 0.5 * x + effect + rng.normal(0, 0.5)})
    result = regression.mixed_model(pl.DataFrame(rows), "y", ["x"], "group")
    assert any(table.title == "Variance Components" for table in result.tables)
    assert any(table.title == "Random Effects BLUPs" for table in result.tables)
    assert "Wald z" in result.notes


def test_forecast_intervals_widen_for_naive_and_are_constant_for_mean():
    rng = np.random.default_rng(9)
    frame = pl.DataFrame({"v": rng.normal(size=200)})
    naive = timeseries.forecast(frame, "v", method="naive", horizon=6)
    mean = timeseries.forecast(frame, "v", method="mean", horizon=6)
    naive_table = next(table.frame for table in naive.tables if table.title == "Forecast")
    mean_table = next(table.frame for table in mean.tables if table.title == "Forecast")
    naive_widths = (naive_table["Upper"] - naive_table["Lower"]).to_numpy()
    mean_widths = (mean_table["Upper"] - mean_table["Lower"]).to_numpy()
    assert np.all(np.diff(naive_widths) > 0)
    assert np.allclose(mean_widths, mean_widths[0])


def test_mean_forecast_interval_uses_t_quantile():
    from scipy import stats

    rng = np.random.default_rng(12)
    values = rng.normal(size=25)
    frame = pl.DataFrame({"v": values})
    result = timeseries.forecast(frame, "v", method="mean", horizon=3, level=95)
    table = next(table.frame for table in result.tables if table.title == "Forecast")
    n = len(values)
    expected_half = stats.t.ppf(0.975, n - 1) * float(np.std(values, ddof=1)) * np.sqrt(1 + 1 / n)
    observed_half = (table["Upper"] - table["Lower"]).to_numpy() / 2
    assert np.allclose(observed_half, expected_half)


def test_drift_forecast_interval_uses_estimated_drift_variance():
    from scipy import stats

    rng = np.random.default_rng(14)
    values = np.cumsum(rng.normal(loc=0.5, size=30))
    frame = pl.DataFrame({"v": values})
    result = timeseries.forecast(frame, "v", method="drift", horizon=5, level=95)
    table = next(table.frame for table in result.tables if table.title == "Forecast")
    steps = np.arange(1, 6, dtype=float)
    critical = stats.t.ppf(0.975, len(values) - 2)
    residual_sd = float(np.diff(values).std(ddof=1))
    expected_half = critical * residual_sd * np.sqrt(steps * (1 + steps / (len(values) - 1)))
    observed_half = (table["Upper"] - table["Lower"]).to_numpy() / 2
    assert np.allclose(observed_half, expected_half)


def test_auto_backtest_uses_requested_auto_method(monkeypatch):
    rng = np.random.default_rng(13)
    frame = pl.DataFrame({"v": np.cumsum(rng.normal(size=30)) + 50})
    calls = []

    def fake_backtest(series, method, *args, **kwargs):
        calls.append(method)
        return [{"Window": 1, "RMSE": 1.0}]

    monkeypatch.setattr(timeseries, "_backtest", fake_backtest)
    result = timeseries.forecast(frame, "v", method="auto", horizon=3, backtest=2)
    table = next(table.frame for table in result.tables if table.title == "Backtest")
    assert calls == ["auto"]
    assert not table.empty


def test_optimal_design_allows_replicated_runs():
    table = optimal_doe.optimal_design([doe.Factor("A")], runs=4, criterion="D", seed=3)
    assert len(table.data) == 4
    assert table.data["A"].is_duplicated().any()
    assert table.metadata["design"]["rank"] == 2
    assert table.metadata["design"]["replicate"] == 2


def test_small_optimal_design_uses_exact_search():
    factors = [doe.Factor("A"), doe.Factor("B")]
    table = optimal_doe.optimal_design(factors, runs=4, criterion="D", seed=3)
    info = table.metadata["design"]
    assert info["search"] == "exact"
    assert info["rank"] == 4
    assert len(np.unique(table.data[["A", "B"]].to_numpy(), axis=0)) == 4
