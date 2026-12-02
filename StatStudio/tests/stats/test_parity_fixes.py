from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import statsmodels.formula.api as smf
from scipy import stats

from statstudio.stats import descriptive, distributions, doe, multivariate, predictive, quality, regression, timeseries

ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / "validation" / "parity" / "data" / "master.csv"


def _table(result, title):
    return next(table.frame for table in result.tables if table.title == title)


def _metric(frame, name):
    return float(frame.loc[frame["Metric"].astype(str) == name, "Value"].iloc[0])


def _components(result):
    return _table(result, "Variance Components").set_index("Component")


def test_population_skewness_and_kurtosis():
    values = pl.Series([1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0])
    frame = pl.DataFrame({"x": values})
    standardised = (values - values.mean()) / values.std(ddof=1)
    expected_skewness = float((standardised**3).mean())
    expected_kurtosis = float((standardised**4).mean() - 3.0)
    described = descriptive.describe(frame, ["x"]).tables[0].frame.iloc[0]
    summarised = distributions.distribution_summary(frame, ["x"]).tables[0].frame.iloc[0]
    assert described["Skewness"] == pytest.approx(expected_skewness)
    assert described["Kurtosis"] == pytest.approx(expected_kurtosis)
    assert summarised["Skewness"] == pytest.approx(expected_skewness)
    assert summarised["Kurtosis"] == pytest.approx(expected_kurtosis)


def test_capability_sigma_level_is_z_bench(sample_frame):
    result = quality.capability(sample_frame, "y", lsl=20, usl=60, sigma_method="overall")
    row = result.tables[0].frame.iloc[0]
    expected = stats.norm.ppf(1 - float(row["PPM Total"]) / 1e6)
    assert row["Sigma Level"] == pytest.approx(expected)


def test_pca_eigenvalues_use_population_normalisation():
    rng = np.random.default_rng(17)
    frame = pl.DataFrame(rng.normal(size=(120, 4)), schema=["a", "b", "c", "d"], orient="row")
    result = multivariate.pca(frame, ["a", "b", "c", "d"], n_components=4, standardize=True)
    eigenvalues = result.tables[0].frame["Eigenvalue"]
    assert float(eigenvalues.sum()) == pytest.approx(4.0)


def test_ols_information_criteria_match_statsmodels():
    frame = pl.DataFrame(
        {
            "x": np.arange(1, 31, dtype=float),
            "y": 4.0 + 1.5 * np.arange(1, 31, dtype=float) + np.sin(np.arange(1, 31)),
        }
    )
    result = regression.linear_regression(frame, "y", ["x"])
    metrics = _table(result, "Model Metrics")
    model = smf.ols("y ~ x", data=frame).fit()
    parameters = len(model.params)
    expected_aicc = model.aic + 2 * parameters * (parameters + 1) / (model.nobs - parameters - 1)
    assert _metric(metrics, "AIC") == pytest.approx(model.aic)
    assert _metric(metrics, "BIC") == pytest.approx(model.bic)
    assert _metric(metrics, "AICc") == pytest.approx(expected_aicc)


def test_doe_d_efficiency_uses_percentage_scale():
    factors = [doe.Factor(name) for name in ["A", "B", "C"]]
    design = doe.full_factorial(factors, randomize=False)
    diagnostics = doe.design_diagnostics(design)
    assert _metric(diagnostics.tables[0].frame, "D-efficiency") == pytest.approx(100.0)


def test_forecast_ets_method_returns_forecast():
    frame = pl.DataFrame(
        {
            "v": 100 + 0.4 * np.arange(72) + 5 * np.sin(2 * np.pi * np.arange(72) / 12) + np.random.default_rng(3).normal(0, 0.5, 72)
        }
    )
    result = timeseries.forecast(frame, "v", method="ets", period=12, horizon=6)
    assert len(_table(result, "Forecast")) == 6


def test_classical_decomposition_uses_centered_moving_average():
    index = np.arange(120)
    frame = pl.DataFrame({"v": 100 + 0.3 * index + 4 * np.sin(2 * np.pi * index / 12)})
    result = timeseries.decomposition(frame, "v", period=12)
    table = result.tables[0].frame
    assert table["Trend"].isna().sum() == 12
    assert float(np.nanmean(table["Seasonal"])) == pytest.approx(0.0, abs=1e-10)


def test_neural_network_standardises_and_fits_regression():
    rng = np.random.default_rng(13)
    x = np.linspace(-2, 2, 120)
    frame = pl.DataFrame({"x": x, "y": 5 + 3 * x + rng.normal(0, 0.1, len(x))})
    result = predictive.neural_network(
        frame,
        "y",
        ["x"],
        criterion="regression",
        hidden=5,
        decay=0.01,
        max_iter=200,
        validation=0,
        seed=12345,
    )
    assert _metric(_table(result, "Model Summary"), "Train R-squared") > 0.8


@pytest.mark.skipif(not MASTER.exists(), reason="parity dataset is unavailable")
def test_mixed_model_matches_reference():
    frame = pl.read_csv(MASTER)
    result = regression.mixed_model(frame, "y", ["x1", "group"], "part")
    effects = _table(result, "Fixed Effects").set_index("Term")
    random = _table(result, "Random Effects").set_index("Effect")
    metrics = _table(result, "Model Metrics")
    assert effects.loc["Intercept", "Estimate"] == pytest.approx(0.62946838513, rel=1e-6)
    assert effects.loc["x1", "Estimate"] == pytest.approx(0.77506474733, rel=1e-6)
    assert random.loc["Group", "Variance"] == pytest.approx(0.72898050944, rel=1e-6)
    assert random.loc["Residual", "Variance"] == pytest.approx(18.3269239821, rel=1e-6)
    assert _metric(metrics, "Log likelihood") == pytest.approx(-346.366698081, rel=1e-6)
    assert _metric(metrics, "Converged") == 1


@pytest.mark.skipif(not MASTER.exists(), reason="parity dataset is unavailable")
def test_nested_gage_rr_matches_reference():
    frame = pl.read_csv(MASTER)
    result = quality.gage_rr(frame, "measure", "nesting", "operator", design="nested")
    components = _components(result)
    assert components.loc["Repeatability", "Variance"] == pytest.approx(1.03487586479, rel=1e-6)
    assert components.loc["Operator", "Variance"] == pytest.approx(0.93769481984, rel=1e-6)
    assert components.loc["Part (Operator)", "Variance"] == pytest.approx(5.52066030460, rel=1e-6)
    summary = _table(result, "Gage R&R Summary").iloc[0]
    assert summary["Gage R&R %Study Var"] == pytest.approx(51.3076031598, rel=1e-6)
    assert summary["ndc"] == 2


@pytest.mark.skipif(not MASTER.exists(), reason="parity dataset is unavailable")
def test_expanded_gage_rr_matches_reference():
    frame = pl.read_csv(MASTER)
    result = quality.gage_rr(frame, "measure", "part", "operator", design="expanded", batch="batch")
    components = _components(result)
    assert components.loc["Repeatability", "Variance"] == pytest.approx(1.03487586479, rel=1e-6)
    assert components.loc["Part (Batch)", "Variance"] == pytest.approx(0.25944258934, rel=1e-6)
    assert components.loc["Batch", "Variance"] == pytest.approx(5.85721529381, rel=1e-6)
    assert components.loc["Total", "Variance"] == pytest.approx(8.76924131357, rel=1e-6)
    summary = _table(result, "Gage R&R Summary").iloc[0]
    assert summary["Gage R&R %Study Var"] == pytest.approx(54.9988382107, rel=1e-6)
    assert summary["ndc"] == 0
