from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pymc")
pytest.importorskip("arviz")

from statstudio.core import dtypes
from statstudio.plots.registry import build_figure
from statstudio.stats import bayesian


DRAWS = {"draws": 100, "tune": 100, "chains": 1, "target_accept": 0.9, "seed": 42}


def test_bayesian_linear_regression(sample_frame):
    result = bayesian.bayesian_linear_regression(sample_frame, "y", ["x", "z"], **DRAWS)
    titles = [table.title for table in result.tables]
    assert "Posterior Coefficients" in titles
    assert "MCMC Diagnostics" in titles
    assert "idata" in result.models
    assert {plot.kind for plot in result.plots} == {"bayes_trace", "bayes_forest", "bayes_posterior", "bayes_ppc"}
    for plot in result.plots:
        assert build_figure(plot).axes


def test_bayesian_logistic_regression(sample_frame):
    frame = sample_frame.assign(unrelated_missing=np.nan)
    result = bayesian.bayesian_logistic_regression(frame, "flag", ["x", "z"], **DRAWS)
    coefficients = result.tables[0].frame
    assert "Odds Ratio" in coefficients.columns
    assert dtypes.is_missing(coefficients.loc[coefficients["Term"] == "Intercept", "Odds Ratio"].iloc[0])
    assert result.analysis_type == "bayesian_logistic_regression"
    assert "idata" in result.models
    fit = result.tables[1].frame.set_index("Metric")["Value"]
    assert int(fit["N"]) == len(sample_frame)


def test_bayesian_two_sample(sample_frame):
    result = bayesian.bayesian_two_sample(
        sample_frame,
        "y",
        "flag",
        improvement_pct=10.0,
        improvement_direction="group2",
        **DRAWS,
    )
    difference = result.tables[1].frame
    assert "P(Difference > 0)" in difference.columns
    assert result.analysis_type == "bayesian_two_sample"
    improvement = next(table.frame for table in result.tables if table.title == "Probability of Improvement")
    assert improvement.loc[0, "Threshold (%)"] == 10.0
    assert 0.0 <= improvement.loc[0, "P(Improvement > Threshold)"] <= 1.0
    assert result.params["improvement_pct"] == 10.0
    assert result.params["improvement_direction"] == "group2"
    assert "baseline group's posterior mean" in result.notes


def test_bayesian_anova(sample_frame):
    result = bayesian.bayesian_oneway_anova(sample_frame, "y", "group", **DRAWS)
    titles = [table.title for table in result.tables]
    assert "Pairwise Differences" in titles
    assert "Variance Components" in titles
    assert result.analysis_type == "bayesian_anova"
    variance = next(table.frame for table in result.tables if table.title == "Variance Components")
    assert "Between-group SD" in variance["Component"].tolist()
    diagnostics = next(table.frame for table in result.tables if table.title == "MCMC Diagnostics")
    assert "Convergence warning" in diagnostics["Diagnostic"].tolist()


def test_bayesian_logistic_event_level_is_explicit(sample_frame):
    frame = sample_frame.copy()
    frame["flag"] = np.where(frame["flag"] == "yes", "Case", "Control")
    result = bayesian.bayesian_logistic_regression(frame, "flag", ["x"], event_level="Control", **DRAWS)
    assert result.params["event_level"] == "Control"
    assert "event level Control versus Case" in result.summary


def test_bayesian_anova_fit_table_has_single_groups_row(sample_frame):
    result = bayesian.bayesian_oneway_anova(sample_frame, "y", "group", **DRAWS)
    fit = next(table.frame for table in result.tables if table.title == "Model Fit")
    assert fit["Metric"].tolist().count("Groups") == 1
