from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from statstudio.stats import (
    descriptive,
    distributions,
    doe,
    hypothesis,
    predictive,
    quality,
    regression,
    survival,
    timeseries,
)


def test_fit_y_by_x_and_levene(sample_frame):
    anova_result = hypothesis.fit_y_by_x(sample_frame, "x", "group")
    assert anova_result.tables
    regression_result = hypothesis.fit_y_by_x(sample_frame, "y", "x")
    assert regression_result.plots
    assert hypothesis.levene_test(sample_frame, "x", "group").tables


def test_two_way_and_posthoc(sample_frame):
    frame = sample_frame.assign(
        f1=np.where(sample_frame["x"] > sample_frame["x"].median(), "hi", "lo"),
        f2=np.where(sample_frame["z"] > sample_frame["z"].median(), "up", "down"),
    )
    assert hypothesis.two_way_anova(frame, "y", "f1", "f2").tables
    assert hypothesis.posthoc_test(sample_frame, "x", "group", "tukey").tables
    assert hypothesis.posthoc_test(sample_frame, "x", "group", "bonferroni").tables


def test_contingency(sample_frame):
    result = hypothesis.contingency_table(sample_frame, "group", "flag")
    titles = [table.title for table in result.tables]
    assert "Cell Details" in titles
    assert "Tests" in titles


def test_repeated_measures(sample_frame):
    frame = sample_frame.head(30).copy()
    frame["subject"] = np.tile(np.arange(10), 3)
    frame["condition"] = np.repeat(["a", "b", "c"], 10)
    assert hypothesis.repeated_measures_anova(frame, "x", "subject", ["condition"]).tables


def test_distribution_summary(sample_frame):
    result = distributions.distribution_summary(sample_frame, ["x", "y"], group="group")
    assert result.tables
    assert any("Normality" in t.title for t in result.tables)


def test_mixed_model_extras(sample_frame):
    frame = sample_frame.copy()
    frame["cluster"] = np.repeat(np.arange(12), 5)
    result = regression.mixed_model(frame, "y", ["x"], "cluster")
    titles = [table.title for table in result.tables]
    assert "Fixed Effects" in titles


def test_predictive_models(sample_frame):
    frame = sample_frame.assign(target=(sample_frame["y"] > sample_frame["y"].median()).astype(int))
    assert predictive.cart(frame, "y", ["x", "z"], validation=20).tables
    assert predictive.random_forest(frame, "target", ["x", "z"], trees=30, validation=20).tables
    assert predictive.neural_network(frame, "y", ["x", "z"], max_iter=200, validation=20).tables
    assert predictive.automl(frame, "y", ["x", "z"], folds=3, validation=20, rf_trees=20, rounds=20).tables


def test_spc_attribute_and_capability(sample_frame):
    frame = sample_frame.head(20).copy()
    frame["defects"] = (frame["x"] > 12).astype(int)
    assert quality.spc_chart(frame, "defects", "c").tables
    assert quality.spc_chart(sample_frame, "x", "xbar_s", "subgroup").tables
    assert quality.capability(sample_frame, "x", 0, 20, 10).tables


def test_gage_rr(sample_frame):
    frame = sample_frame.head(40).copy()
    frame["part"] = np.repeat(np.arange(10), 4)
    frame["operator"] = np.tile(np.repeat(["op1", "op2"], 2), 10)
    assert quality.gage_rr(frame, "x", "part", "operator").tables


def test_survival_extensions(sample_frame):
    frame = sample_frame.copy()
    frame["competing"] = np.where(frame["event"] == 1, 1, np.where(frame["x"] > 10, 2, 0))
    assert survival.cumulative_incidence(frame, "time", "competing", 1, 2).tables
    assert survival.weibull_aft(frame, "time", "event").tables


def test_cause_specific_logrank_uses_requested_time_column(sample_frame):
    frame = sample_frame.copy()
    frame["competing"] = np.where(frame["event"] == 1, 1, np.where(frame["x"] > 10, 2, 0))
    frame = frame.rename(columns={"time": "duration", "competing": "status"})
    result = survival.cumulative_incidence(frame, "duration", "status", 1, 2, group="flag")
    assert any(table.title == "Cause-Specific Log-Rank" for table in result.tables)


def test_timeseries_extensions(sample_frame):
    frame = sample_frame.assign(date=pd.date_range("2024-01-01", periods=len(sample_frame), freq="D")).set_index("date")
    assert timeseries.stl_decomposition(frame, "x", 7, 7).tables
    assert timeseries.forecast(frame, "x", method="mean", horizon=5).tables
    assert timeseries.forecast(frame, "x", method="arima", order=(1, 0, 0), horizon=5).tables
    assert timeseries.forecast(frame, "x", method="mean", horizon=5, backtest=2).tables


def test_doe_extensions():
    factors = [doe.Factor("A", 0, 1), doe.Factor("B", 0, 1)]
    design = doe.full_factorial(factors, replicates=1, center_points=2)
    blocked = doe.assign_blocks(design, 2)
    assert "Block" in blocked.columns
    folded = doe.fold_over(design)
    assert len(folded) > len(design)
    diagnostics = doe.design_diagnostics(design)
    assert diagnostics.tables


def test_phase_limits(sample_frame):
    frame = sample_frame.head(24).copy()
    frame["phase"] = np.where(np.arange(len(frame)) < 12, "Baseline", "After")
    result = quality.spc_chart(frame, "x", "imr", phase="phase")
    table = result.tables[0].frame
    assert "Phase" in table.columns
    assert "Center" in table.columns


def test_gage_nested(sample_frame):
    frame = pd.DataFrame(
        {
            "measure": sample_frame["x"].to_numpy()[:24],
            "part": np.repeat(np.arange(8), 3),
            "operator": np.repeat(["op1", "op2"], 12),
        }
    )
    result = quality.gage_rr(frame, "measure", "part", "operator", "nested")
    assert any(table.title == "Variance Components" for table in result.tables)


def test_multilevel_factorial():
    factors = [doe.Factor("A", 0, 1), doe.Factor("B", 0, 1), doe.Factor("C", 0, 1)]
    design = doe.factorial_levels(factors, levels=3)
    assert len(design) == 27
    assert doe.design_diagnostics(design).tables


def test_predictive_classification_labels(sample_frame):
    frame = sample_frame.assign(label=(sample_frame["y"] > sample_frame["y"].median()).map({True: "high", False: "low"}))
    result = predictive.random_forest(frame, "label", ["x", "z"], criterion="classification", trees=25, validation=20)
    confusion = [table for table in result.tables if table.title == "Confusion Matrix"][0].frame
    labels = set(confusion.columns) - {"Actual"}
    assert {"high", "low"} <= labels | set(confusion["Actual"].astype(str))
    assert not any(table.title == "Predictions" for table in result.tables)
    assert any(plot.kind == "roc" for plot in result.plots)


def test_predictive_label_map_includes_all_training_classes():
    frame = pd.DataFrame(
        {
            "x": np.arange(12, dtype=float),
            "label": ["a"] * 4 + ["b"] * 4 + ["c"] * 4,
        }
    )
    _, _, _, classification, _, label_map, *_ = predictive._prepare(
        frame, "label", ["x"], criterion="classification"
    )
    assert classification is True
    assert label_map == {0: "a", 1: "b", 2: "c"}


def test_regression_diagnostics(sample_frame):
    result = regression.linear_regression(sample_frame, "y", ["x", "z"])
    titles = [table.title for table in result.tables]
    assert "Influence Diagnostics" in titles
    kinds = {plot.kind for plot in result.plots}
    assert {"residual_order", "scale_location", "leverage", "cooks_distance"} <= kinds


def test_expanded_gage_rr():
    import numpy as np

    rng = np.random.default_rng(7)
    rows = []
    for batch, part in [("B1", 0), ("B1", 1), ("B2", 2), ("B2", 3)]:
        for operator in ["a", "b"]:
            for replicate in range(3):
                rows.append(
                    {
                        "m": rng.normal(10, 1),
                        "part": part,
                        "op": operator,
                        "batch": batch,
                        "replicate": replicate,
                    }
                )
    frame = pd.DataFrame(rows)
    result = quality.gage_rr(frame, "m", "part", "op", "expanded", True, "batch")
    assert any("Variance Components" in table.title for table in result.tables)


def test_spc_rejects_missing_subgroup_and_unknown_chart(sample_frame):
    with pytest.raises(ValueError, match="subgroup"):
        quality.spc_chart(sample_frame, "x", "xbar_r")
    with pytest.raises(ValueError, match="Unsupported control chart type"):
        quality.spc_chart(sample_frame, "x", "not_a_chart")


def test_explicit_ets_failure_is_not_silently_replaced(sample_frame, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("fit failed")

    monkeypatch.setattr(timeseries, "ExponentialSmoothing", fail)
    with pytest.raises(ValueError, match="ETS forecast failed"):
        timeseries.forecast(sample_frame, "x", method="ets", horizon=3)


def test_competing_risk_without_explicit_event_excludes_competing_code():
    values = pd.Series([0, 1, 2, 2, 1])
    codes = survival._cause_code(values, None, 2)
    assert codes.tolist() == [0.0, 1.0, 2.0, 2.0, 1.0]


def test_proportion_matching_handles_numeric_values():
    values = pd.Series([1.0, 1.0, 0.0])
    assert hypothesis._matches_value(values, 1).tolist() == [True, True, False]
    assert hypothesis._matches_value(values, "1").tolist() == [True, True, False]


def test_float_binary_response_is_classification():
    assert predictive._is_classification(pd.Series([0.0, 1.0, 1.0, 0.0]))


def test_gage_rr_rejects_unbalanced_crossed_design():
    frame = pd.DataFrame(
        {
            "measure": [1.0, 1.1, 1.2, 1.0, 1.0, 1.0, 1.0, 1.0],
            "part": ["p1", "p1", "p1", "p1", "p2", "p2", "p2", "p2"],
            "operator": ["a", "a", "b", "b", "a", "a", "a", "b"],
        }
    )
    with pytest.raises(ValueError, match="same number of replicates"):
        quality.gage_rr(frame, "measure", "part", "operator")


def test_spc_phase_missing_values_do_not_misalign_limits(sample_frame):
    frame = sample_frame.head(12).copy()
    frame["phase"] = ["A"] * 6 + ["B"] * 6
    frame.loc[frame.index[0], "phase"] = np.nan
    result = quality.spc_chart(frame, "x", "imr", phase="phase")
    table = result.tables[0].frame
    assert len(table) == len(frame)
    assert "Missing" in table["Phase"].tolist()


def test_capability_rejects_missing_subgroups(sample_frame):
    frame = sample_frame.copy()
    frame.loc[frame.index[0], "subgroup"] = np.nan
    with pytest.raises(ValueError, match="Subgroup values must be non-missing"):
        quality.capability(frame, "x", lsl=0, usl=20, sigma_method="rbar", subgroup="subgroup")


def test_grouped_weighted_describe_handles_frequency_expansion(sample_frame):
    frame = sample_frame[["x", "group"]].head(8).copy()
    frame["weight"] = 1.0
    frame["freq"] = 2
    result = descriptive.describe(frame, ["x"], group="group", weight="weight", freq="freq")
    assert result.tables


def test_two_way_anova_type_three_uses_contrast_invariant_coding(sample_frame):
    frame = sample_frame.copy()
    frame["f1"] = np.where(frame["x"] > frame["x"].median(), "hi", "lo")
    frame["f2"] = np.where(frame["z"] > frame["z"].median(), "up", "down")
    result = hypothesis.two_way_anova(frame, "y", "f1", "f2", ss_type=3)
    assert result.tables
