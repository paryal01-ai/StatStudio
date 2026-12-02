from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats as scipy_stats

from statstudio.stats import custom_doe, descriptive, doe, hypothesis, quality, regression, survival, tolerance


def test_nonparametric_tolerance_uses_widest_valid_order_statistics():
    frame = pl.DataFrame({"x": np.linspace(0.0, 1.0, 100)})
    result = tolerance.tolerance_interval(frame, "x", method="nonparametric")
    row = result.tables[0].frame.iloc[0]
    assert row["Order Statistics"] == "X(1) and X(100)"
    assert row["Achieved Confidence"] == pytest.approx(scipy_stats.beta.sf(0.95, 99, 2))
    assert row["Achieved Confidence"] > 0.95


def test_nonparametric_tolerance_reports_unattainable_confidence():
    frame = pl.DataFrame({"x": np.linspace(0.0, 1.0, 60)})
    result = tolerance.tolerance_interval(frame, "x", method="nonparametric")
    row = result.tables[0].frame.iloc[0]
    assert row["Order Statistics"] == "X(1) and X(60)"
    assert row["Achieved Confidence"] < 0.95
    assert "below the requested" in result.notes


def test_axial_points_use_factor_centers():
    factors = [doe.Factor("A", 10.0, 20.0), doe.Factor("B", 100.0, 200.0)]
    table = doe.full_factorial(factors, randomize=False)
    augmented = doe.add_axial_points(table, alpha=2.0)
    axial = augmented.data.filter(augmented.data["Point Type"] == "Axial")
    assert axial.loc[0, "A"] == pytest.approx(5.0)
    assert axial.loc[0, "B"] == pytest.approx(150.0)
    assert axial.loc[1, "A"] == pytest.approx(25.0)
    assert axial.loc[1, "B"] == pytest.approx(150.0)
    assert axial.loc[2, "A"] == pytest.approx(15.0)
    assert axial.loc[2, "B"] == pytest.approx(50.0)
    assert axial.loc[3, "A"] == pytest.approx(15.0)
    assert axial.loc[3, "B"] == pytest.approx(250.0)


def test_missing_survival_event_is_not_silently_censored():
    frame = pl.DataFrame(
        {
            "time": [1.0, 2.0, 3.0, 4.0, 5.0],
            "event": [1.0, None, 0.0, 1.0, 0.0],
        }
    )
    result = survival.kaplan_meier(frame, "time", "event")
    assert "4 subjects" in result.summary
    assert "2 events" in result.summary


def test_numeric_event_values_match_string_labels():
    frame = pl.DataFrame({"time": [1.0, 2.0, 3.0], "event": [1, 0, 1]})
    result = survival.kaplan_meier(frame, "time", "event", event_value="1")
    assert "2 events" in result.summary


def test_grouped_descriptives_keep_missing_groups_and_missing_counts():
    frame = pl.DataFrame(
        {
            "x": [1.0, 2.0, np.nan, 4.0],
            "group": ["A", None, "A", "B"],
        }
    )
    result = descriptive.describe(frame, ["x"], "group")
    table = result.tables[0].frame
    assert "Missing" in set(table["Group"])
    assert table.filter(pl.col("Group") == "A")["Missing"][0] == 1
    assert table["N"].sum() == 3


def test_chi_square_reports_uncorrected_pearson_statistic():
    frame = pl.DataFrame(
        {
            "row": ["a"] * 30 + ["b"] * 30,
            "col": ["x"] * 10 + ["y"] * 20 + ["x"] * 20 + ["y"] * 10,
        }
    )
    result = hypothesis.chi_square_test(frame, "row", "col")
    counts = frame.group_by(["row", "col"]).len().pivot(index="row", on="col", values="len", aggregate_function="sum").drop("row")
    expected = scipy_stats.chi2_contingency(counts.to_numpy(), correction=False)[0]
    tested = result.tables[2].frame.row(0, named=True)
    assert tested["Chi-Square"] == pytest.approx(expected)
    alternatives = result.tables[3].frame
    assert "Yates-corrected Pearson" in set(alternatives["Test"])
    assert "Fisher Exact" in set(alternatives["Test"])


def test_stepwise_selection_and_final_model_use_same_complete_cases():
    rng = np.random.default_rng(4)
    frame = pl.DataFrame(
        {
            "y": rng.normal(size=40),
            "a": rng.normal(size=40),
            "b": rng.normal(size=40),
        }
    )
    frame["y"] = 2.0 * frame["a"] + rng.normal(0, 0.2, 40)
    frame.loc[:4, "b"] = np.nan
    result = regression.stepwise_regression(frame, "y", ["a", "b"])
    metrics = next(table.frame for table in result.tables if table.title == "Model Metrics")
    assert int(metrics.set_index("Metric").loc["N", "Value"]) == 35


def test_stepwise_backward_elimination_removes_redundant_predictor():
    rng = np.random.default_rng(19)
    n = 25
    base = rng.normal(size=n)
    frame = pl.DataFrame(
        {
            "x1": base + rng.normal(scale=0.8, size=n),
            "x2": base + rng.normal(scale=0.8, size=n),
            "x3": rng.normal(size=n),
            "x4": rng.normal(size=n),
        }
    )
    frame["y"] = 1.5 * base + 0.5 * frame["x3"] + rng.normal(scale=1.0, size=n)
    result = regression.stepwise_regression(
        frame,
        "y",
        ["x1", "x2", "x3", "x4"],
        criterion="pvalue",
        threshold=0.1,
    )
    history = next(table.frame for table in result.tables if table.title == "Selection History")
    assert history["Removed"].dropna().tolist() == ["x1"]
    assert "x1" not in result.summary


def test_boxcox_capability_with_zero_lower_limit_has_no_lower_tail():
    frame = pl.DataFrame({"x": np.linspace(1.0, 20.0, 40)})
    result = quality.capability(frame, "x", lsl=0.0, usl=30.0, nonnormal="boxcox")
    row = result.tables[0].frame.iloc[0]
    transformed_limit = -1.0 / float(row["Box-Cox Lambda"])
    expected = scipy_stats.norm.cdf((transformed_limit - row["Mean"]) / row["Std Dev (Overall)"]) * 1e6
    assert row["PPM Below"] == pytest.approx(expected, rel=1e-6)


def test_boxcox_capability_uses_transformed_sigma():
    values = np.exp(np.linspace(0.0, 3.0, 30))
    frame = pl.DataFrame({"x": values})
    result = quality.capability(
        frame,
        "x",
        lsl=0.1,
        usl=20.0,
        sigma_method="moving_range",
        nonnormal="boxcox",
    )
    row = result.tables[0].frame.iloc[0]
    transformed, lambda_value = scipy_stats.boxcox(values)
    within = pl.Series(transformed).diff().abs().mean() / quality._D2[2]
    mean = float(np.mean(transformed))
    lsl = float(scipy_stats.boxcox([0.1], lambda_value)[0])
    usl = float(scipy_stats.boxcox([20.0], lambda_value)[0])
    expected_cpk = min((usl - mean) / (3 * within), (mean - lsl) / (3 * within))
    assert row["Std Dev (Within)"] == pytest.approx(within)
    assert row["Cpk"] == pytest.approx(expected_cpk)


def test_capability_unequal_subgroups_use_per_subgroup_constants():
    rng = np.random.default_rng(3)
    rows = []
    for group, size in [("a", 2), ("b", 4), ("c", 8)]:
        for value in rng.normal(10, 2, size):
            rows.append({"x": value, "group": group})
    frame = pl.DataFrame(rows)
    result = quality.capability(frame, "x", lsl=0, usl=20, sigma_method="rbar", subgroup="group")
    row = result.tables[0].frame.iloc[0]
    agg = frame.group_by("group").agg(
        pl.col("x").max().alias("max"),
        pl.col("x").min().alias("min"),
        pl.len().alias("size"),
    )
    expected = float(
        ((agg["max"] - agg["min"]) / agg["size"].replace_strict(quality._D2, default=None))
        .drop_nulls()
        .mean()
    )
    assert row["Std Dev (Within)"] == pytest.approx(expected)


def test_np_chart_requires_explicit_sample_size():
    frame = pl.DataFrame({"defects": [3, 5, 4, 6, 5]})
    with pytest.raises(ValueError, match="sample size"):
        quality.spc_chart(frame, "defects", chart="np")
    with pytest.raises(ValueError, match="cannot exceed"):
        quality.spc_chart(frame, "defects", chart="np", sample_size=4)


def test_custom_response_simulation_respects_linear_constraints():
    factors = [
        custom_doe.CustomFactor("A", role="continuous", low=0, high=10),
        custom_doe.CustomFactor("B", role="continuous", low=0, high=10),
    ]
    constraint = custom_doe.LinearConstraint({"A": 1.0, "B": 1.0}, "<=", 12.0)
    table = custom_doe.build_custom_design(
        custom_doe.CustomDesignSpec(
            factors=factors,
            responses=[custom_doe.ResponseSpec("Y")],
            terms=["A", "B", "A*B"],
            runs=8,
            constraints=[constraint],
            randomize=False,
        )
    )
    rng = np.random.default_rng(7)
    table.replace_column("Y", 5.0 + 0.2 * table.data["A"] + 0.1 * table.data["B"] + pl.Series(rng.normal(0, 0.1, len(table))))
    result = custom_doe.simulate_response(table, "Y", simulations=100, seed=3)
    simulated = result.tables[1].frame
    assert ((simulated["A"] + simulated["B"]) <= 12 + 1e-9).all()


def test_capability_rejects_invalid_historical_sigma():
    frame = pl.DataFrame({"x": np.linspace(1.0, 20.0, 20)})
    for value in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Historical sigma"):
            quality.capability(frame, "x", lsl=0, usl=25, historical_sigma=value)
    with pytest.raises(ValueError, match="Box-Cox"):
        quality.capability(
            frame,
            "x",
            lsl=0,
            usl=25,
            historical_sigma=2.0,
            nonnormal="boxcox",
        )


def test_attribute_charts_reject_fractional_defect_counts():
    frame = pl.DataFrame({"defects": [1.5, 2.0], "n": [10, 10]})
    with pytest.raises(ValueError, match="whole numbers"):
        quality.spc_chart(frame, "defects", "p", sample_size_column="n")
    with pytest.raises(ValueError, match="whole numbers"):
        quality.spc_chart(frame, "defects", "np", sample_size=10)


def test_xbar_limits_support_unequal_subgroup_sizes():
    frame = pl.DataFrame(
        {
            "x": [1.0, 2.0, 10.0, 11.0, 12.0, 9.0, 10.0, 11.0],
            "sg": ["a", "a", "b", "b", "b", "c", "c", "c"],
        }
    )
    table = quality.spc_chart(frame, "x", "xbar_r", "sg").tables[0].frame
    assert table["N"].tolist() == [2, 3, 3]
    upper_delta = table["UCL"] - table["Center"]
    assert upper_delta.iloc[0] > upper_delta.iloc[1]
