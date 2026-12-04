from __future__ import annotations

import polars as pl
import pytest

from statstudio.stats import correlation, descriptive, distributions, hypothesis, multivariate, power, quality, regression, survival, timeseries


def test_descriptive(sample_frame):
    result = descriptive.describe(sample_frame, ["x", "y"], "group")
    assert result.tables
    assert result.plots
    assert "Summary" in result.tables[0].title


def test_descriptive_builds_vertical_panels(sample_frame):
    result = descriptive.describe(sample_frame, ["x", "y"])
    assert [panel.title for panel in result.panels] == ["x", "y"]
    assert result.tables[0].title == "Summary Statistics"
    assert result.tables[0].include_in_view is False
    for panel in result.panels:
        assert panel.table.frame.columns == ["Statistic", "Value"]
        assert "Mean" in panel.table.frame["Statistic"].to_list()
        assert panel.plot is not None


def test_descriptive_grouped_panel_has_group_columns(sample_frame):
    result = descriptive.describe(sample_frame, ["x"], group="group")
    panel = result.panels[0]
    assert panel.title == "x"
    assert panel.table.frame.columns[0] == "Statistic"
    assert set(panel.table.frame.columns[1:]) == set(
        sample_frame["group"].drop_nulls().cast(pl.Utf8).unique().to_list()
    )


def test_grouped_summary(sample_frame):
    result = descriptive.grouped_summary(sample_frame, "x", "group")
    table = result.tables[0].frame
    assert result.analysis_type == "grouped_summary"
    assert set(table.columns) == {"group", "N", "Mean", "Std Dev", "Min", "Median", "Max"}
    assert table["N"].sum() == sample_frame["x"].notna().sum()


def test_frequency(sample_frame):
    result = descriptive.frequency_table(sample_frame, "group")
    assert result.tables[0].frame["Count"].sum() == len(sample_frame)


def test_distribution_fit(sample_frame):
    result = distributions.fit_distribution(sample_frame, "x", "normal")
    assert result.tables
    assert result.plots


def test_hypothesis_suite(sample_frame):
    assert hypothesis.one_sample_t_test(sample_frame, "x", 10).tables
    assert hypothesis.two_sample_t_test(sample_frame, "x", "flag").tables
    assert hypothesis.paired_t_test(sample_frame, "x", "z").tables
    assert hypothesis.anova_oneway(sample_frame, "x", "group").tables
    assert hypothesis.kruskal_test(sample_frame, "x", "group").tables
    assert hypothesis.mann_whitney_test(sample_frame, "x", "flag").tables
    assert hypothesis.wilcoxon_test(sample_frame, "x", "z").tables
    assert hypothesis.chi_square_test(sample_frame, "group", "flag").tables
    assert hypothesis.proportion_test(sample_frame, "flag", "yes").tables
    assert hypothesis.normality_test(sample_frame, "x").tables


def test_hypothesis_ignores_nan_values():
    import numpy as np

    frame = pl.DataFrame({"x": [1.0, 2.0, np.nan, 3.0, 4.0], "group": ["a", "a", "b", "b", "b"]})
    result = hypothesis.one_sample_t_test(frame, "x", 0)
    table = result.tables[0].frame
    assert int(table["N"][0]) == 4
    assert np.isfinite(float(table["t"][0]))
    result = hypothesis.anova_oneway(frame, "x", "group")
    assert result.tables


def test_correlation(sample_frame):
    result = correlation.correlation_matrix(sample_frame, ["x", "y", "z"], "spearman")
    assert len(result.tables[0].frame) == 3
    assert result.plots


def test_covariance_matrix(sample_frame):
    result = correlation.covariance_matrix(sample_frame, ["x", "y"])
    table = result.tables[0].frame
    assert result.analysis_type == "covariance"
    assert table.shape == (2, 3)
    assert table.loc[table["Variable"] == "x", "x"].iloc[0] == pytest.approx(sample_frame["x"].var())


def test_regression(sample_frame):
    assert regression.linear_regression(sample_frame, "y", ["x", "z"]).tables
    assert regression.polynomial_regression(sample_frame, "y", "x", 2).tables
    binary = sample_frame.assign(class_flag=(sample_frame["y"] > sample_frame["y"].median()).astype(int))
    assert regression.logistic_regression(binary, "class_flag", ["x"]).tables
    count = sample_frame.assign(counts=(sample_frame["x"] > 10).astype(int))
    assert regression.glm_regression(count, "counts", ["x"], "poisson").tables
    assert regression.stepwise_regression(sample_frame, "y", ["x", "z"]).tables


def test_regression_summary_displays_plain_formula_names(sample_frame):
    result = regression.linear_regression(sample_frame, "y", ["x", "group"])
    assert 'Formula: y ~ x + C(group)' in result.summary
    assert 'Q("' not in result.summary
    coefficients = next(table.frame for table in result.tables if table.title == "Coefficients")
    anova = next(table.frame for table in result.tables if table.title == "ANOVA")
    assert not coefficients["Term"].astype(str).str.contains("Q(", literal=True).any()
    assert not anova["Source"].astype(str).str.contains("Q(", literal=True).any()

    spaced = sample_frame.rename({"x": "my x"})
    spaced_result = regression.linear_regression(spaced, "y", ["my x"])
    assert 'Formula: y ~ Q("my x")' in spaced_result.summary


def test_anova_source_labels_use_plain_names(sample_frame):
    result = hypothesis.anova_oneway(sample_frame, "x", "group")
    anova = next(table.frame for table in result.tables if "Source" in table.frame.columns)
    assert not anova["Source"].astype(str).str.contains("Q(", literal=True).any()


def test_anova_tukey_grouping_letters():
    frame = pl.DataFrame(
        {
            "value": [
                10.0, 10.2, 9.8, 10.1, 9.9, 10.05, 9.95,
                10.05, 9.95, 10.1, 9.9, 10.0, 10.02, 9.98,
                20.0, 20.2, 19.8, 20.1, 19.9, 20.05, 19.95,
                20.05, 19.95, 20.1, 19.9, 20.0, 20.02, 19.98,
            ],
            "group": ["A"] * 7 + ["B"] * 7 + ["C"] * 14,
        }
    )
    result = hypothesis.anova_oneway(frame, "value", "group")
    titles = [table.title for table in result.tables]
    assert "Tukey HSD" in titles
    means = next(table.frame for table in result.tables if table.title == "Group Means")
    assert "Tukey Grouping" in means.columns
    letters = dict(zip(means["group"], means["Tukey Grouping"], strict=True))
    assert letters["A"] == letters["B"]
    assert letters["A"] != letters["C"]

    without = hypothesis.anova_oneway(frame, "value", "group", tukey_letters=False)
    assert "Tukey HSD" not in [table.title for table in without.tables]
    assert "Tukey Grouping" not in next(table.frame for table in without.tables if table.title == "Group Means").columns


def test_tukey_compact_letters_allow_overlap():
    letters = hypothesis._compact_letters(
        ["A", "B", "C"],
        {"A": 3.0, "B": 2.0, "C": 1.0},
        [
            {"Group 1": "A", "Group 2": "B", "Adjusted p": 0.4},
            {"Group 1": "B", "Group 2": "C", "Adjusted p": 0.4},
            {"Group 1": "A", "Group 2": "C", "Adjusted p": 0.01},
        ],
        0.05,
    )
    assert letters == {"A": "A", "B": "AB", "C": "B"}


def test_tukey_posthoc_adds_grouping_table(sample_frame):
    result = hypothesis.posthoc_test(sample_frame, "x", "group", "tukey")
    grouping = next(table.frame for table in result.tables if table.title == "Tukey Grouping")
    assert "Tukey Grouping" in grouping.columns
    assert grouping["Mean"].is_sorted(descending=True)
    other = hypothesis.posthoc_test(sample_frame, "x", "group", "bonferroni")
    assert "Tukey Grouping" not in [table.title for table in other.tables]


def test_multivariate(sample_frame):
    assert multivariate.pca(sample_frame, ["x", "y", "z"]).tables
    assert multivariate.kmeans_clustering(sample_frame, ["x", "y", "z"], 3).tables
    assert multivariate.hierarchical_clustering(sample_frame, ["x", "y", "z"], 3).tables
    assert multivariate.discriminant_analysis(sample_frame, "group", ["x", "y", "z"]).tables
    assert multivariate.factor_analysis(sample_frame, ["x", "y", "z"], 2).tables
    assert multivariate.manova(sample_frame, ["x", "y", "z"], "group").tables


def test_kmeans_respects_standardize_flag():
    frame = pl.DataFrame({
        "a": [0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        "b": [0.0, 100.0, 0.0, 100.0, 50.0, 50.0],
    })
    standardized = multivariate.kmeans_clustering(frame, ["a", "b"], 2, standardize=True)
    raw = multivariate.kmeans_clustering(frame, ["a", "b"], 2, standardize=False)

    def assignments(result):
        return next(t.frame for t in result.tables if t.title == "Cluster Assignments")["Cluster"].to_list()

    assert assignments(standardized) != assignments(raw)


def test_timeseries(sample_frame):
    frame = sample_frame
    assert timeseries.time_series_summary(frame, "x", 7).tables
    assert timeseries.acf_pacf(frame, "x", 8).tables
    assert timeseries.stationarity_tests(frame, "x").tables
    assert timeseries.decomposition(frame, "x", 7).tables
    assert timeseries.arima_forecast(frame, "x", (1, 1, 0), None, 5).tables
    assert timeseries.exponential_smoothing(frame, "x", "add", None, None, 5).tables


def test_survival(sample_frame):
    assert survival.kaplan_meier(sample_frame, "time", "event", "group").tables
    assert survival.cox_regression(sample_frame, "time", "event", ["x", "z"]).tables


def test_quality(sample_frame):
    assert quality.control_chart(sample_frame, "x").tables
    assert quality.control_chart(sample_frame, "x", "subgroup", "xbar_r").tables
    assert quality.process_capability(sample_frame, "x", 0, 20, 10).tables
    assert quality.pareto_chart(sample_frame, "group").tables


def test_power():
    assert power.sample_size_t_test().tables
    assert power.power_t_test(0.5, 30).tables
    assert power.sample_size_proportion(0.2, 0.3).tables
    assert power.sample_size_anova(0.25, 3).tables
