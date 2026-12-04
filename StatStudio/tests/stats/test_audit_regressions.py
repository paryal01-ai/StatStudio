from __future__ import annotations
from statstudio.core import dtypes

import numpy as np
import polars as pl
import pytest

from statstudio.core import transform
from statstudio.core.project import JournalEntry, Project
from statstudio.core.table import DataTable
from statstudio.core import scripting
from statstudio.core.formulas import evaluate_formula
from statstudio.plots.registry import build_figure
from statstudio.stats import descriptive, distributions, hypothesis
from statstudio.stats.results import PlotSpec


def _three_groups() -> pl.DataFrame:
    rng = np.random.default_rng(7)
    return pl.DataFrame(
        {
            "value": np.concatenate(
                [rng.normal(0, 1, 15), rng.normal(1, 1, 15), rng.normal(3, 1.5, 15)]
            ),
            "group": np.repeat(["a", "b", "c"], 15),
        }
    )


def test_posthoc_nonparametric_tests_are_distinct():
    frame = _three_groups()
    dunn = hypothesis.posthoc_test(frame, "value", "group", "dunn").tables[0].frame
    steel = hypothesis.posthoc_test(frame, "value", "group", "steel-dwass").tables[0].frame
    neuman = hypothesis.posthoc_test(frame, "value", "group", "newman-keuls").tables[0].frame
    fisher = hypothesis.posthoc_test(frame, "value", "group", "fisher-lsd").tables[0].frame

    assert not np.allclose(dunn["Adjusted p"].to_numpy(), steel["p-value"].to_numpy())
    assert not np.allclose(neuman["p-value"].to_numpy(), fisher["p-value"].to_numpy(), rtol=1e-6, atol=0)
    assert {"z"} <= set(dunn.columns)
    assert {"U", "Statistic"} <= set(steel.columns)
    assert {"Range", "q"} <= set(neuman.columns)


def test_recode_matches_missing_values():
    frame = pl.DataFrame({"a": ["Yes", "No", None, None]})
    table = DataTable(frame, "T")
    result = transform.recode_column(table, "a", {"Yes": 1, "No": 0, None: "M"}, keep_unmapped=False)
    assert result.data["a"].to_list() == ["1", "0", "M", "M"]

    kept = transform.recode_column(table, "a", {"Yes": 1, "No": 0}, keep_unmapped=False)
    assert kept.data["a"].isna().tolist() == [False, False, True, True]


def test_string_formulas_preserve_missing_values_and_types():
    frame = pl.DataFrame({"first": ["A", "B", None], "last": ["C", None, "D"]})
    combined = evaluate_formula(frame, 'concat(col("first"), "-", col("last"))')
    assert combined.isna().tolist() == [False, True, True]

    table = DataTable(frame, "T")
    transform.add_formula_column(table, "label", 'concat(col("first"), "-", col("last"))')
    assert table.specs["label"].data_type == "text"
    assert table.specs["label"].modeling_type == "nominal"
    assert table.data["label"].isna().tolist() == [False, True, True]


def test_export_and_prep_use_visible_rows(tmp_path):
    from statstudio.io.export import export_table

    frame = pl.DataFrame({"x": [1, 2, 3, 4], "g": ["a", "a", "b", "b"]})
    table = DataTable(frame, "T")
    table.set_excluded([1])
    table.set_hidden([2])
    table.set_filter('col("x") > 1')

    path = export_table(table, tmp_path / "out.csv")
    exported = pl.read_csv(path)
    assert exported["x"].tolist() == [2, 4]
    assert table.visible_df()["x"].tolist() == [2, 4]
    assert table.visible_df(include_excluded=False)["x"].tolist() == [4]


def test_distribution_bootstrap_pvalue_is_bounded():
    rng = np.random.default_rng(3)
    frame = pl.DataFrame({"x": rng.weibull(2.0, 30) + 1.0})
    result = distributions.fit_distribution(frame, "x", "weibull_min")
    metrics = result.tables[1].frame.set_index("Metric")["Value"]
    assert 0.0 < float(metrics["KS p-value (parametric bootstrap)"]) <= 1.0


def test_frequency_table_other_level_keeps_total_percent():
    frame = pl.DataFrame({"g": [f"L{i}" for i in range(60)]})
    result = descriptive.frequency_table(frame, "g", max_levels=50)
    table = result.tables[0].frame
    assert table.iloc[-1]["g"] == "(other levels)"
    assert table["Count"].sum() == 60
    assert abs(table["Percent"].sum() - 100.0) < 1e-6


def test_bar_chart_aggregates_and_groups():
    frame = pl.DataFrame(
        {
            "category": ["A", "A", "A", "B", "B", "B"],
            "value": [1, 2, 3, 4, 5, 6],
            "group": ["u", "v", "u", "v", "u", "v"],
        }
    )
    figure = build_figure(
        PlotSpec(kind="bar", params={"x": "category", "y": "value", "group": "group"}, data=frame)
    )
    ax = figure.axes[0]
    heights = [patch.get_height() for patch in ax.patches]
    assert sorted(heights) == [2.0, 4.0, 5.0, 10.0]


def test_scatter_date_axis_uses_dates():
    frame = pl.DataFrame(
        {
            "when": pl.Series(["2020-01-01", "2020-01-02", "2020-01-03"]).str.to_datetime(),
            "value": [1.0, 2.0, 3.0],
        }
    )
    figure = build_figure(PlotSpec(kind="scatter", params={"x": "when", "y": "value"}, data=frame))
    x_values = figure.axes[0].collections[0].get_offsets()[:, 0]
    assert x_values.min() > 18000


def test_report_hash_tracks_filters_and_modeling(sample_table):
    from statstudio.ui.main_window import MainWindow

    window = MainWindow.__new__(MainWindow)
    baseline = window._table_hash(sample_table)
    sample_table.set_filter('col("x") > 0')
    filtered = window._table_hash(sample_table)
    sample_table.set_modeling_type("x", "nominal")
    modeled = window._table_hash(sample_table)
    assert baseline != filtered
    assert filtered != modeled


def test_cumulative_script_skips_undone_entries(sample_table):
    project = Project(name="P")
    project.add_table(sample_table)
    project.add_journal(
        JournalEntry(
            kind="data_prep",
            operation="filter",
            result_table=sample_table.name,
            code="_tables['Sample'].set_filter('col(\"x\") > 0')",
            undone=True,
        )
    )
    script = scripting.cumulative_script(project)
    assert "(undone)" in script
    assert "set_filter" not in script


def test_cumulative_script_seeds_tables_without_creation_events(sample_table):
    project = Project(name="P")
    project.add_table(sample_table)
    project.add_journal(
        JournalEntry(
            kind="data_prep",
            operation="rename_column",
            result_table=sample_table.name,
            params={"old": "x", "new": "x2"},
            code=f"_tables[{sample_table.name!r}].rename_column('x', 'x2')",
        )
    )
    script = scripting.cumulative_script(project)
    assert "already reflected in the seeded table snapshot" in script
    assert f"_tables = {{name: sdk.dataset(name).copy() for name in [{sample_table.name!r}]}}" in script


def test_tamhane_adjusts_all_pairwise_comparisons():
    frame = _three_groups()
    result = hypothesis.posthoc_test(frame, "value", "group", "tamhane")
    table = result.tables[0].frame
    raw = table["p-value"].to_numpy(dtype=float)
    adjusted = table["Adjusted p"].to_numpy(dtype=float)
    pairs = len(table)
    assert pairs == 3
    np.testing.assert_allclose(adjusted, 1 - (1 - raw) ** pairs)


def test_mood_median_uses_uncorrected_pearson_statistic():
    import pytest
    from scipy import stats

    frame = pl.DataFrame(
        {
            "value": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20],
            "group": ["a"] * 6 + ["b"] * 6,
        }
    )
    result = hypothesis.mood_median_test(frame, "value", "group")
    grand = float(np.median(frame["value"]))
    above = [int((frame.loc[frame["group"] == level, "value"] > grand).sum()) for level in ["a", "b"]]
    below = [int((frame.loc[frame["group"] == level, "value"] < grand).sum()) for level in ["a", "b"]]
    expected_statistic, _, _, _ = stats.chi2_contingency(np.array([above, below]).T, correction=False)
    assert result.tables[1].frame["Chi-Square"].iloc[0] == pytest.approx(expected_statistic)


def test_tolerance_factor_uses_lower_chi_square_quantile():
    from statstudio.stats import tolerance

    result = tolerance.tolerance_interval(
        pl.DataFrame({"x": np.random.default_rng(1).normal(0, 1, 10)}), "x"
    )
    k = float(result.tables[0].frame["K Factor"].iloc[0])
    assert 3.0 < k < 3.6


def test_contingency_g_statistic_handles_zero_cells():
    frame = pl.DataFrame(
        {
            "row": ["a", "a", "b", "b", "c", "c"],
            "col": ["x", "y", "x", "x", "y", "y"],
        }
    )
    result = hypothesis.contingency_table(frame, "row", "col")
    tests = result.tables[2].frame
    g = float(tests.filter(tests["Test"] == "Likelihood-Ratio G")["Statistic"][0])
    assert np.isfinite(g)


def test_find_replace_literal_does_not_interpret_replacement():
    table = DataTable(pl.DataFrame({"a": ["x", "y"]}), "T")
    transform.find_replace(table, ["a"], "x", r"\\1", regex=False, match_case=True, whole_cell=False)
    assert table.data["a"].tolist() == [r"\\1", "y"]


def test_text_to_columns_preserves_missing():
    table = DataTable(pl.DataFrame({"a": ["x,y", None]}), "T")
    result = transform.text_to_columns(table, "a", ",")
    assert all(dtypes.is_missing(value) for value in result.data.row(1))


def test_round_accepts_decimals_keyword():
    series = evaluate_formula(pl.DataFrame({"x": [1.2345]}), 'round(col("x"), decimals=2)')
    assert series.tolist() == [1.23]


def test_date_detection_does_not_convert_fractions(tmp_path):
    from statstudio.io.file_import import _convert_date_columns

    frame = _convert_date_columns(pl.DataFrame({"a": ["1/2", "3/4", "5/8"]}))
    assert frame["a"].dtype == pl.Utf8


def test_overall_desirability_aligns_importance_with_nan():
    from statstudio.stats.desirability import overall_desirability

    score = overall_desirability([0.9, float("nan"), 0.1], [1.0, 99.0, 1.0])
    assert np.isfinite(score)


def test_overall_desirability_ignores_zero_importance_responses():
    from statstudio.stats.desirability import overall_desirability

    score = overall_desirability([0.8, 0.0], [1.0, 0.0])
    assert score == pytest.approx(0.8)


def test_set_cells_preserves_integer_dtype_for_integers():
    table = DataTable(pl.DataFrame({"a": [1, 2, 3]}), "T")
    table.set_cells([(table.row_ids()[0], "a", "5")])
    assert dtypes.is_integer(table.data["a"].dtype)
    assert table.data["a"].to_list()[0] == 5


def test_set_cells_upcasts_only_for_fractional_values():
    table = DataTable(pl.DataFrame({"a": [1, 2, 3]}), "T")
    table.set_cells([(table.row_ids()[0], "a", "5.5")])
    assert dtypes.is_float(table.data["a"].dtype)
    assert table.data["a"].to_list()[0] == 5.5


def test_gee_qic_is_a_number():
    from statstudio.stats import regression

    rng = np.random.default_rng(3)
    frame = pl.DataFrame(
        {
            "y": rng.normal(size=40),
            "x": rng.normal(size=40),
            "group": np.repeat(np.arange(10), 4),
        }
    )
    result = regression.gee_regression(frame, "y", ["x"], "group")
    qic = result.tables[1].frame["QIC"].iloc[0]
    assert np.isfinite(float(qic))


def test_proportion_test_rejects_more_than_two_levels():
    import pytest

    frame = pl.DataFrame({"flag": ["a", "b", "c", "a"], "group": ["x", "y", "z", "x"]})
    with pytest.raises(ValueError):
        hypothesis.proportion_test(frame, "flag", "a", group="group")


def test_fit_y_by_x_numeric_branch_replays_with_factor():
    rng = np.random.default_rng(5)
    frame = pl.DataFrame({"x": rng.normal(size=40), "y": rng.normal(size=40)})
    frame["y"] = 2 * frame["x"] + frame["y"] * 0.1
    result = hypothesis.fit_y_by_x(frame, "y", "x")
    code = scripting.analysis_code(result)
    assert "fit_y_by_x" in code
    assert "factor='x'" in code


def test_power_sample_size_uses_distinct_analysis_type():
    from statstudio.stats import power

    result = power.sample_size_t_test(0.5)
    assert result.analysis_type == "power_t_sample_size"
    assert "sample_size_t_test" in scripting.analysis_code(result)


def test_stepwise_replay_records_criterion_and_candidates():
    from statstudio.stats import regression

    rng = np.random.default_rng(6)
    x = rng.normal(size=60)
    frame = pl.DataFrame({"y": 2 * x + rng.normal(scale=0.5, size=60), "x": x, "z": rng.normal(size=60)})
    result = regression.stepwise_regression(frame, "y", ["x", "z"])
    assert result.params["criterion"] == "pvalue"
    code = scripting.analysis_code(result)
    assert "criterion='pvalue'" in code
    assert "predictors=['x', 'z']" in code


def test_fisher_ci_only_for_pearson():
    from statstudio.stats import correlation

    rng = np.random.default_rng(7)
    frame = pl.DataFrame({"a": rng.normal(size=30), "b": rng.normal(size=30), "c": rng.normal(size=30)})
    spearman = correlation.correlation_matrix(frame, ["a", "b", "c"], "spearman")
    titles = [table.title for table in spearman.tables]
    assert "Fisher 95% CI Low" not in titles
    assert spearman.notes
    pearson = correlation.correlation_matrix(frame, ["a", "b", "c"], "pearson")
    assert "Fisher 95% CI Low" in [table.title for table in pearson.tables]


def test_tolerance_one_sided_factor_matches_noncentral_t_reference():
    import math

    from scipy import stats

    from statstudio.stats import tolerance

    frame = pl.DataFrame({"value": np.linspace(0, 10, 30)})
    two_sided = tolerance.tolerance_interval(frame, "value", sided="two-sided").tables[0].frame["K Factor"].iloc[0]
    one_sided = tolerance.tolerance_interval(frame, "value", sided="lower").tables[0].frame["K Factor"].iloc[0]
    n = len(frame)
    delta = stats.norm.ppf(0.95) * math.sqrt(n)
    expected = stats.nct.ppf(0.95, n - 1, delta) / math.sqrt(n)
    assert one_sided == pytest.approx(expected)
    assert one_sided < two_sided


def test_acf_pacf_requires_at_least_three_observations():
    import pytest
    from statstudio.stats import timeseries

    with pytest.raises(ValueError):
        timeseries.acf_pacf(pl.DataFrame({"x": [1.0]}), "x")



def test_linear_regression_drops_constant_predictors():
    from statstudio.stats import regression

    frame = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 5.0], "x": [1.0] * 5, "z": [1.0, 2.0, 1.0, 2.0, 3.0]})
    result = regression.linear_regression(frame, "y", ["x", "z"])
    assert result.params["dropped_constant"] == ["x"]
    assert "x" not in result.params["predictors"]


def test_polynomial_regression_rejects_constant_predictor():
    from statstudio.stats import regression

    frame = pl.DataFrame({"y": [1.0, 2.0, 3.0], "x": [2.0, 2.0, 2.0]})
    with pytest.raises(ValueError, match="constant"):
        regression.polynomial_regression(frame, "y", "x")


def test_logistic_regression_allows_explicit_positive_class():
    from statstudio.stats import regression

    frame = pl.DataFrame({"y": ["No", "No", "Yes", "Yes"] * 5, "x": list(range(20))})
    result = regression.logistic_regression(frame, "y", ["x"], positive="No")
    assert result.params["positive"] == "No"


def test_logistic_regression_rejects_separated_data():
    from statstudio.stats import regression

    frame = pl.DataFrame({"y": [0, 0, 0, 1, 1, 1], "x": [-3, -2, -1, 1, 2, 3]})
    with pytest.raises(ValueError, match="converge|non-finite"):
        regression.logistic_regression(frame, "y", ["x"])


def test_binomial_positive_class_replays_for_numeric_and_boolean_responses():
    from statstudio.stats import regression

    cases = [
        pl.DataFrame({"y": [0, 1, 0, 1, 0, 1, 0, 1], "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]}),
        pl.DataFrame({"y": [False, True, False, True, False, True, False, True], "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]}),
    ]
    for frame in cases:
        for run in (regression.logistic_regression, lambda f, r, p, **kw: regression.glm_regression(f, r, p, family="binomial", **kw)):
            result = run(frame, "y", ["x"])
            positive = result.params["positive"]
            assert positive is not None
            replayed = run(frame, "y", ["x"], positive=positive)
            assert replayed.tables


def test_logistic_regression_drops_nan_rows():
    from statstudio.stats import regression

    frame = pl.DataFrame({"y": pl.Series([0.0, 1.0, 0.0, float("nan")]), "x": pl.Series([1.0, 2.0, 3.0, 4.0])})
    result = regression.logistic_regression(frame, "y", ["x"])
    fitted = result.models["regression"]
    assert fitted.frame.height == int(fitted.model.nobs) == 3


def test_exponential_two_parameter_fit_does_not_use_lilliefors():
    from statstudio.stats import distributions

    rng = np.random.default_rng(7)
    frame = pl.DataFrame({"x": rng.exponential(scale=2.0, size=80) + 5.0})
    result = distributions.fit_distribution(frame, "x", "expon", bootstrap_ks=True, seed=123)
    metrics = next(table.frame for table in result.tables if "Metric" in table.frame.columns)
    labels = metrics["Metric"].astype(str).tolist()
    assert "KS p-value (Lilliefors)" not in labels
    assert "KS p-value (parametric bootstrap)" in labels
