from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats

from statstudio.stats import variance_components


def _crossed_frame():
    rng = np.random.default_rng(12)
    a_effect = rng.normal(0, 2.0, 3)
    b_effect = rng.normal(0, 1.2, 4)
    interaction = rng.normal(0, 0.8, (3, 4))
    rows = []
    for a in range(3):
        for b in range(4):
            for replicate in range(3):
                rows.append(
                    {
                        "Strength": a_effect[a] + b_effect[b] + interaction[a, b] + rng.normal(0, 0.7),
                        "Machine": f"m{a}",
                        "Batch": f"b{b}",
                    }
                )
    return pl.DataFrame(rows)


def _nested_frame():
    rng = np.random.default_rng(9)
    a_effect = rng.normal(0, 1.5, 3)
    rows = []
    for a in range(3):
        for b in range(4):
            b_effect = rng.normal(0, 1.0)
            for replicate in range(3):
                rows.append(
                    {
                        "Strength": a_effect[a] + b_effect + rng.normal(0, 0.6),
                        "Line": f"l{a}",
                        "Operator": f"l{a}o{b}",
                    }
                )
    return pl.DataFrame(rows)


def _table(result, title):
    return next(table.frame for table in result.tables if table.title == title)


def test_crossed_two_factor_components_match_expected_mean_squares():
    frame = _crossed_frame()
    result = variance_components.variance_components(frame, "Strength", ["Machine", "Batch"])
    assert result.analysis_type == "variance_components"
    anova = _table(result, "ANOVA").set_index("Source")
    components = _table(result, "Variance Components").set_index("Component")
    n = 3
    b = 4
    a = 3
    expected_machine = (anova.loc["Machine", "Mean Sq"] - anova.loc["Machine × Batch", "Mean Sq"]) / (b * n)
    expected_batch = (anova.loc["Batch", "Mean Sq"] - anova.loc["Machine × Batch", "Mean Sq"]) / (a * n)
    expected_interaction = (anova.loc["Machine × Batch", "Mean Sq"] - anova.loc["Error", "Mean Sq"]) / n
    assert components.loc["Machine", "Raw Estimate"] == pytest.approx(expected_machine)
    assert components.loc["Batch", "Raw Estimate"] == pytest.approx(expected_batch)
    assert components.loc["Machine × Batch", "Raw Estimate"] == pytest.approx(expected_interaction)
    assert components.loc["Error", "Variance"] == pytest.approx(anova.loc["Error", "Mean Sq"])
    assert components.loc["Total", "Variance"] == pytest.approx(components.loc["Machine":"Error", "Variance"].sum())
    assert components.loc["Machine":"Error", "Contribution %"].sum() == pytest.approx(100.0)
    summary = _table(result, "Design Summary").set_index("Metric")["Value"]
    assert int(summary["Observations"]) == len(frame)
    assert int(summary["Cells / nested units"]) == 12
    assert result.plots[0].kind == "components_of_variation"


def test_nested_components_and_f_tests_use_nesting_denominators():
    frame = _nested_frame()
    result = variance_components.variance_components(frame, "Strength", ["Line", "Operator"], design="nested")
    anova = _table(result, "ANOVA").set_index("Source")
    components = _table(result, "Variance Components").set_index("Component")
    n = 3
    b = 4
    expected_line = (anova.loc["Line", "Mean Sq"] - anova.loc["Operator(Line)", "Mean Sq"]) / (b * n)
    expected_operator = (anova.loc["Operator(Line)", "Mean Sq"] - anova.loc["Error", "Mean Sq"]) / n
    assert components.loc["Line", "Raw Estimate"] == pytest.approx(expected_line)
    assert components.loc["Operator(Line)", "Raw Estimate"] == pytest.approx(expected_operator)
    expected_f = anova.loc["Line", "Mean Sq"] / anova.loc["Operator(Line)", "Mean Sq"]
    assert anova.loc["Line", "F"] == pytest.approx(expected_f)
    degrees = anova.loc["Operator(Line)", "df"]
    assert anova.loc["Line", "p-value"] == pytest.approx(stats.f.sf(expected_f, anova.loc["Line", "df"], degrees))
    assert anova["df"].sum() == len(frame) - 1
    total_ss = float(((frame["Strength"] - frame["Strength"].mean()) ** 2).sum())
    assert anova["Sum Sq"].sum() == pytest.approx(total_ss)
    assert anova.loc["Operator(Line)", "df"] == 3 * (4 - 1)


def test_one_factor_crossed_does_not_claim_interaction():
    frame = _crossed_frame()[["Strength", "Machine"]]
    result = variance_components.variance_components(frame, "Strength", ["Machine"])
    summary = _table(result, "Design Summary").set_index("Metric")["Value"]
    assert summary["Interaction"] == "Not included"
    assert result.params["interaction"] is False


def test_one_factor_nested_design_is_rejected():
    frame = _crossed_frame()[["Strength", "Machine"]]
    with pytest.raises(ValueError, match="Nested designs require at least two random factors"):
        variance_components.variance_components(frame, "Strength", ["Machine"], design="nested")


def test_three_level_nested_design_partitions_df_and_sums_of_squares():
    rng = np.random.default_rng(31)
    rows = []
    for a in range(2):
        for b in range(3):
            for c in range(2):
                for replicate in range(3):
                    rows.append(
                        {
                            "y": rng.normal(20 + a + b, 1.0),
                            "A": f"a{a}",
                            "B": f"a{a}b{b}",
                            "C": f"a{a}b{b}c{c}",
                        }
                    )
    frame = pl.DataFrame(rows)
    result = variance_components.variance_components(frame, "y", ["A", "B", "C"], design="nested")
    anova = _table(result, "ANOVA")
    assert anova["df"].sum() == len(frame) - 1
    total_ss = float(((frame["y"] - frame["y"].mean()) ** 2).sum())
    assert anova["Sum Sq"].sum() == pytest.approx(total_ss)
    assert list(anova["Source"]) == ["A", "B(A)", "C(B(A))", "Error"]


def test_three_factor_crossed_design_reports_all_components():
    rng = np.random.default_rng(21)
    rows = []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for replicate in range(2):
                    rows.append(
                        {
                            "y": rng.normal(0, 1) + a + b + c,
                            "A": f"a{a}",
                            "B": f"b{b}",
                            "C": f"c{c}",
                        }
                    )
    result = variance_components.variance_components(pl.DataFrame(rows), "y", ["A", "B", "C"])
    components = _table(result, "Variance Components")
    assert {"A", "B", "C", "A × B", "A × C", "B × C", "A × B × C", "Error", "Total"} <= set(components["Component"])
    assert components.loc[components["Component"] != "Total", "Contribution %"].sum() == pytest.approx(100.0)


def test_negative_component_is_zero_truncated_but_raw_value_is_retained():
    frame = pl.DataFrame(
        {
            "y": [0.0, 10.0, 0.0, 10.0],
            "Group": ["a", "a", "b", "b"],
        }
    )
    result = variance_components.variance_components(frame, "y", ["Group"])
    component = _table(result, "Variance Components").set_index("Component").loc["Group"]
    assert component["Raw Estimate"] < 0
    assert component["Variance"] == 0
    assert component["Contribution %"] == 0


def test_unbalanced_or_incomplete_designs_are_rejected():
    frame = _crossed_frame().iloc[:-1]
    with pytest.raises(ValueError, match="unbalanced"):
        variance_components.variance_components(frame, "Strength", ["Machine", "Batch"])
    nested = _nested_frame()
    nested.loc[nested.index[0], "Operator"] = nested.loc[nested.index[-1], "Operator"]
    with pytest.raises(ValueError, match="Nested design"):
        variance_components.variance_components(nested, "Strength", ["Line", "Operator"], design="nested")


def test_variance_components_replay_code_round_trips():
    from statstudio.core import scripting
    from statstudio.core.table import DataTable

    frame = _crossed_frame()
    result = variance_components.variance_components(frame, "Strength", ["Machine", "Batch"])
    code = scripting.analysis_code(result, "table")
    assert "stats.variance_components.variance_components" in code
    table = DataTable(frame, "Replay")
    namespace = {"table": table, "stats": __import__("statstudio.stats", fromlist=["stats"])}
    exec(code, namespace)
    assert namespace["result"].analysis_type == "variance_components"
