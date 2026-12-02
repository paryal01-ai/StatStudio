from __future__ import annotations

import polars as pl

from statstudio.stats import multivariate, quality, timeseries
from statstudio.stats.results import AnalysisResult


def _table(result, title):
    return next(table for table in result.tables if table.title == title)


def test_control_chart_data_table_is_hidden_from_report(sample_frame):
    result = quality.control_chart(sample_frame, "x")
    table = _table(result, "Control Chart Data")
    assert table.include_in_report is False
    html = result.to_html(include_plots=False)
    assert "Control Chart Data" not in html


def test_multivariate_score_tables_are_hidden_but_summary_tables_remain(sample_frame):
    result = multivariate.pca(sample_frame, ["x", "y", "z"])
    assert _table(result, "Component Scores (first rows)").include_in_report is False
    assert _table(result, "Explained Variance").include_in_report is True
    html = result.to_html(include_plots=False)
    assert "Component Scores" not in html
    assert "Explained Variance" in html


def test_decomposition_components_table_is_hidden_from_report(sample_frame):
    result = timeseries.decomposition(sample_frame, "x", period=4)
    assert _table(result, "Components").include_in_report is False
    html = result.to_html(include_plots=False)
    assert "Components" not in html


def test_tables_are_visible_in_reports_by_default():
    result = AnalysisResult(title="Summary")
    result.add_table("Summary", pl.DataFrame({"a": [1, 2]}))
    assert result.tables[0].include_in_report is True
    assert "Summary" in result.to_html(include_plots=False)
