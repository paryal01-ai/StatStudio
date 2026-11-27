from __future__ import annotations

import pandas as pd
import pytest
from PySide6.QtWidgets import QApplication

from statstudio.stats.results import AnalysisResult, PlotSpec
from statstudio.ui.reports.report_view import ReportView


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def _view(frame, row_ids, **kwargs):
    result = AnalysisResult(title="Plot", analysis_type="plot")
    result.plots.append(PlotSpec("scatter", {"x": "x", "y": "y"}, data=frame, row_ids=row_ids))
    return ReportView(result, **kwargs), result


def test_report_local_filter_subsets_plot(app):
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0]}, index=[4, 5, 6])
    view, result = _view(frame, [4, 5, 6])
    try:
        assert view.set_local_filter('col("x") > 1.5')
        assert list(result.plots[0].row_ids) == [5, 6]
        assert list(result.plots[0].data.index) == [5, 6]
        assert view.set_local_filter("")
        assert list(result.plots[0].row_ids) == [4, 5, 6]
        assert list(result.plots[0].data.index) == [4, 5, 6]
    finally:
        view.deleteLater()


def test_report_local_filter_rejects_invalid_expression(app):
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0]}, index=[4, 5, 6])
    view, result = _view(frame, [4, 5, 6])
    try:
        assert not view.set_local_filter('col("missing") > 1', silent=True)
        assert list(result.plots[0].row_ids) == [4, 5, 6]
    finally:
        view.deleteLater()


def test_plot_page_local_filter_survives_roundtrip(app, sample_table, tmp_path):
    from statstudio.core.project import Project
    from statstudio.ui.main_window import MainWindow

    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        frame = sample_table.plot_df()
        result = AnalysisResult(title="Graph", analysis_type="plot")
        result.plots.append(PlotSpec("scatter", {"x": "x", "y": "y"}, data=frame, row_ids=list(frame.index)))
        window._show_plot_result(sample_table, result)
        page = window._plot_pages_for_table(sample_table)[-1]
        expression = 'col("x") > 0'
        assert page.set_local_filter(expression)
        window._update_plot_report(page)
        record = window._plot_records[page]
        assert record.params["local_filter"] == expression
        assert sorted(record.params["specs"][0]["row_ids"]) == sorted(frame.index)

        path = tmp_path / "filtered.sst"
        window.project.save(path)
    finally:
        window.close()

    reopened = MainWindow(Project.load(path))
    try:
        table = reopened.project.find_table(sample_table.name)
        page = reopened._plot_pages_for_table(table)[-1]
        assert page.local_filter == expression
        expected = int((frame["x"] > 0).sum())
        assert len(page.result.plots[0].data) == expected
    finally:
        reopened.close()
