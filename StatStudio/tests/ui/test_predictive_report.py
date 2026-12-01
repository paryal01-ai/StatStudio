from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from statstudio.core.project import Project
from statstudio.stats import predictive
from statstudio.stats.results import AnalysisResult
from statstudio.ui.main_window import MainWindow
from statstudio.ui.reports.report_view import ReportView


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def _kinds(result) -> set[str]:
    return {plot.kind for plot in result.plots}


def test_classification_report_keeps_roc_and_saves_predictions(app, sample_table):
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        result = predictive.random_forest(
            sample_table.data,
            "flag",
            ["x", "z"],
            criterion="classification",
            trees=15,
            validation=20,
        )
        view = window.show_result(result)
        assert {"roc", "pr_curve", "calibration", "confusion", "importance"} <= _kinds(result)
        assert result.deferred_plots == []
        buttons = {button.text() for button in view.findChildren(QPushButton)}
        assert "Save Predictions..." in buttons

        window._save_predictions(result)
        saved = next(table for table in window.project.tables if table.name.endswith("Predictions"))
        assert {"Actual", "Prediction", "Split"} <= set(saved.data.columns)
        assert any(column.startswith("Probability:") for column in saved.data.columns)
        assert not any(table.title == "Predictions" for table in result.tables)
    finally:
        window.close()


def test_regression_report_keeps_residuals_and_saves_residuals(app, sample_table):
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        result = predictive.cart(sample_table.data, "y", ["x", "z"], validation=20)
        window.show_result(result)
        assert {"actual_predicted", "residual_fitted", "qq", "residual_order", "tree"} <= _kinds(result)
        assert result.deferred_plots == []

        window._save_predictions(result)
        saved = next(table for table in window.project.tables if table.name.endswith("Predictions"))
        assert {"Actual", "Prediction", "Residual", "Split"} <= set(saved.data.columns)
    finally:
        window.close()


def test_predictive_plots_are_minimized_except_importance(app, sample_table):
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        result = predictive.random_forest(
            sample_table.data,
            "flag",
            ["x", "z"],
            criterion="classification",
            trees=15,
            validation=20,
        )
        view = window.show_result(result)
        entries = {entry["plot"].kind: entry for entry in view._plot_views}

        assert entries["importance"]["collapsed"] is False
        assert entries["importance"]["toggle"].text() == "-"
        assert not entries["importance"]["splitter"].isHidden()

        for kind in ("roc", "pr_curve", "calibration", "confusion", "line"):
            entry = entries[kind]
            assert entry["collapsed"] is True
            assert entry["toggle"].text() == "+"
            assert entry["splitter"].isHidden()
            assert entry["plot"].include_in_report is False
            assert entry["figure"] is None

        included = {plot.kind for plot in result.plots if plot.include_in_report}
        assert included == {"importance"}

        entries["roc"]["toggle"].click()
        assert entries["roc"]["collapsed"] is False
        assert entries["roc"]["toggle"].text() == "-"
        assert not entries["roc"]["splitter"].isHidden()
        assert entries["roc"]["plot"].include_in_report is True
        assert "roc" in {plot.kind for plot in result.plots if plot.include_in_report}
        assert entries["roc"]["figure"] is None
        for _ in range(10):
            app.processEvents()
            if entries["roc"]["figure"] is not None:
                break
        assert entries["roc"]["figure"] is not None

        view.refresh()
        refreshed = {entry["plot"].kind: entry for entry in view._plot_views}
        assert refreshed["importance"]["collapsed"] is False
        assert refreshed["roc"]["collapsed"] is False
        assert refreshed["pr_curve"]["collapsed"] is True

        texts = [label.text() for label in view.findChildren(QLabel)]
        assert not any(text.startswith(("Rows:", "Columns:", "Selected:")) for text in texts)
    finally:
        window.close()


def test_restored_live_predictive_report_keeps_save_predictions(app, sample_table):
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        result = predictive.cart(
            sample_table.data,
            "flag",
            ["x", "z"],
            criterion="classification",
            validation=20,
            max_depth=3,
        )
        result.source_table = sample_table.name
        view = window.show_result(result)
        record = view.report_record
        assert record is not None
        assert window._restore_analysis_report(record)
        restored = window.report_views[-1]
        buttons = {button.text() for button in restored.findChildren(QPushButton)}
        assert "Save Predictions..." in buttons
        entries = {entry["plot"].kind: entry for entry in restored._plot_views}
        assert entries["importance"]["collapsed"] is False
        assert entries["importance"]["plot"].include_in_report is True
        assert entries["roc"]["collapsed"] is True
        assert entries["roc"]["plot"].include_in_report is False
    finally:
        window.close()

def test_predictive_report_without_importance_expands_first_plot_lazily(app, sample_table):
    result = AnalysisResult(title="Predictive", analysis_type="cart")
    result.add_plot(
        "histogram",
        {"column": "x"},
        title="Distribution",
        data=sample_table.plot_df(),
    )
    view = ReportView(result)
    try:
        entry = view._plot_views[0]
        assert entry["collapsed"] is False
        assert entry["toggle"].text() == "-"
        assert not entry["splitter"].isHidden()
        assert entry["plot"].include_in_report is True
        assert entry["figure"] is None
        for _ in range(20):
            app.processEvents()
            if entry["figure"] is not None:
                break
        assert entry["figure"] is not None
    finally:
        view.deleteLater()
