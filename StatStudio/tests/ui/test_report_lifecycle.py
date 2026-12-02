from __future__ import annotations

import polars as pl
from PySide6.QtWidgets import QApplication, QLabel, QTableWidgetSelectionRange

from statstudio.core.project import Project
from statstudio.core.table import DataTable
from statstudio.stats import descriptive
from statstudio.stats.results import AnalysisResult
from statstudio.ui.main_window import MainWindow
from statstudio.ui.reports.report_view import CopyableTableWidget, ReportView


def _app():
    return QApplication.instance() or QApplication([])


def _make_report(window: MainWindow):
    table = DataTable(pl.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6], "g": ["a", "b", "a"]}), "T")
    window._add_table(table)
    result = descriptive.describe(table.data, ["x", "y"], "g")
    result.source_table = table.name
    view = window.show_result(result)
    return table, view, view.report_record


def test_report_delete_button_deletes_record(monkeypatch):
    _app()
    window = MainWindow(Project())
    window.show()
    table, view, record = _make_report(window)
    _app().processEvents()
    assert any(item is record for item in window.project.reports)
    import statstudio.ui.main_window as main_window

    monkeypatch.setattr(
        main_window.QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: main_window.QMessageBox.StandardButton.Yes),
    )
    view.window_controls.delete_button.click()
    _app().processEvents()
    assert all(item is not record for item in window.project.reports)
    assert all(widget is not view for widget in window._windows)
    window._mark_project_clean()
    window.close()


def test_report_minimize_closes_view_keeps_report():
    _app()
    window = MainWindow(Project())
    window.show()
    table, view, record = _make_report(window)
    _app().processEvents()
    view.window_controls.minimize_button.click()
    _app().processEvents()
    assert any(item is record for item in window.project.reports)
    assert all(widget is not view for widget in window._windows)
    window._mark_project_clean()
    window.close()


def test_summary_table_context_menu_copies_full_table():
    _app()
    frame = pl.DataFrame({"a": range(600), "b": ["x"] * 600})
    result = AnalysisResult(title="Summary", analysis_type="summary")
    result.add_table("Descriptive", frame)
    view = ReportView(result)
    try:
        table = view.findChild(CopyableTableWidget)
        assert table is not None
        assert table.rowCount() == 500
        menu = table.build_context_menu()
        texts = [action.text() for action in menu.actions()]
        assert "Copy Table" in texts
        assert "Export Table as CSV..." in texts
        assert "Export Table as Excel..." in texts
        copy_action = next(action for action in menu.actions() if action.text() == "Copy Table")
        copy_action.trigger()
        text = QApplication.clipboard().text()
        assert text.splitlines()[0] == "a\tb"
        assert "599\tx" in text
    finally:
        view.deleteLater()


def test_summary_formula_can_be_copied_from_context_menu():
    _app()
    result = AnalysisResult(title="Regression", analysis_type="summary")
    result.summary = "R² = 0.9. Formula: y ~ x + z"
    view = ReportView(result)
    try:
        label = next(label for label in view.findChildren(QLabel) if "Formula:" in label.text())
        menu = view.build_summary_context_menu(label, "y ~ x + z")
        copy_action = next(action for action in menu.actions() if action.text() == "Copy Formula")
        copy_action.trigger()
        assert QApplication.clipboard().text() == "y ~ x + z"
    finally:
        view.deleteLater()


def test_all_result_tables_are_visible_by_default():
    _app()
    result = AnalysisResult(title="Summary", analysis_type="summary")
    result.add_table("Descriptive", pl.DataFrame({"a": range(20), "b": ["x"] * 20}))
    result.add_table("Second", pl.DataFrame({"c": [1, 2]}))
    view = ReportView(result)
    try:
        tables = view.findChildren(CopyableTableWidget)
        assert len(tables) == 2
        assert all(not table.parentWidget().isHidden() for table in tables)
        assert all(not section.isHidden() for section in view._table_sections.values())
        assert not hasattr(view, "add_table_button")
        assert not hasattr(view, "add_table_menu")
        menu = tables[0].build_context_menu()
        assert "Hide Table" not in [action.text() for action in menu.actions()]
        view.refresh()
        _app().processEvents()
        assert len(view._table_sections) == 2
        assert all(not section.isHidden() for section in view._table_sections.values())
    finally:
        view.deleteLater()


def test_table_export_uses_full_frame(monkeypatch, tmp_path):
    _app()
    frame = pl.DataFrame({"a": range(600), "b": ["x"] * 600})
    result = AnalysisResult(title="Summary", analysis_type="summary")
    result.add_table("Descriptive", frame)
    view = ReportView(result)
    try:
        table = view.findChild(CopyableTableWidget)
        assert table is not None
        target = tmp_path / "descriptive.csv"
        monkeypatch.setattr(
            "statstudio.ui.reports.report_view.QFileDialog.getSaveFileName",
            lambda *args, **kwargs: (str(target), "CSV (*.csv)"),
        )
        table.export_csv()
        text = target.read_text(encoding="utf-8")
        assert text.splitlines()[0] == "a,b"
        assert "599,x" in text
    finally:
        view.deleteLater()


def test_saved_analysis_reopens_live_and_restores_table_state(tmp_path):
    _app()
    window = MainWindow(Project())
    try:
        table, view, record = _make_report(window)
        path = window.project.save(tmp_path / "live-report.sst")
    finally:
        window._mark_project_clean()
        window.close()

    reopened = MainWindow(Project.load(path))
    try:
        live = [item for item in reopened.report_views if isinstance(item, ReportView)]
        assert live
        report = live[0]
        assert report.report_record is not None
        assert report.report_record.kind == record.kind
        assert report.result.tables
        first_table = report.findChild(CopyableTableWidget)
        assert first_table is not None
        assert not first_table.parentWidget().isHidden()
    finally:
        reopened._mark_project_clean()
        reopened.close()


def test_opening_already_open_report_activates_existing_view():
    _app()
    window = MainWindow(Project())
    try:
        _table, view, record = _make_report(window)
        count = len(window.report_views)
        window._open_saved_report(record)
        assert len(window.report_views) == count
        assert window.report_views[-1] is view
        assert all(not section.isHidden() for section in view._table_sections.values())
    finally:
        window._mark_project_clean()
        window.close()


def test_summary_table_selection_can_be_copied():
    _app()
    frame = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "z"]})
    result = AnalysisResult(title="Summary", analysis_type="summary")
    result.add_table("Descriptive", frame)
    view = ReportView(result)
    try:
        table = view.findChild(CopyableTableWidget)
        assert table is not None
        table.setRangeSelected(QTableWidgetSelectionRange(0, 0, 1, 1), True)
        table.copy_selection()
        expected = "\n".join(
            "\t".join(table.item(row, column).text() for column in (0, 1))
            for row in (0, 1)
        )
        assert QApplication.clipboard().text() == expected
    finally:
        view.deleteLater()
