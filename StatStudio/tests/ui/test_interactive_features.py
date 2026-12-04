from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project, ReportRecord
from statstudio.stats import descriptive
from statstudio.stats.results import AnalysisResult, PlotSpec
from statstudio.ui.dialogs.plot_dialog import ColumnSwitcherDialog, PlotDialog
from statstudio.ui.dialogs.table_dialogs import ColumnManagerDialog, ColumnPropertiesDialog, FormulaDialog, SimpleRecodeDialog
from statstudio.ui.main_window import MainWindow


def _app():
    return QApplication.instance() or QApplication([])


def test_plot_dialog_roles_accept_dropped_columns(sample_table):
    _app()
    dialog = PlotDialog(sample_table, default_kind="scatter")
    for zone in (dialog.x_zone, dialog.y_zone, dialog.group_zone, dialog.facet_zone):
        assert zone.acceptDrops()
    assert dialog.column_palette.count() == len(sample_table.columns)
    dialog.deleteLater()


def test_column_switcher_reports_updated_params(sample_table):
    _app()
    result = AnalysisResult(title="Graph", analysis_type="plot_page", source_table=sample_table.name)
    result.plots.append(PlotSpec("scatter", {"x": "x", "y": "y", "group": "group"}, title="Scatter", data=sample_table.plot_df()))
    dialog = ColumnSwitcherDialog(sample_table, result.plots)
    for row in range(dialog.widget.rowCount()):
        combo = dialog.widget.cellWidget(row, 2)
        if dialog.widget.item(row, 1).text() == "X":
            combo.setCurrentIndex(combo.findData("z"))
    dialog.accept()
    assert dialog.result[0]["x"] == "z"
    assert dialog.result[0]["y"] == "y"
    dialog.deleteLater()


def test_report_view_refresh_rebuilds_plot(sample_table):
    _app()
    result = AnalysisResult(title="Graph", analysis_type="plot_page", source_table=sample_table.name)
    result.plots.append(PlotSpec("histogram", {"column": "x"}, title="Histogram", data=sample_table.plot_df()))
    from statstudio.ui.reports.report_view import ReportView

    view = ReportView(result)
    assert len(view._plot_views) == 1
    result.plots[0].params = {"column": "y"}
    view.refresh()
    assert len(view._plot_views) == 1
    assert view.result.plots[0].params["column"] == "y"
    view.deleteLater()


def test_formula_editor_column_picker_and_completion(sample_table):
    _app()
    dialog = FormulaDialog(sample_table)
    assert dialog.expression_edit._completer is not None
    dialog._insert_column_reference()
    assert dialog.expression_edit.toPlainText() == 'col("x")'
    dialog.deleteLater()


def test_column_manager_reports_specs_and_recodes(sample_table):
    _app()
    dialog = ColumnManagerDialog(sample_table)
    dialog.widget.selectRow(0)
    recode = SimpleRecodeDialog(sample_table, "group")
    recode.result = {"A": "Alpha"}
    dialog._recodes["group"] = recode.result
    result = dialog.compute()
    assert set(result["specs"]) == set(sample_table.columns)
    assert result["recodes"]["group"] == {"A": "Alpha"}
    assert result["specs"]["x"]["data_type"] in {"numeric", "categorical", "text", "date"}
    dialog.deleteLater()


def test_simple_recode_roundtrips_missing(sample_table):
    _app()
    dialog = SimpleRecodeDialog(sample_table, "group", existing={"A": None, "B": "Beta"})
    rows = {dialog.widget.item(row, 0).text(): row for row in range(dialog.widget.rowCount())}
    assert dialog.widget.item(rows["A"], 1).text() == "missing"
    assert dialog.widget.item(rows["B"], 1).text() == "Beta"
    assert dialog.widget.item(rows["C"], 1).text() == ""
    dialog.accept()
    assert dialog.result == {"A": None, "B": "Beta"}
    dialog.deleteLater()


def test_completion_functions_take_precedence_over_column_names():
    from statstudio.ui.formula_editor import completion_model

    _model, insert_map = completion_model(["mean"])
    assert insert_map["mean"] == "mean("


def test_report_refresh_closes_old_figures(sample_table, monkeypatch):
    _app()
    import matplotlib.pyplot as plt

    from statstudio.ui.reports.report_view import ReportView

    result = AnalysisResult(title="Graph", analysis_type="plot_page", source_table=sample_table.name)
    result.plots.append(PlotSpec("histogram", {"column": "x"}, title="Histogram", data=sample_table.plot_df()))
    view = ReportView(result)
    old_figures = [figure for figure, _canvas in view._figures]
    closed = []
    monkeypatch.setattr(plt, "close", lambda figure=None: closed.append(figure))
    view.refresh()
    assert len(view._figures) == 1
    assert all(figure in closed for figure in old_figures)
    view.deleteLater()


def test_interactive_html_embeds_plotly(sample_table):
    pytest.importorskip("plotly")
    _app()
    result = AnalysisResult(title="Graph", analysis_type="plot", source_table=sample_table.name)
    result.plots.append(PlotSpec("scatter", {"x": "x", "y": "y"}, title="Scatter", data=sample_table.plot_df()))
    html = result.to_html(include_plots=True, interactive=True)
    assert "plotly" in html.lower()
    assert "Plotly.newPlot" in html


def test_headless_recompute_and_apply(sample_table):
    _app()
    window = MainWindow(Project())
    window._add_table(sample_table)
    result = descriptive.describe(sample_table.data, ["x", "y"])
    record = ReportRecord(
        title=result.title,
        html="",
        kind=result.analysis_type,
        source_table=sample_table.name,
        params=dict(result.params),
    )
    recomputed = window._recompute_record(record)
    assert recomputed is not None
    assert recomputed.analysis_type == "descriptive"
    window._apply_recomputed_record(record, recomputed)
    assert record.html
    assert record.data_hash == window._table_hash(sample_table)
    window.close()


def test_plot_page_headless_rebuild(sample_table):
    _app()
    window = MainWindow(Project())
    window._add_table(sample_table)
    record = ReportRecord(
        title="Graph — Sample",
        html="",
        kind="plot_page",
        source_table=sample_table.name,
        params={"specs": [{"kind": "histogram", "params": {"column": "x"}, "title": "Histogram", "row_ids": list(sample_table.plot_df().index)}]},
    )
    rebuilt = window._recompute_record(record)
    assert rebuilt is not None
    assert len(rebuilt.plots) == 1
    assert len(rebuilt.plots[0].data) == len(sample_table.plot_df())
    window.close()


def test_column_properties_exposes_format_and_missing_values(sample_table):
    _app()
    dialog = ColumnPropertiesDialog(sample_table, "x")
    dialog.format_edit.setText(".2f")
    dialog.missing_edit.setText("-999, NA")
    values = dialog.compute()
    assert values["format"] == ".2f"
    assert values["missing_values"] == [-999, "NA"]
    dialog.deleteLater()


def test_column_properties_rejects_continuous_for_categorical(sample_table):
    _app()
    dialog = ColumnPropertiesDialog(sample_table, "group")
    dialog.data_type_combo.setCurrentText("categorical")
    dialog.modeling_combo.setCurrentText("continuous")
    values = dialog.compute()
    assert values["data_type"] == "categorical"
    assert values["modeling_type"] == "nominal"
    dialog.deleteLater()


def test_formula_error_badge_in_model(sample_table):
    _app()
    sample_table.specs["x"].formula = 'col("missing")'
    sample_table.recompute_formulas()
    from statstudio.ui.table_view import DataTableView

    view = DataTableView(sample_table)
    model = view.model()
    assert model.headerData(0, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole).startswith("(!)")
    index = model.index(0, 0)
    assert model.data(index, Qt.ItemDataRole.BackgroundRole) is not None
    assert "Formula error" in model.data(index, Qt.ItemDataRole.ToolTipRole)
    view.deleteLater()
