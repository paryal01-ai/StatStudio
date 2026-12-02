from __future__ import annotations

import polars as pl
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from statstudio.core.project import Project, ReportRecord
from statstudio.core.table import DataTable, add_rows
from statstudio.stats.results import AnalysisResult, PlotSpec
from statstudio.ui.dialogs.plot_dialog import PlotDialog
from statstudio.ui.dialogs.stats_dialogs import (
    MultivariateDialog,
    PowerDialog,
    ProportionDialog,
    TimeSeriesDialog,
    WilcoxonDialog,
)
from statstudio.ui.main_window import MainWindow


def _app():
    return QApplication.instance() or QApplication([])


def _table() -> DataTable:
    return DataTable(
        pl.DataFrame(
            {
                "a": [1, 2, 3, 4, 5, 6],
                "b": [2, 3, 4, 5, 6, 7],
                "c": [3, 4, 5, 6, 7, 8],
                "group": ["x", "y", "x", "y", "x", "y"],
            }
        ),
        "T",
    )


def _checked(widget) -> set[str]:
    return {
        widget.item(index).text()
        for index in range(widget.count())
        if widget.item(index).checkState() == Qt.CheckState.Checked
    }


def test_wilcoxon_apply_params_restores_columns():
    _app()
    dialog = WilcoxonDialog(_table())
    dialog.apply_params({"column1": "a", "column2": "c", "alternative": "greater"})
    assert dialog.first_combo.currentData() == "a"
    assert dialog.second_combo.currentData() == "c"
    assert dialog.alternative_combo.currentData() == "greater"
    dialog.deleteLater()


def test_multivariate_apply_params_restores_controls():
    _app()
    dialog = MultivariateDialog(_table())
    dialog.apply_params(
        {
            "n_components": 3,
            "n_clusters": 4,
            "n_factors": 5,
            "method": "QDA",
            "cross_validate": False,
            "response": "group",
            "predictors": ["a", "b"],
        }
    )
    assert dialog.components_spin.value() == 3
    assert dialog.clusters_spin.value() == 4
    assert dialog.factors_spin.value() == 5
    assert dialog.discriminant_method_combo.currentText() == "QDA"
    assert not dialog.cv_check.isChecked()
    assert dialog.class_combo.currentData() == "group"
    assert _checked(dialog.columns) == {"a", "b"}
    dialog.deleteLater()


def test_multivariate_apply_params_restores_canonical_columns():
    _app()
    dialog = MultivariateDialog(_table())
    dialog.apply_params({"x_columns": ["a"], "y_columns": ["b", "c"]})
    assert _checked(dialog.columns) == {"a", "b", "c"}
    assert _checked(dialog.second_columns) == {"b", "c"}
    dialog.deleteLater()


def test_proportion_apply_params_restores_null_proportion():
    _app()
    dialog = ProportionDialog(_table())
    dialog.apply_params({"null_proportion": 0.3})
    assert abs(dialog.null_spin.value() - 0.3) < 1e-9
    dialog.deleteLater()


def test_power_apply_kind_maps_sample_size():
    _app()
    dialog = PowerDialog(_table())
    dialog.apply_kind("power_t_sample_size")
    assert dialog.type_combo.currentText() == "Sample size: t test"
    dialog.deleteLater()


def test_time_series_apply_params_restores_stl_seasonal():
    _app()
    dialog = TimeSeriesDialog(_table())
    dialog.apply_params({"seasonal": 9})
    assert dialog.stl_seasonal_spin.value() == 9
    dialog.deleteLater()


def test_plot_dialog_apply_params_restores_columns():
    _app()
    dialog = PlotDialog(_table(), default_kind="correlation_heatmap")
    dialog.apply_params({"columns": ["a", "b"], "method": "spearman"})
    assert set(dialog.columns_zone.columns()) == {"a", "b"}
    assert dialog._editor_kind() == "correlation_heatmap"
    dialog.deleteLater()


def test_base_apply_params_resets_optional_combo_to_none():
    _app()
    dialog = ProportionDialog(_table())
    dialog.group_combo.setCurrentIndex(dialog.group_combo.findData("group"))
    dialog.apply_params({"group": None})
    assert dialog.group_combo.currentData() is None
    dialog.deleteLater()


def test_linked_data_prep_script_targets_live_table():
    _app()
    window = MainWindow(Project())
    table = DataTable(pl.DataFrame({"a": [1, 2]}), "T")
    window._add_table(table)
    assert window._mutate_table(
        table,
        "Add rows",
        lambda: add_rows(table, 2),
        operation="add_rows",
        journal_params={"count": 2},
    )
    scripts = [script for script in table.scripts if script.analysis_type == ""]
    assert scripts
    assert "add_rows(table" in scripts[-1].code
    assert "_tables[" not in scripts[-1].code
    window.close()


def test_run_script_with_table_applies_rebound_result():
    _app()
    window = MainWindow(Project())
    table = DataTable(pl.DataFrame({"a": [1, 2, 3]}), "T")
    window._add_table(table)
    window.console.run_script_with_table(
        "table = transform.recode_column(table, 'a', {1: 10}, keep_unmapped=True)",
        table,
    )
    assert table.data["a"].tolist()[0] == 10
    window.close()


def test_delete_table_closes_plot_page_and_removes_record(monkeypatch):
    _app()
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *args, **kwargs: None))
    window = MainWindow(Project())
    first = DataTable(pl.DataFrame({"x": [1, 2, 3, 4]}), "A")
    second = DataTable(pl.DataFrame({"x": [5, 6, 7, 8]}), "B")
    window._add_table(first)
    window._add_table(second)
    result = AnalysisResult(title="Graph", analysis_type="plot", source_table="A")
    result.plots.append(PlotSpec("histogram", {"column": "x"}, title="Histogram", data=first.plot_df()))
    window._show_plot_result(first, result)
    assert window._plot_pages_for_table(first)
    assert any(record.kind == "plot_page" and record.source_table == "A" for record in window.project.reports)
    window._activate_document(window._table_documents[first])
    window._delete_table()
    assert first not in window.project.tables
    assert not window._plot_pages_for_table(first)
    assert not any(record.kind == "plot_page" and record.source_table == "A" for record in window.project.reports)
    assert second in window.project.tables
    window.close()


def test_plot_page_recompute_persists_fresh_specs():
    _app()
    window = MainWindow(Project())
    table = DataTable(pl.DataFrame({"x": [1, 2, 3, 4, 5]}), "T")
    window._add_table(table)
    record = ReportRecord(
        title="Graph — T",
        html="",
        kind="plot_page",
        source_table="T",
        params={
            "specs": [
                {
                    "kind": "histogram",
                    "params": {"column": "x"},
                    "title": "Histogram",
                    "row_ids": [0, 1],
                }
            ]
        },
    )
    rebuilt = window._recompute_record(record)
    window._apply_recomputed_record(record, rebuilt)
    spec = record.params["specs"][0]
    assert spec["kind"] == "histogram"
    assert spec["row_ids"] == [0, 1]
    window.close()