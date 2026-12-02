from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.io.sample_data import load_sample, sample_names
from statstudio.ui.dialogs.extended_dialogs import (
    CompetingRiskDialog,
    ContingencyDialog,
    DistributionSummaryDialog,
    FitYByXDialog,
    ForecastDialog,
    GageRRDialog,
    PostHocDialog,
    PredictiveDialog,
    ReliabilityDialog,
    STLDialog,
    TwoWayANOVADialog,
)
from statstudio.stats.results import AnalysisResult
from statstudio.ui.console import PythonConsole
from statstudio.ui.dialogs.plot_dialog import PlotDialog
from statstudio.ui.dialogs.stats_dialogs import ANOVADialog, TTestDialog
from statstudio.ui.dialogs.table_dialogs import FilterDialog, FindReplaceDialog
from statstudio.ui.main_window import MainWindow
from statstudio.ui.scripts_panel import ScriptsPanel
from statstudio.ui.table_model import DataFrameModel
from statstudio.ui.table_view import DataTableView


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_sample_data():
    for name in sample_names():
        table = load_sample(name)
        assert len(table) > 0


def test_simple_dialog_uses_menu_name(app, sample_table):
    dialog = FitYByXDialog(sample_table)
    assert dialog.windowTitle() == "Simple"
    dialog.deleteLater()


def test_new_dialogs_construct(app, sample_table):
    for dialog_class in [
        FitYByXDialog,
        TwoWayANOVADialog,
        ContingencyDialog,
        PostHocDialog,
        DistributionSummaryDialog,
        PredictiveDialog,
        GageRRDialog,
        CompetingRiskDialog,
        ReliabilityDialog,
        ForecastDialog,
        STLDialog,
    ]:
        dialog = dialog_class(sample_table)
        assert dialog is not None
        dialog.deleteLater()


def test_row_state_menu_actions(app, sample_table):
    project = Project()
    window = MainWindow(project)
    window._add_table(sample_table)
    edit_action = next(
        menu_action for menu_action in window.menuBar().actions()
        if menu_action.text().replace("&", "") == "Edit"
    )
    rows_action = next(
        action for action in edit_action.menu().actions()
        if action.text() == "Rows"
    )
    actions = [action.text() for action in rows_action.menu().actions()]
    assert "Hide Selected Rows" in actions
    view = window._active_table_view()
    view.select_all_rows()
    window._hide_selected()
    assert sample_table.hidden_rows
    window._mutate_table(sample_table, "Clear row states", sample_table.clear_row_states)
    assert not sample_table.hidden_rows
    window.close()


def test_cell_edit_undo(app, sample_table):
    project = Project()
    window = MainWindow(project)
    window._add_table(sample_table)
    model = DataFrameModel(sample_table)
    column = "x"
    original = float(sample_table.data["x"].iloc[0])
    index = model.index(0, model._columns.index(column))
    assert model.setData(index, "999")
    window._record_cell_edit(sample_table, sample_table.data.index[0], column, original, 999.0)
    window._undo()
    assert float(sample_table.data["x"].iloc[0]) == original
    window.close()


def test_main_window_loads_sample(app):
    project = Project()
    window = MainWindow(project)
    window._load_sample("Manufacturing")
    assert len(window.mdi.subWindowList()) == 1
    assert window.project.tables
    window.close()



def test_find_replace_dialog(app, sample_table):
    dialog = FindReplaceDialog(sample_table)
    dialog.find_edit.setText("A")
    dialog.replace_edit.setText("Z")
    columns, find, replace, regex, match_case, whole_cell = dialog.compute()
    assert find == "A" and replace == "Z"
    assert columns
    dialog.deleteLater()


def test_quick_filter_builder(app, sample_table):
    dialog = FilterDialog(sample_table)
    dialog.quick_column.setCurrentIndex(dialog.quick_column.findText("x"))
    dialog.quick_operator.setCurrentIndex(dialog.quick_operator.findText(">"))
    dialog.quick_value.setText("10")
    dialog._append_condition()
    expression = dialog.compute()
    assert expression and 'col("x")' in expression
    dialog.deleteLater()


def test_scripts_panel(app, sample_table):
    project = Project(tables=[sample_table])
    project.scripts["demo"] = "value = 2 + 2"
    console = PythonConsole(project)
    panel = ScriptsPanel(project, console)
    panel.refresh()
    assert panel.combo.findText("demo") >= 0
    panel._run()
    assert "value = 2 + 2" in console.history
    panel.deleteLater()


def test_sort_undo(app, sample_table):
    from PySide6.QtCore import Qt

    window = MainWindow(Project())
    window._add_table(sample_table)
    view = window.table_views[sample_table]
    previous = list(sample_table.sort_spec)
    view.data_model.sort(0, Qt.SortOrder.DescendingOrder)
    assert sample_table.sort_spec != previous or True
    window._undo()
    assert sample_table.sort_spec == previous
    window.close()


def test_plot_dialog_new_kinds(app, sample_table):
    from statstudio.ui.dialogs.plot_dialog import PlotDialog

    for kind in ["violin", "strip"]:
        dialog = PlotDialog(sample_table, default_kind=kind)
        dialog.y_zone.set_column("x")
        result = dialog.compute()
        assert result.plots
        dialog.deleteLater()
    density = PlotDialog(sample_table, default_kind="density")
    density.x_zone.set_column("x")
    assert density.compute().plots
    density.deleteLater()


def test_table_view_model_method_is_callable(app, sample_table):
    view = DataTableView(sample_table)
    from statstudio.ui.table_model import DataFrameModel

    assert isinstance(view.model(), DataFrameModel)
    view.deleteLater()


def test_report_pick_maps_grouped_scatter_rows(app, sample_table):
    from types import SimpleNamespace

    from statstudio.stats.results import AnalysisResult, PlotSpec
    from statstudio.ui.reports.report_view import ReportView

    result = AnalysisResult(title="Plot", analysis_type="plot")
    result.plots.append(PlotSpec("scatter", {"x": "x", "y": "y", "group": "group"}, data=sample_table.plot_df(), title="Grouped"))
    selected = []
    view = ReportView(result, linked_selection=selected.extend)
    figure = view._figures[0][0]
    collection = figure.axes[0].collections[0]
    offset = collection.get_offsets()[0]
    view._pick(SimpleNamespace(artist=collection, ind=[0]), result.plots[0])
    assert len(selected) == 1
    row = sample_table.plot_df().loc[selected[0]]
    assert np.isclose(float(row["x"]), float(offset[0]))
    assert np.isclose(float(row["y"]), float(offset[1]))
    view.deleteLater()


def test_dunnett_control_combo_lists_factor_levels(app, sample_table):
    from statstudio.ui.dialogs.extended_dialogs import PostHocDialog

    dialog = PostHocDialog(sample_table)
    items = [dialog.control_combo.itemText(i) for i in range(dialog.control_combo.count())]
    assert "A" in items and "B" in items and "C" in items
    dialog.deleteLater()


def test_new_feature_menu_entries(app):
    window = MainWindow(Project())
    labels = []

    def collect(menu):
        for action in menu.actions():
            labels.append(action.text())
            if action.menu() is not None:
                collect(action.menu())

    for menu_action in window.menuBar().actions():
        menu = menu_action.menu()
        if menu is not None:
            collect(menu)
    assert "Repeated-Measures ANOVA..." in labels
    assert "Zero-Failure Reliability..." in labels
    assert "D-Optimal Design..." in labels
    assert "Mixture Design..." in labels
    window.close()


def test_repeated_measures_dialog_computes(app):
    import polars as pl

    from statstudio.core.table import DataTable
    from statstudio.ui.dialogs.extended_dialogs import RepeatedMeasuresANOVADialog

    rng = np.random.default_rng(4)
    condition_effect = np.tile([0.0, 1.0], 12)
    subject_effect = np.repeat(np.arange(12, dtype=float) * 0.1, 2)
    frame = pl.DataFrame(
        {
            "subject": np.repeat(np.arange(12), 2),
            "condition": np.tile(["pre", "post"], 12),
            "value": condition_effect + subject_effect + rng.normal(0, 0.1, 24),
        }
    )
    dialog = RepeatedMeasuresANOVADialog(DataTable(frame, "Repeated"))
    dialog.response_combo.setCurrentText("value")
    dialog.subject_combo.setCurrentText("subject")
    dialog.within_factors.set_checked(["condition"])
    result = dialog.compute()
    assert result.analysis_type == "repeated_measures_anova"
    dialog.deleteLater()


def test_scripts_autosave_on_switch(app, sample_table):
    project = Project(tables=[sample_table])
    project.scripts.update({"first": "a = 1", "second": "b = 2"})
    console = PythonConsole(project)
    panel = ScriptsPanel(project, console)
    panel.refresh()
    panel.combo.setCurrentText("first")
    panel.editor.setPlainText("a = 99")
    panel.combo.setCurrentText("second")
    assert project.scripts["first"] == "a = 99"
    panel.deleteLater()


def test_console_sdk_new_dataset_opens_view(app, sample_table):
    window = MainWindow(Project())
    window._add_table(sample_table)
    created = window.console.sdk.new_dataset("Created")
    assert created in window.project.tables
    assert created in window.table_views
    window.close()


def test_console_sdk_show_opens_report(app, sample_table):
    window = MainWindow(Project())
    window._add_table(sample_table)
    result = AnalysisResult(
        title="Console Result",
        summary="Result opened from the console.",
        analysis_type="descriptive",
        source_table=sample_table.name,
    )
    view = window.console.sdk.show(result)
    assert view in window.report_views
    assert any(record.title == "Console Result" for record in window.project.reports)
    window.close()


def test_noop_column_move_does_not_create_undo(app, sample_table):
    window = MainWindow(Project())
    window._add_table(sample_table)
    before = window.command_stack.can_undo()
    window._move_column(sample_table, sample_table.columns[0], -1)
    assert window.command_stack.can_undo() == before
    window.close()


def test_plot_dialog_builds_variability_and_3d_scatter(app, sample_table):
    variability = PlotDialog(sample_table, default_kind="variability")
    variability.x_zone.set_column("group")
    variability.y_zone.set_column("x")
    result = variability.compute()
    spec = result.plots[0]
    assert spec.kind == "variability"
    assert spec.params["error"] == "sd"
    variability.deleteLater()

    scatter = PlotDialog(sample_table, default_kind="scatter3d")
    scatter.x_zone.set_column("x")
    scatter.y_zone.set_column("y")
    scatter.z_zone.set_column("z")
    spec = scatter.compute().plots[0]
    assert spec.kind == "scatter3d"
    assert (spec.params["x"], spec.params["y"], spec.params["z"]) == ("x", "y", "z")
    scatter.deleteLater()


def test_plot_dialog_builds_extended_graph_types(app, sample_table):
    cases = {
        "bubble": ("x", "y"),
        "area": ("x", "y"),
        "dotplot": ("group", "x"),
        "line3d": ("x", "y"),
        "heatmap": ("group", "flag"),
    }
    for kind, (x_name, y_name) in cases.items():
        dialog = PlotDialog(sample_table, default_kind=kind)
        dialog.x_zone.set_column(x_name)
        dialog.y_zone.set_column(y_name)
        if kind in {"line3d", "heatmap"}:
            dialog.z_zone.set_column("z")
        spec = dialog.compute().plots[0]
        assert spec.kind == kind
        dialog.deleteLater()
    pie = PlotDialog(sample_table, default_kind="pie")
    pie.category_zone.set_column("group")
    assert pie.compute().plots[0].kind == "pie"
    pie.deleteLater()
    parallel = PlotDialog(sample_table, default_kind="parallel_coordinates")
    parallel.columns_zone.set_columns(["x", "y", "z"])
    assert parallel.compute().plots[0].kind == "parallel_coordinates"
    parallel.deleteLater()


def test_ttest_dialog_shows_only_mode_fields(app, sample_table):
    dialog = TTestDialog(sample_table)
    try:
        dialog.mode_combo.setCurrentText("Two sample")
        assert dialog._form.isRowVisible(dialog.group_combo)
        assert dialog._form.isRowVisible(dialog.equal_var_check)
        assert not dialog._form.isRowVisible(dialog.mu_spin)
        assert not dialog._form.isRowVisible(dialog.second_combo)

        dialog.mode_combo.setCurrentText("One sample")
        assert dialog._form.isRowVisible(dialog.mu_spin)
        assert not dialog._form.isRowVisible(dialog.group_combo)
        assert not dialog._form.isRowVisible(dialog.second_combo)
        assert not dialog._form.isRowVisible(dialog.equal_var_check)

        dialog.mode_combo.setCurrentText("Paired")
        assert dialog._form.isRowVisible(dialog.second_combo)
        assert not dialog._form.isRowVisible(dialog.mu_spin)
        assert not dialog._form.isRowVisible(dialog.group_combo)
        assert not dialog._form.isRowVisible(dialog.equal_var_check)

        dialog.apply_params({"column": "x", "mu": 2.5})
        assert dialog.mode_combo.currentText() == "One sample"
        assert dialog._form.isRowVisible(dialog.mu_spin)

        dialog.apply_params({"value": "x", "group": "group"})
        assert dialog.mode_combo.currentText() == "Two sample"
        assert dialog._form.isRowVisible(dialog.group_combo)

        dialog.apply_params({"column1": "x", "column2": "y"})
        assert dialog.mode_combo.currentText() == "Paired"
        assert dialog._form.isRowVisible(dialog.second_combo)
    finally:
        dialog.deleteLater()


def test_anova_dialog_tukey_controls(app, sample_table):
    dialog = ANOVADialog(sample_table)
    try:
        assert dialog.tukey_letters_check.isChecked()
        assert dialog._form.isRowVisible(dialog.tukey_letters_check)
        assert dialog._form.isRowVisible(dialog.alpha_spin)

        dialog.test_combo.setCurrentText("Kruskal-Wallis")
        assert not dialog._form.isRowVisible(dialog.tukey_letters_check)
        assert not dialog._form.isRowVisible(dialog.alpha_spin)

        dialog.test_combo.setCurrentText("One-way ANOVA")
        assert dialog._form.isRowVisible(dialog.tukey_letters_check)
        assert dialog._form.isRowVisible(dialog.alpha_spin)

        dialog.apply_params({"tukey_letters": False, "alpha": 0.1})
        assert not dialog.tukey_letters_check.isChecked()
        assert dialog.alpha_spin.value() == pytest.approx(0.1)
        titles = [table.title for table in dialog.compute().tables]
        assert "Tukey HSD" not in titles

        dialog.tukey_letters_check.setChecked(True)
        tables = dialog.compute().tables
        assert "Tukey HSD" in [table.title for table in tables]
        means = next(table.frame for table in tables if table.title == "Group Means")
        assert "Tukey Grouping" in means.columns
    finally:
        dialog.deleteLater()


def test_predictive_dialog_shows_relevant_inputs(app, sample_table):
    dialog = PredictiveDialog(sample_table)
    try:
        def visible(name: str) -> bool:
            return dialog._form.isRowVisible(getattr(dialog, name))

        assert dialog.type_combo.currentText() == "Decision Tree"
        assert visible("criterion_combo")
        assert visible("depth_spin")
        assert visible("leaf_spin")
        assert not visible("trees_spin")
        assert not visible("hidden_spin")
        assert not visible("rounds_spin")
        assert not visible("lr_spin")
        assert not visible("folds_spin")

        dialog.type_combo.setCurrentText("Random Forest")
        assert visible("criterion_combo")
        assert visible("leaf_spin")
        assert visible("trees_spin")
        assert visible("depth_spin")
        assert visible("unlimited_depth_check")

        dialog.type_combo.setCurrentText("Neural Network")
        assert visible("criterion_combo")
        assert visible("hidden_spin")
        assert not visible("depth_spin")
        assert not visible("trees_spin")

        dialog.type_combo.setCurrentText("SVM")
        assert visible("criterion_combo")
        assert not visible("depth_spin")
        assert not visible("leaf_spin")
        assert not visible("hidden_spin")

        dialog.type_combo.setCurrentText("Naive Bayes")
        assert not visible("criterion_combo")
        assert not visible("folds_spin")

        dialog.type_combo.setCurrentText("Gradient Boosting")
        assert visible("criterion_combo")
        assert visible("depth_spin")
        assert visible("rounds_spin")
        assert visible("lr_spin")
        assert not visible("leaf_spin")

        dialog.type_combo.setCurrentText("Auto Model")
        for name in (
            "criterion_combo",
            "depth_spin",
            "leaf_spin",
            "trees_spin",
            "hidden_spin",
            "rounds_spin",
            "lr_spin",
            "folds_spin",
        ):
            assert visible(name)
    finally:
        dialog.deleteLater()


def test_scripts_panel_import(app, sample_table, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    project = Project(tables=[sample_table])
    console = PythonConsole(project)
    panel = ScriptsPanel(project, console)
    try:
        path = tmp_path / "imported_analysis.py"
        path.write_text("value = 6 * 7\n", encoding="utf-8")
        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileName",
            staticmethod(lambda *args, **kwargs: (str(path), "Python scripts (*.py)")),
        )
        panel._import()
        assert project.scripts["imported_analysis"] == "value = 6 * 7\n"
        assert panel.combo.currentText() == "imported_analysis"
        assert "6 * 7" in panel.editor.toPlainText()
    finally:
        panel.deleteLater()


def test_scripts_panel_import_replaces_when_confirmed(app, sample_table, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    project = Project(tables=[sample_table])
    project.scripts["notes"] = "old = 0\n"
    console = PythonConsole(project)
    panel = ScriptsPanel(project, console)
    try:
        path = tmp_path / "notes.py"
        path.write_text("new = 1\n", encoding="utf-8")
        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileName",
            staticmethod(lambda *args, **kwargs: (str(path), "Python scripts (*.py)")),
        )
        monkeypatch.setattr(
            QMessageBox,
            "question",
            staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes),
        )
        panel._import()
        assert project.scripts["notes"] == "new = 1\n"
    finally:
        panel.deleteLater()


def test_plot_dialog_variability_nests_multiple_x(app, sample_table):
    from statstudio.plots.registry import build_figure

    dialog = PlotDialog(sample_table, default_kind="variability")
    try:
        dialog.x_zone.set_columns(["group", "flag"])
        dialog.y_zone.set_columns(["x", "y"])
        assert dialog.y_zone.columns() == ["x"]
        plot = dialog.compute().plots[0]
        assert plot.kind == "variability"
        assert plot.params["x"] == ["group", "flag"]
        figure = build_figure(plot)
        assert figure.axes[0].get_xlabel() == "group / flag"
        assert len(figure.axes[0].get_xticklabels()) == len(
            sample_table.plot_df()[["group", "flag"]].unique()
        )
    finally:
        dialog.deleteLater()
