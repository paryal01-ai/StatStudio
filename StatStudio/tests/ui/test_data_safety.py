from __future__ import annotations

import os

import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import statstudio.ui.main_window as main_window
from statstudio.core.project import Project
from statstudio.core.table import DataTable
from statstudio.ui.main_window import MainWindow
from statstudio.ui.table_model import DataFrameModel
from statstudio.ui.table_view import DataTableView


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_add_table_marks_dirty_and_save_clears_table_flags(app, tmp_path, monkeypatch):
    window = MainWindow(Project())
    table = DataTable(pd.DataFrame({"x": [1.0, 2.0]}), "T")
    window._add_table(table)
    assert window._has_unsaved_changes()

    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(tmp_path / "p.sst"), ""))
    assert window._save_project()
    assert not window._has_unsaved_changes()
    assert not table.modified
    window.close()


def test_new_project_requires_confirmation_and_cancel_keeps_data(app, sample_table, monkeypatch):
    window = MainWindow(Project())
    window._add_table(sample_table)
    assert window._has_unsaved_changes()

    monkeypatch.setattr(
        main_window.QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: main_window.QMessageBox.StandardButton.Cancel),
    )
    window._new_project()
    assert window.project.tables == [sample_table]

    monkeypatch.setattr(
        main_window.QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: main_window.QMessageBox.StandardButton.Discard),
    )
    window._new_project()
    assert not window.project.tables
    window.close()


def test_table_delete_without_confirmation_keeps_table(app, monkeypatch):
    window = MainWindow(Project())
    first = DataTable(pd.DataFrame({"x": [1]}), "First")
    second = DataTable(pd.DataFrame({"x": [2]}), "Second")
    window._add_table(first)
    window._add_table(second)

    monkeypatch.setattr(
        main_window.QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: main_window.QMessageBox.StandardButton.No),
    )
    window._delete_table_now(second)
    assert second in window.project.tables
    window._mark_project_clean()
    window.close()


def test_cell_edit_marks_dirty_and_preserves_formula(app):
    table = DataTable(pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]}), "T")
    table.specs["y"].formula = 'col("x") * 2'
    table.recompute_formulas()
    model = DataFrameModel(table)
    index = model.index(0, model._columns.index("y"))
    assert not (model.flags(index) & main_window.Qt.ItemFlag.ItemIsEditable)
    assert not model.setData(index, "99")
    assert table.specs["y"].formula == 'col("x") * 2'
    assert table.data.at[table.data.index[0], "y"] == 2.0


def test_cell_edit_notifies_dirty_state(app, sample_table):
    window = MainWindow(Project())
    window._add_table(sample_table)
    window._mark_project_clean()
    row_id = sample_table.data.index[0]
    old = sample_table.data.at[row_id, "x"]
    sample_table.data.at[row_id, "x"] = 999.0
    window._record_cell_edit(sample_table, row_id, "x", old, 999.0)
    assert window._has_unsaved_changes()
    window._mark_project_clean()
    window.close()


def test_save_project_flushes_script_editor(app, tmp_path, monkeypatch):
    window = MainWindow(Project(scripts={"Draft": "old = 1\n"}))
    try:
        window.scripts_panel.combo.setCurrentText("Draft")
        window.scripts_panel.editor.setPlainText("new = 2\n")
        assert window.scripts_panel._dirty
        target = tmp_path / "scripts.sst"
        monkeypatch.setattr(
            main_window.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *args, **kwargs: (str(target), "")),
        )
        assert window._save_project()
        assert window.project.scripts["Draft"] == "new = 2\n"
        assert Project.load(target).scripts["Draft"] == "new = 2\n"
        assert not window.scripts_panel._dirty
    finally:
        window._mark_project_clean()
        window.close()


def test_delete_table_clears_stale_undo_history(app):
    window = MainWindow(Project())
    first = DataTable(pd.DataFrame({"x": [1]}), "First")
    second = DataTable(pd.DataFrame({"x": [2]}), "Second")
    window._add_table(first)
    window._add_table(second)
    window.command_stack.record("Earlier edit", lambda: None, lambda: None)
    window._delete_table_checked(second, confirm=False)
    assert not window.command_stack.can_undo()
    window._mark_project_clean()
    window.close()


def test_save_project_flushes_pending_report_changes(app, tmp_path, monkeypatch):
    window = MainWindow(Project())
    try:
        flushed: list[bool] = []
        window._register_report_flush(lambda: flushed.append(True))
        monkeypatch.setattr(
            main_window.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *args, **kwargs: (str(tmp_path / "report.sst"), "")),
        )
        assert window._save_project()
        assert flushed == [True]
        assert window._pending_report_flushes == []
    finally:
        window._mark_project_clean()
        window.close()


def test_table_view_preserves_saved_sort_state(app):
    table = DataTable(pd.DataFrame({"x": [2, 1], "y": [4, 3]}), "T")
    table.sort_by([("x", False)])
    table.modified = False
    view = DataTableView(table)
    try:
        assert table.sort_spec == [("x", False)]
        assert not table.modified
        assert view.data_model.frame()["x"].tolist() == [2, 1]
    finally:
        view.deleteLater()
