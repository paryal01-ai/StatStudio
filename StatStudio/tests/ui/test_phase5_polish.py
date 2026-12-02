from __future__ import annotations

import os

import polars as pl
import pytest
from PySide6.QtCore import QItemSelection, QItemSelectionModel, Qt
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from statstudio.core.table import DataTable
from statstudio.ui.table_model import DataFrameModel
from statstudio.ui.table_view import DataTableView
from statstudio.ui.workers import run_with_progress


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_grid_copy_uses_displayed_cells(app):
    table = DataTable(pl.DataFrame({"a": [1, 2], "b": ["x", "y"]}), "T")
    view = DataTableView(table)
    selection = QItemSelection(view.model().index(0, 0), view.model().index(1, 1))
    view.selectionModel().select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)
    view.copy_selection()
    assert QApplication.clipboard().text() == "1\tx\n2\ty"


def test_continuous_text_column_sorts_numerically(app):
    table = DataTable(pl.DataFrame({"x": ["10", "2", "1"]}), "T")
    table.specs["x"].modeling_type = "continuous"
    table.sort_by([("x", True)])
    assert table.display_df()["x"].tolist() == ["1", "2", "10"]


def test_set_cells_does_not_break_formula_columns():
    table = DataTable(pl.DataFrame({"x": [1.0, 2.0], "y": [2.0, 4.0]}), "T")
    table.specs["y"].formula = 'col("x") * 2'
    table.set_cells([(table.data.index[0], "y", "99")])
    assert table.specs["y"].formula == 'col("x") * 2'
    assert table.data.at[table.data.index[0], "y"] == 2.0


def test_accessible_cell_text_includes_row_state(app):
    table = DataTable(pl.DataFrame({"x": [1.0]}), "T")
    row_id = table.data.index[0]
    table.set_excluded([row_id], True)
    table.set_labels([row_id], "check")
    model = DataFrameModel(table)
    text = model.data(model.index(0, 0), Qt.ItemDataRole.AccessibleTextRole)
    assert "excluded" in text and "check" in text


def test_run_with_progress_returns_result(app):
    ok, result, error = run_with_progress(None, "Test", lambda is_cancelled: 42)
    assert ok and result == 42 and not error


def test_base_dialog_async_job_finishes_without_blocking(app):
    import time

    from statstudio.ui.dialogs.base import BaseDialog

    class AsyncDialog(BaseDialog):
        def __init__(self) -> None:
            super().__init__(None, "Async")
            self._value = 21

        def make_job(self):
            value = self._value
            return lambda token, progress: value * 2

        def compute(self):
            return 0

    dialog = AsyncDialog()
    dialog.accept()
    for _ in range(200):
        if dialog._active_job is None:
            break
        app.processEvents()
        time.sleep(0.01)
    assert dialog.result == 42
    dialog.deleteLater()


def test_base_dialog_can_be_destroyed_while_job_runs(app):
    import time

    from statstudio.ui.dialogs.base import BaseDialog

    class SlowDialog(BaseDialog):
        def __init__(self) -> None:
            super().__init__(None, "Slow")
            self._value = 7

        def make_job(self):
            value = self._value

            def run(_token, _progress):
                time.sleep(0.1)
                return value

            return run

        def compute(self):
            return 0

    dialog = SlowDialog()
    dialog.accept()
    dialog.deleteLater()
    for _ in range(30):
        app.processEvents()
        time.sleep(0.01)


def test_opening_view_preserves_multi_column_sort_and_modified_flag(app):
    table = DataTable(pl.DataFrame({"a": [1, 1, 2], "b": [2, 1, 3]}), "T")
    table.sort_by([("a", True), ("b", False)])
    table.modified = False
    DataTableView(table)
    assert table.sort_spec == [("a", True), ("b", False)]
    assert table.modified is False


def test_opening_view_without_sort_does_not_modify_table(app):
    table = DataTable(pl.DataFrame({"a": [2, 1]}), "T")
    table.modified = False
    DataTableView(table)
    assert table.sort_spec == []
    assert table.modified is False
