import polars as pl
from PySide6.QtWidgets import QApplication

from statstudio.core.table import DataTable
from statstudio.ui.dialogs.stats_dialogs import RegressionDialog, TimeSeriesDialog
from statstudio.ui.dialogs.table_dialogs import ImportPreviewDialog


def _app():
    return QApplication.instance() or QApplication([])


def test_long_dialogs_use_tabs():
    _app()
    table = DataTable(pl.DataFrame({"x": [1, 2, 3], "g": ["a", "b", "a"]}), "T")
    assert TimeSeriesDialog(table)._tabs.count() >= 3
    assert RegressionDialog(table)._tabs.count() >= 2


def test_import_preview_renames_table():
    _app()
    table = DataTable(pl.DataFrame({"x": [1, 2], "y": [3, 4]}), "Imported")
    dialog = ImportPreviewDialog(table, "example.csv")
    dialog.name_edit.setText("Renamed Import")
    assert dialog.compute().name == "Renamed Import"
