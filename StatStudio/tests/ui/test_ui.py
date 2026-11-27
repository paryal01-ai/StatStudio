from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.stats import descriptive
from statstudio.ui.main_window import MainWindow
from statstudio.ui.table_model import DataFrameModel


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_main_window_add_table(app, sample_table):
    project = Project()
    window = MainWindow(project)
    window._add_table(sample_table)
    assert len(window.mdi.subWindowList()) == 1
    assert window.table_views
    window.close()


def test_table_cell_editing(app, sample_table):
    model = DataFrameModel(sample_table)
    index = model.index(0, model._columns.index("x"))
    assert model.setData(index, "123.5")
    assert float(sample_table.data["x"].iloc[0]) == 123.5


def test_report_view(app, sample_table):
    project = Project()
    window = MainWindow(project)
    window._add_table(sample_table)
    result = descriptive.describe(sample_table.data, ["x", "y"], "group")
    result.source_table = sample_table.name
    view = window.show_result(result)
    assert view is not None
    assert len(window.mdi.subWindowList()) == 2
    window.close()
