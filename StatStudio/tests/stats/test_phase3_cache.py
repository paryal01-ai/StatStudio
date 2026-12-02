from __future__ import annotations

import os

import polars as pl
import pytest
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from statstudio.core.project import Project
from statstudio.core.table import DataTable
from statstudio.ui.main_window import MainWindow


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_table_hash_is_cached_and_invalidated(app):
    window = MainWindow(Project())
    table = DataTable(pl.DataFrame({"x": [1.0, 2.0]}), "T")
    window._add_table(table)
    first = window._table_hash(table)
    assert window._table_hash(table) == first
    cache_size = len(window._hash_cache)
    window._mark_project_dirty()
    assert not window._hash_cache
    assert window._table_hash(table) == first
    assert len(window._hash_cache) == cache_size
    window._mark_project_clean()
    window.close()
