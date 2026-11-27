from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication

from statstudio.ui.dialogs.plot_dialog import PlotDialog


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_plot_dialog_builds_preview(app, sample_table):
    dialog = PlotDialog(sample_table)
    try:
        assert dialog._preview_figure is None
        dialog.x_zone.set_column("x")
        dialog._update_preview()
        assert dialog._preview_figure is not None
        assert dialog._preview_figure.axes
        assert dialog._preview_canvas is not None
    finally:
        dialog.deleteLater()


def test_plot_dialog_preview_updates_on_kind_change(app, sample_table):
    dialog = PlotDialog(sample_table)
    try:
        dialog.x_zone.set_column("x")
        dialog.y_zone.set_column("y")
        dialog._update_preview()
        first = dialog._preview_figure
        dialog.kind_combo.setCurrentText("Scatter Plot")
        dialog._update_preview()
        assert dialog._preview_figure is not first
        assert dialog._preview_figure.axes
    finally:
        dialog.deleteLater()


def test_plot_dialog_preview_reports_errors(app, sample_table):
    dialog = PlotDialog(sample_table)
    try:
        dialog.kind_combo.setCurrentText("Scatter Plot")
        dialog.x_zone.clear()
        dialog._update_preview()
        assert "unavailable" in dialog.preview_status.text().lower()
    finally:
        dialog.deleteLater()
