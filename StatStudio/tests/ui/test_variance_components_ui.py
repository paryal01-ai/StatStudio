from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import polars as pl
import pytest
from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.core.table import DataTable
from statstudio.ui.command_catalog import build_catalog
from statstudio.ui.dialogs.stats_dialogs import VarianceComponentsDialog
from statstudio.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture()
def table():
    rng = np.random.default_rng(5)
    rows = []
    for machine in range(3):
        for batch in range(3):
            for replicate in range(3):
                rows.append(
                    {
                        "Strength": rng.normal(50 + machine, 2),
                        "Machine": f"m{machine}",
                        "Batch": f"b{batch}",
                    }
                )
    return DataTable(pl.DataFrame(rows), "Manufacturing")


def test_variance_components_dialog_computes_balanced_crossed_design(app, table):
    dialog = VarianceComponentsDialog(table)
    assert dialog.response_combo.currentData() == "Strength"
    assert dialog.factor1_combo.currentData() == "Machine"
    assert dialog.factor2_combo.currentData() == "Batch"
    result = dialog.compute()
    assert result.analysis_type == "variance_components"
    assert [item.title for item in result.tables] == ["Design Summary", "ANOVA", "Variance Components"]
    assert result.plots[0].kind == "components_of_variation"
    assert result.params["design"] == "crossed"
    assert result.params["factors"] == ["Machine", "Batch"]
    dialog.deleteLater()


def test_variance_components_dialog_rebuilds_factor_choices_for_response(app):
    frame = pl.DataFrame(
        {
            "Response A": np.arange(18, dtype=float),
            "Response B": np.arange(18, dtype=float) * 2,
            "A": [f"a{i % 2}" for i in range(18)],
            "B": [f"b{i % 3}" for i in range(18)],
        }
    )
    dialog = VarianceComponentsDialog(DataTable(frame, "Choices"))
    dialog.response_combo.setCurrentIndex(dialog.response_combo.findData("Response B"))
    choices = [dialog.factor1_combo.itemData(index) for index in range(dialog.factor1_combo.count())]
    assert "Response A" in choices
    assert "Response B" not in choices
    dialog.deleteLater()


def test_variance_components_dialog_restores_saved_params(app, table):
    dialog = VarianceComponentsDialog(table)
    dialog.apply_params(
        {
            "response": "Strength",
            "factors": ["Machine", "Batch"],
            "design": "nested",
            "interaction": True,
            "alpha": 0.1,
        }
    )
    assert dialog.design_combo.currentText() == "Nested"
    assert dialog.confidence_spin.value() == pytest.approx(90.0)
    assert not dialog.interaction_check.isChecked()
    assert not dialog.interaction_check.isEnabled()
    dialog.deleteLater()


def test_variance_components_is_in_quality_menu_and_command_catalog(app, table):
    window = MainWindow(Project())
    try:
        window._add_table(table)
        labels = []
        for menu_action in window.menuBar().actions():
            menu = menu_action.menu()
            if menu is not None and "Analyze" in menu_action.text().replace("&", ""):
                for sub_action in menu.actions():
                    submenu = sub_action.menu()
                    if submenu is not None and "Quality" in sub_action.text():
                        labels = [action.text() for action in submenu.actions()]
        assert "Variance Components..." in labels
        assert window._dialog_for_analysis("variance_components") is VarianceComponentsDialog
        catalog = build_catalog(window.menuBar())
        assert "analyze.variance-components" in catalog
        assert catalog["analyze.variance-components"].menu_path.endswith("Variance Components...")
    finally:
        window.close()
