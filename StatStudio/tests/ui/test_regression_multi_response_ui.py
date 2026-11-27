from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from statstudio.ui.dialogs.stats_dialogs import RegressionMultiResponseDialog


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_regression_multi_response_dialog_computes(app, sample_table):
    dialog = RegressionMultiResponseDialog(sample_table)
    dialog.responses.set_checked(["y", "z"])
    dialog.predictors.set_checked(["x", "group"])
    dialog.goals_table.item(1, 1).setText("Minimize")
    dialog.starts_spin.setValue(4)
    result = dialog.compute()
    assert result.analysis_type == "regression_multi_response_optimization"
    assert result.params["responses"] == ["y", "z"]
    assert result.params["goals"]["z"]["goal"] == "minimize"
    assert any(table.title == "Optimal Settings" for table in result.tables)
    assert any(table.title == "Response Desirability" for table in result.tables)
    assert any(plot.kind == "bar" for plot in result.plots)


def test_regression_multi_response_dialog_restores_params(app, sample_table):
    dialog = RegressionMultiResponseDialog(sample_table)
    dialog.apply_params(
        {
            "responses": ["y", "z"],
            "predictors": ["x", "group"],
            "model_type": "Linear",
            "starts": 3,
            "seed": 7,
            "goals": {
                "y": {"goal": "maximize", "low": 0.0, "high": 10.0, "target": None, "weight": 2.0, "importance": 1.0},
                "z": {"goal": "target", "low": 0.0, "high": 10.0, "target": 5.0, "weight": 1.0, "importance": 3.0},
            },
        }
    )
    assert dialog.type_combo.currentText() == "Linear"
    assert dialog.responses.checked_items() == ["y", "z"]
    assert dialog.predictors.checked_items() == ["x", "group"]
    assert dialog.starts_spin.value() == 3
    goals = dialog._goals_from_table()
    assert goals["z"]["goal"] == "Target"
    assert goals["z"]["target"] == pytest.approx(5.0)
    assert goals["z"]["importance"] == pytest.approx(3.0)
    result = dialog.compute()
    assert result.params["seed"] == 7
    assert result.params["goals"]["z"]["goal"] == "target"
