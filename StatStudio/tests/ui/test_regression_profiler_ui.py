from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from statstudio.ui.dialogs.stats_dialogs import RegressionDialog, RegressionProfilerDialog


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_regression_profiler_dialog_computes(app, sample_table):
    dialog = RegressionProfilerDialog(sample_table)
    assert dialog.windowTitle() == "Prediction Profiler"
    dialog.response_combo.setCurrentText("y")
    dialog.predictors.set_checked(["x", "group"])
    dialog.points_spin.setValue(5)
    result = dialog.compute()
    assert result.analysis_type == "regression_prediction_profiler"
    assert result.params["points"] == 5
    assert result.models["regression"].response == "y"
    assert any(table.title == "Profiler Grid" for table in result.tables)
    assert any(plot.kind == "profiler" for plot in result.plots)


def test_regression_profiler_dialog_restores_model_and_options(app, sample_table):
    dialog = RegressionProfilerDialog(sample_table)
    dialog.apply_params(
        {
            "model_type": "Logistic",
            "response": "flag",
            "predictors": ["x"],
            "points": 7,
        }
    )
    assert dialog.type_combo.currentText() == "Logistic"
    assert dialog.response_combo.currentText() == "flag"
    assert dialog.predictors.checked_items() == ["x"]
    assert dialog.points_spin.value() == 7
    result = dialog.compute()
    assert result.params["model_type"] == "Logistic"
    assert result.models["regression"].kind == "logistic"


def test_regression_dialog_still_embeds_profiler(app, sample_table):
    dialog = RegressionDialog(sample_table)
    dialog.response_combo.setCurrentText("y")
    dialog.predictors.set_checked(["x", "z"])
    result = dialog.compute()
    assert any(table.title == "Profiler Grid" for table in result.tables)
    assert any(plot.kind == "profiler" for plot in result.plots)
