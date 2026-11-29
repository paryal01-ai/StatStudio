import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
import pytest
from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.core.table import DataTable
from statstudio.stats import doe
from statstudio.ui.dialogs.advanced_dialogs import (
    DistributionIDDialog,
    EquivalentTestDialog,
    FriedmanDialog,
    MoodMedianDialog,
    MultiResponseDialog,
    ProcessScreeningDialog,
    ProfilerDialog,
    RunsTestDialog,
    SignTestDialog,
    SimulationDialog,
    ToleranceDialog,
    WilcoxonOneDialog,
)
from statstudio.ui.dialogs.extended_dialogs import PostHocDialog, PredictiveDialog
from statstudio.ui.dialogs.stats_dialogs import DescriptiveDialog, QualityDialog, RegressionDialog, SurvivalDialog
from statstudio.ui.main_window import MainWindow


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def _design_table():
    factors = [doe.Factor("A", 0, 1), doe.Factor("B", 0, 1)]
    table = doe.full_factorial(factors, replicates=2, randomize=False)
    frame = table.data.copy()
    frame["response"] = 10 + 2 * frame["A"] + 3 * frame["B"]
    return DataTable(frame, name="DOE", metadata=table.metadata, specs=table.specs)


def test_new_dialogs_construct(app, sample_table):
    for dialog_class in [
        DistributionIDDialog,
        ToleranceDialog,
        ProcessScreeningDialog,
        EquivalentTestDialog,
        SignTestDialog,
        WilcoxonOneDialog,
        MoodMedianDialog,
        FriedmanDialog,
        RunsTestDialog,
        DescriptiveDialog,
        QualityDialog,
        RegressionDialog,
        SurvivalDialog,
        PostHocDialog,
        PredictiveDialog,
    ]:
        dialog = dialog_class(sample_table)
        assert dialog is not None
        dialog.deleteLater()
    table = _design_table()
    for dialog_class in [SimulationDialog, ProfilerDialog, MultiResponseDialog]:
        dialog = dialog_class(table)
        assert dialog is not None
        dialog.deleteLater()


def test_multi_linear_dialog_uses_menu_name(app, sample_table):
    dialog = RegressionDialog(sample_table)
    assert dialog.windowTitle() == "Multi Linear"
    dialog.deleteLater()


def test_new_dialogs_compute(app, sample_table):
    dialog = ToleranceDialog(sample_table)
    assert dialog.compute().tables
    positive = DataTable(sample_table.data.assign(x=sample_table.data["x"].abs() + 1), name="Positive", specs=sample_table.specs)
    dialog = DistributionIDDialog(positive)
    assert dialog.compute().tables
    dialog = QualityDialog(sample_table)
    dialog.type_combo.setCurrentText("EWMA Chart")
    assert dialog.compute().tables
    dialog = PostHocDialog(sample_table)
    dialog.method_combo.setCurrentText("Games-Howell")
    assert dialog.compute().tables
    dialog = RegressionDialog(sample_table)
    dialog.type_combo.setCurrentText("GLM")
    assert dialog.compute().tables


def test_main_window_exposes_new_actions(app):
    window = MainWindow(Project())
    def collect(menu):
        labels = []
        for action in menu.actions():
            if action.menu() is not None:
                labels.extend(collect(action.menu()))
            else:
                labels.append(action.text())
        return labels

    actions = []
    for menu_action in window.menuBar().actions():
        menu = menu_action.menu()
        if menu is not None:
            actions.extend(collect(menu))
    for label in ["Distribution Identification...", "Tolerance Interval...", "Process Screening...", "Response Simulation...", "Multi-Response Optimization..."]:
        assert label in actions
    window.close()


def test_quality_dialog_presets_tabs_and_restores_sample_size(app):
    frame = pd.DataFrame(
        {
            "Defects": [2, 3, 1, 4, 2, 3],
            "N": [50, 60, 55, 70, 50, 65],
            "Batch": ["a", "b", "c", "d", "e", "f"],
        }
    )
    quality_table = DataTable(frame, "SPC")
    quality = QualityDialog(quality_table)
    quality.apply_kind("capability")
    assert quality._tabs.tabText(quality._tabs.currentIndex()) == "Capability / Advanced"
    quality.apply_kind("gage_rr")
    assert quality._tabs.tabText(quality._tabs.currentIndex()) == "Gage / Agreement"
    quality.apply_params(
        {
            "chart": "p",
            "column": "Defects",
            "sample_size_column": "N",
            "sample_size": 75,
            "rules": 6,
        }
    )
    assert quality.type_combo.currentText() == "p Chart"
    assert quality.sample_size_combo.currentData() == "N"
    assert quality.sample_size_spin.value() == 75
    assert quality.rules_spin.value() == 6
    quality.deleteLater()
