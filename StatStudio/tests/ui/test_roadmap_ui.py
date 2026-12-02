import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import polars as pl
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
from statstudio.ui.dialogs.extended_dialogs import GageRRDialog, PostHocDialog, PredictiveDialog
from statstudio.ui.dialogs.stats_dialogs import (
    AttributeAgreementDialog,
    CapabilityDialog,
    DescriptiveDialog,
    ParetoChartDialog,
    RegressionDialog,
    SPCDialog,
    SurvivalDialog,
)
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
        SPCDialog,
        CapabilityDialog,
        AttributeAgreementDialog,
        ParetoChartDialog,
        GageRRDialog,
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
    dialog = SPCDialog(sample_table)
    dialog.type_combo.setCurrentText("EWMA Chart")
    assert dialog.compute().tables
    dialog = CapabilityDialog(sample_table)
    dialog.lsl_edit.setText("5")
    dialog.usl_edit.setText("15")
    assert dialog.compute().tables
    dialog = ParetoChartDialog(sample_table)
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


def test_spc_dialog_restores_limits_x_columns_and_sample_size(app):
    frame = pl.DataFrame(
        {
            "Defects": [2, 3, 1, 4, 2, 3],
            "N": [50, 60, 55, 70, 50, 65],
            "Batch": ["a", "b", "c", "d", "e", "f"],
            "Run": [1, 2, 3, 4, 5, 6],
        }
    )
    quality_table = DataTable(frame, "SPC")
    quality = SPCDialog(quality_table)
    quality.apply_params(
        {
            "chart": "p",
            "column": "Defects",
            "sample_size_column": "N",
            "sample_size": 75,
            "rules": 6,
            "lsl": 0,
            "usl": 0.1,
            "x_columns": ["Run", "Batch"],
        }
    )
    assert quality.type_combo.currentText() == "p Chart"
    assert quality.sample_size_combo.currentData() == "N"
    assert quality.sample_size_spin.value() == 75
    assert quality.rules_spin.value() == 6
    assert quality.lsl_edit.text() == "0"
    assert quality.usl_edit.text() == "0.1"
    assert quality.x_columns_list.checked_items() == ["Batch", "Run"]
    assert quality._ordered_x_columns() == ["Run", "Batch"]
    result = quality.compute()
    assert result.params["x_columns"] == ["Run", "Batch"]
    assert result.plots[0].params["x_title"] == "Run / Batch"
    assert result.plots[0].params["lsl"] == 0
    assert result.plots[0].params["usl"] == 0.1
    quality.type_combo.setCurrentText("X-bar / R Chart")
    assert not quality.x_columns_list.isEnabled()
    quality.deleteLater()


def test_capability_and_pareto_dialogs_restore_params(app, sample_table):
    capability = CapabilityDialog(sample_table)
    capability.apply_params(
        {
            "column": "x",
            "lsl": 2,
            "usl": 18,
            "target": 10,
            "sigma_method": "overall",
            "nonnormal": "boxcox",
            "confidence": 0.9,
        }
    )
    assert capability.column_combo.currentData() == "x"
    assert capability.lsl_edit.text() == "2"
    assert capability.usl_edit.text() == "18"
    assert capability.target_edit.text() == "10"
    assert capability.sigma_combo.currentText() == "Overall"
    assert capability.nonnormal_combo.currentText() == "Box-Cox"
    assert capability.confidence_spin.value() == 90
    pareto = ParetoChartDialog(sample_table)
    pareto.apply_params({"column": "group", "max_categories": 4})
    assert pareto.column_combo.currentData() == "group"
    assert pareto.max_categories_spin.value() == 4
    capability.deleteLater()
    pareto.deleteLater()


def test_measurement_system_dialogs_restore_and_compute(app):
    frame = pl.DataFrame(
        {
            "Measurement": [10.0, 10.2, 10.1, 10.3, 10.4, 10.6, 10.5, 10.7],
            "Part": ["P1", "P2", "P1", "P2", "P1", "P2", "P1", "P2"],
            "Operator": ["A", "A", "A", "A", "B", "B", "B", "B"],
            "Rating": ["Pass", "Pass", "Fail", "Pass", "Pass", "Pass", "Pass", "Fail"],
        }
    )
    table = DataTable(frame, "Gage")
    gage = GageRRDialog(table)
    gage.apply_params(
        {
            "measurement": "Measurement",
            "part": "Part",
            "operator": "Operator",
            "design": "crossed",
            "interaction": False,
            "tolerance": 2.5,
        }
    )
    assert gage.measurement_combo.currentData() == "Measurement"
    assert gage.part_combo.currentData() == "Part"
    assert gage.operator_combo.currentData() == "Operator"
    assert gage.design_combo.currentText() == "Crossed"
    assert not gage.interaction_check.isChecked()
    assert gage.tolerance_edit.text() == "2.5"
    assert gage.compute().tables
    agreement = AttributeAgreementDialog(table)
    agreement.apply_params({"part": "Part", "appraiser": "Operator", "rating": "Rating"})
    assert agreement.part_combo.currentData() == "Part"
    assert agreement.appraiser_combo.currentData() == "Operator"
    assert agreement.rating_combo.currentData() == "Rating"
    assert agreement.compute().tables
    gage.deleteLater()
    agreement.deleteLater()
