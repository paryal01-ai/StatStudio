from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.io.sample_data import load_sample
from statstudio.stats import custom_doe
from statstudio.ui.dialogs.advanced_dialogs import MultiResponseDialog, ProfilerDialog, SimulationDialog
from statstudio.ui.dialogs.custom_doe_dialog import CustomDesignDialog
from statstudio.ui.dialogs.stats_dialogs import DOEAnalysisDialog
from statstudio.ui.main_window import MainWindow


def _app():
    return QApplication.instance() or QApplication([])


def test_custom_design_dialog_preview_and_compute():
    _app()
    dialog = CustomDesignDialog()
    dialog.starts_spin.setValue(3)
    dialog.make_design()
    import time

    for _ in range(500):
        if dialog._design_job is None:
            break
        _app().processEvents()
        time.sleep(0.01)
    assert dialog.preview_widget.rowCount() > 0
    assert "D-efficiency" in dialog.preview_summary.text()
    table = dialog.compute()
    assert table.metadata["design"]["design_type"] == "Custom"
    assert table.data.shape[0] == dialog.runs_spin.value()
    dialog.deleteLater()


def test_custom_design_dialog_mixed_factors_and_model():
    _app()
    dialog = CustomDesignDialog()
    dialog.starts_spin.setValue(3)
    dialog.factor_table.setRowCount(3)
    dialog._set_factor_row(0, "Temp", "continuous", "20", "80", "", "C")
    dialog._set_factor_row(1, "Time", "continuous", "1", "5", "", "min")
    dialog._set_factor_row(2, "Material", "categorical", "", "", "A, B, C", "")
    dialog._refresh_terms()
    dialog._refresh_constraint_columns()
    dialog.make_design()
    table = dialog.compute()
    assert {"Temp", "Time", "Material", "Response"} <= set(table.columns)
    assert set(table.data["Material"]) == {"A", "B", "C"}
    dialog.deleteLater()


def test_custom_design_journal_code_and_analysis_dialog():
    _app()
    window = MainWindow(Project())
    dialog = CustomDesignDialog()
    dialog.starts_spin.setValue(3)
    table = dialog.compute()
    window._add_table(
        table,
        operation="custom_design",
        journal_params={"spec": table.metadata["design"]["spec"]},
    )
    assert window.project.journal[-1].operation == "custom_design"
    assert "CustomDesignSpec.from_dict" in window.project.journal[-1].code
    dialog.deleteLater()
    window.close()


def test_custom_doe_sample_analysis_dialog():
    _app()
    table = load_sample("Custom DOE")
    dialog = DOEAnalysisDialog(table)
    result = dialog.compute()
    assert result.analysis_type == "custom_doe_analysis"
    assert result.tables
    dialog.deleteLater()


def test_custom_design_menu_action_present():
    _app()
    window = MainWindow(Project())
    labels = []
    for menu_action in window.menuBar().actions():
        menu = menu_action.menu()
        if menu is not None:
            labels.extend(action.text() for action in menu.actions() if action.menu() is None)
    assert "Custom Design..." in labels
    window.close()


def test_custom_design_profiler_and_simulation_routing():
    _app()
    factors = [
        custom_doe.CustomFactor("A", role="continuous", low=0, high=10),
        custom_doe.CustomFactor("B", role="continuous", low=0, high=10),
    ]
    spec = custom_doe.CustomDesignSpec(
        factors=factors,
        responses=[custom_doe.ResponseSpec("Y")],
        terms=["A", "B", "A*B", "A^2", "B^2"],
        runs=8,
        seed=2,
        starts=2,
    )
    table = custom_doe.build_custom_design(spec)
    table.replace_column("Y", [1, 2, 3, 4, 5, 6, 7, 8])
    profiler = ProfilerDialog(table)
    assert profiler.compute().analysis_type == "custom_prediction_profiler"
    simulation = SimulationDialog(table)
    simulation.simulations_spin.setValue(20)
    assert simulation.compute().analysis_type == "custom_response_simulation"
    try:
        MultiResponseDialog(table).compute()
    except ValueError as exc:
        assert "not yet available" in str(exc)
    else:
        raise AssertionError("custom multi-response should be gated")
