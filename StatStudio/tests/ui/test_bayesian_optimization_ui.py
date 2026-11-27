from __future__ import annotations

from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.stats.results import AnalysisResult
from statstudio.ui.dialogs.bayesian_optimization_dialog import BayesianOptimizationDialog
from statstudio.ui.main_window import MainWindow


def _app():
    return QApplication.instance() or QApplication([])


def _row(dialog: BayesianOptimizationDialog, name: str) -> int:
    for row in range(dialog.factor_table.rowCount()):
        item = dialog.factor_table.item(row, 1)
        if item is not None and item.text() == name:
            return row
    raise AssertionError(name)


def test_bayesian_optimization_dialog_defaults(sample_table):
    _app()
    dialog = BayesianOptimizationDialog(sample_table)
    assert dialog._tabs.count() == 3
    assert dialog.factor_table.rowCount() == len(sample_table.columns) - 1
    group_row = _row(dialog, "group")
    assert dialog.factor_table.cellWidget(group_row, 2).currentText() == "Categorical"
    assert dialog.factor_table.item(group_row, 5).text() == "A, B, C"
    x_row = _row(dialog, "x")
    assert dialog.factor_table.cellWidget(x_row, 2).currentText() == "Continuous"
    assert dialog.factor_table.item(x_row, 0).checkState().name == "Checked"
    dialog.deleteLater()


def test_bayesian_optimization_dialog_restores_params(sample_table):
    _app()
    dialog = BayesianOptimizationDialog(sample_table)
    dialog.apply_params(
        {
            "response": "y",
            "factors": ["x", "group"],
            "factor_types": {"x": "continuous", "group": "categorical"},
            "bounds": {"x": [0.5, 9.5]},
            "levels": {"group": ["A", "B", "C"]},
            "goal": "minimize",
            "acquisition": "probability_improvement",
            "proposals": 2,
            "xi": 0.05,
            "kappa": 3.0,
            "restarts": 2,
            "max_categorical_combinations": 64,
            "seed": 7,
        }
    )
    assert dialog.response_combo.currentData() == "y"
    assert dialog.goal_combo.currentText() == "Minimize"
    assert dialog.acquisition_combo.currentText() == "Probability of Improvement"
    assert dialog.proposals_spin.value() == 2
    x_row = _row(dialog, "x")
    group_row = _row(dialog, "group")
    assert dialog.factor_table.item(x_row, 0).checkState().name == "Checked"
    assert dialog.factor_table.item(group_row, 0).checkState().name == "Checked"
    assert dialog.factor_table.item(x_row, 3).text() == "0.5"
    assert dialog.factor_table.item(x_row, 4).text() == "9.5"
    assert dialog.factor_table.item(group_row, 5).text() == "A, B, C"
    z_row = _row(dialog, "z")
    assert dialog.factor_table.item(z_row, 0).checkState().name == "Unchecked"
    dialog.deleteLater()


def test_bayesian_optimization_dialog_sends_params(monkeypatch, sample_table):
    _app()
    captured = {}

    def fake(_df, response, factors, **kwargs):
        captured.update({"response": response, "factors": factors, **kwargs})
        return AnalysisResult(title="fake")

    monkeypatch.setattr(
        "statstudio.ui.dialogs.bayesian_optimization_dialog.bayesian_optimization.bayesian_optimize",
        fake,
    )
    dialog = BayesianOptimizationDialog(sample_table)
    dialog.apply_params(
        {
            "response": "y",
            "factors": ["x", "group"],
            "factor_types": {"x": "continuous", "group": "categorical"},
            "bounds": {"x": [0.0, 10.0]},
            "levels": {"group": ["A", "B", "C"]},
        }
    )
    dialog.compute()
    assert captured["response"] == "y"
    assert captured["factors"] == ["x", "group"]
    assert captured["factor_types"] == {"x": "continuous", "group": "categorical"}
    assert captured["bounds"] == {"x": [0.0, 10.0]}
    assert captured["levels"] == {"group": ["A", "B", "C"]}
    dialog.deleteLater()


def test_bayesian_optimization_menu_mapping():
    _app()
    window = MainWindow(Project())
    labels = []

    def collect(menu):
        for action in menu.actions():
            if action.menu() is not None:
                collect(action.menu())
            else:
                labels.append(action.text())

    for menu_action in window.menuBar().actions():
        if menu_action.menu() is not None:
            collect(menu_action.menu())
    assert "Bayesian Optimization..." in labels
    assert window._dialog_for_analysis("bayesian_optimization") is BayesianOptimizationDialog
    window.close()


def test_bayesian_optimization_dialog_default_bounds_compute(sample_table):
    _app()
    dialog = BayesianOptimizationDialog(sample_table)
    result = dialog.compute()
    assert result.analysis_type == "bayesian_optimization"
    assert result.tables
    dialog.deleteLater()
