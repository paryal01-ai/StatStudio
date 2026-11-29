from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.io.sample_data import load_sample
from statstudio.stats.results import AnalysisResult
from statstudio.ui.dialogs.bayesian_dialogs import (
    BayesianANOVADialog,
    BayesianHierarchicalRegressionDialog,
    BayesianLinearRegressionDialog,
    BayesianLogisticRegressionDialog,
    BayesianTwoSampleDialog,
)
from statstudio.ui.dialogs.stats_dialogs import binary_columns, low_cardinality_columns, numeric_columns
from statstudio.ui.main_window import MainWindow


def _app():
    return QApplication.instance() or QApplication([])


def test_bayesian_dialogs_and_tabs(sample_table):
    _app()
    for dialog_class in [
        BayesianLinearRegressionDialog,
        BayesianLogisticRegressionDialog,
        BayesianTwoSampleDialog,
        BayesianANOVADialog,
        BayesianHierarchicalRegressionDialog,
    ]:
        dialog = dialog_class(sample_table)
        assert dialog._tabs.count() == 3
        dialog.deleteLater()


def test_bayesian_dialog_selectors_use_valid_column_types(sample_table):
    _app()
    numeric = numeric_columns(sample_table)
    binary = binary_columns(sample_table)
    low_cardinality = low_cardinality_columns(sample_table)

    linear = BayesianLinearRegressionDialog(sample_table)
    assert [linear.response_combo.itemText(i) for i in range(linear.response_combo.count())] == numeric
    assert [linear.predictors.item(i).text() for i in range(linear.predictors.count())] == numeric
    linear.deleteLater()

    logistic = BayesianLogisticRegressionDialog(sample_table)
    assert [logistic.response_combo.itemText(i) for i in range(logistic.response_combo.count())] == binary
    logistic.deleteLater()

    two_sample = BayesianTwoSampleDialog(sample_table)
    assert [two_sample.response_combo.itemText(i) for i in range(two_sample.response_combo.count())] == numeric
    group_columns = [two_sample.group_combo.itemText(i) for i in range(two_sample.group_combo.count())]
    assert "flag" in group_columns
    assert "group" in group_columns
    assert "event" in group_columns
    assert numeric[-1] not in group_columns
    two_sample.deleteLater()

    anova = BayesianANOVADialog(sample_table)
    assert [anova.response_combo.itemText(i) for i in range(anova.response_combo.count())] == numeric
    assert [anova.factor_combo.itemText(i) for i in range(anova.factor_combo.count())] == low_cardinality
    anova.deleteLater()

    hierarchical = BayesianHierarchicalRegressionDialog(sample_table)
    assert [hierarchical.response_combo.itemText(i) for i in range(hierarchical.response_combo.count())] == numeric
    assert [hierarchical.predictors.item(i).text() for i in range(hierarchical.predictors.count())] == numeric
    assert [hierarchical.group_combo.itemText(i) for i in range(hierarchical.group_combo.count())] == low_cardinality
    assert hierarchical.response_combo.currentText() not in hierarchical.predictors.checked_items()
    assert hierarchical.group_combo.currentText() not in hierarchical.predictors.checked_items()
    assert not hierarchical.random_slope.isChecked()
    hierarchical.deleteLater()


def test_bayesian_two_sample_group_excludes_response():
    _app()
    dialog = BayesianTwoSampleDialog(load_sample("Survival"))
    try:
        assert dialog.response_combo.currentText() == "Event"
        assert dialog.group_combo.currentText() == "Group"
        assert dialog.group_combo.findText("Event") == -1
        assert dialog.group_a_combo.isHidden()
        assert dialog.group_b_combo.isHidden()
        assert dialog.improvement_direction_combo.currentText() == "Treatment over Control"

        dialog.apply_params({"response": "Time", "group": "Event", "prior_scale": 2.0})
        assert dialog.response_combo.currentText() == "Time"
        assert dialog.group_combo.currentText() == "Event"
        assert dialog.prior_scale.value() == 2.0

        dialog.response_combo.setCurrentText("Event")
        assert dialog.group_combo.currentText() == "Group"
    finally:
        dialog.deleteLater()


def test_bayesian_two_sample_selects_two_levels_from_multilevel_group():
    _app()
    dialog = BayesianTwoSampleDialog(load_sample("Manufacturing"))
    try:
        assert dialog.group_combo.currentText() == "Machine"
        assert not dialog.group_a_combo.isHidden()
        assert not dialog.group_b_combo.isHidden()
        assert [dialog.group_a_combo.itemText(i) for i in range(dialog.group_a_combo.count())] == [
            "M1",
            "M2",
            "M3",
        ]

        dialog.group_a_combo.setCurrentText("M1")
        dialog.group_b_combo.setCurrentText("M2")
        frame = dialog._request()[0]
        assert sorted(frame["Machine"].astype(str).unique().tolist()) == ["M1", "M2"]

        dialog.group_b_combo.setCurrentText("M1")
        assert dialog.group_a_combo.currentText() != dialog.group_b_combo.currentText()

        dialog.response_combo.setCurrentText("Strength")
        assert not dialog.group_a_combo.isHidden()
        assert dialog.group_combo.currentText() == "Machine"

        dialog.apply_params({"response": "Defects", "group": "Machine", "levels": ["M1", "M3"]})
        assert dialog.group_a_combo.currentText() == "M1"
        assert dialog.group_b_combo.currentText() == "M3"
    finally:
        dialog.deleteLater()


def test_bayesian_two_sample_without_two_level_group():
    _app()
    dialog = BayesianTwoSampleDialog(load_sample("Time Series"))
    try:
        assert dialog.group_combo.count() == 0
        with pytest.raises(ValueError, match="grouping"):
            dialog._request()
    finally:
        dialog.deleteLater()


def test_bayesian_dialog_restores_params(sample_table):
    _app()
    dialog = BayesianLinearRegressionDialog(sample_table)
    dialog.apply_params({"response": "y", "predictors": ["x", "z"], "prior_scale": 3.5, "draws": 250})
    assert dialog.response_combo.currentData() == "y"
    assert dialog.predictors.checked_items() == ["x", "z"]
    assert dialog.prior_scale.value() == 3.5
    assert dialog.draws.value() == 250
    dialog.deleteLater()


def test_bayesian_two_sample_improvement_controls(sample_table):
    _app()
    dialog = BayesianTwoSampleDialog(sample_table)
    assert not dialog.improvement_check.isChecked()
    assert not dialog.improvement_pct.isEnabled()
    dialog.improvement_check.setChecked(True)
    assert dialog.improvement_pct.isEnabled()
    assert dialog.improvement_direction_combo.isEnabled()

    dialog.apply_params(
        {
            "response": "y",
            "group": "flag",
            "improvement_pct": 12.5,
            "improvement_direction": "group1",
        }
    )
    assert dialog.improvement_check.isChecked()
    assert dialog.improvement_pct.value() == 12.5
    assert dialog.improvement_direction_combo.currentIndex() == 1
    assert dialog.improvement_direction_combo.currentText() == "no over yes"

    dialog.apply_params({"response": "y", "group": "flag", "improvement_pct": None})
    assert not dialog.improvement_check.isChecked()
    assert not dialog.improvement_pct.isEnabled()
    dialog.deleteLater()


def test_bayesian_two_sample_sends_improvement_params(monkeypatch, sample_table):
    _app()
    captured = {}

    def fake(*_args, **kwargs):
        captured.update(kwargs)
        return AnalysisResult(title="fake")

    monkeypatch.setattr("statstudio.ui.dialogs.bayesian_dialogs.bayesian.bayesian_two_sample", fake)
    dialog = BayesianTwoSampleDialog(sample_table)
    dialog.improvement_check.setChecked(True)
    dialog.improvement_pct.setValue(15.0)
    dialog.improvement_direction_combo.setCurrentIndex(1)
    dialog.compute()
    assert captured["improvement_pct"] == 15.0
    assert captured["improvement_direction"] == "group1"

    dialog.improvement_check.setChecked(False)
    dialog.compute()
    assert captured["improvement_pct"] is None
    dialog.deleteLater()


def test_bayesian_menu_and_report_mapping():
    _app()
    window = MainWindow(Project())

    def collect(menu):
        labels = []
        for action in menu.actions():
            if action.menu() is not None:
                labels.append(action.text())
                labels.extend(collect(action.menu()))
            else:
                labels.append(action.text())
        return labels

    labels = []
    for menu_action in window.menuBar().actions():
        if menu_action.menu() is not None:
            labels.extend(collect(menu_action.menu()))
    for label in [
        "Bayesian",
        "Linear Regression...",
        "Logistic Regression...",
        "Two-Sample Comparison...",
        "One-Way ANOVA...",
        "Hierarchical Regression...",
        "Parametric",
        "Nonparametric",
        "Distribution",
        "Summary",
    ]:
        assert label in labels
    assert window._dialog_for_analysis("bayesian_linear_regression") is BayesianLinearRegressionDialog
    assert window._dialog_for_analysis("bayesian_logistic_regression") is BayesianLogisticRegressionDialog
    assert window._dialog_for_analysis("bayesian_two_sample") is BayesianTwoSampleDialog
    assert window._dialog_for_analysis("bayesian_anova") is BayesianANOVADialog
    assert window._dialog_for_analysis("bayesian_hierarchical_regression") is BayesianHierarchicalRegressionDialog
    assert window._primary_plot_kinds("bayesian_hierarchical_regression") == ["bayes_caterpillar"]
    assert "bayes_ppc" in window._profiler_keep_kinds("bayesian_hierarchical_regression")
    assert window._primary_plot_kinds("bayesian_linear_regression") == ["bayes_forest"]
    assert "bayes_ppc" in window._profiler_keep_kinds("bayesian_linear_regression")
    assert window._primary_plot_kinds("bayesian_optimization") == ["actual_predicted"]
    assert "contour" in window._profiler_keep_kinds("bayesian_optimization")
    window.close()
