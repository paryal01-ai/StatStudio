from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.stats import predictive
from statstudio.stats.results import AnalysisResult
from statstudio.ui.command_catalog import build_catalog
from statstudio.ui.dialogs.extended_dialogs import (
    AutoModelDialog,
    CARTDialog,
    NaiveBayesDialog,
    NeuralNetworkDialog,
    PredictiveDialog,
    RandomForestDialog,
    SVMDialog,
    XGBoostDialog,
)
from statstudio.ui.dialogs.help_topics import analysis_help_topic
from statstudio.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def _visible(dialog: PredictiveDialog, name: str) -> bool:
    return dialog._form.isRowVisible(getattr(dialog, name))


def test_predictive_dialog_exposes_advanced_controls(app, sample_table):
    dialog = PredictiveDialog(sample_table)
    try:
        for name in ("cp_spin",):
            assert _visible(dialog, name)
        for name in (
            "max_features_combo",
            "decay_spin",
            "max_iter_spin",
            "subsample_spin",
            "c_spin",
            "gamma_combo",
            "rf_criterion_combo",
            "var_smoothing_spin",
            "activation_combo",
            "solver_combo",
        ):
            assert not _visible(dialog, name)

        dialog.type_combo.setCurrentText("Random Forest")
        for name in ("max_features_combo", "depth_spin", "unlimited_depth_check", "rf_criterion_combo"):
            assert _visible(dialog, name)

        dialog.type_combo.setCurrentText("Neural Network")
        assert _visible(dialog, "decay_spin")
        assert _visible(dialog, "max_iter_spin")
        assert _visible(dialog, "activation_combo")
        assert _visible(dialog, "solver_combo")

        dialog.type_combo.setCurrentText("SVM")
        assert _visible(dialog, "c_spin")
        assert _visible(dialog, "gamma_combo")

        dialog.type_combo.setCurrentText("Naive Bayes")
        assert _visible(dialog, "var_smoothing_spin")

        dialog.type_combo.setCurrentText("Gradient Boosting")
        for name in (
            "subsample_spin",
            "colsample_spin",
            "min_child_weight_spin",
            "reg_lambda_spin",
            "reg_alpha_spin",
        ):
            assert _visible(dialog, name)

        dialog.type_combo.setCurrentText("Auto Model")
        for name in (
            "cp_spin",
            "max_features_combo",
            "decay_spin",
            "max_iter_spin",
            "boost_depth_spin",
            "activation_combo",
            "solver_combo",
            "subsample_spin",
            "colsample_spin",
            "min_child_weight_spin",
            "reg_lambda_spin",
            "reg_alpha_spin",
        ):
            assert _visible(dialog, name)
        assert _visible(dialog, "depth_spin")
    finally:
        dialog.deleteLater()


def test_predictive_dialog_restores_all_saved_parameters(app, sample_table):
    dialog = PredictiveDialog(sample_table)
    try:
        dialog.apply_kind("random_forest")
        dialog.apply_params(
            {
                "response": "y",
                "predictors": ["x"],
                "trees": 250,
                "max_features": 2,
                "cp": 0.0123,
                "decay": 0.05,
                "max_iter": 750,
                "subsample": 0.8,
                "colsample": 0.7,
                "min_child_weight": 2.5,
                "reg_lambda": 1.5,
                "reg_alpha": 0.25,
                "c": 2.5,
                "gamma": "auto",
                "boost_depth": 4,
                "split_criterion": "entropy",
                "var_smoothing": 0.0001,
                "activation": "relu",
                "solver": "adam",
                "validation": 15,
                "seed": 7,
            }
        )
        assert dialog.type_combo.currentText() == "Random Forest"
        assert dialog.trees_spin.value() == 250
        assert dialog.max_features_combo.currentText() == "2"
        assert dialog.cp_spin.value() == pytest.approx(0.0123)
        assert dialog.decay_spin.value() == pytest.approx(0.05)
        assert dialog.max_iter_spin.value() == 750
        assert dialog.subsample_spin.value() == pytest.approx(0.8)
        assert dialog.colsample_spin.value() == pytest.approx(0.7)
        assert dialog.min_child_weight_spin.value() == pytest.approx(2.5)
        assert dialog.reg_lambda_spin.value() == pytest.approx(1.5)
        assert dialog.reg_alpha_spin.value() == pytest.approx(0.25)
        assert dialog.c_spin.value() == pytest.approx(2.5)
        assert dialog.gamma_combo.currentText() == "Auto"
        assert dialog.boost_depth_spin.value() == 4
        assert dialog.rf_criterion_combo.currentText() == "Entropy"
        assert dialog.var_smoothing_spin.value() == pytest.approx(0.0001)
        assert dialog.activation_combo.currentText() == "Relu"
        assert dialog.solver_combo.currentText() == "Adam"
        assert dialog.validation_spin.value() == pytest.approx(15)
        assert dialog.seed_spin.value() == 7

        dialog.apply_params({"trees": 300, "mtry": None})
        assert dialog.trees_spin.value() == 300
        assert dialog.max_features_combo.currentText() == "All"
    finally:
        dialog.deleteLater()


def test_predictive_dialog_passes_advanced_parameters(app, sample_table, monkeypatch):
    dialog = PredictiveDialog(sample_table)
    captured: dict[str, dict] = {}

    def capture(name):
        def run(*args, **kwargs):
            captured[name] = dict(kwargs) if kwargs else {"args": args}
            return AnalysisResult(title=name, analysis_type=name)

        return run

    for name in ("cart", "random_forest", "neural_network", "svm_model", "naive_bayes", "xgboost_model", "automl"):
        monkeypatch.setattr(predictive, name, capture(name))

    try:
        dialog.apply_params(
            {
                "response": "y",
                "predictors": ["x", "z"],
                "max_depth": 5,
                "boost_depth": 2,
                "leaf": 3,
                "trees": 120,
                "hidden": 12,
                "rounds": 80,
                "learning_rate": 0.05,
                "folds": 4,
                "cp": 0.02,
                "max_features": 2,
                "decay": 0.01,
                "max_iter": 600,
                "subsample": 0.9,
                "colsample": 0.8,
                "min_child_weight": 3.0,
                "reg_lambda": 2.0,
                "reg_alpha": 0.5,
                "c": 1.5,
                "gamma": "auto",
                "split_criterion": "entropy",
                "var_smoothing": 0.001,
                "activation": "tanh",
                "solver": "adam",
                "validation": 10,
                "seed": 11,
            }
        )

        dialog.type_combo.setCurrentText("Decision Tree")
        PredictiveDialog._run_request(dialog._request())
        values = captured["cart"]
        assert values["max_depth"] == 5
        assert values["min_leaf"] == 3
        assert values["cp"] == pytest.approx(0.02)

        dialog.type_combo.setCurrentText("Random Forest")
        PredictiveDialog._run_request(dialog._request())
        values = captured["random_forest"]
        assert values["trees"] == 120
        assert values["max_features"] == 2
        assert values["min_leaf"] == 3
        assert values["max_depth"] == 5
        assert values["split_criterion"] == "entropy"

        dialog.type_combo.setCurrentText("Neural Network")
        PredictiveDialog._run_request(dialog._request())
        values = captured["neural_network"]
        assert values["hidden"] == 12
        assert values["decay"] == pytest.approx(0.01)
        assert values["max_iter"] == 600
        assert values["activation"] == "tanh"
        assert values["solver"] == "adam"

        dialog.type_combo.setCurrentText("SVM")
        PredictiveDialog._run_request(dialog._request())
        values = captured["svm_model"]
        assert values["c"] == pytest.approx(1.5)
        assert values["gamma"] == "auto"

        dialog.type_combo.setCurrentText("Naive Bayes")
        PredictiveDialog._run_request(dialog._request())
        values = captured["naive_bayes"]
        assert values["var_smoothing"] == pytest.approx(0.001)

        dialog.type_combo.setCurrentText("Gradient Boosting")
        PredictiveDialog._run_request(dialog._request())
        values = captured["xgboost_model"]
        assert values["rounds"] == 80
        assert values["max_depth"] == 5
        assert values["learning_rate"] == pytest.approx(0.05)
        assert values["subsample"] == pytest.approx(0.9)
        assert values["colsample"] == pytest.approx(0.8)
        assert values["min_child_weight"] == pytest.approx(3.0)
        assert values["reg_lambda"] == pytest.approx(2.0)
        assert values["reg_alpha"] == pytest.approx(0.5)

        dialog.type_combo.setCurrentText("Auto Model")
        PredictiveDialog._run_request(dialog._request())
        values = captured["automl"]
        assert values["folds"] == 4
        assert values["max_depth"] == 5
        assert values["cp"] == pytest.approx(0.02)
        assert values["rf_trees"] == 120
        assert values["rf_max_features"] == 2
        assert values["rf_min_leaf"] == 3
        assert values["rounds"] == 80
        assert values["boost_depth"] == 2
        assert values["learning_rate"] == pytest.approx(0.05)
        assert values["hidden"] == 12
        assert values["decay"] == pytest.approx(0.01)
        assert values["max_iter"] == 600
        assert values["subsample"] == pytest.approx(0.9)
        assert values["colsample"] == pytest.approx(0.8)
        assert values["min_child_weight"] == pytest.approx(3.0)
        assert values["reg_lambda"] == pytest.approx(2.0)
        assert values["reg_alpha"] == pytest.approx(0.5)
        assert values["activation"] == "tanh"
        assert values["solver"] == "adam"
    finally:
        dialog.deleteLater()


def test_neural_analysis_uses_predictive_help_topic():
    assert analysis_help_topic("neural") == "predictive-modeling"


def test_predictive_dialog_unlimited_depth_and_wide_ranges(app, sample_table):
    dialog = PredictiveDialog(sample_table)
    try:
        assert _visible(dialog, "unlimited_depth_check")
        dialog.unlimited_depth_check.setChecked(True)
        assert not dialog.depth_spin.isEnabled()
        values = dialog._request()
        assert values["max_depth"] is None

        dialog.type_combo.setCurrentText("Random Forest")
        assert _visible(dialog, "unlimited_depth_check")
        assert not dialog.depth_spin.isEnabled()
        assert dialog._request()["max_depth"] is None

        dialog.type_combo.setCurrentText("Gradient Boosting")
        values = dialog._request()
        assert values["max_depth"] == dialog.depth_spin.value()
        assert dialog.depth_spin.isEnabled()

        dialog.type_combo.setCurrentText("Auto Model")
        assert _visible(dialog, "unlimited_depth_check")
        values = dialog._request()
        assert values["max_depth"] is None

        dialog.unlimited_depth_check.setChecked(False)
        assert dialog.depth_spin.isEnabled()
        assert dialog._request()["max_depth"] == dialog.depth_spin.value()

        dialog.validation_spin.setValue(75.0)
        dialog.max_features_combo.setCurrentText("2500")
        values = dialog._request()
        assert values["validation"] == pytest.approx(75.0)
        assert values["max_features"] == 2500
    finally:
        dialog.deleteLater()


def test_predictive_dialog_restores_unlimited_depth(app, sample_table):
    dialog = PredictiveDialog(sample_table)
    try:
        dialog.apply_kind("cart")
        dialog.apply_params({"response": "y", "predictors": ["x"], "max_depth": None})
        assert dialog.unlimited_depth_check.isChecked()
        assert not dialog.depth_spin.isEnabled()

        dialog.apply_params({"max_depth": 4})
        assert not dialog.unlimited_depth_check.isChecked()
        assert dialog.depth_spin.value() == 4
        assert dialog.depth_spin.isEnabled()

        dialog.apply_kind("automl")
        dialog.apply_params({"max_depth": None})
        assert dialog.unlimited_depth_check.isChecked()
        assert not dialog.depth_spin.isEnabled()
    finally:
        dialog.deleteLater()


def test_predictive_dialog_forwards_unlimited_depth_for_tree_models(app, sample_table, monkeypatch):
    dialog = PredictiveDialog(sample_table)
    captured: dict[str, dict] = {}

    def capture(name):
        def run(*args, **kwargs):
            captured[name] = dict(kwargs)
            return AnalysisResult(title=name, analysis_type=name)

        return run

    for name in ("cart", "random_forest", "xgboost_model", "automl"):
        monkeypatch.setattr(predictive, name, capture(name))

    try:
        dialog.apply_params({"response": "y", "predictors": ["x"]})
        dialog.unlimited_depth_check.setChecked(True)

        dialog.type_combo.setCurrentText("Decision Tree")
        PredictiveDialog._run_request(dialog._request())
        assert captured["cart"]["max_depth"] is None

        dialog.type_combo.setCurrentText("Random Forest")
        PredictiveDialog._run_request(dialog._request())
        assert captured["random_forest"]["max_depth"] is None

        dialog.type_combo.setCurrentText("Gradient Boosting")
        PredictiveDialog._run_request(dialog._request())
        assert captured["xgboost_model"]["max_depth"] == dialog.depth_spin.value()

        dialog.type_combo.setCurrentText("Auto Model")
        PredictiveDialog._run_request(dialog._request())
        assert captured["automl"]["max_depth"] is None
        assert captured["automl"]["boost_depth"] == dialog.boost_depth_spin.value()
    finally:
        dialog.deleteLater()


def test_predictive_submenu_dialogs_and_catalog(app):
    window = MainWindow(Project())
    try:
        analyze = next(action for action in window.menuBar().actions() if action.text().replace("&", "") == "Analyze")
        modeling = next(action for action in analyze.menu().actions() if action.text() == "Regression && Multivariate")
        predictive_menu = next(action for action in modeling.menu().actions() if action.text() == "Predictive Modeling")
        labels = [action.text() for action in predictive_menu.menu().actions() if not action.isSeparator()]
        assert labels == [
            "Decision Tree...",
            "Random Forest...",
            "Neural Network...",
            "Support Vector Machine...",
            "Naive Bayes...",
            "Gradient Boosting...",
            "Auto Model (Compare)...",
        ]
        expected = {
            "cart": CARTDialog,
            "random_forest": RandomForestDialog,
            "neural": NeuralNetworkDialog,
            "svm": SVMDialog,
            "naive_bayes": NaiveBayesDialog,
            "xgboost": XGBoostDialog,
            "automl": AutoModelDialog,
        }
        for kind, dialog_class in expected.items():
            assert window._dialog_for_analysis(kind) is dialog_class
        catalog = build_catalog(window.menuBar())
        for command_id in (
            "analyze.predictive-cart",
            "analyze.predictive-forest",
            "analyze.predictive-neural",
            "analyze.predictive-svm",
            "analyze.predictive-naive-bayes",
            "analyze.predictive-xgboost",
            "analyze.predictive-auto",
        ):
            assert command_id in catalog, command_id
    finally:
        window.close()


def test_fixed_predictive_dialogs_lock_model(app, sample_table):
    for dialog_class, kind in [
        (CARTDialog, "Decision Tree"),
        (RandomForestDialog, "Random Forest"),
        (NeuralNetworkDialog, "Neural Network"),
        (SVMDialog, "SVM"),
        (NaiveBayesDialog, "Naive Bayes"),
        (XGBoostDialog, "Gradient Boosting"),
        (AutoModelDialog, "Auto Model"),
    ]:
        dialog = dialog_class(sample_table)
        try:
            assert dialog.windowTitle()
            assert dialog.type_combo.currentText() == kind
            assert not dialog.type_combo.isEnabled()
            assert dialog._request()["kind"] == kind
            if dialog_class is RandomForestDialog:
                assert dialog.unlimited_depth_check.isChecked()
                assert dialog._request()["max_depth"] is None
            elif dialog_class is CARTDialog:
                assert not dialog.unlimited_depth_check.isChecked()
                assert dialog._request()["max_depth"] == dialog.depth_spin.value()
        finally:
            dialog.deleteLater()


def test_predictive_dialog_exposes_new_controls(app, sample_table):
    dialog = PredictiveDialog(sample_table)
    try:
        for name in ("imputation_combo", "threshold_spin", "balance_check", "learning_curve_check"):
            assert _visible(dialog, name)

        dialog.type_combo.setCurrentText("Neural Network")
        assert _visible(dialog, "threshold_spin")
        assert not _visible(dialog, "balance_check")

        dialog.type_combo.setCurrentText("Naive Bayes")
        assert _visible(dialog, "threshold_spin")
        assert not _visible(dialog, "balance_check")

        dialog.type_combo.setCurrentText("Random Forest")
        dialog.criterion_combo.setCurrentText("Regression")
        assert not _visible(dialog, "threshold_spin")
        assert not _visible(dialog, "balance_check")
    finally:
        dialog.deleteLater()


def test_predictive_dialog_restores_new_parameters(app, sample_table):
    dialog = PredictiveDialog(sample_table)
    try:
        dialog.apply_params(
            {
                "imputation": "median",
                "threshold": 0.7,
                "class_weight": "balanced",
                "learning_curve": True,
            }
        )
        assert dialog.imputation_combo.currentText() == "Median + Mode"
        assert dialog.threshold_spin.value() == pytest.approx(0.7)
        assert dialog.balance_check.isChecked()
        assert dialog.learning_curve_check.isChecked()

        dialog.apply_params({"imputation": "hybrid"})
        assert dialog.imputation_combo.currentText() == "Mean + Mode"
    finally:
        dialog.deleteLater()


def test_predictive_dialog_forwards_new_parameters(app, sample_table, monkeypatch):
    dialog = PredictiveDialog(sample_table)
    captured: dict[str, dict] = {}

    def capture(name):
        def run(*args, **kwargs):
            captured[name] = dict(kwargs)
            return AnalysisResult(title=name, analysis_type=name)

        return run

    for name in ("cart", "random_forest", "neural_network", "svm_model", "naive_bayes", "xgboost_model", "automl"):
        monkeypatch.setattr(predictive, name, capture(name))

    try:
        dialog.apply_params(
            {
                "imputation": "mode",
                "threshold": 0.4,
                "class_weight": "balanced",
                "learning_curve": True,
            }
        )
        dialog.type_combo.setCurrentText("Random Forest")
        PredictiveDialog._run_request(dialog._request())
        values = captured["random_forest"]
        assert values["imputation"] == "mean_mode"
        assert values["threshold"] == pytest.approx(0.4)
        assert values["class_weight"] == "balanced"
        assert values["learning_curve"] is True

        dialog.type_combo.setCurrentText("Neural Network")
        PredictiveDialog._run_request(dialog._request())
        values = captured["neural_network"]
        assert values["imputation"] == "mean_mode"
        assert values["threshold"] == pytest.approx(0.4)
        assert values["learning_curve"] is True
        assert "class_weight" not in values
    finally:
        dialog.deleteLater()


def test_random_forest_criterion_options_follow_task(app, sample_table):
    dialog = PredictiveDialog(sample_table)
    try:
        dialog.type_combo.setCurrentText("Random Forest")
        dialog.criterion_combo.setCurrentText("Classification")
        choices = {dialog.rf_criterion_combo.itemData(index) for index in range(dialog.rf_criterion_combo.count())}
        assert {"Auto", "Gini", "Entropy", "Log loss"} <= choices
        assert "Squared error" not in choices
        dialog.rf_criterion_combo.setCurrentText("Gini")
        assert dialog._request()["rf_criterion"] == "gini"

        dialog.criterion_combo.setCurrentText("Regression")
        choices = {dialog.rf_criterion_combo.itemData(index) for index in range(dialog.rf_criterion_combo.count())}
        assert {"Auto", "Squared error", "Friedman MSE", "Absolute error", "Poisson"} <= choices
        assert "Gini" not in choices
        dialog.rf_criterion_combo.setCurrentText("Poisson")
        assert dialog._request()["rf_criterion"] == "poisson"
    finally:
        dialog.deleteLater()


def test_multiclass_threshold_control_is_hidden(app, sample_table):
    dialog = PredictiveDialog(sample_table)
    try:
        dialog.type_combo.setCurrentText("Random Forest")
        dialog.criterion_combo.setCurrentText("Classification")
        dialog.response_combo.setCurrentIndex(dialog.response_combo.findData("group"))
        assert not _visible(dialog, "threshold_spin")
        dialog.response_combo.setCurrentIndex(dialog.response_combo.findData("flag"))
        assert _visible(dialog, "threshold_spin")
    finally:
        dialog.deleteLater()


def test_backend_toggle_visibility_and_tooltip(app, sample_table, monkeypatch):
    from statstudio.stats import forest_backend

    monkeypatch.setattr(forest_backend, "supported", lambda: False)
    monkeypatch.setattr(
        forest_backend,
        "unavailable_reason",
        lambda: "YDF is only available on Linux. Using scikit-learn.",
    )
    dialog = PredictiveDialog(sample_table)
    try:
        assert _visible(dialog, "backend_check")
        assert not dialog.backend_check.isEnabled()
        assert "Linux" in dialog.backend_check.toolTip()

        dialog.type_combo.setCurrentText("Neural Network")
        assert not _visible(dialog, "backend_check")
        dialog.type_combo.setCurrentText("Random Forest")
        assert _visible(dialog, "backend_check")
    finally:
        dialog.deleteLater()


def test_backend_toggle_passes_selected_backend(app, sample_table, monkeypatch):
    from statstudio.stats import forest_backend

    monkeypatch.setattr(forest_backend, "supported", lambda: True)
    dialog = PredictiveDialog(sample_table)
    captured: dict[str, object] = {}

    def fake_random_forest(**kwargs):
        captured.update(kwargs)
        return AnalysisResult(title="rf", analysis_type="random_forest")

    monkeypatch.setattr(predictive, "random_forest", fake_random_forest)
    try:
        dialog.type_combo.setCurrentText("Random Forest")
        dialog.backend_check.setChecked(True)
        dialog._run_request(dialog._request())
        assert captured["backend"] == "ydf"
    finally:
        dialog.deleteLater()
