from __future__ import annotations

import polars as pl

from statstudio.core import dtypes
from statstudio.core.table import DataTable
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QDialog, QMessageBox

from statstudio.stats import distributions, forest_backend, hypothesis, predictive, quality, survival, timeseries
from statstudio.stats.encoding import RAW_FAMILIES, EncodingSpec, resolve_specs
from statstudio.stats.results import AnalysisResult
from statstudio.ui.dialogs.base import BaseDialog, combo_value, text_value
from statstudio.ui.dialogs.encoding_dialog import EncodingReviewDialog
from statstudio.ui.dialogs.stats_dialogs import (
    all_columns,
    binary_columns,
    categorical_columns,
    first_categorical,
    low_cardinality_columns,
    numeric_columns,
    preferred_categorical,
)


def _parse_int_list(text: str) -> list[int]:
    values = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(int(float(part)))
        except ValueError:
            raise ValueError(f"Invalid index: {part!r}")
    return values


class FitYByXDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Simple", parent)
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Y (response)", numeric, default=numeric[0] if numeric else None)
        self.factor_combo = self.add_combo("X (factor or covariate)", all_columns(table), default=first_categorical(table))
        self.robust_check = self.add_bool("Robust standard errors (HC3, regression only)", False)

    def compute(self) -> AnalysisResult:
        return self.finish(
            hypothesis.fit_y_by_x(
                self.df,
                combo_value(self.response_combo) or "",
                combo_value(self.factor_combo) or "",
                self.robust_check.isChecked(),
            )
        )


class TwoWayANOVADialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Two-Way ANOVA", parent)
        numeric = numeric_columns(table)
        categorical = low_cardinality_columns(table) or categorical_columns(table) or all_columns(table)
        self.response_combo = self.add_combo("Response", numeric, default=numeric[0] if numeric else None)
        self.factor1_combo = self.add_combo("Factor 1", categorical, default=categorical[0] if categorical else None)
        self.factor2_combo = self.add_combo("Factor 2", categorical, default=categorical[1] if len(categorical) > 1 else None)
        if len(categorical) < 2:
            self.factor2_combo.setCurrentIndex(-1)
        self.interaction_check = self.add_bool("Include interaction", True)
        self.ss_combo = self.add_combo("Sums of squares", ["Type II", "Type III", "Type I"], default="Type II")

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        ss_type = params.pop("ss_type", None)
        if ss_type is not None:
            self.ss_combo.setCurrentText({1: "Type I", 2: "Type II", 3: "Type III"}.get(int(ss_type), "Type II"))
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        factor2 = combo_value(self.factor2_combo)
        if not factor2:
            raise ValueError("Choose a second factor.")
        return self.finish(
            hypothesis.two_way_anova(
                self.df,
                combo_value(self.response_combo) or "",
                combo_value(self.factor1_combo) or "",
                factor2,
                self.interaction_check.isChecked(),
                {"Type I": 1, "Type II": 2, "Type III": 3}.get(combo_value(self.ss_combo) or "Type II", 2),
            )
        )


class RepeatedMeasuresANOVADialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Repeated-Measures ANOVA", parent)
        numeric = numeric_columns(table)
        categorical = low_cardinality_columns(table) or categorical_columns(table) or all_columns(table)
        self.response_combo = self.add_combo("Response", numeric, default=numeric[0] if numeric else None)
        self.subject_combo = self.add_combo("Subject", all_columns(table), default=preferred_categorical(table))
        self.within_factors = self.add_multi("Within-subject factors", categorical, categorical[:1])

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        within = params.pop("within", None)
        if within:
            self.within_factors.set_checked(within)
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        within = list(self.within_factors.checked_items())
        if not within:
            raise ValueError("Choose at least one within-subject factor.")
        return self.finish(
            hypothesis.repeated_measures_anova(
                self.df,
                combo_value(self.response_combo) or "",
                combo_value(self.subject_combo) or "",
                within,
            )
        )


class ContingencyDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Contingency Analysis", parent)
        categorical = low_cardinality_columns(table) or categorical_columns(table) or all_columns(table)
        self.row_combo = self.add_combo("Row variable", all_columns(table), default=categorical[0] if categorical else None)
        self.column_combo = self.add_combo("Column variable", all_columns(table), default=categorical[1] if len(categorical) > 1 else None)
        if len(categorical) < 2:
            self.column_combo.setCurrentIndex(-1)

    def compute(self) -> AnalysisResult:
        column = combo_value(self.column_combo)
        if not column:
            raise ValueError("Choose a second (column) variable.")
        return self.finish(
            hypothesis.contingency_table(
                self.df,
                combo_value(self.row_combo) or "",
                column,
            )
        )


class PostHocDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Post-Hoc Comparisons", parent)
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response", numeric, default=numeric[0] if numeric else None)
        self.factor_combo = self.add_combo("Factor", all_columns(table), default=preferred_categorical(table))
        self.method_combo = self.add_combo(
            "Method",
            [
                "Tukey HSD",
                "Bonferroni",
                "Dunnett (vs control)",
                "Games-Howell",
                "Tamhane T2",
                "Fisher LSD",
                "Newman-Keuls",
                "Steel-Dwass",
                "Dunn",
            ],
            default="Tukey HSD",
        )
        self.alpha_spin = self.add_float("Alpha", 0.05, 0.0001, 0.5, 4)
        self.control_combo = self.add_combo("Control level (Dunnett)", [], allow_none=True)
        self.factor_combo.currentTextChanged.connect(self._refresh_control_levels)
        self._refresh_control_levels()

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        method = params.pop("method", None)
        labels = {
            "tukey": "Tukey HSD",
            "bonferroni": "Bonferroni",
            "dunnett": "Dunnett (vs control)",
            "games-howell": "Games-Howell",
            "tamhane": "Tamhane T2",
            "fisher-lsd": "Fisher LSD",
            "newman-keuls": "Newman-Keuls",
            "steel-dwass": "Steel-Dwass",
            "dunn": "Dunn",
        }
        if method:
            self.method_combo.setCurrentText(labels.get(str(method).lower(), str(method)))
        control = params.get("control")
        super().apply_params(params)
        self._refresh_control_levels()
        if control is not None:
            index = self.control_combo.findData(str(control))
            if index < 0:
                index = self.control_combo.findText(str(control))
            if index >= 0:
                self.control_combo.setCurrentIndex(index)

    def _refresh_control_levels(self) -> None:
        factor = combo_value(self.factor_combo)
        self.control_combo.blockSignals(True)
        self.control_combo.clear()
        self.control_combo.addItem("(none)", None)
        if factor and factor in self.df.columns:
            for level in sorted(self.df[factor].drop_nulls().unique().to_list(), key=str):
                self.control_combo.addItem(str(level), str(level))
        self.control_combo.blockSignals(False)

    def compute(self) -> AnalysisResult:
        method = {
            "Tukey HSD": "tukey",
            "Bonferroni": "bonferroni",
            "Dunnett (vs control)": "dunnett",
            "Games-Howell": "games-howell",
            "Tamhane T2": "tamhane",
            "Fisher LSD": "fisher-lsd",
            "Newman-Keuls": "newman-keuls",
            "Steel-Dwass": "steel-dwass",
            "Dunn": "dunn",
        }.get(combo_value(self.method_combo) or "", "tukey")
        factor = combo_value(self.factor_combo) or ""
        control = combo_value(self.control_combo)
        if method == "dunnett" and not control:
            levels = sorted(self.df[factor].drop_nulls().unique().to_list(), key=str) if factor in self.df.columns else []
            control = str(levels[0]) if levels else None
        return self.finish(
            hypothesis.posthoc_test(self.df, combo_value(self.response_combo) or "", factor, method, control, self.alpha_spin.value())
        )


class DistributionSummaryDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Distribution Summary", parent)
        numeric = numeric_columns(table)
        self.columns = self.add_multi("Variables", numeric, numeric[: min(4, len(numeric))])
        self.group_combo = self.add_combo("Group by", all_columns(table), allow_none=True)
        self.ci_spin = self.add_float("Confidence level (%)", 95.0, 50.0, 99.9, 2)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        if params.get("ci_width") is not None:
            self.ci_spin.setValue(float(params.pop("ci_width")))
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        return self.finish(
            distributions.distribution_summary(
                self.df,
                self.columns.checked_items(),
                combo_value(self.group_combo),
                self.ci_spin.value(),
            )
        )


class PredictiveDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Predictive Modeling", parent)
        self.type_combo = self.add_combo(
            "Model",
            ["Decision Tree", "Random Forest", "Neural Network", "SVM", "Naive Bayes", "Gradient Boosting", "Auto Model"],
            default="Decision Tree",
        )
        self._encoding_specs: list[EncodingSpec] | None = None
        self.response_combo = self.add_combo(
            "Response",
            all_columns(table),
            default=None,
            allow_none=True,
            none_label="(select a response)",
        )
        self.predictors = self.add_multi("Predictors", [c for c in all_columns(table)], [])
        self.predictors.setMaximumHeight(130)
        self.criterion_combo = self.add_combo("Criterion", ["Auto", "Regression", "Classification"], default="Auto")
        self.validation_spin = self.add_float("Validation holdout (%)", 20.0, 0.0, 99.9, 1)
        self.seed_spin = self.add_int("Random seed", 42, 0, 2_000_000_000)
        self.imputation_combo = self.add_combo(
            "Missing values",
            ["Drop rows", "Mean + Mode", "Median + Mode"],
            default="Drop rows",
        )
        self.threshold_spin = self.add_float("Classification threshold", 0.5, 0.0, 1.0, 2)
        self.balance_check = self.add_bool("Balance class weights", False)
        self.learning_curve_check = self.add_bool("Learning curve (slower)", False)
        self.backend_check = self.add_bool("Use YDF backend (Linux only)", False)
        self.backend_check.setToolTip(self._ydf_tooltip())
        self.backend_check.setEnabled(forest_backend.supported())
        if forest_backend.supported():
            saved = QSettings("StatStudio", "StatStudio").value("predictive/backend", "sklearn")
            self.backend_check.setChecked(str(saved).lower() == "ydf")
        self.depth_spin = self.add_int("Max tree depth", 6, 1, 50)
        self.unlimited_depth_check = self.add_bool("Unlimited max depth", False)
        self.leaf_spin = self.add_int("Min samples per leaf", 1, 1, 1000)
        self.trees_spin = self.add_int("Trees (forest)", 100, 10, 5000)
        self.hidden_spin = self.add_int("Hidden units (neural)", 10, 1, 200)
        self.rounds_spin = self.add_int("Boosting rounds", 100, 10, 5000)
        self.lr_spin = self.add_float("Learning rate", 0.1, 0.001, 1.0, 4)
        self.folds_spin = self.add_int("CV folds (Auto Model)", 5, 2, 20)
        self.cp_spin = self.add_float("Complexity parameter (cp)", 0.0, 0.0, 1e6, 6)
        self.max_features_combo = self.add_combo(
            "Max features per split",
            ["Auto", "sqrt", "log2", "All"],
            default="Auto",
        )
        self.max_features_combo.setEditable(True)
        self.decay_spin = self.add_float("Weight decay (neural)", 0.0001, 0.0, 1e6, 6)
        self.max_iter_spin = self.add_int("Max iterations (neural)", 500, 200, 100000)
        self.subsample_spin = self.add_float("Row subsample (Gradient Boosting)", 1.0, 0.01, 1.0, 4)
        self.colsample_spin = self.add_float("Column subsample (Gradient Boosting)", 1.0, 0.01, 1.0, 4)
        self.min_child_weight_spin = self.add_float("Min child weight (Gradient Boosting)", 1.0, 0.0, 1e6, 4)
        self.reg_lambda_spin = self.add_float("L2 regularization (Gradient Boosting)", 1.0, 0.0, 1e6, 4)
        self.reg_alpha_spin = self.add_float("L1 regularization (Gradient Boosting)", 0.0, 0.0, 1e6, 4)
        self.c_spin = self.add_float("Cost C (SVM)", 1.0, 0.0001, 1e6, 4)
        self.gamma_combo = self.add_combo("Gamma (SVM)", ["Scale", "Auto"], default="Scale")
        self.gamma_combo.setEditable(True)
        self.rf_criterion_combo = self.add_combo(
            "Split criterion (Random Forest)",
            ["Auto", "Gini", "Entropy", "Squared error", "Absolute error"],
            default="Auto",
        )
        self.var_smoothing_spin = self.add_float("Variance smoothing (Naive Bayes)", 1e-9, 1e-12, 1.0, 12)
        self.activation_combo = self.add_combo("Activation (neural)", ["Logistic", "Tanh", "Relu", "Identity"], default="Logistic")
        self.solver_combo = self.add_combo("Solver (neural)", ["Lbfgs", "Adam", "Sgd"], default="Lbfgs")
        self.boost_depth_spin = self.add_int("Boosting depth (Auto Model)", 3, 1, 50)
        self.cp_spin.setSingleStep(0.01)
        self.decay_spin.setSingleStep(0.0001)
        self.subsample_spin.setSingleStep(0.05)
        self.colsample_spin.setSingleStep(0.05)
        self.min_child_weight_spin.setSingleStep(0.5)
        self.reg_lambda_spin.setSingleStep(0.1)
        self.reg_alpha_spin.setSingleStep(0.1)
        self.c_spin.setSingleStep(0.1)
        self.unlimited_depth_check.toggled.connect(self._update_depth_control)
        self.type_combo.currentTextChanged.connect(self._update_model_controls)
        self.criterion_combo.currentTextChanged.connect(self._update_model_controls)
        self.response_combo.currentTextChanged.connect(self._update_model_controls)
        self._update_model_controls()

    def _update_depth_control(self, *_args) -> None:
        model = combo_value(self.type_combo) or "Decision Tree"
        unlimited = model in {"Decision Tree", "Random Forest", "Auto Model"} and self.unlimited_depth_check.isChecked()
        self.depth_spin.setEnabled(not unlimited)

    def _ydf_tooltip(self) -> str:
        if forest_backend.supported():
            return (
                "Use the Yggdrasil Decision Forests (YDF) backend for tree models. "
                "Requires the optional 'ydf' package."
            )
        return forest_backend.unavailable_reason()

    def _set_visible(self, widget, visible: bool) -> None:
        self._form.setRowVisible(widget, visible)

    def _update_model_controls(self, *_args) -> None:
        model = combo_value(self.type_combo) or "Decision Tree"
        visible = {
            "Decision Tree": {"criterion_combo", "depth_spin", "unlimited_depth_check", "leaf_spin", "cp_spin", "backend_check"},
            "Random Forest": {
                "criterion_combo",
                "depth_spin",
                "unlimited_depth_check",
                "leaf_spin",
                "trees_spin",
                "max_features_combo",
                "rf_criterion_combo",
                "backend_check",
            },
            "Neural Network": {"criterion_combo", "hidden_spin", "decay_spin", "max_iter_spin", "activation_combo", "solver_combo"},
            "SVM": {"criterion_combo", "c_spin", "gamma_combo"},
            "Naive Bayes": {"var_smoothing_spin"},
            "Gradient Boosting": {
                "criterion_combo",
                "depth_spin",
                "rounds_spin",
                "lr_spin",
                "subsample_spin",
                "colsample_spin",
                "min_child_weight_spin",
                "reg_lambda_spin",
                "reg_alpha_spin",
                "backend_check",
            },
            "Auto Model": {
                "criterion_combo",
                "depth_spin",
                "unlimited_depth_check",
                "boost_depth_spin",
                "leaf_spin",
                "trees_spin",
                "max_features_combo",
                "hidden_spin",
                "rounds_spin",
                "lr_spin",
                "folds_spin",
                "cp_spin",
                "decay_spin",
                "max_iter_spin",
                "activation_combo",
                "solver_combo",
                "subsample_spin",
                "colsample_spin",
                "min_child_weight_spin",
                "reg_lambda_spin",
                "reg_alpha_spin",
                "backend_check",
            },
        }.get(model, set())
        widgets = {
            "criterion_combo": self.criterion_combo,
            "depth_spin": self.depth_spin,
            "unlimited_depth_check": self.unlimited_depth_check,
            "boost_depth_spin": self.boost_depth_spin,
            "leaf_spin": self.leaf_spin,
            "trees_spin": self.trees_spin,
            "max_features_combo": self.max_features_combo,
            "hidden_spin": self.hidden_spin,
            "rounds_spin": self.rounds_spin,
            "lr_spin": self.lr_spin,
            "folds_spin": self.folds_spin,
            "cp_spin": self.cp_spin,
            "decay_spin": self.decay_spin,
            "max_iter_spin": self.max_iter_spin,
            "subsample_spin": self.subsample_spin,
            "colsample_spin": self.colsample_spin,
            "min_child_weight_spin": self.min_child_weight_spin,
            "reg_lambda_spin": self.reg_lambda_spin,
            "reg_alpha_spin": self.reg_alpha_spin,
            "c_spin": self.c_spin,
            "gamma_combo": self.gamma_combo,
            "rf_criterion_combo": self.rf_criterion_combo,
            "var_smoothing_spin": self.var_smoothing_spin,
            "activation_combo": self.activation_combo,
            "solver_combo": self.solver_combo,
            "backend_check": self.backend_check,
        }
        for name, widget in widgets.items():
            self._set_visible(widget, name in visible)
        classification_ui = model == "Naive Bayes" or combo_value(self.criterion_combo) != "Regression"
        response = combo_value(self.response_combo)
        multiclass = False
        criterion_value = combo_value(self.criterion_combo) or "Auto"
        if classification_ui and response and response in self.df.columns:
            series = self.df[response]
            classified = criterion_value == "Classification" or (
                criterion_value == "Auto" and predictive._is_classification(series)
            )
            multiclass = classified and series.cast(pl.Utf8).drop_nulls().n_unique() > 2
        self._set_visible(self.threshold_spin, classification_ui and not multiclass)
        balance_supported = model in {"Decision Tree", "Random Forest", "SVM", "Gradient Boosting", "Auto Model"}
        self._set_visible(self.balance_check, classification_ui and balance_supported)
        self._sync_rf_criteria()
        self._update_depth_control()

    def _sync_rf_criteria(self) -> None:
        criterion = combo_value(self.criterion_combo) or "Auto"
        if criterion == "Regression":
            choices = ["Auto", "Squared error", "Friedman MSE", "Absolute error", "Poisson"]
        elif criterion == "Classification" or (combo_value(self.type_combo) or "") == "Naive Bayes":
            choices = ["Auto", "Gini", "Entropy", "Log loss"]
        else:
            choices = [
                "Auto",
                "Gini",
                "Entropy",
                "Log loss",
                "Squared error",
                "Friedman MSE",
                "Absolute error",
                "Poisson",
            ]
        current = combo_value(self.rf_criterion_combo)
        self.rf_criterion_combo.blockSignals(True)
        self.rf_criterion_combo.clear()
        for choice in choices:
            self.rf_criterion_combo.addItem(choice, choice)
        index = self.rf_criterion_combo.findData(current) if current in choices else self.rf_criterion_combo.findData("Auto")
        if index >= 0:
            self.rf_criterion_combo.setCurrentIndex(index)
        self.rf_criterion_combo.blockSignals(False)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        criterion = params.pop("criterion", None)
        if criterion:
            self.criterion_combo.setCurrentText({"auto": "Auto", "regression": "Regression", "classification": "Classification"}.get(str(criterion).lower(), str(criterion).title()))
        gamma = params.pop("gamma", None)
        if gamma is not None:
            text = str(gamma)
            lowered = text.lower()
            self.gamma_combo.setCurrentText("Auto" if lowered == "auto" else "Scale" if lowered == "scale" else text)
        encodings = params.pop("encodings", None)
        if encodings:
            try:
                self._encoding_specs = [EncodingSpec.from_dict(item) for item in encodings]
            except Exception:
                self._encoding_specs = None
        imputation = params.pop("imputation", None)
        if imputation is not None:
            label = {
                "drop": "Drop rows",
                "mean_mode": "Mean + Mode",
                "mean": "Mean + Mode",
                "hybrid": "Mean + Mode",
                "mode": "Mean + Mode",
                "median_mode": "Median + Mode",
                "median": "Median + Mode",
            }.get(str(imputation).lower(), "Drop rows")
            self.imputation_combo.setCurrentText(label)
        threshold = params.pop("threshold", None)
        if threshold is not None:
            self.threshold_spin.setValue(float(threshold))
        class_weight = params.pop("class_weight", None)
        if class_weight is not None:
            self.balance_check.setChecked(str(class_weight).lower() == "balanced")
        learning_curve = params.pop("learning_curve", None)
        if learning_curve is not None:
            self.learning_curve_check.setChecked(bool(learning_curve))
        for key in ("split_criterion", "rf_criterion"):
            if key in params:
                value = params.pop(key)
                label = {
                    "gini": "Gini",
                    "entropy": "Entropy",
                    "log_loss": "Log loss",
                    "squared_error": "Squared error",
                    "friedman_mse": "Friedman MSE",
                    "absolute_error": "Absolute error",
                    "poisson": "Poisson",
                }.get(str(value).lower(), "Auto")
                self.rf_criterion_combo.setCurrentText(label)
                break
        for key, combo, labels in (
            ("activation", self.activation_combo, {"logistic": "Logistic", "tanh": "Tanh", "relu": "Relu", "identity": "Identity"}),
            ("solver", self.solver_combo, {"lbfgs": "Lbfgs", "adam": "Adam", "sgd": "Sgd"}),
        ):
            if key in params:
                value = params.pop(key)
                combo.setCurrentText(labels.get(str(value).lower(), str(value).title()))
        for key in ("max_features", "rf_max_features", "mtry", "rf_mtry"):
            if key in params:
                value = params.pop(key)
                if value is None:
                    text = "All"
                elif isinstance(value, str):
                    text = {"auto": "Auto", "sqrt": "sqrt", "log2": "log2", "all": "All"}.get(
                        value.strip().lower(), str(value)
                    )
                else:
                    text = str(int(value))
                self.max_features_combo.setCurrentText(text)
                break
        if "max_depth" in params:
            value = params.pop("max_depth")
            self.unlimited_depth_check.setChecked(value is None)
            self.depth_spin.setValue(6 if value is None else int(value))
        aliases = {
            "boost_depth": self.boost_depth_spin,
            "cp": self.cp_spin,
            "rf_trees": self.trees_spin,
            "trees": self.trees_spin,
            "rf_min_leaf": self.leaf_spin,
            "min_leaf": self.leaf_spin,
            "leaf": self.leaf_spin,
            "rounds": self.rounds_spin,
            "learning_rate": self.lr_spin,
            "hidden": self.hidden_spin,
            "decay": self.decay_spin,
            "max_iter": self.max_iter_spin,
            "subsample": self.subsample_spin,
            "colsample": self.colsample_spin,
            "min_child_weight": self.min_child_weight_spin,
            "reg_lambda": self.reg_lambda_spin,
            "reg_alpha": self.reg_alpha_spin,
            "c": self.c_spin,
            "folds": self.folds_spin,
            "validation": self.validation_spin,
            "var_smoothing": self.var_smoothing_spin,
        }
        for key, widget in aliases.items():
            if params.get(key) is not None:
                widget.setValue(params.pop(key))
        backend = params.pop("backend", None)
        if backend is not None and forest_backend.supported():
            self.backend_check.setChecked(str(backend).lower() == "ydf")
        super().apply_params(params)
        self._update_model_controls()

    def apply_kind(self, kind: str) -> None:
        label = {
            "cart": "Decision Tree",
            "random_forest": "Random Forest",
            "neural": "Neural Network",
            "svm": "SVM",
            "naive_bayes": "Naive Bayes",
            "xgboost": "Gradient Boosting",
            "automl": "Auto Model",
        }.get(kind)
        if label:
            self.type_combo.setCurrentText(label)

    def _request(self):
        response = combo_value(self.response_combo) or ""
        predictors = [p for p in self.predictors.checked_items() if p != response]
        criterion = {"Auto": "auto", "Regression": "regression", "Classification": "classification"}.get(combo_value(self.criterion_combo) or "Auto", "auto")
        kind = combo_value(self.type_combo)
        unlimited_depth = self.unlimited_depth_check.isChecked() and kind in {"Decision Tree", "Random Forest", "Auto Model"}
        rf_criterion = {
            "Auto": None,
            "Gini": "gini",
            "Entropy": "entropy",
            "Log loss": "log_loss",
            "Squared error": "squared_error",
            "Friedman MSE": "friedman_mse",
            "Absolute error": "absolute_error",
            "Poisson": "poisson",
        }.get(combo_value(self.rf_criterion_combo) or "Auto")
        gamma_text = (self.gamma_combo.currentText() or "scale").strip().lower()
        if gamma_text in {"scale", "auto"}:
            gamma: float | str = gamma_text
        else:
            try:
                gamma = float(gamma_text)
            except ValueError:
                gamma = "scale"
        activation = (combo_value(self.activation_combo) or "Logistic").lower()
        solver = (combo_value(self.solver_combo) or "Lbfgs").lower()
        imputation = {
            "Drop rows": "drop",
            "Mean + Mode": "mean_mode",
            "Median + Mode": "median_mode",
        }.get(combo_value(self.imputation_combo) or "Drop rows", "drop")
        max_features_text = (self.max_features_combo.currentText() or "Auto").strip().lower()
        if max_features_text in {"auto", "sqrt", "log2", "all"}:
            max_features: int | str = max_features_text
        else:
            try:
                max_features = int(max_features_text)
            except ValueError:
                max_features = "auto"
        return {
            "df": self.df,
            "response": response,
            "predictors": predictors,
            "criterion": criterion,
            "validation": self.validation_spin.value(),
            "seed": self.seed_spin.value(),
            "imputation": imputation,
            "threshold": self.threshold_spin.value(),
            "class_weight": "balanced" if self.balance_check.isChecked() else None,
            "learning_curve": self.learning_curve_check.isChecked(),
            "kind": kind,
            "max_depth": None if unlimited_depth else self.depth_spin.value(),
            "boost_depth": self.boost_depth_spin.value(),
            "cp": self.cp_spin.value(),
            "max_features": max_features,
            "leaf": self.leaf_spin.value(),
            "trees": self.trees_spin.value(),
            "hidden": self.hidden_spin.value(),
            "decay": self.decay_spin.value(),
            "max_iter": self.max_iter_spin.value(),
            "rounds": self.rounds_spin.value(),
            "learning_rate": self.lr_spin.value(),
            "subsample": self.subsample_spin.value(),
            "colsample": self.colsample_spin.value(),
            "min_child_weight": self.min_child_weight_spin.value(),
            "reg_lambda": self.reg_lambda_spin.value(),
            "reg_alpha": self.reg_alpha_spin.value(),
            "c": self.c_spin.value(),
            "gamma": gamma,
            "folds": self.folds_spin.value(),
            "rf_criterion": rf_criterion,
            "var_smoothing": self.var_smoothing_spin.value(),
            "activation": activation,
            "solver": solver,
            "encodings": [spec.to_dict() for spec in self._encoding_specs] if self._encoding_specs else None,
            "backend": "ydf" if self.backend_check.isChecked() and forest_backend.supported() else "sklearn",
        }

    def accept(self) -> None:
        try:
            values = self._request()
        except Exception as exc:
            QMessageBox.critical(self, "Analysis failed", str(exc))
            return
        response = values.get("response")
        predictors = values.get("predictors") or []
        if not response or not predictors:
            QMessageBox.warning(self, "Predictive Modeling", "Choose a response and at least one predictor.")
            return
        if self._encoding_specs is None:
            source = self.df
            frame = source.select([response] + predictors)
            frame = frame.drop_nulls(subset=[response])
            counts = {predictor: int(frame[predictor].drop_nulls().n_unique()) for predictor in predictors}
            numeric = {
                predictor: bool(dtypes.is_numeric(frame[predictor].dtype))
                for predictor in predictors
            }
            family = {
                "Decision Tree": "cart",
                "Random Forest": "random_forest",
                "Neural Network": "neural",
                "SVM": "svm",
                "Naive Bayes": "naive",
                "Gradient Boosting": "xgboost",
                "Auto Model": "automl",
            }.get(values.get("kind"), "")
            use_ydf = values.get("backend") == "ydf"
            allow_none = use_ydf and family in RAW_FAMILIES
            specs = resolve_specs(
                frame,
                predictors,
                None,
                model_family=family if allow_none else "",
            )
            dialog = EncodingReviewDialog(specs, counts, numeric, self, allow_none=allow_none)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            self._encoding_specs = dialog.specs()
        if forest_backend.supported():
            QSettings("StatStudio", "StatStudio").setValue(
                "predictive/backend",
                "ydf" if values.get("backend") == "ydf" else "sklearn",
            )
        super().accept()

    @staticmethod
    def _run_request(values):
        df = values["df"]
        response = values["response"]
        predictors = values["predictors"]
        criterion = values["criterion"]
        validation = values["validation"]
        seed = values["seed"]
        kind = values["kind"]
        imputation = values["imputation"]
        threshold = values["threshold"]
        class_weight = values["class_weight"]
        learning_curve = values["learning_curve"]
        backend = values.get("backend", "sklearn")
        if kind == "Decision Tree":
            return predictive.cart(
                df=df,
                response=response,
                predictors=predictors,
                criterion=criterion,
                max_depth=values["max_depth"],
                min_leaf=values["leaf"],
                cp=values["cp"],
                validation=validation,
                seed=seed,
                imputation=imputation,
                threshold=threshold,
                class_weight=class_weight,
                learning_curve=learning_curve,
                encodings=values.get("encodings"),
                backend=backend,
            )
        if kind == "Random Forest":
            return predictive.random_forest(
                df=df,
                response=response,
                predictors=predictors,
                criterion=criterion,
                trees=values["trees"],
                max_features=values["max_features"],
                min_leaf=values["leaf"],
                max_depth=values["max_depth"],
                split_criterion=values["rf_criterion"],
                validation=validation,
                seed=seed,
                imputation=imputation,
                threshold=threshold,
                class_weight=class_weight,
                learning_curve=learning_curve,
                encodings=values.get("encodings"),
                backend=backend,
            )
        if kind == "Neural Network":
            return predictive.neural_network(
                df=df,
                response=response,
                predictors=predictors,
                criterion=criterion,
                hidden=values["hidden"],
                decay=values["decay"],
                max_iter=values["max_iter"],
                activation=values["activation"],
                solver=values["solver"],
                validation=validation,
                seed=seed,
                imputation=imputation,
                threshold=threshold,
                learning_curve=learning_curve,
                encodings=values.get("encodings"),
            )
        if kind == "SVM":
            return predictive.svm_model(
                df=df,
                response=response,
                predictors=predictors,
                criterion=criterion,
                c=values["c"],
                gamma=values["gamma"],
                validation=validation,
                seed=seed,
                imputation=imputation,
                threshold=threshold,
                class_weight=class_weight,
                learning_curve=learning_curve,
                encodings=values.get("encodings"),
            )
        if kind == "Naive Bayes":
            return predictive.naive_bayes(
                df=df,
                response=response,
                predictors=predictors,
                criterion="classification",
                var_smoothing=values["var_smoothing"],
                validation=validation,
                seed=seed,
                imputation=imputation,
                threshold=threshold,
                learning_curve=learning_curve,
                encodings=values.get("encodings"),
            )
        if kind == "Gradient Boosting":
            return predictive.xgboost_model(
                df=df,
                response=response,
                predictors=predictors,
                criterion=criterion,
                rounds=values["rounds"],
                max_depth=values["max_depth"],
                learning_rate=values["learning_rate"],
                subsample=values["subsample"],
                colsample=values["colsample"],
                min_child_weight=values["min_child_weight"],
                reg_lambda=values["reg_lambda"],
                reg_alpha=values["reg_alpha"],
                validation=validation,
                seed=seed,
                imputation=imputation,
                threshold=threshold,
                class_weight=class_weight,
                learning_curve=learning_curve,
                encodings=values.get("encodings"),
                backend=backend,
            )
        return predictive.automl(
            df=df,
            response=response,
            predictors=predictors,
            criterion=criterion,
            validation=validation,
            folds=values["folds"],
            seed=seed,
            max_depth=values["max_depth"],
            cp=values["cp"],
            rf_trees=values["trees"],
            rf_max_features=values["max_features"],
            rf_min_leaf=values["leaf"],
            rounds=values["rounds"],
            boost_depth=values["boost_depth"],
            learning_rate=values["learning_rate"],
            hidden=values["hidden"],
            decay=values["decay"],
            max_iter=values["max_iter"],
            subsample=values["subsample"],
            colsample=values["colsample"],
            min_child_weight=values["min_child_weight"],
            reg_lambda=values["reg_lambda"],
            reg_alpha=values["reg_alpha"],
            activation=values["activation"],
            solver=values["solver"],
            imputation=imputation,
            threshold=threshold,
            class_weight=class_weight,
            learning_curve=learning_curve,
            encodings=values.get("encodings"),
            backend=backend,
        )

    def make_job(self):
        values = self._request()
        return lambda token, progress: self._run_request(values)

    def compute(self) -> AnalysisResult:
        return self.finish(self._run_request(self._request()))


class _FixedPredictiveDialog(PredictiveDialog):
    MODEL = ""
    TITLE = ""

    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, parent)
        self.setWindowTitle(self.TITLE or self.MODEL)
        self.type_combo.setCurrentText(self.MODEL)
        self.type_combo.setEnabled(False)
        self._set_visible(self.type_combo, False)

    def apply_kind(self, kind: str) -> None:
        return None


class CARTDialog(_FixedPredictiveDialog):
    MODEL = "Decision Tree"
    TITLE = "Decision Tree"


class RandomForestDialog(_FixedPredictiveDialog):
    MODEL = "Random Forest"
    TITLE = "Random Forest"

    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, parent)
        self.unlimited_depth_check.setChecked(True)


class NeuralNetworkDialog(_FixedPredictiveDialog):
    MODEL = "Neural Network"
    TITLE = "Neural Network"


class SVMDialog(_FixedPredictiveDialog):
    MODEL = "SVM"
    TITLE = "Support Vector Machine"


class NaiveBayesDialog(_FixedPredictiveDialog):
    MODEL = "Naive Bayes"
    TITLE = "Naive Bayes"


class XGBoostDialog(_FixedPredictiveDialog):
    MODEL = "Gradient Boosting"
    TITLE = "Gradient Boosting"


class AutoModelDialog(_FixedPredictiveDialog):
    MODEL = "Auto Model"
    TITLE = "Auto Model (Compare)"


class GageRRDialog(BaseDialog):
    def help_topic(self) -> str:
        return "measurement-systems"

    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Gage R&R", parent)
        numeric = numeric_columns(table)
        measurement = numeric[0] if numeric else None
        self.measurement_combo = self.add_combo("Measurement", numeric, default=measurement)
        low_card = [column for column in low_cardinality_columns(table) if column != measurement]
        self.part_combo = self.add_combo("Part", all_columns(table), default=low_card[0] if low_card else None)
        self.operator_combo = self.add_combo("Operator", all_columns(table), default=low_card[1] if len(low_card) > 1 else None)
        self.batch_combo = self.add_combo("Batch (expanded design)", all_columns(table), allow_none=True, default=low_card[2] if len(low_card) > 2 else None)
        self.design_combo = self.add_combo("Design", ["Crossed", "Nested", "Expanded"], default="Crossed")
        self.interaction_check = self.add_bool("Include part x operator interaction", True)
        self.tolerance_edit = self.add_text("Tolerance (optional)", "")

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        batch_given = "batch" in params
        design = params.pop("design", None)
        if design:
            self.design_combo.setCurrentText(str(design).title())
        tolerance = params.pop("tolerance", None)
        if tolerance is not None:
            self.tolerance_edit.setText(f"{float(tolerance):g}")
        super().apply_params(params)
        if not batch_given:
            batch = combo_value(self.batch_combo)
            if batch in {combo_value(self.measurement_combo), combo_value(self.part_combo), combo_value(self.operator_combo)}:
                index = self.batch_combo.findData(None)
                if index >= 0:
                    self.batch_combo.setCurrentIndex(index)

    def compute(self) -> AnalysisResult:
        measurement = combo_value(self.measurement_combo)
        part = combo_value(self.part_combo)
        operator = combo_value(self.operator_combo)
        batch = combo_value(self.batch_combo)
        if batch in {measurement, part, operator}:
            batch = None
        return self.finish(
            quality.gage_rr(
                self.df,
                measurement or "",
                part or "",
                operator or "",
                (combo_value(self.design_combo) or "crossed").lower(),
                self.interaction_check.isChecked(),
                batch,
                float(text_value(self.tolerance_edit)) if text_value(self.tolerance_edit) else None,
            )
        )


class CompetingRiskDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Competing Risks", parent)
        numeric = numeric_columns(table)
        self.time_combo = self.add_combo("Time", numeric, default=numeric[0] if numeric else None)
        binaries = binary_columns(table)
        self.event_combo = self.add_combo("Event code column", all_columns(table), default=binaries[0] if binaries else None)
        self.event_value_edit = self.add_text("Event of interest value", "1")
        self.competing_value_edit = self.add_text("Competing event value", "2")
        self.group_combo = self.add_combo("Group (optional)", all_columns(table), allow_none=True)

    def compute(self) -> AnalysisResult:
        return self.finish(
            survival.cumulative_incidence(
                self.df,
                combo_value(self.time_combo) or "",
                combo_value(self.event_combo) or "",
                text_value(self.event_value_edit) or None,
                text_value(self.competing_value_edit) or None,
                combo_value(self.group_combo),
            )
        )


class ReliabilityDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Reliability / Weibull", parent)
        numeric = numeric_columns(table)
        self.time_combo = self.add_combo("Time", numeric, default=numeric[0] if numeric else None)
        binaries = binary_columns(table)
        self.event_combo = self.add_combo("Event / censor", all_columns(table), default=binaries[0] if binaries else None)
        self.event_value_edit = self.add_text("Event value (blank = auto)", "")
        self.dist_combo = self.add_combo("Distribution", ["Weibull", "Exponential", "Lognormal", "Loglogistic"], default="Weibull")
        self.predictors = self.add_multi("Accelerating covariates", all_columns(table), [])
        self.predictors.setMaximumHeight(110)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        distribution = params.pop("distribution", None)
        if distribution:
            self.dist_combo.setCurrentText(str(distribution).title())
        super().apply_params(params)

    def make_job(self):
        df = self.df
        time = combo_value(self.time_combo) or ""
        event = combo_value(self.event_combo) or ""
        predictors = [p for p in self.predictors.checked_items() if p not in {time, event}]
        distribution = (combo_value(self.dist_combo) or "weibull").lower()
        event_value = text_value(self.event_value_edit) or None
        return lambda token, progress: survival.weibull_aft(df, time, event, predictors, distribution, event_value)

    def compute(self) -> AnalysisResult:
        return self.finish(
            survival.weibull_aft(
                self.df,
                combo_value(self.time_combo) or "",
                combo_value(self.event_combo) or "",
                self.predictors.checked_items(),
                (combo_value(self.dist_combo) or "weibull").lower(),
                text_value(self.event_value_edit) or None,
            )
        )


class ZeroFailureReliabilityDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Reliability with Zero Failures", parent)
        self.add_label("Reliability demonstration with zero observed failures.")
        self.test_time_spin = self.add_float("Test time per unit", 100.0, 0.0001, 1e12, 4)
        self.units_spin = self.add_int("Units tested", 1, 1, 1_000_000)
        self.confidence_spin = self.add_float("Confidence (%)", 95.0, 50.0, 99.999, 3)
        self.shape_spin = self.add_float("Weibull shape", 1.0, 0.0001, 1000.0, 4)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        if params.get("confidence") is not None:
            self.confidence_spin.setValue(float(params.pop("confidence")) * 100.0)
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        return self.finish(
            survival.reliability_zero_failures(
                self.test_time_spin.value(),
                self.units_spin.value(),
                self.confidence_spin.value() / 100.0,
                self.shape_spin.value(),
            )
        )


class ForecastDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Forecast", parent)
        self.column_combo = self.add_combo("Series", numeric_columns(table))
        self.method_combo = self.add_combo(
            "Method",
            ["Auto (ETS)", "ARIMA", "Manual ARIMA", "STL", "Seasonal naive", "Naive", "Mean", "Drift"],
            default="Auto (ETS)",
        )
        self.period_spin = self.add_int("Seasonal period", 12, 0, 1000)
        self.horizon_spin = self.add_int("Horizon", 12, 1, 1000)
        self.level_spin = self.add_float("Confidence level (%)", 95.0, 50.0, 99.9, 2)
        self.p_spin = self.add_int("p", 1, 0, 10)
        self.d_spin = self.add_int("d", 0, 0, 3)
        self.q_spin = self.add_int("q", 0, 0, 10)
        self.sp_spin = self.add_int("Seasonal P", 0, 0, 5)
        self.sd_spin = self.add_int("Seasonal D", 0, 0, 2)
        self.sq_spin = self.add_int("Seasonal Q", 0, 0, 5)
        self.seasonal_period_spin = self.add_int("Seasonal period (SARIMA)", 0, 0, 365)
        self.term_combo = self.add_combo("ARIMA term", ["none", "constant", "trend", "constant+trend"], default="none")
        self.backtest_spin = self.add_int("Backtest windows", 0, 0, 50)
        self.pulse_edit = self.add_text("Pulse interventions (indices, comma separated)", "")
        self.step_edit = self.add_text("Step interventions (indices, comma separated)", "")
        self.robust_check = self.add_bool("Robust STL", False)

    def apply_kind(self, kind: str) -> None:
        label = {
            "forecast": "Auto (ETS)",
            "arima": "ARIMA",
            "exponential_smoothing": "Auto (ETS)",
        }.get(kind)
        if label:
            self.method_combo.setCurrentText(label)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        method = params.get("method")
        label = {
            "auto": "Auto (ETS)",
            "arima": "ARIMA",
            "manual": "Manual ARIMA",
            "stl": "STL",
            "snaive": "Seasonal naive",
            "naive": "Naive",
            "mean": "Mean",
            "drift": "Drift",
        }.get(method or "")
        if label:
            self.method_combo.setCurrentText(label)
        order = params.get("order")
        if order and len(order) >= 3:
            self.p_spin.setValue(int(order[0]))
            self.d_spin.setValue(int(order[1]))
            self.q_spin.setValue(int(order[2]))
        seasonal_order = params.get("seasonal_order")
        if seasonal_order and len(seasonal_order) >= 4:
            self.sp_spin.setValue(int(seasonal_order[0]))
            self.sd_spin.setValue(int(seasonal_order[1]))
            self.sq_spin.setValue(int(seasonal_order[2]))
            self.seasonal_period_spin.setValue(int(seasonal_order[3]))
        manual_term = params.get("manual_term")
        if manual_term:
            label = {"none": "none", "c": "constant", "t": "trend", "ct": "constant+trend"}.get(manual_term)
            if label:
                self.term_combo.setCurrentText(label)
        super().apply_params(params)

    def make_job(self):
        method = {
            "Auto (ETS)": "auto",
            "ARIMA": "arima",
            "Manual ARIMA": "manual",
            "STL": "stl",
            "Seasonal naive": "snaive",
            "Naive": "naive",
            "Mean": "mean",
            "Drift": "drift",
        }.get(combo_value(self.method_combo) or "Auto (ETS)", "auto")
        term = {"none": "none", "constant": "c", "trend": "t", "constant+trend": "ct"}.get(combo_value(self.term_combo) or "none", "none")
        seasonal = None
        if self.seasonal_period_spin.value() > 0:
            seasonal = (self.sp_spin.value(), self.sd_spin.value(), self.sq_spin.value(), self.seasonal_period_spin.value())
        values = {
            "df": self.df,
            "column": combo_value(self.column_combo) or "",
            "method": method,
            "period": self.period_spin.value() or None,
            "horizon": self.horizon_spin.value(),
            "level": self.level_spin.value(),
            "order": (self.p_spin.value(), self.d_spin.value(), self.q_spin.value()),
            "seasonal_order": seasonal,
            "manual_term": term,
            "backtest": self.backtest_spin.value(),
            "pulse": _parse_int_list(text_value(self.pulse_edit)),
            "step": _parse_int_list(text_value(self.step_edit)),
            "robust": self.robust_check.isChecked(),
        }
        return lambda token, progress: timeseries.forecast(
            values["df"],
            values["column"],
            method=values["method"],
            period=values["period"],
            horizon=values["horizon"],
            level=values["level"],
            order=values["order"],
            seasonal_order=values["seasonal_order"],
            manual_term=values["manual_term"],
            backtest=values["backtest"],
            pulse=values["pulse"],
            step=values["step"],
            robust=values["robust"],
        )

    def compute(self) -> AnalysisResult:
        method = {
            "Auto (ETS)": "auto",
            "ARIMA": "arima",
            "Manual ARIMA": "manual",
            "STL": "stl",
            "Seasonal naive": "snaive",
            "Naive": "naive",
            "Mean": "mean",
            "Drift": "drift",
        }.get(combo_value(self.method_combo) or "Auto (ETS)", "auto")
        term = {"none": "none", "constant": "c", "trend": "t", "constant+trend": "ct"}.get(combo_value(self.term_combo) or "none", "none")
        seasonal = None
        if self.seasonal_period_spin.value() > 0:
            seasonal = (self.sp_spin.value(), self.sd_spin.value(), self.sq_spin.value(), self.seasonal_period_spin.value())
        period = self.period_spin.value() or None
        return self.finish(
            timeseries.forecast(
                self.df,
                combo_value(self.column_combo) or "",
                method=method,
                period=period,
                horizon=self.horizon_spin.value(),
                level=self.level_spin.value(),
                order=(self.p_spin.value(), self.d_spin.value(), self.q_spin.value()),
                seasonal_order=seasonal,
                manual_term=term,
                backtest=self.backtest_spin.value(),
                pulse=_parse_int_list(text_value(self.pulse_edit)),
                step=_parse_int_list(text_value(self.step_edit)),
                robust=self.robust_check.isChecked(),
            )
        )


class STLDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "STL Decomposition", parent)
        self.column_combo = self.add_combo("Series", numeric_columns(table))
        self.period_spin = self.add_int("Period", 12, 2, 1000)
        self.seasonal_spin = self.add_int("Seasonal smoother", 7, 3, 101)
        self.robust_check = self.add_bool("Robust", False)

    def compute(self) -> AnalysisResult:
        return self.finish(
            timeseries.stl_decomposition(
                self.df,
                combo_value(self.column_combo) or "",
                self.period_spin.value(),
                self.seasonal_spin.value(),
                self.robust_check.isChecked(),
            )
        )
