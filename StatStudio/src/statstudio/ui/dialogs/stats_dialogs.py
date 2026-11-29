from __future__ import annotations


import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QLabel, QTableWidget, QTableWidgetItem

from statstudio.core.table import DataTable
from statstudio.stats import (
    correlation,
    custom_doe,
    optimal_doe,
    descriptive,
    distributions,
    doe,
    hypothesis,
    multivariate,
    power,
    quality,
    regression,
    survival,
    timeseries,
    variance_components,
)
from statstudio.stats.results import AnalysisResult
from statstudio.ui.dialogs.base import BaseDialog, combo_value, text_value


REGRESSION_MODELS = ["Linear", "Logistic", "GLM", "Polynomial", "Mixed", "GEE", "Stepwise"]


def numeric_columns(table: DataTable) -> list[str]:
    result = []
    for column in table.columns:
        spec = table.specs.get(column)
        if spec is not None and spec.modeling_type in {"nominal", "ordinal"}:
            continue
        if pd.api.types.is_numeric_dtype(table.data[column]):
            result.append(column)
    return result


def all_columns(table: DataTable) -> list[str]:
    return list(table.columns)


def categorical_columns(table: DataTable) -> list[str]:
    numeric = set(numeric_columns(table))
    return [c for c in table.columns if c not in numeric]


def first_categorical(table: DataTable, exclude: list[str] | None = None) -> str | None:
    exclude = set(exclude or [])
    for column in categorical_columns(table):
        if column not in exclude:
            return column
    return None


def low_cardinality_columns(table: DataTable, max_levels: int = 15, min_levels: int = 2) -> list[str]:
    result = []
    for column in table.columns:
        try:
            levels = table.data[column].nunique(dropna=True)
        except Exception:
            continue
        if min_levels <= levels <= max_levels:
            result.append(column)
    return result


def preferred_categorical(table: DataTable) -> str | None:
    low = low_cardinality_columns(table)
    if low:
        return low[0]
    return first_categorical(table)


def binary_columns(table: DataTable) -> list[str]:
    result = []
    for column in table.columns:
        try:
            if 1 < table.data[column].nunique(dropna=True) <= 2:
                result.append(column)
        except Exception:
            continue
    return result


class DescriptiveDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Descriptive Statistics", parent)
        numeric = numeric_columns(table)
        self.variables = self.add_multi("Variables", numeric, numeric[: min(4, len(numeric))])
        self.group_combo = self.add_combo("Group by", all_columns(table), allow_none=True)
        self.weight_combo = self.add_combo("Weight column", all_columns(table), allow_none=True)
        self.freq_combo = self.add_combo("Frequency column", all_columns(table), allow_none=True)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        columns = params.pop("columns", None)
        if columns:
            self.variables.check_all(False)
            selected = {str(column) for column in columns}
            for index in range(self.variables.count()):
                item = self.variables.item(index)
                if item.text() in selected:
                    item.setCheckState(Qt.CheckState.Checked)
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        return self.finish(
            descriptive.describe(
                self.df,
                self.variables.checked_items(),
                combo_value(self.group_combo),
                combo_value(self.weight_combo),
                combo_value(self.freq_combo),
            )
        )


class DistributionDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Distribution Fit", parent)
        self.column_combo = self.add_combo("Column", numeric_columns(table))
        keys = list(distributions.DISTRIBUTIONS.keys())
        self.distribution_combo = self.add_combo(
            "Distribution",
            [distributions.DISTRIBUTIONS[key] for key in keys],
            default="Normal",
        )
        self._keys = keys

    def apply_params(self, params: dict | None) -> None:
        super().apply_params(params)
        params = params or {}
        column = params.get("column")
        if column:
            index = self.column_combo.findData(column)
            if index >= 0:
                self.column_combo.setCurrentIndex(index)
        distribution = params.get("distribution")
        if distribution:
            label = distributions.DISTRIBUTIONS.get(distribution)
            if label:
                self.distribution_combo.setCurrentText(label)

    def compute(self) -> AnalysisResult:
        index = self.distribution_combo.currentIndex()
        key = self._keys[index] if 0 <= index < len(self._keys) else "normal"
        return self.finish(distributions.fit_distribution(self.df, combo_value(self.column_combo) or "", key))


class FrequencyDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Frequency Distribution", parent)
        self.column_combo = self.add_combo("Column", all_columns(table), default=first_categorical(table) or table.columns[0])

    def compute(self) -> AnalysisResult:
        return self.finish(descriptive.frequency_table(self.df, combo_value(self.column_combo) or ""))

    def finish(self, result):
        result.source_table = self.table.name
        return result


class GroupSummaryDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Grouped Summary", parent)
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response", numeric, default=numeric[0] if numeric else None)
        self.group_combo = self.add_combo("Group", all_columns(table), default=first_categorical(table) or table.columns[0])
        self.aggregate_combo = self.add_combo("Aggregate", ["mean", "sum", "median", "count"], default="mean")

    def compute(self) -> AnalysisResult:
        return self.finish(
            descriptive.grouped_summary(
                self.df,
                combo_value(self.response_combo) or "",
                combo_value(self.group_combo) or "",
                combo_value(self.aggregate_combo) or "mean",
            )
        )


class TTestDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "t Test", parent)
        numeric = numeric_columns(table)
        has_categorical = first_categorical(table) is not None
        default_mode = "Two sample" if has_categorical else ("Paired" if len(numeric) > 1 else "One sample")
        self.mode_combo = self.add_combo("Test", ["One sample", "Two sample", "Paired"], default=default_mode)
        self.value_combo = self.add_combo("Value / first column", numeric, default=numeric[0] if numeric else None)
        self.group_combo = self.add_combo("Group column (two sample)", all_columns(table), allow_none=True, default=first_categorical(table))
        self.second_combo = self.add_combo("Second column (paired)", all_columns(table), allow_none=True, default=numeric[1] if len(numeric) > 1 else None)
        self.mu_spin = self.add_float("Hypothesized mean", 0.0)
        self.equal_var_check = self.add_bool("Assume equal variances", False)
        self.alternative_combo = self.add_combo("Alternative", ["two-sided", "greater", "less"], default="two-sided")
        self.mode_combo.currentTextChanged.connect(self._sync_mode_controls)
        self._sync_mode_controls()

    def _sync_mode_controls(self, *_args) -> None:
        mode = combo_value(self.mode_combo) or "One sample"
        one_sample = mode == "One sample"
        two_sample = mode == "Two sample"
        paired = mode == "Paired"
        self._form.setRowVisible(self.mu_spin, one_sample)
        self._form.setRowVisible(self.group_combo, two_sample)
        self._form.setRowVisible(self.second_combo, paired)
        self._form.setRowVisible(self.equal_var_check, two_sample)

    def apply_params(self, params: dict | None) -> None:
        super().apply_params(params)
        params = params or {}
        if "mu" in params:
            self.mode_combo.setCurrentText("One sample")
        elif "group" in params:
            self.mode_combo.setCurrentText("Two sample")
        elif "column1" in params or "column2" in params:
            self.mode_combo.setCurrentText("Paired")
        value = params.get("column") or params.get("value") or params.get("column1")
        if value:
            index = self.value_combo.findData(value)
            if index >= 0:
                self.value_combo.setCurrentIndex(index)
        group = params.get("group")
        if group:
            index = self.group_combo.findData(group)
            if index >= 0:
                self.group_combo.setCurrentIndex(index)
        second = params.get("column2")
        if second:
            index = self.second_combo.findData(second)
            if index >= 0:
                self.second_combo.setCurrentIndex(index)
        if "mu" in params:
            self.mu_spin.setValue(float(params["mu"]))
        if params.get("alternative"):
            self.alternative_combo.setCurrentText(str(params["alternative"]))
        if "equal_var" in params:
            self.equal_var_check.setChecked(bool(params["equal_var"]))
        self._sync_mode_controls()

    def compute(self) -> AnalysisResult:
        mode = combo_value(self.mode_combo)
        value = combo_value(self.value_combo) or ""
        alternative = combo_value(self.alternative_combo) or "two-sided"
        if mode == "One sample":
            result = hypothesis.one_sample_t_test(self.df, value, self.mu_spin.value(), alternative)
        elif mode == "Two sample":
            group = combo_value(self.group_combo)
            if not group:
                raise ValueError("Choose a group column for a two-sample test.")
            result = hypothesis.two_sample_t_test(self.df, value, group, self.equal_var_check.isChecked(), alternative)
        elif mode == "Paired":
            second = combo_value(self.second_combo)
            if not second:
                raise ValueError("Choose the second column for a paired test.")
            result = hypothesis.paired_t_test(self.df, value, second, alternative)
        else:
            raise ValueError("Unknown test.")
        return self.finish(result)


class ANOVADialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Analysis of Variance", parent)
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response", numeric, default=numeric[0] if numeric else None)
        self.factor_combo = self.add_combo("Factor", all_columns(table), default=first_categorical(table))
        self.test_combo = self.add_combo("Test", ["One-way ANOVA", "Kruskal-Wallis"], default="One-way ANOVA")
        self.tukey_letters_check = self.add_bool("Tukey HSD grouping letters", True)
        self.alpha_spin = self.add_float("Tukey alpha", 0.05, 0.0001, 0.9999, 4)
        self.test_combo.currentTextChanged.connect(self._sync_test_controls)
        self._sync_test_controls()

    def _sync_test_controls(self, *_args) -> None:
        show_tukey = combo_value(self.test_combo) == "One-way ANOVA"
        self._form.setRowVisible(self.tukey_letters_check, show_tukey)
        self._form.setRowVisible(self.alpha_spin, show_tukey)

    def apply_kind(self, kind: str) -> None:
        if kind == "kruskal":
            self.test_combo.setCurrentText("Kruskal-Wallis")
        elif kind in {"anova", "one_way_anova"}:
            self.test_combo.setCurrentText("One-way ANOVA")
        self._sync_test_controls()

    def compute(self) -> AnalysisResult:
        response = combo_value(self.response_combo) or ""
        factor = combo_value(self.factor_combo) or ""
        if not response or not factor or response == factor:
            raise ValueError("Choose distinct numeric response and categorical factor columns.")
        if combo_value(self.test_combo) == "Kruskal-Wallis":
            result = hypothesis.kruskal_test(self.df, response, factor)
        else:
            result = hypothesis.anova_oneway(
                self.df,
                response,
                factor,
                tukey_letters=self.tukey_letters_check.isChecked(),
                alpha=self.alpha_spin.value(),
            )
        return self.finish(result)


class MannWhitneyDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Mann-Whitney Test", parent)
        numeric = numeric_columns(table)
        self.value_combo = self.add_combo("Value", numeric, default=numeric[0] if numeric else None)
        group_default = first_categorical(table) or (low_cardinality_columns(table)[0] if low_cardinality_columns(table) else None)
        self.group_combo = self.add_combo("Group", all_columns(table), allow_none=True, default=group_default)
        self.alternative_combo = self.add_combo("Alternative", ["two-sided", "greater", "less"], default="two-sided")

    def compute(self) -> AnalysisResult:
        return self.finish(
            hypothesis.mann_whitney_test(
                self.df,
                combo_value(self.value_combo) or "",
                combo_value(self.group_combo) or "",
                combo_value(self.alternative_combo) or "two-sided",
            )
        )


class WilcoxonDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Wilcoxon Signed-Rank Test", parent)
        numeric = numeric_columns(table)
        self.first_combo = self.add_combo("First column", numeric)
        self.second_combo = self.add_combo("Second column", numeric, default=numeric[1] if len(numeric) > 1 else None)
        self.alternative_combo = self.add_combo("Alternative", ["two-sided", "greater", "less"], default="two-sided")

    def compute(self) -> AnalysisResult:
        first = combo_value(self.first_combo) or ""
        second = combo_value(self.second_combo) or ""
        if not first or not second:
            raise ValueError("Choose two numeric columns.")
        if first == second:
            raise ValueError("Choose two different columns for the signed-rank test.")
        return self.finish(
            hypothesis.wilcoxon_test(
                self.df,
                first,
                second,
                combo_value(self.alternative_combo) or "two-sided",
            )
        )

    def apply_params(self, params: dict | None) -> None:
        super().apply_params(params)
        params = params or {}
        for key, widget in (("column1", self.first_combo), ("column2", self.second_combo)):
            value = params.get(key)
            if value is None:
                continue
            index = widget.findData(value)
            if index < 0:
                index = widget.findText(str(value))
            if index >= 0:
                widget.setCurrentIndex(index)


class ChiSquareDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Chi-Square Test", parent)
        categorical = categorical_columns(table)
        self.row_combo = self.add_combo("Row variable", all_columns(table), default=categorical[0] if categorical else None)
        self.column_combo = self.add_combo("Column variable", all_columns(table), default=categorical[1] if len(categorical) > 1 else None)
        if len(categorical) < 2:
            self.column_combo.setCurrentIndex(-1)

    def compute(self) -> AnalysisResult:
        column = combo_value(self.column_combo)
        if not column:
            raise ValueError("Choose a second (column) variable.")
        return self.finish(
            hypothesis.chi_square_test(
                self.df,
                combo_value(self.row_combo) or "",
                column,
            )
        )


class ProportionDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Proportion Test", parent)
        self.column_combo = self.add_combo("Column", all_columns(table), default=first_categorical(table) or table.columns[0])
        self.success_edit = self.add_text("Success value", "")
        self.null_spin = self.add_float("Null proportion", 0.5, 0.0001, 0.9999, 4)
        self.group_combo = self.add_combo("Group (optional)", all_columns(table), allow_none=True)

    def compute(self) -> AnalysisResult:
        success = text_value(self.success_edit)
        if not success:
            raise ValueError("Enter the success value.")
        return self.finish(
            hypothesis.proportion_test(
                self.df,
                combo_value(self.column_combo) or "",
                success,
                self.null_spin.value(),
                combo_value(self.group_combo),
            )
        )

    def apply_params(self, params: dict | None) -> None:
        super().apply_params(params)
        value = (params or {}).get("null_proportion")
        if value is not None:
            self.null_spin.setValue(float(value))


class NormalityDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Normality Test", parent)
        self.column_combo = self.add_combo("Column", numeric_columns(table))

    def compute(self) -> AnalysisResult:
        return self.finish(hypothesis.normality_test(self.df, combo_value(self.column_combo) or ""))


class LeveneDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Homogeneity of Variance (Levene)", parent)
        numeric = numeric_columns(table)
        factor = first_categorical(table, exclude=numeric)
        self.response_combo = self.add_combo("Response", numeric, default=numeric[0] if numeric else None)
        self.factor_combo = self.add_combo("Factor", all_columns(table), default=factor)

    def apply_params(self, params: dict | None) -> None:
        super().apply_params(params)
        params = params or {}
        for key, widget in (("response", self.response_combo), ("factor", self.factor_combo)):
            value = params.get(key)
            if value:
                index = widget.findData(value)
                if index >= 0:
                    widget.setCurrentIndex(index)

    def compute(self) -> AnalysisResult:
        return self.finish(
            hypothesis.levene_test(
                self.df,
                combo_value(self.response_combo) or "",
                combo_value(self.factor_combo) or "",
            )
        )


class CorrelationDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Correlation", parent)
        numeric = numeric_columns(table)
        self.columns = self.add_multi("Variables", numeric, numeric[: min(4, len(numeric))])
        self.method_combo = self.add_combo("Method", ["pearson", "spearman", "kendall"], default="pearson")
        self.covariance_check = self.add_bool("Also show covariance matrix", False)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        if params.get("covariance") is not None:
            self.covariance_check.setChecked(bool(params.pop("covariance")))
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        result = correlation.correlation_matrix(
            self.df,
            self.columns.checked_items(),
            combo_value(self.method_combo) or "pearson",
            covariance=self.covariance_check.isChecked(),
        )
        return self.finish(result)


class CovarianceDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Covariance", parent)
        numeric = numeric_columns(table)
        self.columns = self.add_multi("Variables", numeric, numeric[: min(4, len(numeric))])

    def compute(self) -> AnalysisResult:
        return self.finish(correlation.covariance_matrix(self.df, self.columns.checked_items()))


class RegressionDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Multi Linear", parent)
        self.type_combo = self.add_combo(
            "Model",
            REGRESSION_MODELS,
            default="Linear",
        )
        numeric = numeric_columns(table)
        default_response = numeric[-1] if numeric else (table.columns[-1] if table.columns else None)
        self.response_combo = self.add_combo("Response", all_columns(table), default=default_response)
        predictors_default = [c for c in numeric if c != default_response][:3]
        if not predictors_default:
            predictors_default = [c for c in all_columns(table) if c != default_response][:3]
        self.predictors = self.add_multi("Predictors", all_columns(table), predictors_default)
        self.interactions_check = self.add_bool("Include two-way interactions", False)
        self.add_page("Advanced")
        self.robust_check = self.add_bool("Robust standard errors (HC3, linear only)", False)
        self.degree_spin = self.add_int("Polynomial degree", 2, 1, 8)
        self.family_combo = self.add_combo("GLM family", ["gaussian", "binomial", "poisson", "gamma", "inverse_gaussian", "negative_binomial"], default="gaussian")
        self.link_combo = self.add_combo("GLM link", ["default", "identity", "log", "logit", "probit", "inverse", "sqrt", "cloglog"], default="default")
        self.correlation_combo = self.add_combo("GEE correlation", ["exchangeable", "independence", "ar", "stationary"], default="exchangeable")
        self.gee_compare_check = self.add_bool("Compare GEE correlation structures", False)
        self.test_size_spin = self.add_float("Holdout fraction", 0.0, 0.0, 0.5, 2)
        self.weight_combo = self.add_combo("Weight column (linear)", all_columns(table), allow_none=True)
        self.group_combo = self.add_combo("Mixed model group", all_columns(table), allow_none=True, default=preferred_categorical(table))
        self.random_slope_combo = self.add_combo("Random slope (optional)", all_columns(table), allow_none=True)
        self.threshold_spin = self.add_float("Stepwise p threshold", 0.05, 0.0001, 0.9999, 4)

    def apply_kind(self, kind: str) -> None:
        label = {
            "linear_regression": "Linear",
            "regression": "Linear",
            "logistic_regression": "Logistic",
            "glm": "GLM",
            "polynomial_regression": "Polynomial",
            "mixed_model": "Mixed",
            "gee": "GEE",
            "stepwise_regression": "Stepwise",
            "poisson_regression": "GLM",
            "negative_binomial_regression": "GLM",
        }.get(kind)
        if label:
            self.type_combo.setCurrentText(label)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        if params.get("compare_structures") is not None:
            params.setdefault("gee_compare", params["compare_structures"])
        predictor = params.pop("predictor", None)
        if predictor:
            self.predictors.check_all(False)
            for index in range(self.predictors.count()):
                item = self.predictors.item(index)
                if item.text() == str(predictor):
                    item.setCheckState(Qt.CheckState.Checked)
                    break
        super().apply_params(params)

    def _request(self):
        model_type = combo_value(self.type_combo)
        response = combo_value(self.response_combo) or ""
        predictors = [p for p in self.predictors.checked_items() if p != response]
        if not predictors:
            raise ValueError("Choose at least one predictor.")
        return {
            "df": self.df,
            "model_type": model_type,
            "response": response,
            "predictors": predictors,
            "interactions": self.interactions_check.isChecked(),
            "robust": self.robust_check.isChecked(),
            "weight": combo_value(self.weight_combo),
            "test_size": self.test_size_spin.value(),
            "link": combo_value(self.link_combo),
            "family": combo_value(self.family_combo) or "gaussian",
            "degree": self.degree_spin.value(),
            "group": combo_value(self.group_combo),
            "random_slope": combo_value(self.random_slope_combo),
            "correlation": combo_value(self.correlation_combo) or "exchangeable",
            "compare_structures": self.gee_compare_check.isChecked(),
            "threshold": self.threshold_spin.value(),
        }

    @staticmethod
    def _run_request(values):
        df = values["df"]
        model_type = values["model_type"]
        response = values["response"]
        predictors = values["predictors"]
        if model_type == "Linear":
            return regression.linear_regression(df, response, predictors, values["interactions"], values["robust"], values["weight"], values["test_size"])
        if model_type == "Logistic":
            return regression.logistic_regression(df, response, predictors, values["interactions"])
        if model_type == "GLM":
            link = values["link"]
            return regression.glm_regression(df, response, predictors, values["family"], values["interactions"], None if link == "default" else link, values["test_size"])
        if model_type == "Polynomial":
            if len(predictors) != 1:
                raise ValueError("Polynomial regression uses exactly one predictor.")
            return regression.polynomial_regression(df, response, predictors[0], values["degree"])
        if model_type == "Mixed":
            group = values["group"]
            if not group:
                raise ValueError("Choose a group column for a mixed model.")
            return regression.mixed_model(df, response, predictors, group, values["random_slope"])
        if model_type == "GEE":
            group = values["group"]
            if not group:
                raise ValueError("Choose a group column for GEE.")
            return regression.gee_regression(df, response, predictors, group, values["correlation"], values["family"], values["compare_structures"])
        if model_type == "Stepwise":
            return regression.stepwise_regression(df, response, predictors, "pvalue", values["threshold"])
        raise ValueError("Unknown regression model.")

    def make_job(self):
        values = self._request()
        return lambda token, progress: self._run_request(values)

    def compute(self) -> AnalysisResult:
        return self.finish(self._run_request(self._request()))


class RegressionProfilerDialog(RegressionDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, parent)
        self.setWindowTitle("Prediction Profiler")
        self.add_page("Profiler")
        self.points_spin = self.add_int("Grid points", 9, 3, 51)

    def apply_kind(self, kind: str) -> None:
        if kind == "regression_prediction_profiler":
            return
        super().apply_kind(kind)

    def apply_params(self, params: dict | None = None) -> None:
        model_type = (params or {}).get("model_type")
        if model_type:
            self.type_combo.setCurrentText(str(model_type))
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        fit_result = super().compute()
        fitted = fit_result.models.get("regression")
        if not isinstance(fitted, regression.FittedRegression):
            raise ValueError("The fitted regression model is not available for profiling.")
        params = dict(fit_result.params)
        params["model_type"] = combo_value(self.type_combo) or "Linear"
        params["predictors"] = list(fitted.predictors)
        params["points"] = self.points_spin.value()
        return self.finish(regression.profile_result(fitted, self.points_spin.value(), params))


class RegressionMultiResponseDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Multi-Response Optimization", parent)
        self.type_combo = self.add_combo("Model", REGRESSION_MODELS, default="Linear")
        numeric = numeric_columns(table)
        responses_default = numeric[: min(2, len(numeric))]
        self.responses = self.add_multi("Responses", numeric, responses_default)
        self.responses.setMaximumHeight(110)
        predictors_default = [column for column in numeric if column not in responses_default][:3]
        if not predictors_default:
            predictors_default = [
                column for column in all_columns(table) if column not in responses_default
            ][:3]
        self.predictors = self.add_multi("Predictors", all_columns(table), predictors_default)
        self.interactions_check = self.add_bool("Include two-way interactions", False)

        self.add_page("Goals")
        self.add_label(
            "Set a desirability goal for each response. Lower and upper bounds default to the "
            "observed response range."
        )
        self.goals_table = QTableWidget(0, 7)
        self.goals_table.setHorizontalHeaderLabels(
            ["Response", "Goal", "Lower", "Upper", "Target", "Weight", "Importance"]
        )
        self.goals_table.horizontalHeader().setStretchLastSection(True)
        self.goals_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.goals_table.setMaximumHeight(190)
        self.add_row("Response goals", self.goals_table)

        self.add_page("Advanced")
        self.robust_check = self.add_bool("Robust standard errors (HC3, linear only)", False)
        self.degree_spin = self.add_int("Polynomial degree", 2, 1, 8)
        self.family_combo = self.add_combo(
            "GLM family",
            ["gaussian", "binomial", "poisson", "gamma", "inverse_gaussian", "negative_binomial"],
            default="gaussian",
        )
        self.link_combo = self.add_combo(
            "GLM link",
            ["default", "identity", "log", "logit", "probit", "inverse", "sqrt", "cloglog"],
            default="default",
        )
        self.correlation_combo = self.add_combo(
            "GEE correlation", ["exchangeable", "independence", "ar", "stationary"], default="exchangeable"
        )
        self.gee_compare_check = self.add_bool("Compare GEE correlation structures", False)
        self.test_size_spin = self.add_float("Holdout fraction", 0.0, 0.0, 0.5, 2)
        self.weight_combo = self.add_combo("Weight column (linear)", all_columns(table), allow_none=True)
        self.group_combo = self.add_combo(
            "Mixed / GEE group", all_columns(table), allow_none=True, default=preferred_categorical(table)
        )
        self.random_slope_combo = self.add_combo("Random slope (optional)", all_columns(table), allow_none=True)
        self.threshold_spin = self.add_float("Stepwise p threshold", 0.05, 0.0001, 0.9999, 4)

        self.add_page("Optimization")
        self.starts_spin = self.add_int("Optimization starts", 20, 1, 500)
        self.seed_spin = self.add_int("Random seed", 42, 0, 2_000_000_000)
        self.max_categories_spin = self.add_int("Max categorical combinations", 256, 1, 100_000)

        self._refreshing_goals = False
        self.responses.itemChanged.connect(self._refresh_goal_rows)
        self._refresh_goal_rows()

    def _default_goal(self, response: str) -> dict[str, str]:
        values = pd.to_numeric(self.df[response], errors="coerce").dropna()
        if values.empty:
            low = high = target = ""
        else:
            low_value = float(values.min())
            high_value = float(values.max())
            low = f"{low_value:.6g}"
            high = f"{high_value:.6g}"
            target = f"{(low_value + high_value) / 2:.6g}"
        return {
            "goal": "Maximize",
            "low": low,
            "upper": high,
            "target": target,
            "weight": "1",
            "importance": "1",
        }

    def _goal_row_values(self) -> dict[str, list[str]]:
        previous: dict[str, list[str]] = {}
        for row in range(self.goals_table.rowCount()):
            response_item = self.goals_table.item(row, 0)
            if response_item is None:
                continue
            values = []
            for column in range(1, self.goals_table.columnCount()):
                item = self.goals_table.item(row, column)
                values.append("" if item is None else item.text())
            previous[response_item.text()] = values
        return previous

    def _refresh_goal_rows(self) -> None:
        if self._refreshing_goals:
            return
        self._refreshing_goals = True
        try:
            previous = self._goal_row_values()
            selected = self.responses.checked_items()
            self.goals_table.setRowCount(len(selected))
            for row, response in enumerate(selected):
                values = previous.get(response)
                if values is None:
                    defaults = self._default_goal(response)
                    values = [
                        defaults["goal"],
                        defaults["low"],
                        defaults["upper"],
                        defaults["target"],
                        defaults["weight"],
                        defaults["importance"],
                    ]
                response_item = QTableWidgetItem(response)
                response_item.setFlags(response_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.goals_table.setItem(row, 0, response_item)
                for column, value in enumerate(values, start=1):
                    self.goals_table.setItem(row, column, QTableWidgetItem(str(value)))
        finally:
            self._refreshing_goals = False

    @staticmethod
    def _goal_float(text: str) -> float | None:
        text = text.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid goal value: {text!r}") from exc

    def _goals_from_table(self) -> dict[str, dict]:
        goals: dict[str, dict] = {}
        for row in range(self.goals_table.rowCount()):
            response_item = self.goals_table.item(row, 0)
            if response_item is None:
                continue
            cells = [
                self.goals_table.item(row, column)
                for column in range(1, self.goals_table.columnCount())
            ]
            texts = [cell.text() if cell is not None else "" for cell in cells]
            goals[response_item.text()] = {
                "goal": texts[0],
                "low": self._goal_float(texts[1]),
                "high": self._goal_float(texts[2]),
                "target": self._goal_float(texts[3]),
                "weight": self._goal_float(texts[4]),
                "importance": self._goal_float(texts[5]),
            }
        return goals

    def _apply_goals(self, goals: dict[str, dict]) -> None:
        self._refresh_goal_rows()
        for row in range(self.goals_table.rowCount()):
            response_item = self.goals_table.item(row, 0)
            if response_item is None:
                continue
            values = goals.get(response_item.text())
            if not values:
                continue
            raw = [
                str(values.get("goal", "none")).title(),
                "" if values.get("low") is None else f"{float(values['low']):.6g}",
                "" if values.get("high") is None else f"{float(values['high']):.6g}",
                "" if values.get("target") is None else f"{float(values['target']):.6g}",
                "" if values.get("weight") is None else f"{float(values['weight']):.6g}",
                "" if values.get("importance") is None else f"{float(values['importance']):.6g}",
            ]
            for column, value in enumerate(raw, start=1):
                self.goals_table.setItem(row, column, QTableWidgetItem(value))

    def apply_kind(self, kind: str) -> None:
        if kind == "regression_multi_response_optimization":
            return

    def apply_params(self, params: dict | None = None) -> None:
        params = dict(params or {})
        model_type = params.get("model_type")
        if params.get("max_categorical_combinations") is not None:
            params.setdefault("max_categories", params["max_categorical_combinations"])
        if params.get("compare_structures") is not None:
            params.setdefault("gee_compare", params["compare_structures"])
        if model_type:
            self.type_combo.setCurrentText(str(model_type))
        super().apply_params(params)
        responses = params.get("responses")
        if responses:
            self.responses.set_checked(responses)
        self._apply_goals(params.get("goals") or {})

    def make_job(self):
        model_type = combo_value(self.type_combo) or "Linear"
        responses = self.responses.checked_items()
        predictors = [item for item in self.predictors.checked_items() if item not in responses]
        if not responses:
            raise ValueError("Choose at least one response.")
        if not predictors:
            raise ValueError("Choose at least one predictor.")
        link = combo_value(self.link_combo)
        values = {
            "df": self.df,
            "responses": responses,
            "predictors": predictors,
            "model_type": model_type,
            "goals": self._goals_from_table(),
            "starts": self.starts_spin.value(),
            "seed": self.seed_spin.value(),
            "interactions": self.interactions_check.isChecked(),
            "robust": self.robust_check.isChecked(),
            "weight": combo_value(self.weight_combo),
            "test_size": self.test_size_spin.value(),
            "degree": self.degree_spin.value(),
            "family": combo_value(self.family_combo) or "gaussian",
            "link": None if link == "default" else link,
            "group": combo_value(self.group_combo),
            "random_slope": combo_value(self.random_slope_combo),
            "correlation": combo_value(self.correlation_combo) or "exchangeable",
            "compare_structures": self.gee_compare_check.isChecked(),
            "criterion": "auto",
            "threshold": self.threshold_spin.value(),
            "max_categorical_combinations": self.max_categories_spin.value(),
        }
        return lambda token, progress: regression.multi_response_optimize(
            values["df"],
            values["responses"],
            values["predictors"],
            values["model_type"],
            values["goals"],
            values["starts"],
            values["seed"],
            values["interactions"],
            values["robust"],
            values["weight"],
            values["test_size"],
            values["degree"],
            values["family"],
            values["link"],
            values["group"],
            values["random_slope"],
            values["correlation"],
            values["compare_structures"],
            values["criterion"],
            values["threshold"],
            values["max_categorical_combinations"],
        )

    def compute(self) -> AnalysisResult:
        model_type = combo_value(self.type_combo) or "Linear"
        responses = self.responses.checked_items()
        predictors = [item for item in self.predictors.checked_items() if item not in responses]
        if not responses:
            raise ValueError("Choose at least one response.")
        if not predictors:
            raise ValueError("Choose at least one predictor.")
        link = combo_value(self.link_combo)
        result = regression.multi_response_optimize(
            self.df,
            responses,
            predictors,
            model_type,
            self._goals_from_table(),
            self.starts_spin.value(),
            self.seed_spin.value(),
            self.interactions_check.isChecked(),
            self.robust_check.isChecked(),
            combo_value(self.weight_combo),
            self.test_size_spin.value(),
            self.degree_spin.value(),
            combo_value(self.family_combo) or "gaussian",
            None if link == "default" else link,
            combo_value(self.group_combo),
            combo_value(self.random_slope_combo),
            combo_value(self.correlation_combo) or "exchangeable",
            self.gee_compare_check.isChecked(),
            "pvalue",
            self.threshold_spin.value(),
            self.max_categories_spin.value(),
        )
        return self.finish(result)


class MultivariateDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Multivariate Analysis", parent)
        self.type_combo = self.add_combo(
            "Analysis",
            ["PCA", "K-Means", "Hierarchical Clustering", "Discriminant Analysis", "Factor Analysis", "MANOVA", "Canonical Correlation"],
            default="PCA",
        )
        numeric = numeric_columns(table)
        self.columns = self.add_multi("Numeric variables", numeric, numeric[: min(5, len(numeric))])
        self.class_combo = self.add_combo("Class / factor (discriminant, MANOVA)", all_columns(table), allow_none=True, default=low_cardinality_columns(table)[0] if low_cardinality_columns(table) else first_categorical(table))
        self.components_spin = self.add_int("PCA components", 2, 1, 30)
        self.factors_spin = self.add_int("Factor count", 2, 1, 20)
        self.clusters_spin = self.add_int("Clusters", 3, 1, 50)
        self.linkage_combo = self.add_combo("Linkage", ["ward", "complete", "average", "single"], default="ward")
        self.standardize_check = self.add_bool("Standardize variables", True)
        self.discriminant_method_combo = self.add_combo("Discriminant method", ["LDA", "QDA"], default="LDA")
        self.cv_check = self.add_bool("Cross-validate discriminant model", True)
        self.second_columns = self.add_multi("Canonical Y variables", numeric, numeric[-min(2, len(numeric)):])
        self.type_combo.currentTextChanged.connect(self._update_model_controls)
        self._update_model_controls()

    def _set_visible(self, widget, visible: bool) -> None:
        self._form.setRowVisible(widget, visible)

    def _update_model_controls(self, *_args) -> None:
        kind = combo_value(self.type_combo) or "PCA"
        visible = {
            "PCA": {"columns", "components_spin", "standardize_check"},
            "K-Means": {"columns", "clusters_spin", "standardize_check"},
            "Hierarchical Clustering": {"columns", "clusters_spin", "linkage_combo"},
            "Discriminant Analysis": {"columns", "class_combo", "discriminant_method_combo", "cv_check"},
            "Factor Analysis": {"columns", "factors_spin"},
            "MANOVA": {"columns", "class_combo"},
            "Canonical Correlation": {"columns", "second_columns"},
        }.get(kind, set())
        widgets = {
            "columns": self.columns,
            "class_combo": self.class_combo,
            "components_spin": self.components_spin,
            "factors_spin": self.factors_spin,
            "clusters_spin": self.clusters_spin,
            "linkage_combo": self.linkage_combo,
            "standardize_check": self.standardize_check,
            "discriminant_method_combo": self.discriminant_method_combo,
            "cv_check": self.cv_check,
            "second_columns": self.second_columns,
        }
        for name, widget in widgets.items():
            self._set_visible(widget, name in visible)

    def apply_kind(self, kind: str) -> None:
        label = {
            "pca": "PCA",
            "kmeans": "K-Means",
            "hierarchical_clustering": "Hierarchical Clustering",
            "discriminant": "Discriminant Analysis",
            "factor_analysis": "Factor Analysis",
            "manova": "MANOVA",
            "canonical_correlation": "Canonical Correlation",
        }.get(kind)
        if label:
            self.type_combo.setCurrentText(label)

    @staticmethod
    def _set_checked(widget, values) -> None:
        if values is None:
            return
        wanted = {str(value) for value in values}
        for index in range(widget.count()):
            item = widget.item(index)
            item.setCheckState(Qt.CheckState.Checked if item.text() in wanted else Qt.CheckState.Unchecked)

    def apply_params(self, params: dict | None) -> None:
        super().apply_params(params)
        params = params or {}
        if params.get("n_components") is not None:
            self.components_spin.setValue(int(params["n_components"]))
        if params.get("n_clusters") is not None:
            self.clusters_spin.setValue(int(params["n_clusters"]))
        if params.get("n_factors") is not None:
            self.factors_spin.setValue(int(params["n_factors"]))
        if params.get("linkage_method") is not None:
            self.linkage_combo.setCurrentText(str(params["linkage_method"]))
        if params.get("method") is not None:
            index = self.discriminant_method_combo.findText(str(params["method"]).upper())
            if index >= 0:
                self.discriminant_method_combo.setCurrentIndex(index)
        if params.get("cross_validate") is not None:
            self.cv_check.setChecked(bool(params["cross_validate"]))
        response = params.get("response") or params.get("factor")
        if response is not None:
            index = self.class_combo.findData(response)
            if index >= 0:
                self.class_combo.setCurrentIndex(index)
        if params.get("predictors") is not None:
            self._set_checked(self.columns, params["predictors"])
        if params.get("responses") is not None:
            self._set_checked(self.columns, params["responses"])
        if params.get("x_columns") is not None or params.get("y_columns") is not None:
            x_columns = list(params.get("x_columns") or [])
            y_columns = list(params.get("y_columns") or [])
            self._set_checked(self.columns, x_columns + y_columns)
            self._set_checked(self.second_columns, y_columns)
        self._update_model_controls()

    def _request(self):
        return {
            "df": self.df,
            "kind": combo_value(self.type_combo),
            "columns": self.columns.checked_items(),
            "components": self.components_spin.value(),
            "standardize": self.standardize_check.isChecked(),
            "clusters": self.clusters_spin.value(),
            "linkage": combo_value(self.linkage_combo) or "ward",
            "class_column": combo_value(self.class_combo),
            "method": (combo_value(self.discriminant_method_combo) or "LDA").lower(),
            "cv": self.cv_check.isChecked(),
            "factors": self.factors_spin.value(),
            "second": self.second_columns.checked_items(),
        }

    @staticmethod
    def _run_request(values):
        df = values["df"]
        kind = values["kind"]
        columns = values["columns"]
        if not columns:
            raise ValueError("Choose at least one variable.")
        if kind == "PCA":
            return multivariate.pca(df, columns, values["components"], values["standardize"])
        if kind == "K-Means":
            return multivariate.kmeans_clustering(df, columns, values["clusters"], values["standardize"])
        if kind == "Hierarchical Clustering":
            return multivariate.hierarchical_clustering(df, columns, values["clusters"], values["linkage"])
        if kind == "Discriminant Analysis":
            class_column = values["class_column"]
            if not class_column:
                raise ValueError("Choose a class column.")
            return multivariate.discriminant_analysis(df, class_column, [c for c in columns if c != class_column], values["method"], values["cv"])
        if kind == "Factor Analysis":
            return multivariate.factor_analysis(df, columns, values["factors"])
        if kind == "MANOVA":
            class_column = values["class_column"]
            if not class_column:
                raise ValueError("Choose a factor column.")
            return multivariate.manova(df, [c for c in columns if c != class_column], class_column)
        if kind == "Canonical Correlation":
            second = values["second"]
            predictors = [c for c in columns if c not in second]
            if not second:
                raise ValueError("Choose at least one canonical Y variable.")
            if not predictors:
                raise ValueError("Choose at least one X variable that is not also a Y variable.")
            return multivariate.canonical_correlation(df, predictors, second)
        raise ValueError("Unknown analysis.")

    def make_job(self):
        values = self._request()
        return lambda token, progress: self._run_request(values)

    def compute(self) -> AnalysisResult:
        return self.finish(self._run_request(self._request()))


class _FixedMultivariateDialog(MultivariateDialog):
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


class PCADialog(_FixedMultivariateDialog):
    MODEL = "PCA"
    TITLE = "Principal Component Analysis"


class KMeansDialog(_FixedMultivariateDialog):
    MODEL = "K-Means"
    TITLE = "K-Means Clustering"


class HierarchicalClusteringDialog(_FixedMultivariateDialog):
    MODEL = "Hierarchical Clustering"
    TITLE = "Hierarchical Clustering"


class DiscriminantAnalysisDialog(_FixedMultivariateDialog):
    MODEL = "Discriminant Analysis"
    TITLE = "Discriminant Analysis"


class FactorAnalysisDialog(_FixedMultivariateDialog):
    MODEL = "Factor Analysis"
    TITLE = "Factor Analysis"


class MANOVADialog(_FixedMultivariateDialog):
    MODEL = "MANOVA"
    TITLE = "MANOVA"


class CanonicalCorrelationDialog(_FixedMultivariateDialog):
    MODEL = "Canonical Correlation"
    TITLE = "Canonical Correlation"


class TimeSeriesDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Time Series", parent)
        self.type_combo = self.add_combo(
            "Analysis",
            [
                "Summary",
                "ACF / PACF",
                "Stationarity",
                "Seasonal Decomposition",
                "STL Decomposition",
                "ARIMA",
                "Exponential Smoothing",
                "Forecast",
            ],
            default="Summary",
        )
        self.column_combo = self.add_combo("Series column", numeric_columns(table))
        self.period_spin = self.add_int("Period", 12, 0, 1000)
        self.model_combo = self.add_combo("Decomposition model", ["additive", "multiplicative"], default="additive")
        self.lags_spin = self.add_int("ACF lags", 20, 1, 500)
        self.add_page("ARIMA / Smoothing")
        self.p_spin = self.add_int("AR order p", 1, 0, 10)
        self.d_spin = self.add_int("Difference order d", 1, 0, 3)
        self.q_spin = self.add_int("MA order q", 0, 0, 10)
        self.seasonal_p_spin = self.add_int("Seasonal P", 0, 0, 5)
        self.seasonal_d_spin = self.add_int("Seasonal D", 0, 0, 2)
        self.seasonal_q_spin = self.add_int("Seasonal Q", 0, 0, 5)
        self.seasonal_period_spin = self.add_int("Seasonal period (SARIMA)", 0, 0, 365)
        self.steps_spin = self.add_int("Forecast / horizon periods", 12, 1, 1000)
        self.trend_combo = self.add_combo("Smoothing trend", ["add", "mul", "none"], default="add")
        self.seasonal_combo = self.add_combo("Smoothing seasonality", ["none", "add", "mul"], default="none")
        self.forecast_method_combo = self.add_combo(
            "Forecast method",
            ["Auto (ETS)", "ARIMA", "STL", "Seasonal naive", "Naive", "Mean", "Drift"],
            default="Auto (ETS)",
        )
        self.add_page("Forecast / Interventions")
        self.term_combo = self.add_combo("ARIMA term", ["none", "constant", "trend", "constant+trend"], default="none")
        self.backtest_spin = self.add_int("Backtest windows", 0, 0, 50)
        self.pulse_edit = self.add_text("Pulse interventions (indices)", "")
        self.step_edit = self.add_text("Step interventions (indices)", "")
        self.robust_check = self.add_bool("Robust STL", False)
        self.stl_seasonal_spin = self.add_int("STL seasonal smoother", 7, 3, 101)

    def _seasonal(self):
        if self.seasonal_period_spin.value() > 0:
            return (self.seasonal_p_spin.value(), self.seasonal_d_spin.value(), self.seasonal_q_spin.value(), self.seasonal_period_spin.value())
        return None

    def apply_kind(self, kind: str) -> None:
        label = {
            "ts_summary": "Summary",
            "acf_pacf": "ACF / PACF",
            "stationarity": "Stationarity",
            "decomposition": "Seasonal Decomposition",
            "stl": "STL Decomposition",
            "arima": "ARIMA",
            "exponential_smoothing": "Exponential Smoothing",
            "forecast": "Forecast",
        }.get(kind)
        if label:
            self.type_combo.setCurrentText(label)

    def apply_params(self, params: dict | None) -> None:
        super().apply_params(params)
        params = params or {}
        seasonal = params.get("seasonal")
        if isinstance(seasonal, int) and not isinstance(seasonal, bool):
            self.stl_seasonal_spin.setValue(int(seasonal))
        order = params.get("order")
        if order and len(order) >= 3:
            self.p_spin.setValue(int(order[0]))
            self.d_spin.setValue(int(order[1]))
            self.q_spin.setValue(int(order[2]))
        seasonal_order = params.get("seasonal_order")
        if seasonal_order and len(seasonal_order) >= 4:
            self.seasonal_p_spin.setValue(int(seasonal_order[0]))
            self.seasonal_d_spin.setValue(int(seasonal_order[1]))
            self.seasonal_q_spin.setValue(int(seasonal_order[2]))
            self.seasonal_period_spin.setValue(int(seasonal_order[3]))
        method = params.get("method")
        if method:
            label = {
                "auto": "Auto (ETS)",
                "arima": "ARIMA",
                "manual": "Manual ARIMA",
                "stl": "STL",
                "snaive": "Seasonal naive",
                "naive": "Naive",
                "mean": "Mean",
                "drift": "Drift",
            }.get(method)
            if label:
                self.forecast_method_combo.setCurrentText(label)
        manual_term = params.get("manual_term")
        if manual_term:
            label = {"none": "none", "c": "constant", "t": "trend", "ct": "constant+trend"}.get(manual_term)
            if label:
                self.term_combo.setCurrentText(label)
        if params.get("backtest") is not None:
            self.backtest_spin.setValue(int(params["backtest"]))
        if params.get("horizon") is not None:
            self.steps_spin.setValue(int(params["horizon"]))
        if params.get("steps") is not None:
            self.steps_spin.setValue(int(params["steps"]))
        if params.get("pulse") is not None:
            self.pulse_edit.setText(", ".join(str(value) for value in params["pulse"]))
        if params.get("step") is not None:
            self.step_edit.setText(", ".join(str(value) for value in params["step"]))
        if params.get("robust") is not None:
            self.robust_check.setChecked(bool(params["robust"]))

    def _request(self):
        return {
            "df": self.df,
            "kind": combo_value(self.type_combo),
            "column": combo_value(self.column_combo) or "",
            "period": self.period_spin.value(),
            "model": combo_value(self.model_combo) or "additive",
            "lags": self.lags_spin.value(),
            "stl_seasonal": self.stl_seasonal_spin.value(),
            "robust": self.robust_check.isChecked(),
            "order": (self.p_spin.value(), self.d_spin.value(), self.q_spin.value()),
            "seasonal_order": self._seasonal(),
            "steps": self.steps_spin.value(),
            "trend": combo_value(self.trend_combo),
            "seasonal": combo_value(self.seasonal_combo),
            "forecast_method": combo_value(self.forecast_method_combo) or "Auto (ETS)",
            "term": combo_value(self.term_combo) or "none",
            "backtest": self.backtest_spin.value(),
            "pulse": text_value(self.pulse_edit),
            "step": text_value(self.step_edit),
        }

    @staticmethod
    def _run_request(values):
        kind = values["kind"]
        column = values["column"]
        df = values["df"]
        if kind == "Summary":
            return timeseries.time_series_summary(df, column, values["period"] or None)
        if kind == "ACF / PACF":
            return timeseries.acf_pacf(df, column, values["lags"])
        if kind == "Stationarity":
            return timeseries.stationarity_tests(df, column)
        if kind == "Seasonal Decomposition":
            return timeseries.decomposition(df, column, max(2, values["period"]), values["model"])
        if kind == "STL Decomposition":
            return timeseries.stl_decomposition(df, column, max(2, values["period"]), values["stl_seasonal"], values["robust"])
        if kind == "ARIMA":
            return timeseries.arima_forecast(df, column, values["order"], values["seasonal_order"], values["steps"])
        if kind == "Exponential Smoothing":
            trend = values["trend"]
            seasonal = values["seasonal"]
            return timeseries.exponential_smoothing(
                df,
                column,
                None if trend == "none" else trend,
                None if seasonal == "none" else seasonal,
                values["period"] if seasonal != "none" else None,
                values["steps"],
            )
        method = {
            "Auto (ETS)": "auto",
            "ARIMA": "arima",
            "STL": "stl",
            "Seasonal naive": "snaive",
            "Naive": "naive",
            "Mean": "mean",
            "Drift": "drift",
        }.get(values["forecast_method"], "auto")
        term = {"none": "none", "constant": "c", "trend": "t", "constant+trend": "ct"}.get(values["term"], "none")
        from statstudio.ui.dialogs.extended_dialogs import _parse_int_list

        return timeseries.forecast(
            df,
            column,
            method=method,
            period=values["period"] or None,
            horizon=values["steps"],
            order=values["order"],
            seasonal_order=values["seasonal_order"],
            manual_term=term,
            backtest=values["backtest"],
            pulse=_parse_int_list(values["pulse"]),
            step=_parse_int_list(values["step"]),
            robust=values["robust"],
        )

    def make_job(self):
        values = self._request()
        return lambda token, progress: self._run_request(values)

    def compute(self) -> AnalysisResult:
        return self.finish(self._run_request(self._request()))


class SurvivalDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Survival Analysis", parent)
        self.type_combo = self.add_combo(
            "Analysis",
            ["Kaplan-Meier", "Cox Regression", "Log-Rank", "Competing Risks", "Weibull / AFT", "Interval-Censored Weibull"],
            default="Kaplan-Meier",
        )
        numeric = numeric_columns(table)
        binaries = binary_columns(table)
        self.time_combo = self.add_combo("Time column", numeric, default=numeric[0] if numeric else None)
        self.upper_combo = self.add_combo("Upper time (interval-censored)", numeric, allow_none=True, default=numeric[1] if len(numeric) > 1 else None)
        self.event_combo = self.add_combo("Event / censor column", all_columns(table), allow_none=True, default=binaries[0] if binaries else None)
        if not binaries:
            self.event_combo.setCurrentIndex(0)
        self.event_value_edit = self.add_text("Event value (blank = auto)", "")
        self.competing_value_edit = self.add_text("Competing event value (competing risks)", "2")
        self.group_combo = self.add_combo("Group (optional)", all_columns(table), allow_none=True, default=first_categorical(table, exclude=binaries[:1]))
        self.dist_combo = self.add_combo("AFT distribution", ["Weibull", "Exponential", "Lognormal", "Loglogistic"], default="Weibull")
        self.predictors = self.add_multi("Predictors / covariates", all_columns(table), [])
        self.predictors.setMaximumHeight(110)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        distribution = params.pop("distribution", None)
        if distribution:
            self.dist_combo.setCurrentText(str(distribution).title())
        lower = params.pop("lower", None)
        upper = params.pop("upper", None)
        if lower:
            index = self.time_combo.findData(lower)
            if index < 0:
                index = self.time_combo.findText(str(lower))
            if index >= 0:
                self.time_combo.setCurrentIndex(index)
        super().apply_params(params)
        if upper:
            index = self.upper_combo.findData(upper)
            if index < 0:
                index = self.upper_combo.findText(str(upper))
            if index >= 0:
                self.upper_combo.setCurrentIndex(index)

    def apply_kind(self, kind: str) -> None:
        label = {
            "kaplan_meier": "Kaplan-Meier",
            "cox": "Cox Regression",
            "cox_regression": "Cox Regression",
            "logrank": "Log-Rank",
            "competing_risk": "Competing Risks",
            "cumulative_incidence": "Competing Risks",
            "weibull_aft": "Weibull / AFT",
            "interval_censored_weibull": "Interval-Censored Weibull",
        }.get(kind)
        if label:
            self.type_combo.setCurrentText(label)

    def _request(self):
        kind = combo_value(self.type_combo)
        return {
            "df": self.df,
            "kind": kind,
            "event_value": text_value(self.event_value_edit) or None,
            "time": combo_value(self.time_combo) or "",
            "event": combo_value(self.event_combo) or "",
            "predictors": self.predictors.checked_items(),
            "group": combo_value(self.group_combo),
            "distribution": (combo_value(self.dist_combo) or "weibull").lower(),
            "upper": combo_value(self.upper_combo) or combo_value(self.time_combo) or "",
            "competing_value": text_value(self.competing_value_edit) or None,
        }

    @staticmethod
    def _run_request(values):
        df = values["df"]
        kind = values["kind"]
        event_value = values["event_value"]
        time = values["time"]
        event = values["event"]
        if kind == "Interval-Censored Weibull":
            return survival.interval_censored_weibull(df, time, values["upper"], values["distribution"])
        if kind == "Cox Regression":
            predictors = [p for p in values["predictors"] if p not in {time, event, values["group"]}]
            return survival.cox_regression(df, time, event, predictors, event_value)
        if kind == "Log-Rank":
            return survival.logrank_test(df, time, event, values["group"] or "", event_value)
        if kind == "Competing Risks":
            return survival.cumulative_incidence(df, time, event, event_value, values["competing_value"], values["group"])
        if kind == "Weibull / AFT":
            predictors = [p for p in values["predictors"] if p not in {time, event, values["group"]}]
            return survival.weibull_aft(df, time, event, predictors, values["distribution"], event_value)
        return survival.kaplan_meier(df, time, event, values["group"], event_value)

    def make_job(self):
        values = self._request()
        return lambda token, progress: self._run_request(values)

    def compute(self) -> AnalysisResult:
        return self.finish(self._run_request(self._request()))


class QualityDialog(BaseDialog):
    def help_topic(self) -> str:
        kind = combo_value(self.type_combo)
        if kind in {"Gage R&R", "Attribute Agreement"}:
            return "measurement-systems"
        return "quality-spc"

    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Quality", parent)
        self.type_combo = self.add_combo(
            "Analysis",
            [
                "Individuals / Moving Range",
                "X-bar / R Chart",
                "X-bar / S Chart",
                "p Chart",
                "np Chart",
                "c Chart",
                "u Chart",
                "CUSUM Chart",
                "EWMA Chart",
                "Laney P' Chart",
                "Laney U' Chart",
                "Process Capability",
                "Pareto Chart",
                "Gage R&R",
                "Attribute Agreement",
            ],
            default="Individuals / Moving Range",
        )
        numeric = numeric_columns(table)
        self._numeric_choices = list(numeric)
        self._all_choices = list(all_columns(table))
        self.column_combo = self.add_combo("Measurement", numeric)
        self.type_combo.currentTextChanged.connect(self._sync_column_choices)
        self.subgroup_combo = self.add_combo("Subgroup (X-bar/R/S)", all_columns(table), allow_none=True, default=first_categorical(table))
        self.sample_size_spin = self.add_int("Sample size (attribute charts)", 50, 1, 1_000_000)
        self.sample_size_combo = self.add_combo("Sample-size column (variable N)", numeric, allow_none=True)
        self.sigma_combo = self.add_combo("Within sigma method", ["Moving range", "Overall", "R-bar", "S-bar", "Pooled", "Median MR"], default="Moving range")
        self.rules_spin = self.add_int("Nelson rules to apply", 8, 1, 8)
        self.add_page("Capability / Advanced")
        self.historical_sigma_edit = self.add_text("Historical sigma (optional)", "")
        self.nonnormal_combo = self.add_combo("Capability distribution", ["Normal", "Box-Cox"], default="Normal")
        self.confidence_spin = self.add_float("Capability confidence (%)", 95.0, 50.0, 99.9, 2)
        self.lsl_edit = self.add_text("LSL (optional)", "")
        self.usl_edit = self.add_text("USL (optional)", "")
        self.target_edit = self.add_text("Target (optional)", "")
        self.add_page("Gage / Agreement")
        self.gage_tolerance_edit = self.add_text("Gage tolerance (optional)", "")
        low_card = low_cardinality_columns(table)
        self.part_combo = self.add_combo("Gage R&R: Part", all_columns(table), allow_none=True, default=low_card[0] if low_card else None)
        self.operator_combo = self.add_combo("Gage R&R: Operator", all_columns(table), allow_none=True, default=low_card[1] if len(low_card) > 1 else None)
        self.gage_design_combo = self.add_combo("Gage R&R design", ["Crossed", "Nested", "Expanded"], default="Crossed")
        self.batch_combo = self.add_combo("Gage R&R: Batch (expanded)", all_columns(table), allow_none=True, default=low_card[2] if len(low_card) > 2 else None)
        self.gage_interaction_check = self.add_bool("Gage R&R interaction", True)
        self.appraiser_combo = self.add_combo("Attribute appraiser", all_columns(table), allow_none=True, default=low_card[1] if len(low_card) > 1 else None)
        self.rating_combo = self.add_combo("Attribute rating", all_columns(table), allow_none=True, default=low_card[2] if len(low_card) > 2 else None)
        self._sync_column_choices()

    def _sync_column_choices(self, *_args) -> None:
        kind = combo_value(self.type_combo) or ""
        choices = self._all_choices if kind == "Pareto Chart" else self._numeric_choices
        current = combo_value(self.column_combo)
        self.column_combo.blockSignals(True)
        self.column_combo.clear()
        for column in choices:
            self.column_combo.addItem(str(column), str(column))
        if current:
            index = self.column_combo.findData(current)
            if index < 0:
                index = self.column_combo.findText(str(current))
            if index >= 0:
                self.column_combo.setCurrentIndex(index)
        self.column_combo.blockSignals(False)

    def apply_kind(self, kind: str) -> None:
        label = {
            "capability": "Process Capability",
            "gage_rr": "Gage R&R",
            "attribute_agreement": "Attribute Agreement",
            "pareto": "Pareto Chart",
        }.get(kind)
        if label:
            self.type_combo.setCurrentText(label)
        elif kind == "control_chart":
            self.type_combo.setCurrentText("Individuals / Moving Range")
        if kind == "capability":
            self.select_page("Capability / Advanced")
        elif kind in {"gage_rr", "attribute_agreement"}:
            self.select_page("Gage / Agreement")
        elif label or kind == "control_chart":
            self.select_page("Main")

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        chart = params.get("chart")
        label = {
            "individuals": "Individuals / Moving Range",
            "imr": "Individuals / Moving Range",
            "xbar_r": "X-bar / R Chart",
            "xbar_s": "X-bar / S Chart",
            "p": "p Chart",
            "np": "np Chart",
            "c": "c Chart",
            "u": "u Chart",
            "cusum": "CUSUM Chart",
            "ewma": "EWMA Chart",
            "laney_p": "Laney P' Chart",
            "laney_u": "Laney U' Chart",
        }.get(chart)
        if label:
            self.type_combo.setCurrentText(label)
        measurement = params.pop("measurement", None)
        if measurement:
            index = self.column_combo.findData(measurement)
            if index >= 0:
                self.column_combo.setCurrentIndex(index)
        column = params.pop("column", None)
        if column and column != measurement:
            index = self.column_combo.findData(column)
            if index >= 0:
                self.column_combo.setCurrentIndex(index)
        sigma_method = params.pop("sigma_method", None)
        if sigma_method:
            label = {
                "overall": "Overall",
                "moving_range": "Moving range",
                "rbar": "R-bar",
                "sbar": "S-bar",
                "pooled": "Pooled",
                "median_mr": "Median MR",
            }.get(sigma_method)
            if label:
                self.sigma_combo.setCurrentText(label)
        if "sample_size" in params:
            value = params.pop("sample_size")
            if value is not None:
                self.sample_size_spin.setValue(int(value))
        if "sample_size_column" in params:
            value = params.pop("sample_size_column")
            index = self.sample_size_combo.findData(value)
            if index >= 0:
                self.sample_size_combo.setCurrentIndex(index)
        nonnormal = params.pop("nonnormal", None)
        if nonnormal:
            if nonnormal == "boxcox":
                self.nonnormal_combo.setCurrentText("Box-Cox")
        confidence = params.pop("confidence", None)
        if confidence is not None:
            value = float(confidence)
            if value <= 1.0:
                value *= 100.0
            self.confidence_spin.setValue(value)
        design = params.pop("design", None)
        if design:
            self.gage_design_combo.setCurrentText(str(design).title())
        interaction = params.pop("interaction", None)
        if interaction is not None:
            self.gage_interaction_check.setChecked(bool(interaction))
        tolerance = params.pop("tolerance", None)
        if tolerance is not None:
            self.gage_tolerance_edit.setText(f"{float(tolerance):g}")
        for key, widget in (("lsl", self.lsl_edit), ("usl", self.usl_edit), ("target", self.target_edit)):
            value = params.pop(key, None)
            if value is not None:
                widget.setText("" if value == "" else f"{float(value):g}")
        super().apply_params(params)

    def _optional_float(self, text: str) -> float | None:
        text = text.strip()
        if not text:
            return None
        return float(text)

    def compute(self) -> AnalysisResult:
        kind = combo_value(self.type_combo)
        column = combo_value(self.column_combo) or ""
        if kind == "Pareto Chart":
            return self.finish(quality.pareto_chart(self.df, column))
        if kind == "Process Capability":
            return self.finish(
                quality.capability(
                    self.df,
                    column,
                    self._optional_float(text_value(self.lsl_edit)),
                    self._optional_float(text_value(self.usl_edit)),
                    self._optional_float(text_value(self.target_edit)),
                    {
                        "Overall": "overall",
                        "Moving range": "moving_range",
                        "R-bar": "rbar",
                        "S-bar": "sbar",
                        "Pooled": "pooled",
                        "Median MR": "median_mr",
                    }.get(combo_value(self.sigma_combo) or "Moving range", "moving_range"),
                    combo_value(self.subgroup_combo),
                    self._optional_float(text_value(self.historical_sigma_edit)),
                    None if combo_value(self.nonnormal_combo) == "Normal" else "boxcox",
                    self.confidence_spin.value() / 100.0,
                )
            )
        if kind == "Attribute Agreement":
            appraiser = combo_value(self.appraiser_combo)
            rating = combo_value(self.rating_combo)
            part = combo_value(self.part_combo)
            if not appraiser or not rating or not part:
                raise ValueError("Choose part, appraiser, and rating columns.")
            return self.finish(quality.attribute_agreement(self.df, part, appraiser, rating))
        if kind == "Gage R&R":
            return self.finish(
                quality.gage_rr(
                    self.df,
                    column,
                    combo_value(self.part_combo) or "",
                    combo_value(self.operator_combo) or "",
                    (combo_value(self.gage_design_combo) or "crossed").lower(),
                    self.gage_interaction_check.isChecked(),
                    combo_value(self.batch_combo),
                    self._optional_float(text_value(self.gage_tolerance_edit)),
                )
            )
        chart_map = {
            "Individuals / Moving Range": "imr",
            "X-bar / R Chart": "xbar_r",
            "X-bar / S Chart": "xbar_s",
            "p Chart": "p",
            "np Chart": "np",
            "c Chart": "c",
            "u Chart": "u",
            "CUSUM Chart": "cusum",
            "EWMA Chart": "ewma",
            "Laney P' Chart": "laney_p",
            "Laney U' Chart": "laney_u",
        }
        chart = chart_map.get(kind, "imr")
        size_column = combo_value(self.sample_size_combo)
        sample_size = self.sample_size_spin.value() if chart in {"p", "np", "u", "laney_p", "laney_u"} and not size_column else None
        return self.finish(
            quality.spc_chart(
                self.df,
                column,
                chart,
                combo_value(self.subgroup_combo),
                sample_size=sample_size,
                sample_size_column=size_column,
                rules=self.rules_spin.value(),
            )
        )


class VarianceComponentsDialog(BaseDialog):
    def help_topic(self) -> str:
        return "variance-components"

    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Variance Components", parent)
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response (numeric)", numeric)
        response = combo_value(self.response_combo)
        factor_choices = [name for name in all_columns(table) if name != response]
        low = [name for name in low_cardinality_columns(table) if name != response]
        first = low[0] if low else (factor_choices[0] if factor_choices else None)
        second = low[1] if len(low) > 1 else None
        third = low[2] if len(low) > 2 else None
        self.design_combo = self.add_combo("Design", ["Crossed", "Nested"], default="Crossed")
        self.factor1_combo = self.add_combo("Random factor 1", factor_choices, default=first)
        self.factor2_combo = self.add_combo("Random factor 2 (optional)", factor_choices, allow_none=True, default=second)
        self.factor3_combo = self.add_combo("Random factor 3 (optional)", factor_choices, allow_none=True, default=third)
        self.interaction_check = self.add_bool("Include interactions (crossed designs)", True)
        self.confidence_spin = self.add_float("Confidence level (%)", 95.0, 50.0, 99.9, 2)
        note = QLabel(
            "Nested designs treat Random factor 2 as nested within factor 1 and factor 3 as nested within factor 2. "
            "Balanced, complete data are required; negative variance estimates are zero-truncated in the report."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#5a6270;")
        self.add_row("", note)
        self.design_combo.currentTextChanged.connect(self._sync_controls)
        self.response_combo.currentIndexChanged.connect(self._sync_factor_choices)
        self.factor1_combo.currentIndexChanged.connect(self._sync_controls)
        self.factor2_combo.currentIndexChanged.connect(self._sync_controls)
        self._sync_controls()

    def _sync_factor_choices(self, *_args) -> None:
        response = combo_value(self.response_combo)
        factor_choices = [name for name in all_columns(self.table) if name != response]
        low = [name for name in low_cardinality_columns(self.table) if name != response]
        defaults = [
            low[0] if low else (factor_choices[0] if factor_choices else None),
            low[1] if len(low) > 1 else None,
            low[2] if len(low) > 2 else None,
        ]
        for combo, default in zip(
            (self.factor1_combo, self.factor2_combo, self.factor3_combo),
            defaults,
            strict=False,
        ):
            current = combo_value(combo)
            combo.blockSignals(True)
            combo.clear()
            if combo is not self.factor1_combo:
                combo.addItem("(none)", None)
            for name in factor_choices:
                combo.addItem(str(name), str(name))
            target = current if current in factor_choices else default
            index = combo.findData(target) if target is not None else combo.findData(None)
            if index >= 0:
                combo.setCurrentIndex(index)
            combo.blockSignals(False)
        self._sync_controls()

    def _sync_controls(self, *_args) -> None:
        design = combo_value(self.design_combo) or "Crossed"
        self.interaction_check.setEnabled(design == "Crossed")
        if design != "Crossed":
            self.interaction_check.setChecked(False)
        has_first = combo_value(self.factor1_combo) is not None
        has_second = combo_value(self.factor2_combo) is not None
        self.factor2_combo.setEnabled(has_first)
        self.factor3_combo.setEnabled(has_first and has_second)
        if not has_second:
            self.factor3_combo.setCurrentIndex(self.factor3_combo.findData(None))

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        response = params.pop("response", None)
        if response:
            index = self.response_combo.findData(response)
            if index >= 0:
                self.response_combo.setCurrentIndex(index)
        factors = list(params.pop("factors", []) or [])
        for combo, value in zip(
            (self.factor1_combo, self.factor2_combo, self.factor3_combo),
            [*factors, None, None, None],
            strict=False,
        ):
            index = combo.findData(value) if value is not None else combo.findData(None)
            if index >= 0:
                combo.setCurrentIndex(index)
        design = params.pop("design", None)
        if design:
            self.design_combo.setCurrentText(str(design).title())
        interaction = params.pop("interaction", None)
        if interaction is not None:
            self.interaction_check.setChecked(bool(interaction))
        alpha = params.pop("alpha", None)
        if alpha is not None:
            value = float(alpha)
            if 0 < value < 1:
                self.confidence_spin.setValue((1 - value) * 100)
        self._sync_controls()
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        response = combo_value(self.response_combo)
        if not response:
            raise ValueError("Choose a numeric response column.")
        factors = [
            value
            for value in (
                combo_value(self.factor1_combo),
                combo_value(self.factor2_combo),
                combo_value(self.factor3_combo),
            )
            if value
        ]
        design = (combo_value(self.design_combo) or "Crossed").lower()
        interaction = self.interaction_check.isChecked() if design == "crossed" else False
        return self.finish(
            variance_components.variance_components(
                self.df,
                response,
                factors,
                design=design,
                interaction=interaction,
                alpha=1 - self.confidence_spin.value() / 100.0,
            )
        )


class PowerDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Power and Sample Size", parent)
        self.type_combo = self.add_combo(
            "Calculation",
            [
                "Sample size: t test",
                "Power: t test",
                "Sample size: paired t",
                "Sample size: proportions",
                "Sample size: ANOVA",
                "Sample size: equivalence",
                "Sample size: variance",
                "Power curve: t test",
            ],
            default="Sample size: t test",
        )
        self.effect_spin = self.add_float("Effect size", 0.5, 0.0001, 100)
        self.nobs_spin = self.add_int("N per group (power)", 30, 2, 1_000_000)
        self.alpha_spin = self.add_float("Alpha", 0.05, 0.000001, 0.9999, 4)
        self.power_spin = self.add_float("Power", 0.8, 0.0001, 0.9999, 4)
        self.ratio_spin = self.add_float("Allocation ratio", 1.0, 0.0001, 100)
        self.baseline_spin = self.add_float("Baseline proportion", 0.2, 0.0001, 0.9999, 4)
        self.alternative_spin = self.add_float("Alternative proportion", 0.3, 0.0001, 0.9999, 4)
        self.groups_spin = self.add_int("Groups (ANOVA)", 3, 2, 100)
        self.difference_spin = self.add_float("Observed difference", 0.2, -1000, 1000)
        self.margin_spin = self.add_float("Equivalence margin", 0.5, 0.0001, 1000)
        self.sd_spin = self.add_float("Standard deviation", 1.0, 0.0001, 1000)
        self.variance_ratio_spin = self.add_float("Variance ratio (variance test)", 1.5, 1.0001, 1000)
        self.curve_max_spin = self.add_int("Max N per group (power curve)", 100, 2, 1_000_000)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        aliases = {
            "effect_size": self.effect_spin,
            "nobs1": self.nobs_spin,
            "standard_deviation": self.sd_spin,
            "max_n": self.curve_max_spin,
        }
        for key, widget in aliases.items():
            if params.get(key) is not None:
                widget.setValue(params.pop(key))
        if params.get("ratio") is not None:
            kind = combo_value(self.type_combo)
            target = self.variance_ratio_spin if kind == "Sample size: variance" else self.ratio_spin
            target.setValue(float(params.pop("ratio")))
        super().apply_params(params)

    def apply_kind(self, kind: str) -> None:
        label = {
            "power_t": "Power: t test",
            "power_t_sample_size": "Sample size: t test",
            "power_proportion": "Sample size: proportions",
            "power_anova": "Sample size: ANOVA",
            "power_paired_t": "Sample size: paired t",
            "power_equivalence": "Sample size: equivalence",
            "power_variance": "Sample size: variance",
            "power_curve": "Power curve: t test",
        }.get(kind)
        if label:
            self.type_combo.setCurrentText(label)

    def _request(self):
        return {
            "kind": combo_value(self.type_combo),
            "effect": self.effect_spin.value(),
            "alpha": self.alpha_spin.value(),
            "power": self.power_spin.value(),
            "ratio": self.ratio_spin.value(),
            "nobs": self.nobs_spin.value(),
            "baseline": self.baseline_spin.value(),
            "alternative": self.alternative_spin.value(),
            "groups": self.groups_spin.value(),
            "difference": self.difference_spin.value(),
            "margin": self.margin_spin.value(),
            "sd": self.sd_spin.value(),
            "variance_ratio": self.variance_ratio_spin.value(),
            "curve_max": self.curve_max_spin.value(),
        }

    @staticmethod
    def _run_request(values):
        kind = values["kind"]
        if kind == "Sample size: t test":
            return power.sample_size_t_test(values["effect"], values["alpha"], values["power"], values["ratio"])
        if kind == "Power: t test":
            return power.power_t_test(values["effect"], values["nobs"], values["alpha"], values["ratio"])
        if kind == "Sample size: proportions":
            return power.sample_size_proportion(values["baseline"], values["alternative"], values["alpha"], values["power"], values["ratio"])
        if kind == "Sample size: paired t":
            return power.sample_size_paired_t(values["effect"], values["alpha"], values["power"])
        if kind == "Sample size: ANOVA":
            return power.sample_size_anova(values["effect"], values["groups"], values["alpha"], values["power"])
        if kind == "Sample size: equivalence":
            return power.sample_size_equivalence(values["difference"], values["margin"], values["sd"], values["alpha"], values["power"])
        if kind == "Sample size: variance":
            return power.sample_size_variance(values["variance_ratio"], values["alpha"], values["power"])
        return power.power_curve(values["effect"], values["alpha"], values["curve_max"], values["ratio"])

    def make_job(self):
        values = self._request()
        return lambda token, progress: self._run_request(values)

    def compute(self) -> AnalysisResult:
        return self.finish(self._run_request(self._request()))


class DOEAnalysisDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "DOE Analysis", parent)
        self.analysis_kind = ""
        info = doe.design_info(table)
        if info:
            self.add_label(f"Design: {info.get('design_type')} | Resolution: {info.get('resolution') or 'n/a'}")
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response", numeric or all_columns(table), default=(numeric[-1] if numeric else table.columns[-1]))
        self.order_combo = self.add_combo("Model order", ["Main effects", "Full quadratic (RSM)", "Quadratic + 3-way (no cubic)"], default="Full quadratic (RSM)")
        self.optimize_combo = self.add_combo("Optimization", ["None", "Maximize", "Minimize"], default="None")
        if info and info.get("design_type") == "Custom":
            self.add_label(
                f"Custom design terms: {', '.join(info.get('terms', [])) or 'main effects'}. "
                f"Criterion: {info.get('criterion', 'D')}."
            )
            self.order_combo.setEnabled(False)
            self.optimize_combo.setEnabled(False)

    def apply_kind(self, kind: str) -> None:
        self.analysis_kind = kind if kind == "doe_diagnostics" else ""

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        order = params.pop("order", None)
        if order is not None:
            self.order_combo.setCurrentText(
                {1: "Main effects", 2: "Full quadratic (RSM)", 3: "Quadratic + 3-way (no cubic)"}.get(int(order), "Full quadratic (RSM)")
            )
        optimize = params.pop("optimize", None)
        if optimize is not None:
            self.optimize_combo.setCurrentText({"max": "Maximize", "min": "Minimize"}.get(str(optimize).lower(), "None"))
        super().apply_params(params)

    def _request(self):
        info = doe.design_info(self.table) or {}
        return {
            "table": self.table,
            "kind": self.analysis_kind,
            "design_type": info.get("design_type"),
            "response": combo_value(self.response_combo) or "",
            "order": {"Main effects": 1, "Full quadratic (RSM)": 2, "Quadratic + 3-way (no cubic)": 3}.get(combo_value(self.order_combo) or "", 2),
            "optimize": {"Maximize": "max", "Minimize": "min"}.get(combo_value(self.optimize_combo) or "", None),
        }

    @staticmethod
    def _run_request(values):
        table = values["table"]
        design_type = values["design_type"]
        if values.get("kind") == "doe_diagnostics":
            return doe.design_diagnostics(table)
        if design_type == "Custom":
            result = custom_doe.analyze_custom_design(table, values["response"])
            result.source_table = table.name
            return result
        if design_type == "Mixture":
            return optimal_doe.analyze_mixture(table, values["response"], values["order"])
        result = doe.analyze_design(table, values["response"], values["order"], values["optimize"])
        result.source_table = table.name
        return result

    def make_job(self):
        values = self._request()
        return lambda token, progress: self._run_request(values)

    def compute(self) -> AnalysisResult:
        return self.finish(self._run_request(self._request()))
