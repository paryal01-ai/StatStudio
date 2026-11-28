from __future__ import annotations

from statstudio.core.table import DataTable
from statstudio.stats import custom_doe, desirability, distributions, doe, hypothesis, quality, simulator, tolerance
from statstudio.stats.results import AnalysisResult
from statstudio.ui.dialogs.base import BaseDialog, combo_value, text_value
from statstudio.ui.dialogs.stats_dialogs import (
    all_columns,
    first_categorical,
    low_cardinality_columns,
    numeric_columns,
)


def _optional_float(text: str) -> float | None:
    text = text.strip()
    return float(text) if text else None


class DistributionIDDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Distribution Identification", parent)
        self.column_combo = self.add_combo("Column", numeric_columns(table))

    def make_job(self):
        df = self.df
        column = combo_value(self.column_combo) or ""
        return lambda token, progress: distributions.distribution_id(df, column)

    def compute(self) -> AnalysisResult:
        return self.finish(distributions.distribution_id(self.df, combo_value(self.column_combo) or ""))


class ToleranceDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Tolerance Interval", parent)
        self.column_combo = self.add_combo("Column", numeric_columns(table))
        self.coverage_spin = self.add_float("Coverage (%)", 95.0, 50.0, 99.999, 3)
        self.confidence_spin = self.add_float("Confidence (%)", 95.0, 50.0, 99.999, 3)
        self.sided_combo = self.add_combo("Sided", ["Two-sided", "Lower bound", "Upper bound"], default="Two-sided")
        self.method_combo = self.add_combo("Method", ["Normal", "Nonparametric"], default="Normal")

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        for key, widget in (("coverage", self.coverage_spin), ("confidence", self.confidence_spin)):
            if params.get(key) is not None:
                widget.setValue(float(params.pop(key)) * 100.0)
        sided = params.pop("sided", None)
        if sided:
            label = {"two-sided": "Two-sided", "lower": "Lower bound", "upper": "Upper bound"}.get(str(sided).lower())
            if label:
                self.sided_combo.setCurrentText(label)
        method = params.pop("method", None)
        if method:
            self.method_combo.setCurrentText(str(method).title())
        super().apply_params(params)

    def _request(self):
        sided = {"Two-sided": "two-sided", "Lower bound": "lower", "Upper bound": "upper"}.get(combo_value(self.sided_combo) or "Two-sided", "two-sided")
        method = (combo_value(self.method_combo) or "Normal").lower()
        return self.df, combo_value(self.column_combo) or "", self.coverage_spin.value() / 100, self.confidence_spin.value() / 100, sided, method

    def make_job(self):
        args = self._request()
        return lambda token, progress: tolerance.tolerance_interval(*args)

    def compute(self) -> AnalysisResult:
        return self.finish(tolerance.tolerance_interval(*self._request()))


class ToleranceSampleSizeDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Sample Size for Tolerance Interval", parent)
        self.standard_deviation_edit = self.add_text("Standard deviation", "1")
        self.margin_edit = self.add_text("Margin", "1")
        self.coverage_spin = self.add_float("Coverage (%)", 95.0, 50.0, 99.999, 3)
        self.confidence_spin = self.add_float("Confidence (%)", 95.0, 50.0, 99.999, 3)
        self.sided_combo = self.add_combo("Sided", ["Two-sided", "Lower bound", "Upper bound"], default="Two-sided")

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        for key, widget in (("standard_deviation", self.standard_deviation_edit), ("margin", self.margin_edit)):
            value = params.pop(key, None)
            if value is not None:
                widget.setText(f"{float(value):g}")
        for key, widget in (("coverage", self.coverage_spin), ("confidence", self.confidence_spin)):
            value = params.pop(key, None)
            if value is not None:
                value = float(value)
                widget.setValue(value * 100.0 if value <= 1.0 else value)
        sided = params.pop("sided", None)
        if sided:
            label = {"two-sided": "Two-sided", "lower": "Lower bound", "upper": "Upper bound"}.get(str(sided).lower())
            if label:
                self.sided_combo.setCurrentText(label)
        super().apply_params(params)

    def _request(self):
        sided = {"Two-sided": "two-sided", "Lower bound": "lower", "Upper bound": "upper"}.get(
            combo_value(self.sided_combo) or "Two-sided",
            "two-sided",
        )
        return {
            "standard_deviation": float(text_value(self.standard_deviation_edit)),
            "margin": float(text_value(self.margin_edit)),
            "coverage": self.coverage_spin.value() / 100.0,
            "confidence": self.confidence_spin.value() / 100.0,
            "sided": sided,
        }

    def compute(self) -> AnalysisResult:
        return self.finish(tolerance.sample_size_tolerance(**self._request()))


class SimulationDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Response Simulation", parent)
        info = doe.design_info(table)
        if info:
            self.add_label(f"Design: {info.get('design_type')} | Factors: {len(info.get('factors', []))}")
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response", numeric or all_columns(table), default=numeric[-1] if numeric else None)
        self.order_combo = self.add_combo("Model order", ["Main effects", "Main + interactions", "Quadratic + 3-way (no cubic)"], default="Main + interactions")
        self.simulations_spin = self.add_int("Simulations", 1000, 10, 1_000_000)
        self.noise_edit = self.add_text("Noise standard deviation (blank = RMSE)", "")
        self.distribution_combo = self.add_combo("Noise distribution", ["Normal", "Lognormal", "Uniform"], default="Normal")
        self.lsl_edit = self.add_text("LSL (optional)", "")
        self.usl_edit = self.add_text("USL (optional)", "")
        self.seed_spin = self.add_int("Random seed", 42, 0, 2_000_000_000)
        if info and info.get("design_type") == "Custom":
            self.order_combo.setEnabled(False)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        order = params.pop("order", None)
        if order is not None:
            label = {1: "Main effects", 2: "Main + interactions", 3: "Quadratic + 3-way (no cubic)"}.get(int(order))
            if label:
                self.order_combo.setCurrentText(label)
        super().apply_params(params)

    def _request(self):
        info = doe.design_info(self.table) or {}
        return {
            "table": self.table,
            "custom": info.get("design_type") == "Custom",
            "response": combo_value(self.response_combo) or "",
            "order": {"Main effects": 1, "Main + interactions": 2, "Quadratic + 3-way (no cubic)": 3}.get(combo_value(self.order_combo) or "", 2),
            "simulations": self.simulations_spin.value(),
            "noise_sd": _optional_float(text_value(self.noise_edit)),
            "distribution": (combo_value(self.distribution_combo) or "Normal").lower(),
            "lsl": _optional_float(text_value(self.lsl_edit)),
            "usl": _optional_float(text_value(self.usl_edit)),
            "seed": self.seed_spin.value(),
        }

    @staticmethod
    def _run_request(values):
        if values["custom"]:
            return custom_doe.simulate_response(
                values["table"],
                values["response"],
                simulations=values["simulations"],
                noise_sd=values["noise_sd"],
                distribution=values["distribution"],
                lsl=values["lsl"],
                usl=values["usl"],
                seed=values["seed"],
            )
        return simulator.simulate_response(
            values["table"],
            values["response"],
            values["order"],
            values["simulations"],
            values["noise_sd"],
            values["distribution"],
            values["lsl"],
            values["usl"],
            values["seed"],
        )

    def make_job(self):
        values = self._request()
        return lambda token, progress: self._run_request(values)

    def compute(self) -> AnalysisResult:
        return self.finish(self._run_request(self._request()))


class EquivalentTestDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Equivalence Test", parent)
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response", numeric)
        group_default = first_categorical(table) or (low_cardinality_columns(table)[0] if low_cardinality_columns(table) else None)
        self.group_combo = self.add_combo("Group", all_columns(table), allow_none=True, default=group_default)
        self.margin_spin = self.add_float("Equivalence margin", 0.5, 0.0001, 1e9)
        self.alpha_spin = self.add_float("Alpha", 0.05, 0.0001, 0.5, 4)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        if "value" in params:
            params.setdefault("response", params.pop("value"))
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        return self.finish(hypothesis.equivalence_test(self.df, combo_value(self.response_combo) or "", combo_value(self.group_combo) or "", self.margin_spin.value(), self.alpha_spin.value()))


class SignTestDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Sign Test", parent)
        self.column_combo = self.add_combo("Column", numeric_columns(table))
        self.median_spin = self.add_float("Hypothesized median", 0.0)
        self.alternative_combo = self.add_combo("Alternative", ["two-sided", "greater", "less"], default="two-sided")

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        if params.get("hypothesized_median") is not None:
            self.median_spin.setValue(float(params.pop("hypothesized_median")))
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        return self.finish(hypothesis.sign_test(self.df, combo_value(self.column_combo) or "", self.median_spin.value(), combo_value(self.alternative_combo) or "two-sided"))


class WilcoxonOneDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "One-Sample Wilcoxon", parent)
        self.column_combo = self.add_combo("Column", numeric_columns(table))
        self.median_spin = self.add_float("Hypothesized median", 0.0)
        self.alternative_combo = self.add_combo("Alternative", ["two-sided", "greater", "less"], default="two-sided")

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        if params.get("hypothesized_median") is not None:
            self.median_spin.setValue(float(params.pop("hypothesized_median")))
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        return self.finish(hypothesis.one_sample_wilcoxon(self.df, combo_value(self.column_combo) or "", self.median_spin.value(), combo_value(self.alternative_combo) or "two-sided"))


class MoodMedianDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Mood's Median Test", parent)
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response", numeric)
        factor_default = first_categorical(table) or (low_cardinality_columns(table)[0] if low_cardinality_columns(table) else None)
        self.factor_combo = self.add_combo("Factor", all_columns(table), allow_none=True, default=factor_default)

    def compute(self) -> AnalysisResult:
        return self.finish(hypothesis.mood_median_test(self.df, combo_value(self.response_combo) or "", combo_value(self.factor_combo) or ""))


class FriedmanDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Friedman Test", parent)
        numeric = numeric_columns(table)
        self.columns = self.add_multi("Related columns", numeric, numeric[:3])

    def compute(self) -> AnalysisResult:
        return self.finish(hypothesis.friedman_test(self.df, self.columns.checked_items()))


class RunsTestDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Runs Test", parent)
        self.column_combo = self.add_combo("Column", numeric_columns(table))

    def compute(self) -> AnalysisResult:
        return self.finish(hypothesis.runs_test(self.df, combo_value(self.column_combo) or ""))


class ProcessScreeningDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Process Screening", parent)
        numeric = numeric_columns(table)
        self.columns = self.add_multi("Measurements", numeric, numeric[: min(6, len(numeric))])
        self.lsl_edit = self.add_text("Common LSL (optional)", "")
        self.usl_edit = self.add_text("Common USL (optional)", "")

    def compute(self) -> AnalysisResult:
        return self.finish(quality.process_screening(self.df, self.columns.checked_items(), _optional_float(text_value(self.lsl_edit)), _optional_float(text_value(self.usl_edit))))


class ProfilerDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Prediction Profiler", parent)
        info = doe.design_info(table) or {}
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response", numeric or all_columns(table), default=numeric[-1] if numeric else None)
        self.order_combo = self.add_combo("Model order", ["Main effects", "Main + interactions", "Quadratic + 3-way (no cubic)"], default="Main + interactions")
        self.points_spin = self.add_int("Grid points", 9, 3, 51)
        if info and info.get("design_type") == "Custom":
            self.order_combo.setEnabled(False)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        order = params.pop("order", None)
        if order is not None:
            label = {1: "Main effects", 2: "Main + interactions", 3: "Quadratic + 3-way (no cubic)"}.get(int(order))
            if label:
                self.order_combo.setCurrentText(label)
        super().apply_params(params)

    def compute(self) -> AnalysisResult:
        info = doe.design_info(self.table) or {}
        if info.get("design_type") == "Custom":
            return self.finish(
                custom_doe.prediction_profiler(
                    self.table,
                    combo_value(self.response_combo) or "",
                    points=self.points_spin.value(),
                )
            )
        orders = {"Main effects": 1, "Main + interactions": 2, "Quadratic + 3-way (no cubic)": 3}
        return self.finish(doe.prediction_profiler(self.table, combo_value(self.response_combo) or "", orders.get(combo_value(self.order_combo) or "", 2), self.points_spin.value()))


class MultiResponseDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Multi-Response Optimization", parent)
        numeric = numeric_columns(table)
        self.responses = self.add_multi("Responses", numeric, numeric[: min(2, len(numeric))])
        self.responses.setMaximumHeight(130)
        self.order_combo = self.add_combo("Model order", ["Main effects", "Main + interactions", "Quadratic + 3-way (no cubic)"], default="Main + interactions")
        self.goal_combo = self.add_combo("Goal", ["Maximize", "Minimize", "Target", "Within range"], default="Maximize")
        self.low_edit = self.add_text("Low / lower bound", "")
        self.high_edit = self.add_text("High / upper bound", "")
        self.target_edit = self.add_text("Target (target goal)", "")
        self.weight_spin = self.add_float("Desirability weight", 1.0, 0.0001, 10.0, 3)
        self.importance_spin = self.add_float("Importance", 1.0, 0.0001, 10.0, 3)
        self.starts_spin = self.add_int("Optimization starts", 20, 1, 200)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        order = params.pop("order", None)
        if order is not None:
            label = {1: "Main effects", 2: "Main + interactions", 3: "Quadratic + 3-way (no cubic)"}.get(int(order))
            if label:
                self.order_combo.setCurrentText(label)
        responses = params.pop("responses", None)
        if responses:
            self.responses.set_checked(responses)
        goals = params.pop("goals", None) or {}
        if goals:
            first = next(iter(goals.values()))
            goal = str(first.get("goal", "maximize")).title()
            self.goal_combo.setCurrentText(goal if goal in {"Maximize", "Minimize", "Target"} else "Within range")
            if first.get("low") is not None:
                self.low_edit.setText(str(first["low"]))
            if first.get("high") is not None:
                self.high_edit.setText(str(first["high"]))
            if first.get("target") is not None:
                self.target_edit.setText(str(first["target"]))
            if first.get("weight") is not None:
                self.weight_spin.setValue(float(first["weight"]))
            if first.get("importance") is not None:
                self.importance_spin.setValue(float(first["importance"]))
        super().apply_params(params)

    def make_job(self):
        info = doe.design_info(self.table) or {}
        if info.get("design_type") == "Custom":
            raise ValueError(
                "Multi-response optimization for custom designs is not yet available. "
                "Use the custom Prediction Profiler with response goals."
            )
        responses = self.responses.checked_items()
        if not responses:
            raise ValueError("Choose at least one response.")
        orders = {"Main effects": 1, "Main + interactions": 2, "Quadratic + 3-way (no cubic)": 3}
        order = orders.get(combo_value(self.order_combo) or "", 2)
        goal = (combo_value(self.goal_combo) or "Maximize").lower()
        table = self.table
        goals = {
            response: {
                "goal": goal,
                "low": _optional_float(text_value(self.low_edit)),
                "high": _optional_float(text_value(self.high_edit)),
                "target": _optional_float(text_value(self.target_edit)),
                "weight": self.weight_spin.value(),
                "importance": self.importance_spin.value(),
            }
            for response in responses
        }
        starts = self.starts_spin.value()

        def run(token, progress):
            models = {}
            for response in responses:
                model, factors, _ = doe.fit_design_model(table, response, order)
                models[response] = model
            _, factors, _ = doe.fit_design_model(table, responses[0], order)
            return desirability.multi_response_optimize(models, factors, goals, ", ".join(responses), starts, order=order)

        return run

    def compute(self) -> AnalysisResult:
        info = doe.design_info(self.table) or {}
        if info.get("design_type") == "Custom":
            raise ValueError(
                "Multi-response optimization for custom designs is not yet available. "
                "Use the custom Prediction Profiler with response goals."
            )
        responses = self.responses.checked_items()
        if not responses:
            raise ValueError("Choose at least one response.")
        orders = {"Main effects": 1, "Main + interactions": 2, "Quadratic + 3-way (no cubic)": 3}
        order = orders.get(combo_value(self.order_combo) or "", 2)
        models = {}
        goals = {}
        goal = (combo_value(self.goal_combo) or "Maximize").lower()
        for response in responses:
            model, factors, _ = doe.fit_design_model(self.table, response, order)
            models[response] = model
            goals[response] = {
                "goal": goal,
                "low": _optional_float(text_value(self.low_edit)),
                "high": _optional_float(text_value(self.high_edit)),
                "target": _optional_float(text_value(self.target_edit)),
                "weight": self.weight_spin.value(),
                "importance": self.importance_spin.value(),
            }
        _, factors, _ = doe.fit_design_model(self.table, responses[0], order)
        return self.finish(
            desirability.multi_response_optimize(
                models,
                factors,
                goals,
                ", ".join(responses),
                self.starts_spin.value(),
                order=order,
            )
        )
