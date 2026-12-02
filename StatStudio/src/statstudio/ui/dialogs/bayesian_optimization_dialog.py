from __future__ import annotations

import polars as pl
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QComboBox, QTableWidget, QTableWidgetItem

from statstudio.core import dtypes
from statstudio.core.table import DataTable
from statstudio.stats import bayesian_optimization
from statstudio.stats.results import AnalysisResult
from statstudio.ui.dialogs.base import BaseDialog, combo_value
from statstudio.ui.dialogs.stats_dialogs import numeric_columns


class BayesianOptimizationDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Bayesian Optimization", parent)
        self.add_label(
            "Fits a Gaussian-process surrogate to the observed runs and recommends the next experiment. "
            "Add the recommended run to the table and re-run to update the recommendation."
        )
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response", numeric, default=numeric[-1] if numeric else None)
        self.goal_combo = self.add_combo("Goal", ["Maximize", "Minimize"], default="Maximize")
        self.factor_table = QTableWidget(0, 6)
        self.factor_table.setHorizontalHeaderLabels(["Use", "Factor", "Type", "Low", "High", "Levels"])
        self.factor_table.horizontalHeader().setStretchLastSection(True)
        self.factor_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.factor_table.setMaximumHeight(230)
        self.add_row("Factors", self.factor_table)
        self.response_combo.currentIndexChanged.connect(self._populate_factors)
        self._populate_factors()

        self.add_page("Acquisition")
        self.acquisition_combo = self.add_combo(
            "Acquisition",
            ["Expected Improvement", "Probability of Improvement", "Upper Confidence Bound"],
            default="Expected Improvement",
        )
        self._acquisition_form = self._form
        self.xi_spin = self.add_float("Exploration xi", 0.01, 0.0, 1000.0, 4)
        self.xi_spin.setToolTip("Exploration margin in standardized response units for EI and PI.")
        self.kappa_spin = self.add_float("Exploration kappa", 2.0, 0.001, 1000.0, 3)
        self.kappa_spin.setToolTip("Standard-deviation multiplier for the upper-confidence-bound acquisition.")
        self.proposals_spin = self.add_int("Proposed runs", 1, 1, 20)
        self.restarts_spin = self.add_int("GP restarts", 5, 0, 50)
        self.seed_spin = self.add_int("Random seed", 42, 0, 2_000_000_000)
        self.acquisition_combo.currentIndexChanged.connect(self._update_acquisition_controls)
        self._update_acquisition_controls()

        self.add_page("Advanced")
        self.max_categories_spin = self.add_int("Max categorical combinations", 512, 1, 5_000)

    def _label(self, value):
        if dtypes.is_missing(value):
            return ""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value).strip()

    def _analysis_frame(self):
        return self.table.analysis_df(honor_modeling=True)

    def _numeric_bounds(self, column: str) -> tuple[str, str]:
        frame = self._analysis_frame()
        values = frame[column].cast(pl.Float64, strict=False).drop_nulls()
        if values.len() == 0:
            return "", ""
        return repr(float(values.min())), repr(float(values.max()))

    def _factor_default(self, column: str) -> tuple[str, str, str, str]:
        spec = self.table.specs.get(column)
        frame = self._analysis_frame()
        numeric = dtypes.is_numeric(frame[column].dtype)
        continuous = numeric and (spec is None or spec.modeling_type == "continuous")
        if continuous:
            low, high = self._numeric_bounds(column)
            return "Continuous", low, high, ""
        values = sorted({self._label(value) for value in frame[column].drop_nulls().unique().to_list()})
        return "Categorical", "", "", ", ".join(value for value in values if value)

    def _populate_factors(self, *_args) -> None:
        response = combo_value(self.response_combo)
        columns = [column for column in self.table.columns if column != response]
        self.factor_table.setRowCount(len(columns))
        numeric_response = response is not None
        for row, column in enumerate(columns):
            kind, low, high, levels = self._factor_default(column)
            use = QTableWidgetItem("")
            use.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            use.setCheckState(Qt.CheckState.Checked if numeric_response and kind == "Continuous" else Qt.CheckState.Unchecked)
            self.factor_table.setItem(row, 0, use)
            name_item = QTableWidgetItem(column)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.factor_table.setItem(row, 1, name_item)
            type_combo = QComboBox()
            type_combo.addItems(["Continuous", "Categorical"])
            type_combo.setCurrentText(kind)
            type_combo.currentTextChanged.connect(
                lambda _text, target=row: self._refresh_factor_type(target)
            )
            self.factor_table.setCellWidget(row, 2, type_combo)
            self.factor_table.setItem(row, 3, QTableWidgetItem(low))
            self.factor_table.setItem(row, 4, QTableWidgetItem(high))
            self.factor_table.setItem(row, 5, QTableWidgetItem(levels))

    def _refresh_factor_type(self, row: int) -> None:
        name_item = self.factor_table.item(row, 1)
        if name_item is None:
            return
        type_combo = self.factor_table.cellWidget(row, 2)
        if not isinstance(type_combo, QComboBox):
            return
        if type_combo.currentText() == "Continuous":
            low, high = self._numeric_bounds(name_item.text())
            self.factor_table.setItem(row, 3, QTableWidgetItem(low))
            self.factor_table.setItem(row, 4, QTableWidgetItem(high))
            self.factor_table.setItem(row, 5, QTableWidgetItem(""))
        else:
            values = sorted(
                {self._label(value) for value in self._analysis_frame()[name_item.text()].drop_nulls().unique().to_list()}
            )
            self.factor_table.setItem(row, 3, QTableWidgetItem(""))
            self.factor_table.setItem(row, 4, QTableWidgetItem(""))
            levels_item = QTableWidgetItem(", ".join(value for value in values if value))
            levels_item.setData(Qt.ItemDataRole.UserRole, [value for value in values if value])
            self.factor_table.setItem(row, 5, levels_item)

    def _update_acquisition_controls(self, *_args) -> None:
        acquisition = combo_value(self.acquisition_combo) or "Expected Improvement"
        xi_enabled = acquisition in {"Expected Improvement", "Probability of Improvement"}
        kappa_enabled = acquisition == "Upper Confidence Bound"
        for widget, enabled in ((self.xi_spin, xi_enabled), (self.kappa_spin, kappa_enabled)):
            widget.setEnabled(enabled)
            label = self._acquisition_form.labelForField(widget)
            if label is not None:
                label.setEnabled(enabled)

    def _set_combo(self, combo: QComboBox, value) -> None:
        if value is None:
            return
        index = combo.findData(value)
        if index < 0:
            index = combo.findText(str(value))
        if index >= 0:
            combo.setCurrentIndex(index)

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        response = params.pop("response", None)
        goal = params.pop("goal", None)
        acquisition = params.pop("acquisition", None)
        proposals = params.pop("proposals", None)
        xi = params.pop("xi", None)
        kappa = params.pop("kappa", None)
        restarts = params.pop("restarts", None)
        seed = params.pop("seed", None)
        max_categories = params.pop("max_categorical_combinations", None)
        factors = params.pop("factors", []) or []
        factor_types = params.pop("factor_types", {}) or {}
        bounds = params.pop("bounds", {}) or {}
        levels = params.pop("levels", {}) or {}
        factor_names = {str(name) for name in factors}

        self._set_combo(self.response_combo, response)
        self._set_combo(self.goal_combo, str(goal).title() if goal else None)
        acquisition_labels = {
            "expected_improvement": "Expected Improvement",
            "probability_improvement": "Probability of Improvement",
            "upper_confidence_bound": "Upper Confidence Bound",
        }
        self._set_combo(self.acquisition_combo, acquisition_labels.get(str(acquisition), acquisition))
        for widget, value in (
            (self.proposals_spin, proposals),
            (self.xi_spin, xi),
            (self.kappa_spin, kappa),
            (self.restarts_spin, restarts),
            (self.seed_spin, seed),
            (self.max_categories_spin, max_categories),
        ):
            if value is not None:
                widget.setValue(value)

        self._populate_factors()
        for row in range(self.factor_table.rowCount()):
            use = self.factor_table.item(row, 0)
            if use is not None:
                use.setCheckState(Qt.CheckState.Unchecked)
        for row in range(self.factor_table.rowCount()):
            name_item = self.factor_table.item(row, 1)
            if name_item is None:
                continue
            name = name_item.text()
            if name not in factor_types and name not in factor_names:
                continue
            use = self.factor_table.item(row, 0)
            if use is not None:
                use.setCheckState(Qt.CheckState.Checked)
            type_combo = self.factor_table.cellWidget(row, 2)
            if isinstance(type_combo, QComboBox) and name in factor_types:
                kind = str(factor_types[name]).lower()
                type_combo.setCurrentText("Categorical" if kind in {"categorical", "nominal", "ordinal"} else "Continuous")
            if name in bounds:
                low, high = bounds[name]
                self.factor_table.setItem(row, 3, QTableWidgetItem(repr(float(low))))
                self.factor_table.setItem(row, 4, QTableWidgetItem(repr(float(high))))
            if name in levels:
                values = [str(level) for level in levels[name]]
                levels_item = QTableWidgetItem(", ".join(values))
                levels_item.setData(Qt.ItemDataRole.UserRole, values)
                self.factor_table.setItem(row, 5, levels_item)
        self._update_acquisition_controls()

    @staticmethod
    def _float(text: str, label: str) -> float:
        try:
            return float(text.strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {label}: {text!r}") from exc

    def _request(self):
        response = combo_value(self.response_combo) or ""
        if not response:
            raise ValueError("Choose a numeric response.")
        factors: list[str] = []
        factor_types: dict[str, str] = {}
        bounds: dict[str, list[float]] = {}
        levels: dict[str, list[str]] = {}
        for row in range(self.factor_table.rowCount()):
            use = self.factor_table.item(row, 0)
            name_item = self.factor_table.item(row, 1)
            if use is None or name_item is None or use.checkState() != Qt.CheckState.Checked:
                continue
            name = name_item.text()
            if name == response:
                raise ValueError("The response cannot also be a factor.")
            type_combo = self.factor_table.cellWidget(row, 2)
            kind = type_combo.currentText().lower() if isinstance(type_combo, QComboBox) else "continuous"
            factors.append(name)
            factor_types[name] = "categorical" if kind == "categorical" else "continuous"
            if factor_types[name] == "continuous":
                low = self.factor_table.item(row, 3)
                high = self.factor_table.item(row, 4)
                bounds[name] = [
                    self._float(low.text() if low else "", f"lower bound for {name}"),
                    self._float(high.text() if high else "", f"upper bound for {name}"),
                ]
            else:
                levels_item = self.factor_table.item(row, 5)
                stored = levels_item.data(Qt.ItemDataRole.UserRole) if levels_item is not None else None
                text = levels_item.text() if levels_item is not None else ""
                if isinstance(stored, list) and text == ", ".join(str(value) for value in stored):
                    values = [str(value) for value in stored]
                else:
                    values = [value.strip() for value in text.split(",") if value.strip()]
                if values:
                    levels[name] = values
        if not factors:
            raise ValueError("Select at least one factor.")
        acquisition = combo_value(self.acquisition_combo) or "Expected Improvement"
        acquisition_key = {
            "Expected Improvement": "expected_improvement",
            "Probability of Improvement": "probability_improvement",
            "Upper Confidence Bound": "upper_confidence_bound",
        }[acquisition]
        return (
            self.df,
            response,
            factors,
            {
                "goal": "maximize" if combo_value(self.goal_combo) == "Maximize" else "minimize",
                "acquisition": acquisition_key,
                "proposals": self.proposals_spin.value(),
                "xi": self.xi_spin.value(),
                "kappa": self.kappa_spin.value(),
                "factor_types": factor_types,
                "bounds": bounds,
                "levels": levels,
                "restarts": self.restarts_spin.value(),
                "max_categorical_combinations": self.max_categories_spin.value(),
                "seed": self.seed_spin.value(),
            },
        )

    def make_job(self):
        df, response, factors, kwargs = self._request()
        return lambda token, progress: bayesian_optimization.bayesian_optimize(
            df,
            response,
            factors,
            **kwargs,
        )

    def compute(self) -> AnalysisResult:
        df, response, factors, kwargs = self._request()
        return self.finish(bayesian_optimization.bayesian_optimize(df, response, factors, **kwargs))
