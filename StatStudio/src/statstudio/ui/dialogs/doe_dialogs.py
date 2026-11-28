from __future__ import annotations


from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from statstudio.core.table import DataTable
from statstudio.stats import doe, optimal_doe
from statstudio.ui.dialogs.base import BaseDialog, combo_value, text_value


class DOEDesignDialog(BaseDialog):
    def help_topic(self) -> str:
        design_type = combo_value(self.type_combo)
        if design_type in {"Central Composite", "Box-Behnken", "Mixture"}:
            return "response-surface-designs"
        if design_type == "D-Optimal":
            return "factorial-designs"
        return "factorial-designs"

    def __init__(self, parent=None, design_type: str | None = None) -> None:
        super().__init__(None, "Create DOE Design", parent)
        self.type_combo = self.add_combo(
            "Design",
            ["Full Factorial", "3-Level Factorial", "Fractional Factorial", "Plackett-Burman Screening", "Central Composite", "Box-Behnken", "D-Optimal", "Mixture"],
            default=design_type or "Full Factorial",
        )
        self.add_label(
            "Define two levels for each factor. StatStudio randomizes runs and stores the design metadata "
            "so the analysis platform can code factors and build response-surface models."
        )
        self.factor_table = QTableWidget(2, 4)
        self.factor_table.setHorizontalHeaderLabels(["Factor", "Low", "High", "Units"])
        self.factor_table.horizontalHeader().setStretchLastSection(True)
        self.factor_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._set_factor_row(0, "A", 0.0, 1.0, "")
        self._set_factor_row(1, "B", 0.0, 1.0, "")
        self.add_row("Factors", self.factor_table)
        buttons = QHBoxLayout()
        add_button = QPushButton("Add factor")
        add_button.clicked.connect(self._add_factor)
        remove_button = QPushButton("Remove selected")
        remove_button.clicked.connect(self._remove_factor)
        buttons.addWidget(add_button)
        buttons.addWidget(remove_button)
        buttons.addStretch(1)
        holder = QWidget()
        holder.setLayout(buttons)
        self.add_row("", holder)
        self.replicates_spin = self.add_int("Replicates", 1, 1, 100)
        self.centers_spin = self.add_int("Center points", 0, 0, 100)
        self.randomize_check = self.add_bool("Randomize run order", True)
        self.seed_spin = self.add_int("Random seed", 42, 0, 2_000_000_000)
        self.resolution_combo = self.add_combo("Fractional resolution", ["Auto", "III", "IV", "V"], default="Auto")
        self.levels_spin = self.add_int("Factorial levels", 3, 2, 5)
        self.runs_combo = self.add_combo("Screening runs", ["8", "12", "16", "20", "24", "32", "44", "48", "64"], default="16")
        self.alpha_edit = self.add_text("CCD alpha (blank = rotatable)", "")
        self.name_edit = self.add_text("Table name", "")
        self.optimal_runs_spin = self.add_int("Optimal design runs", 12, 3, 500)
        self.optimal_criterion_combo = self.add_combo("Optimality criterion", ["D", "A", "I"], default="D")

    def _set_factor_row(self, row: int, name: str, low: float, high: float, units: str) -> None:
        self.factor_table.setItem(row, 0, QTableWidgetItem(name))
        self.factor_table.setItem(row, 1, QTableWidgetItem(str(low)))
        self.factor_table.setItem(row, 2, QTableWidgetItem(str(high)))
        self.factor_table.setItem(row, 3, QTableWidgetItem(units))

    def _add_factor(self) -> None:
        row = self.factor_table.rowCount()
        self.factor_table.insertRow(row)
        self._set_factor_row(row, chr(ord("A") + row) if row < 26 else f"F{row + 1}", 0.0, 1.0, "")

    def _remove_factor(self) -> None:
        rows = sorted({index.row() for index in self.factor_table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.factor_table.removeRow(row)

    def _factors(self) -> list[doe.Factor]:
        factors = []
        names = set()
        for row in range(self.factor_table.rowCount()):
            name_item = self.factor_table.item(row, 0)
            name = name_item.text().strip() if name_item else ""
            if not name:
                continue
            if name in names:
                raise ValueError(f"Duplicate factor name: {name}")
            names.add(name)
            try:
                low = float(self.factor_table.item(row, 1).text())
                high = float(self.factor_table.item(row, 2).text())
            except Exception as exc:
                raise ValueError(f"Factor {name}: enter numeric low and high levels.") from exc
            if high <= low:
                raise ValueError(f"Factor {name}: high level must be greater than low level.")
            units_item = self.factor_table.item(row, 3)
            factors.append(doe.Factor(name=name, low=low, high=high, units=units_item.text().strip() if units_item else ""))
        if len(factors) < 2:
            raise ValueError("Define at least two factors.")
        return factors

    def make_job(self):
        values = self._request()
        return lambda token, progress: self._run_request(values)

    def _request(self):
        factors = self._factors()
        return {
            "factors": factors,
            "design_type": combo_value(self.type_combo),
            "replicates": self.replicates_spin.value(),
            "centers": self.centers_spin.value(),
            "randomize": self.randomize_check.isChecked(),
            "seed": self.seed_spin.value(),
            "levels": self.levels_spin.value(),
            "resolution": combo_value(self.resolution_combo) or "IV",
            "runs": int(combo_value(self.runs_combo) or "16"),
            "alpha": text_value(self.alpha_edit),
            "optimal_runs": self.optimal_runs_spin.value(),
            "criterion": combo_value(self.optimal_criterion_combo) or "D",
        }

    @staticmethod
    def _run_request(values):
        factors = values["factors"]
        design_type = values["design_type"]
        replicates = values["replicates"]
        centers = values["centers"]
        randomize = values["randomize"]
        seed = values["seed"]
        if design_type == "Full Factorial":
            return doe.full_factorial(factors, replicates, centers, randomize, seed)
        if design_type == "3-Level Factorial":
            return doe.factorial_levels(factors, values["levels"], replicates, randomize, seed)
        if design_type == "Fractional Factorial":
            if len(factors) < 3:
                raise ValueError("Fractional factorial designs need at least three factors.")
            return doe.fractional_factorial(factors, values["resolution"], replicates, centers, randomize, seed)
        if design_type == "Plackett-Burman Screening":
            return doe.screening_design(factors, values["runs"], centers, randomize, seed)
        if design_type == "Central Composite":
            alpha = float(values["alpha"]) if values["alpha"] else None
            return doe.central_composite(factors, alpha, max(1, centers), replicates, randomize, seed)
        if design_type == "Box-Behnken":
            return doe.box_behnken(factors, max(1, centers), replicates, randomize, seed)
        if design_type == "D-Optimal":
            return optimal_doe.optimal_design(factors, values["optimal_runs"], values["criterion"], 20, seed)
        names = [factor.name for factor in factors]
        return optimal_doe.mixture_design(names, values["levels"], 1.0, seed)

    def compute(self) -> DataTable:
        factors = self._factors()
        design_type = combo_value(self.type_combo)
        replicates = self.replicates_spin.value()
        centers = self.centers_spin.value()
        randomize = self.randomize_check.isChecked()
        seed = self.seed_spin.value()
        if design_type == "Full Factorial":
            table = doe.full_factorial(factors, replicates, centers, randomize, seed)
        elif design_type == "3-Level Factorial":
            table = doe.factorial_levels(factors, self.levels_spin.value(), replicates, randomize, seed)
        elif design_type == "Fractional Factorial":
            if len(factors) < 3:
                raise ValueError("Fractional factorial designs need at least three factors.")
            table = doe.fractional_factorial(
                factors,
                combo_value(self.resolution_combo) or "IV",
                replicates,
                centers,
                randomize,
                seed,
            )
        elif design_type == "Plackett-Burman Screening":
            table = doe.screening_design(factors, int(combo_value(self.runs_combo) or "16"), centers, randomize, seed)
        elif design_type == "Central Composite":
            alpha_text = text_value(self.alpha_edit)
            alpha = float(alpha_text) if alpha_text else None
            table = doe.central_composite(factors, alpha, max(1, centers), replicates, randomize, seed)
        elif design_type == "Box-Behnken":
            table = doe.box_behnken(factors, max(1, centers), replicates, randomize, seed)
        elif design_type == "D-Optimal":
            table = optimal_doe.optimal_design(
                factors,
                self.optimal_runs_spin.value(),
                combo_value(self.optimal_criterion_combo) or "D",
                20,
                seed,
            )
        elif design_type == "Mixture":
            table = optimal_doe.mixture_design([factor.name for factor in factors], max(2, self.levels_spin.value()), 1.0, seed)
        else:
            raise ValueError("Unknown design type.")
        name = text_value(self.name_edit)
        if name:
            table.name = name
        return table

    def design_spec(self) -> dict:
        factors = self._factors()
        alpha_text = text_value(self.alpha_edit)
        return {
            "design_type": combo_value(self.type_combo),
            "factors": [factor.to_dict() for factor in factors],
            "replicates": self.replicates_spin.value(),
            "centers": self.centers_spin.value(),
            "randomize": self.randomize_check.isChecked(),
            "seed": self.seed_spin.value(),
            "resolution": combo_value(self.resolution_combo) or "IV",
            "levels": self.levels_spin.value(),
            "runs": int(combo_value(self.runs_combo) or "16"),
            "alpha": float(alpha_text) if alpha_text else None,
            "optimal_runs": self.optimal_runs_spin.value(),
            "criterion": combo_value(self.optimal_criterion_combo) or "D",
        }
