from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from statstudio.stats import custom_doe
from statstudio.ui.dialogs.base import CheckList, BaseDialog, combo_value, text_value


class CustomDesignDialog(BaseDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(None, "Custom Design", parent)
        self.setMinimumWidth(760)
        self.preview_widget: QTableWidget | None = None
        self.preview_design = None
        self.design_spec: custom_doe.CustomDesignSpec | None = None
        self._design_job = None
        self._build_responses_page()
        self._build_factors_page()
        self._build_model_page()
        self._build_constraints_page()
        self._build_generation_page()
        self._build_preview_page()
        self._refresh_terms()
        self._refresh_constraint_columns()
        ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok is not None:
            ok.setText("Make Table")
        make_button = QPushButton("Make Design")
        self._buttons.addButton(make_button, QDialogButtonBox.ButtonRole.ActionRole)
        make_button.clicked.connect(self.make_design)

    # ------------------------------------------------------------ responses
    def _build_responses_page(self) -> None:
        self._add_page("Responses")
        self.add_label(
            "Add one or more responses. Goals and limits are saved with the design so they can be used "
            "by the profiler and multi-response optimization later."
        )
        self.response_table = QTableWidget(1, 7)
        self.response_table.setHorizontalHeaderLabels(
            ["Response", "Goal", "Lower", "Upper", "Target", "Importance", "Units"]
        )
        self.response_table.horizontalHeader().setStretchLastSection(True)
        self.response_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._set_response_row(0, "Response", "None", "", "", "", "1", "")
        self.add_row("Responses", self.response_table)
        buttons = QHBoxLayout()
        add_button = QPushButton("Add response")
        add_button.clicked.connect(self._add_response)
        remove_button = QPushButton("Remove selected")
        remove_button.clicked.connect(self._remove_response)
        buttons.addWidget(add_button)
        buttons.addWidget(remove_button)
        buttons.addStretch(1)
        holder = QWidget()
        holder.setLayout(buttons)
        self.add_row("", holder)

    def _set_response_row(
        self,
        row: int,
        name: str,
        goal: str,
        lower: str,
        upper: str,
        target: str,
        importance: str,
        units: str,
    ) -> None:
        for column, value in enumerate([name, goal, lower, upper, target, importance, units]):
            self.response_table.setItem(row, column, QTableWidgetItem(str(value)))

    def _add_response(self) -> None:
        row = self.response_table.rowCount()
        self.response_table.insertRow(row)
        self._set_response_row(row, f"Response {row + 1}", "None", "", "", "", "1", "")

    def _remove_response(self) -> None:
        rows = sorted({index.row() for index in self.response_table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.response_table.removeRow(row)
        if self.response_table.rowCount() == 0:
            self.response_table.setRowCount(1)
            self._set_response_row(0, "Response", "None", "", "", "", "1", "")

    # -------------------------------------------------------------- factors
    def _build_factors_page(self) -> None:
        self._add_page("Factors")
        self.add_label(
            "Continuous factors use low/high levels. Categorical and blocking factors use comma-separated "
            "levels. A blocking factor is added automatically to the design model."
        )
        self.factor_table = QTableWidget(2, 6)
        self.factor_table.setHorizontalHeaderLabels(["Factor", "Role", "Low", "High", "Levels (cat/block)", "Units"])
        self.factor_table.horizontalHeader().setStretchLastSection(True)
        self.factor_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._set_factor_row(0, "A", "continuous", "0", "1", "", "")
        self._set_factor_row(1, "B", "continuous", "0", "1", "", "")
        self.add_row("Factors", self.factor_table)
        buttons = QHBoxLayout()
        for label, role in [
            ("Add continuous", "continuous"),
            ("Add categorical", "categorical"),
            ("Add blocking", "blocking"),
        ]:
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, value=role: self._add_factor(value))
            buttons.addWidget(button)
        remove_button = QPushButton("Remove selected")
        remove_button.clicked.connect(self._remove_factor)
        buttons.addWidget(remove_button)
        buttons.addStretch(1)
        holder = QWidget()
        holder.setLayout(buttons)
        self.add_row("", holder)

    def _set_factor_row(self, row: int, name: str, role: str, low: str, high: str, levels: str, units: str) -> None:
        for column, value in enumerate([name, role, low, high, levels, units]):
            self.factor_table.setItem(row, column, QTableWidgetItem(str(value)))

    def _add_factor(self, role: str = "continuous") -> None:
        row = self.factor_table.rowCount()
        self.factor_table.insertRow(row)
        name = chr(ord("A") + row) if row < 26 else f"F{row + 1}"
        if role == "continuous":
            self._set_factor_row(row, name, role, "0", "1", "", "")
        elif role == "categorical":
            self._set_factor_row(row, name, role, "", "", "Level 1, Level 2", "")
        else:
            self._set_factor_row(row, name, role, "", "", "Block 1, Block 2", "")
        self._refresh_terms()
        self._refresh_constraint_columns()

    def _remove_factor(self) -> None:
        rows = sorted({index.row() for index in self.factor_table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.factor_table.removeRow(row)
        if self.factor_table.rowCount() == 0:
            self.factor_table.setRowCount(1)
            self._set_factor_row(0, "A", "continuous", "0", "1", "", "")
        self._refresh_terms()
        self._refresh_constraint_columns()

    # ---------------------------------------------------------------- model
    def _build_model_page(self) -> None:
        self._add_page("Model")
        self.add_label(
            "Choose the terms the design must estimate. Quadratic terms are available for continuous "
            "factors only. Blocking terms are added automatically."
        )
        self.term_list = CheckList([])
        self.term_list.setMaximumHeight(220)
        self.add_row("Terms", self.term_list)
        buttons = QHBoxLayout()
        for label, mode in [
            ("Refresh terms", "refresh"),
            ("Main effects", "main"),
            ("2-factor interactions", "interaction"),
            ("Quadratic terms", "quadratic"),
            ("Full quadratic", "all"),
        ]:
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, value=mode: self._select_terms(value))
            buttons.addWidget(button)
        holder = QWidget()
        holder.setLayout(buttons)
        self.add_row("", holder)

    def _factor_specs(self, strict: bool = True) -> list[custom_doe.CustomFactor]:
        factors: list[custom_doe.CustomFactor] = []
        names: set[str] = set()
        for row in range(self.factor_table.rowCount()):
            name_item = self.factor_table.item(row, 0)
            name = name_item.text().strip() if name_item else ""
            if not name:
                continue
            if name in names:
                raise ValueError(f"Duplicate factor name: {name}")
            names.add(name)
            role_item = self.factor_table.item(row, 1)
            role = role_item.text().strip().lower() if role_item else "continuous"
            levels_item = self.factor_table.item(row, 4)
            levels = [item.strip() for item in (levels_item.text().split(",") if levels_item else []) if item.strip()]
            units_item = self.factor_table.item(row, 5)
            units = units_item.text().strip() if units_item else ""
            if role == "continuous":
                try:
                    low = float(self.factor_table.item(row, 2).text())
                    high = float(self.factor_table.item(row, 3).text())
                except Exception as exc:
                    raise ValueError(f"Factor {name}: enter numeric low and high levels.") from exc
                factors.append(custom_doe.CustomFactor(name, role="continuous", low=low, high=high, units=units))
            else:
                if strict and len(levels) < 2:
                    raise ValueError(f"Factor {name}: enter at least two levels.")
                factors.append(custom_doe.CustomFactor(name, role=role, levels=levels, units=units))
        if strict and not factors:
            raise ValueError("Define at least one factor.")
        return factors

    def _refresh_terms(self) -> None:
        try:
            factors = self._factor_specs(False)
            terms = custom_doe.default_terms(factors)
        except Exception:
            terms = []
        self.term_list.clear()
        for term in terms:
            item = QListWidgetItem(term)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.term_list.addItem(item)

    def _select_terms(self, mode: str) -> None:
        if mode == "refresh":
            self._refresh_terms()
            return
        for index in range(self.term_list.count()):
            item = self.term_list.item(index)
            text = item.text()
            if mode == "main":
                checked = "*" not in text and "^" not in text
            elif mode == "interaction":
                checked = "*" in text and "^" not in text
            elif mode == "quadratic":
                checked = "^2" in text
            else:
                checked = True
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)

    def _terms(self) -> list[str]:
        return self.term_list.checked_items() if hasattr(self.term_list, "checked_items") else []

    # ----------------------------------------------------------- constraints
    def _build_constraints_page(self) -> None:
        self._add_page("Constraints")
        self.add_label(
            "Optional linear constraints use actual factor values, for example A + B <= 12. "
            "Only continuous factors can be used."
        )
        self.constraint_table = QTableWidget(0, 2)
        self.add_row("Constraints", self.constraint_table)
        buttons = QHBoxLayout()
        add_button = QPushButton("Add constraint")
        add_button.clicked.connect(self._add_constraint)
        remove_button = QPushButton("Remove selected")
        remove_button.clicked.connect(self._remove_constraint)
        buttons.addWidget(add_button)
        buttons.addWidget(remove_button)
        buttons.addStretch(1)
        holder = QWidget()
        holder.setLayout(buttons)
        self.add_row("", holder)

    def _refresh_constraint_columns(self) -> None:
        try:
            continuous = [factor.name for factor in self._factor_specs(False) if factor.role == "continuous"]
        except Exception:
            continuous = []
        self.constraint_table.clear()
        self.constraint_table.setColumnCount(len(continuous) + 2)
        self.constraint_table.setHorizontalHeaderLabels(continuous + ["Relation", "Bound"])
        self.constraint_table.setRowCount(0)

    def _add_constraint(self) -> None:
        row = self.constraint_table.rowCount()
        self.constraint_table.insertRow(row)
        for column in range(self.constraint_table.columnCount() - 2):
            self.constraint_table.setItem(row, column, QTableWidgetItem("0"))
        self.constraint_table.setItem(row, self.constraint_table.columnCount() - 2, QTableWidgetItem("<="))
        self.constraint_table.setItem(row, self.constraint_table.columnCount() - 1, QTableWidgetItem("0"))

    def _remove_constraint(self) -> None:
        rows = sorted({index.row() for index in self.constraint_table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.constraint_table.removeRow(row)

    def _constraints(self) -> list[custom_doe.LinearConstraint]:
        constraints: list[custom_doe.LinearConstraint] = []
        factor_columns = self.constraint_table.columnCount() - 2
        if factor_columns <= 0:
            return constraints
        for row in range(self.constraint_table.rowCount()):
            coefficients: dict[str, float] = {}
            for column in range(factor_columns):
                header = self.constraint_table.horizontalHeaderItem(column)
                name = header.text() if header else ""
                item = self.constraint_table.item(row, column)
                text = item.text().strip() if item else "0"
                try:
                    value = float(text or 0)
                except Exception as exc:
                    raise ValueError(f"Constraint row {row + 1}: coefficient for {name} must be numeric.") from exc
                if abs(value) > 1e-12:
                    coefficients[name] = value
            if not coefficients:
                continue
            relation_item = self.constraint_table.item(row, factor_columns)
            bound_item = self.constraint_table.item(row, factor_columns + 1)
            relation = relation_item.text().strip() if relation_item else "<="
            try:
                bound = float(bound_item.text().strip() if bound_item else "0")
            except Exception as exc:
                raise ValueError(f"Constraint row {row + 1}: bound must be numeric.") from exc
            constraints.append(custom_doe.LinearConstraint(coefficients, relation, bound))
        return constraints

    # ------------------------------------------------------------ generation
    def _build_generation_page(self) -> None:
        self._add_page("Design Generation")
        self.add_label(
            "The optimal runs are the treatment design. Center and replicate runs are added to that design. "
            "A positive block size creates balanced random blocks; a blocking factor overrides it."
        )
        self.criterion_combo = self.add_combo("Optimality criterion", ["D-optimal", "A-optimal", "I-optimal"], default="D-optimal")
        self.runs_spin = self.add_int("Optimal runs", 12, 1, 500)
        self.centers_spin = self.add_int("Center points", 0, 0, 100)
        self.replicates_spin = self.add_int("Replicate runs", 0, 0, 100)
        self.block_size_spin = self.add_int("Random block size (0 = none)", 0, 0, 100)
        self.starts_spin = self.add_int("Number of starts", 5, 1, 200)
        self.randomize_check = self.add_bool("Randomize run order", True)
        self.seed_spin = self.add_int("Random seed", 42, 0, 2_000_000_000)
        self.name_edit = self.add_text("Table name", "Custom Design")

    # --------------------------------------------------------------- preview
    def _build_preview_page(self) -> None:
        self._add_page("Preview")
        self.preview_summary = QLabel("Click Make Design to preview the custom design.")
        self.preview_summary.setWordWrap(True)
        self.preview_summary.setStyleSheet("color:#3c4654;")
        self.add_row("Summary", self.preview_summary)
        self.preview_widget = QTableWidget(0, 0)
        self.preview_widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.add_row("Design", self.preview_widget)

    def _responses(self) -> list[custom_doe.ResponseSpec]:
        responses: list[custom_doe.ResponseSpec] = []
        names: set[str] = set()
        for row in range(self.response_table.rowCount()):
            name_item = self.response_table.item(row, 0)
            name = name_item.text().strip() if name_item else ""
            if not name:
                continue
            if name in names:
                raise ValueError(f"Duplicate response name: {name}")
            names.add(name)
            values = [self.response_table.item(row, column) for column in range(7)]
            texts = [item.text().strip() if item else "" for item in values]
            goal = texts[1] or "None"
            try:
                lower = float(texts[2]) if texts[2] else None
                upper = float(texts[3]) if texts[3] else None
                target = float(texts[4]) if texts[4] else None
                importance = float(texts[5] or 1)
            except Exception as exc:
                raise ValueError(f"Response {name}: limits and importance must be numeric.") from exc
            responses.append(
                custom_doe.ResponseSpec(
                    name=name,
                    goal=goal,
                    lower=lower,
                    upper=upper,
                    target=target,
                    importance=importance,
                    units=texts[6],
                )
            )
        if not responses:
            raise ValueError("Define at least one response.")
        return responses

    def _spec(self) -> custom_doe.CustomDesignSpec:
        criteria = {"D-optimal": "D", "A-optimal": "A", "I-optimal": "I"}
        factors = self._factor_specs()
        terms = self._terms()
        if not terms:
            terms = custom_doe.default_terms(factors)
        return custom_doe.CustomDesignSpec(
            factors=factors,
            responses=self._responses(),
            terms=terms,
            criterion=criteria.get(combo_value(self.criterion_combo) or "D-optimal", "D"),
            runs=self.runs_spin.value(),
            center_points=self.centers_spin.value(),
            replicate_runs=self.replicates_spin.value(),
            block_size=self.block_size_spin.value(),
            randomize=self.randomize_check.isChecked(),
            seed=self.seed_spin.value(),
            starts=self.starts_spin.value(),
            constraints=self._constraints(),
            name=text_value(self.name_edit) or "Custom Design",
        )

    def _show_design(self, spec, table) -> None:
        self._design_job = None
        self.design_spec = spec
        self.preview_design = table
        evaluation = table.metadata["design"]["evaluation"]
        blocks = table.metadata["design"].get("block_levels") or []
        summary = (
            f"{table.name}: {len(table)} runs, {evaluation['model_columns']} treatment columns, "
            f"rank {evaluation['rank']}. D-efficiency {evaluation['d_efficiency']:.1f}%; "
            f"A trace {evaluation['a_criterion']:.3f}; I average variance {evaluation['i_criterion']:.3f}; "
            f"max |correlation| {evaluation['max_correlation']:.3f}."
        )
        if blocks:
            summary += f" Blocks: {', '.join(blocks)}."
        self.preview_summary.setText(summary)
        display = table.data.head(100)
        self.preview_widget.setRowCount(display.height)
        self.preview_widget.setColumnCount(display.width)
        self.preview_widget.setHorizontalHeaderLabels([str(column) for column in display.columns])
        for row in range(display.height):
            values = display.row(row)
            for column, name in enumerate(display.columns):
                value = values[column]
                if value is None or (isinstance(value, float) and value != value):
                    text = ""
                elif isinstance(value, float):
                    text = f"{value:.6g}"
                else:
                    text = str(value)
                self.preview_widget.setItem(row, column, QTableWidgetItem(text))
        self.preview_widget.resizeColumnsToContents()
        self._tabs.setCurrentIndex(self._tabs.count() - 1)

    def make_design(self) -> None:
        try:
            spec = self._spec()
        except Exception as exc:
            QMessageBox.critical(self, "Custom Design", str(exc))
            return
        from statstudio.ui.jobs import start_job

        def failed(message: str, details: str) -> None:
            self._design_job = None
            QMessageBox.critical(self, "Custom Design", f"{message}\n\n{details}".strip())

        self._design_job = start_job(
            self,
            "Building Custom Design",
            lambda token, progress: custom_doe.build_custom_design(spec),
            on_result=lambda table: self._show_design(spec, table),
            on_error=failed,
            on_cancelled=lambda: setattr(self, "_design_job", None),
        )

    def make_job(self):
        spec = self._spec()
        return lambda token, progress: custom_doe.build_custom_design(spec)

    def compute(self):
        spec = self._spec()
        table = custom_doe.build_custom_design(spec)
        self.design_spec = spec
        return table
