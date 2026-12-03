from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from statstudio.stats.encoding import (
    CONTINUOUS,
    ENCODING_LABELS,
    HIGH_CARDINALITY_CUTOFF,
    NONE,
    ROLE_ENCODINGS,
    ROLE_LABELS,
    ROLES,
    EncodingSpec,
    suggest_encoding,
)


class EncodingReviewDialog(QDialog):
    """Let the user override role/encoding for each predictor before modeling."""

    def __init__(
        self,
        specs: list[EncodingSpec],
        counts: dict[str, int] | None = None,
        numeric: dict[str, bool] | None = None,
        parent=None,
        allow_none: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Review Predictor Encoding")
        self._specs = [EncodingSpec.from_dict(spec.to_dict()) for spec in specs]
        self._counts = dict(counts or {})
        self._numeric = dict(numeric or {})
        self._allow_none = bool(allow_none)
        self._role_combos: list[QComboBox] = []
        self._encoding_combos: list[QComboBox] = []
        self._order_edits: list[QLineEdit] = []

        layout = QVBoxLayout(self)
        if self._allow_none:
            intro_text = (
                "Tree models use categorical predictors as-is by default. Choose an encoding to "
                "transform a predictor; encoders are fit on the training data only."
            )
        else:
            intro_text = (
                "Each predictor is encoded automatically. Override the role or encoding below if needed; "
                "encoders are fit on the training data only. Nominal columns with more than "
                f"{HIGH_CARDINALITY_CUTOFF} levels default to frequency encoding."
            )
        intro = QLabel(intro_text)
        intro.setWordWrap(True)
        intro.setStyleSheet("color:#5a6270;")
        layout.addWidget(intro)

        self._table = QTableWidget(len(self._specs), 5, self)
        self._table.setHorizontalHeaderLabels(["Predictor", "Role", "Encoding", "Levels", "Level order"])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._table, 1)

        for row, spec in enumerate(self._specs):
            count = self._counts.get(spec.column)
            self._table.setItem(row, 0, QTableWidgetItem(spec.column))
            role_combo = QComboBox(self._table)
            roles = [
                role
                for role in ROLES
                if role != CONTINUOUS or self._numeric.get(spec.column, True)
            ]
            for role in roles:
                role_combo.addItem(ROLE_LABELS.get(role, role.title()), role)
            role_combo.setCurrentIndex(max(0, role_combo.findData(spec.role)))
            encoding_combo = QComboBox(self._table)
            self._fill_encodings(encoding_combo, spec.role, spec.encoding, count or 0)
            role_combo.currentIndexChanged.connect(
                lambda _index, combo=encoding_combo, role_widget=role_combo, total=count or 0: self._on_role_changed(
                    combo, role_widget, total
                )
            )
            order_edit = QLineEdit(", ".join(spec.order) if spec.role != CONTINUOUS else "", self._table)
            order_edit.setPlaceholderText("optional, comma-separated")
            order_edit.setEnabled(spec.role != CONTINUOUS)
            role_combo.currentIndexChanged.connect(
                lambda _index, edit=order_edit, role_widget=role_combo: edit.setEnabled(
                    str(role_widget.currentData()) != CONTINUOUS
                )
            )
            self._table.setCellWidget(row, 1, role_combo)
            self._table.setCellWidget(row, 2, encoding_combo)
            self._table.setItem(row, 3, QTableWidgetItem("" if count is None else str(count)))
            self._table.setCellWidget(row, 4, order_edit)
            self._role_combos.append(role_combo)
            self._encoding_combos.append(encoding_combo)
            self._order_edits.append(order_edit)

        self._table.resizeRowsToContents()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.setMinimumWidth(720)

    def _fill_encodings(self, combo: QComboBox, role: str, selected: str, count: int) -> None:
        combo.blockSignals(True)
        combo.clear()
        options = [
            encoding
            for encoding in ROLE_ENCODINGS.get(role, ())
            if self._allow_none or encoding != NONE
        ]
        for encoding in options:
            combo.addItem(ENCODING_LABELS.get(encoding, encoding.title()), encoding)
        index = combo.findData(selected)
        if index < 0:
            family = "cart" if self._allow_none else ""
            suggested = suggest_encoding(role, count, family)
            if suggested not in options:
                suggested = options[0] if options else ""
            index = combo.findData(suggested)
        combo.setCurrentIndex(max(0, index))
        combo.blockSignals(False)

    def _on_role_changed(self, encoding_combo: QComboBox, role_widget: QComboBox, count: int) -> None:
        role = str(role_widget.currentData())
        current = str(encoding_combo.currentData() or "")
        self._fill_encodings(encoding_combo, role, current, count)

    def specs(self) -> list[EncodingSpec]:
        resolved: list[EncodingSpec] = []
        for spec, role_combo, encoding_combo, order_edit in zip(
            self._specs, self._role_combos, self._encoding_combos, self._order_edits
        ):
            role = str(role_combo.currentData() or spec.role)
            encoding = str(encoding_combo.currentData() or spec.encoding)
            order = list(spec.order)
            if role != CONTINUOUS:
                parsed = [part.strip() for part in order_edit.text().split(",") if part.strip()]
                if parsed:
                    order = parsed
            resolved.append(EncodingSpec(column=spec.column, role=role, encoding=encoding, order=order))
        return resolved
