from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QCompleter,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from statstudio.core.table import DataTable, format_value
from statstudio.ui import icons
from statstudio.ui.formula_editor import FormulaHighlighter, FormulaTextEdit, completion_model
from statstudio.ui.table_view import DataTableView
from statstudio.ui.window_controls import WindowControls


class DoubleClickLabel(QLabel):
    double_clicked = Signal()

    def mouseDoubleClickEvent(self, event) -> None:
        self.double_clicked.emit()
        event.accept()


class TableNameEdit(QLineEdit):
    cancelled = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class TableDocument(QWidget):
    rename_requested = Signal(str)
    minimize_requested = Signal()
    maximize_requested = Signal()
    delete_requested = Signal()
    filter_requested = Signal(str)
    filter_cleared = Signal()
    formula_requested = Signal(str, str)

    def __init__(self, table: DataTable, view: DataTableView, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.table = table
        self.view = view
        self.setObjectName("tableDocument")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.header = QFrame()
        self.header.setObjectName("documentHeader")
        row = QHBoxLayout(self.header)
        row.setContentsMargins(9, 4, 6, 4)
        row.setSpacing(8)
        self.title_label = DoubleClickLabel(table.name)
        self.title_label.setObjectName("documentTitle")
        self.title_label.setToolTip("Double-click to rename this table")
        self.title_label.double_clicked.connect(self.begin_rename)
        self.title_edit = TableNameEdit(table.name)
        self.title_edit.setVisible(False)
        self.title_edit.setMinimumWidth(180)
        self.title_edit.returnPressed.connect(self.commit_rename)
        self.title_edit.editingFinished.connect(self.commit_rename)
        self.title_edit.cancelled.connect(self.cancel_rename)
        self.meta_label = QLabel("")
        self.meta_label.setObjectName("documentMeta")
        row.addWidget(self.title_label)
        row.addWidget(self.meta_label)
        row.addWidget(self.title_edit, 1)
        row.addStretch(1)
        self.window_controls = WindowControls()
        self.window_controls.minimize_requested.connect(self.minimize_requested.emit)
        self.window_controls.maximize_requested.connect(self.maximize_requested.emit)
        self.window_controls.delete_requested.connect(self.delete_requested.emit)
        row.addWidget(self.window_controls)
        layout.addWidget(self.header)

        filter_bar = QFrame()
        filter_bar.setObjectName("subToolbar")
        filter_row = QHBoxLayout(filter_bar)
        filter_row.setContentsMargins(9, 3, 9, 3)
        filter_row.setSpacing(6)
        filter_label = QLabel("Filter")
        filter_label.setProperty("role", "muted")
        filter_row.addWidget(filter_label)
        self.filter_edit = QLineEdit(table.row_filter or "")
        self.filter_edit.setPlaceholderText('Filter expression, e.g. col("x") > 5')
        self.filter_edit.returnPressed.connect(self._apply_filter)
        filter_row.addWidget(self.filter_edit, 1)
        apply_filter = QPushButton("Apply")
        icons.set_button_icon(apply_filter, "check")
        apply_filter.setToolTip("Apply the row filter")
        apply_filter.clicked.connect(self._apply_filter)
        clear_filter = QPushButton("Clear")
        clear_filter.setProperty("quiet", "true")
        clear_filter.clicked.connect(self._clear_filter)
        filter_row.addWidget(apply_filter)
        filter_row.addWidget(clear_filter)
        layout.addWidget(filter_bar)

        formula_bar = QFrame()
        formula_bar.setObjectName("subToolbar")
        formula_row = QHBoxLayout(formula_bar)
        formula_row.setContentsMargins(9, 3, 9, 3)
        formula_row.setSpacing(6)
        formula_label = QLabel("Formula")
        formula_label.setProperty("role", "muted")
        formula_row.addWidget(formula_label)
        self.formula_edit = FormulaTextEdit()
        self.formula_edit.setMaximumHeight(42)
        self.formula_edit.setPlaceholderText("Selected cell or column formula")
        model, insert_map = completion_model(table.columns)
        self._formula_completer = QCompleter(model, self)
        self.formula_edit.set_completer(self._formula_completer, insert_map)
        self._formula_highlighter = FormulaHighlighter(self.formula_edit.document())
        formula_row.addWidget(self.formula_edit, 1)
        apply_formula = QPushButton("Apply")
        icons.set_button_icon(apply_formula, "check")
        apply_formula.setToolTip("Apply the formula to the selected column or cell")
        apply_formula.clicked.connect(self._apply_formula)
        formula_row.addWidget(apply_formula)
        layout.addWidget(formula_bar)
        layout.addWidget(view, 1)
        view.selectionModel().currentChanged.connect(lambda *_: self._sync_formula_bar())
        self._install_help()
        self._sync_formula_bar()
        self.refresh_meta()

    def _install_help(self) -> None:
        from statstudio.ui.dialogs.help_topics import install_context_help

        install_context_help(self, "table-editing")

    def _apply_filter(self) -> None:
        self.filter_requested.emit(self.filter_edit.text().strip())

    def _clear_filter(self) -> None:
        self.filter_edit.clear()
        self.filter_cleared.emit()

    def _selected_column(self) -> str | None:
        index = self.view.currentIndex()
        if not index.isValid():
            return None
        return self.view.model().column_name(index.column())

    def _sync_formula_bar(self) -> None:
        index = self.view.currentIndex()
        if not index.isValid():
            self.formula_edit.clear()
            return
        column = self.view.model().column_name(index.column())
        if column is None:
            self.formula_edit.clear()
            return
        spec = self.table.specs.get(column)
        if spec is not None and spec.formula:
            self.formula_edit.setPlainText(spec.formula)
            return
        row_ids = self.view.model().row_ids([index.row()])
        if not row_ids:
            self.formula_edit.clear()
            return
        row_id = row_ids[0]
        frame = self.table.data
        if column in frame.columns:
            try:
                position = int(row_id)
            except (TypeError, ValueError):
                position = None
            if position is not None and 0 <= position < frame.height:
                self.formula_edit.setPlainText(format_value(spec, frame[column][position]))
            else:
                self.formula_edit.clear()
        else:
            self.formula_edit.clear()

    def _apply_formula(self) -> None:
        index = self.view.currentIndex()
        if not index.isValid():
            return
        column = self.view.model().column_name(index.column())
        if column is None:
            return
        text = self.formula_edit.toPlainText().strip()
        spec = self.table.specs.get(column)
        if spec is not None and spec.formula:
            self.formula_requested.emit(column, text)
        else:
            self.view.model().setData(index, text, Qt.ItemDataRole.EditRole)

    def refresh_bars(self) -> None:
        self.filter_edit.setText(self.table.row_filter or "")
        self._sync_formula_bar()
        self.refresh_meta()

    def refresh_meta(self) -> None:
        parts = [f"{len(self.table)} rows \u00d7 {len(self.table.columns)} columns"]
        if self.table.row_filter:
            parts.append("filtered")
        if self.table.modified:
            parts.append("modified")
        self.meta_label.setText("  \u00b7  ".join(parts))

    def set_title(self, title: str) -> None:
        if not self.title_edit.isVisible():
            self.title_label.setText(title)
        self.title_edit.setText(title)
        self.refresh_meta()

    def begin_rename(self) -> None:
        self.title_label.setVisible(False)
        self.title_edit.setText(self.table.name)
        self.title_edit.setVisible(True)
        self.title_edit.selectAll()
        self.title_edit.setFocus(Qt.FocusReason.MouseFocusReason)

    def cancel_rename(self) -> None:
        self.title_edit.setVisible(False)
        self.title_label.setVisible(True)

    def commit_rename(self) -> None:
        if not self.title_edit.isVisible():
            return
        name = self.title_edit.text().strip()
        self.title_edit.setVisible(False)
        self.title_label.setVisible(True)
        if name and name != self.table.name:
            self.rename_requested.emit(name)
        else:
            self.title_edit.setText(self.table.name)
