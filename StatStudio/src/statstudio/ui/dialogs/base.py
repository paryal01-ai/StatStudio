from __future__ import annotations

from typing import Any, Iterable, Sequence

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from statstudio.core.table import DataTable
from statstudio.ui.dialogs.window import IndependentDialog


class ColumnDragList(QListWidget):
    """A read-only list of column names that can be dragged onto role widgets."""

    def __init__(self, items: Iterable[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.addItems([str(item) for item in items])
        self.setDragEnabled(True)
        self.setDragDropMode(QListWidget.DragDropMode.DragOnly)
        self.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.setToolTip("Drag a column onto a graph role to assign it.")

    def mimeData(self, items) -> QMimeData:  # type: ignore[override]
        data = QMimeData()
        if items:
            data.setText(items[0].text())
        return data


class ColumnDropCombo(QComboBox):
    """A combo box that accepts a dragged column name and selects it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasText():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasText():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasText():
            text = event.mimeData().text().strip()
            index = self.findData(text)
            if index < 0:
                index = self.findText(text)
            if index >= 0:
                self.setCurrentIndex(index)
                event.acceptProposedAction()
                return
        super().dropEvent(event)


class ColumnDropZone(QFrame):
    """A drag-only graph role cell that holds one or more column names."""

    columns_changed = Signal(list)

    def __init__(
        self,
        label: str,
        columns: Iterable[str] | None = None,
        *,
        multi: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._label = label
        self._multi = multi
        self._columns: list[str] = []
        self.allowed_columns: set[str] | None = None
        self.setObjectName("ColumnDropZone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(34)
        self.setStyleSheet(
            "QFrame#ColumnDropZone {"
            "  border: 1px dashed #9aa4b2;"
            "  border-radius: 7px;"
            "  background: rgba(255, 255, 255, 220);"
            "}"
            "QFrame#ColumnDropZone:hover {"
            "  border-color: #4a7dbd;"
            "  background: rgba(240, 246, 255, 235);"
            "}"
        )
        self.setToolTip(f"Drag one or more columns onto {label}.")
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(7, 3, 7, 3)
        self._layout.setSpacing(4)
        self.set_columns(columns or [])

    def columns(self) -> list[str]:
        return list(self._columns)

    def set_multi(self, multi: bool) -> None:
        if self._multi == multi:
            return
        self._multi = multi
        if not multi and len(self._columns) > 1:
            self.set_columns(self._columns[:1])

    def column(self) -> str | None:
        return self._columns[0] if self._columns else None

    def set_column(self, column: str | None) -> None:
        self.set_columns([column] if column else [])

    def set_columns(self, columns: Iterable[str]) -> None:
        clean: list[str] = []
        for column in columns or []:
            name = str(column)
            if name and name not in clean:
                clean.append(name)
            if not self._multi:
                break
        if clean == self._columns:
            return
        self._columns = clean
        self._rebuild()
        self.columns_changed.emit(list(self._columns))

    def add_column(self, column: str) -> None:
        name = str(column).strip()
        if not name:
            return
        if self._multi:
            if name in self._columns:
                return
            self._columns.append(name)
        else:
            if self._columns == [name]:
                return
            self._columns = [name]
        self._rebuild()
        self.columns_changed.emit(list(self._columns))

    def remove_column(self, column: str) -> None:
        if column not in self._columns:
            return
        self._columns = [name for name in self._columns if name != column]
        self._rebuild()
        self.columns_changed.emit(list(self._columns))

    def clear(self) -> None:
        if not self._columns:
            return
        self._columns = []
        self._rebuild()
        self.columns_changed.emit([])

    def _clear_layout(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _rebuild(self) -> None:
        self._clear_layout()
        if not self._columns:
            placeholder = QLabel(self._label)
            placeholder.setStyleSheet("color: #8a93a0; background: transparent;")
            placeholder.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            self._layout.addWidget(placeholder)
        else:
            for name in self._columns:
                chip = QToolButton(self)
                chip.setText(f"{name} \u00d7")
                chip.setAutoRaise(True)
                chip.setCursor(Qt.CursorShape.PointingHandCursor)
                chip.setToolTip(f"Remove {name}")
                chip.setStyleSheet(
                    "QToolButton {"
                    "  border: 1px solid #c2cbd6;"
                    "  border-radius: 5px;"
                    "  padding: 1px 5px;"
                    "  background: #eef3fa;"
                    "  color: #263447;"
                    "}"
                    "QToolButton:hover { background: #dde9f8; }"
                )
                chip.clicked.connect(lambda _checked=False, column=name: self.remove_column(column))
                self._layout.addWidget(chip)
        self._layout.addStretch(1)
        self.updateGeometry()

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasText():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasText():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasText():
            column = event.mimeData().text().strip()
            if column and (self.allowed_columns is None or column in self.allowed_columns):
                self.add_column(column)
                event.acceptProposedAction()
                return
        super().dropEvent(event)


class CheckList(QListWidget):
    def __init__(self, items: Iterable[str], checked: Iterable[str] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        checked = set(checked or [])
        self.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        for name in items:
            item = QListWidgetItem(str(name))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if str(name) in checked else Qt.CheckState.Unchecked)
            self.addItem(item)

    def checked_items(self) -> list[str]:
        return [self.item(i).text() for i in range(self.count()) if self.item(i).checkState() == Qt.CheckState.Checked]

    def check_all(self, checked: bool = True) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for index in range(self.count()):
            self.item(index).setCheckState(state)

    def set_checked(self, items: Iterable[str]) -> None:
        wanted = {str(item) for item in items}
        for index in range(self.count()):
            item = self.item(index)
            item.setCheckState(Qt.CheckState.Checked if item.text() in wanted else Qt.CheckState.Unchecked)


class BaseDialog(IndependentDialog):
    def __init__(self, table: DataTable | None, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.table = table
        self.result: Any = None
        self._outer = QVBoxLayout(self)
        self._tabs = QTabWidget()
        self._outer.addWidget(self._tabs, 1)
        self._form = QFormLayout()
        self._add_page("Main")
        self._buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        self._outer.addWidget(self._buttons)
        self.setMinimumWidth(460)
        self._active_job = None
        from statstudio.ui.dialogs.help_topics import add_help_button, install_context_help

        self._help_button = add_help_button(self._buttons, self)
        install_context_help(self)

    def _add_page(self, title: str) -> QFormLayout:
        page = QWidget()
        form = QFormLayout(page)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._tabs.addTab(page, title)
        self._form = form
        return form

    def add_page(self, title: str) -> QFormLayout:
        return self._add_page(title)

    def select_page(self, page: int | str) -> None:
        if isinstance(page, int):
            index = page
        else:
            index = next(
                (position for position in range(self._tabs.count()) if self._tabs.tabText(position) == page),
                -1,
            )
        if 0 <= index < self._tabs.count():
            self._tabs.setCurrentIndex(index)

    def add_drag_drop_page(self, title: str, columns: Sequence[str]) -> tuple[QFormLayout, "ColumnDragList"]:
        """Create a page with draggable columns on the left and role inputs on the right."""
        page = QWidget()
        row = QHBoxLayout(page)
        palette = ColumnDragList(columns)
        palette.setFixedWidth(170)
        row.addWidget(palette, 0)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        row.addLayout(form, 1)
        self._tabs.addTab(page, title)
        self._form = form
        return form, palette

    @property
    def df(self):
        if self.table is None:
            raise ValueError("No data table selected.")
        return self.table.analysis_df(honor_modeling=True)

    def add_row(self, label: str, widget: QWidget) -> QWidget:
        self._form.addRow(label, widget)
        return widget

    def add_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet("color:#5a6270;")
        self._outer.insertWidget(0, label)
        return label

    def add_combo(
        self,
        label: str,
        items: Sequence[str],
        *,
        default: str | None = None,
        allow_none: bool = False,
        none_label: str = "(none)",
        drop_enabled: bool = False,
    ) -> QComboBox:
        combo = ColumnDropCombo() if drop_enabled else QComboBox()
        if allow_none:
            combo.addItem(none_label, None)
        for item in items:
            combo.addItem(str(item), str(item))
        if default is not None:
            index = combo.findData(default)
            if index >= 0:
                combo.setCurrentIndex(index)
        self.add_row(label, combo)
        return combo

    def add_multi(self, label: str, items: Sequence[str], checked: Sequence[str] | None = None) -> CheckList:
        widget = CheckList(items, checked)
        widget.setMaximumHeight(150)
        self.add_row(label, widget)
        return widget

    def add_int(self, label: str, value: int = 0, minimum: int = -1_000_000, maximum: int = 1_000_000) -> QSpinBox:
        widget = QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setValue(value)
        self.add_row(label, widget)
        return widget

    def add_float(self, label: str, value: float = 0.0, minimum: float = -1e12, maximum: float = 1e12, decimals: int = 4) -> QDoubleSpinBox:
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(decimals)
        widget.setValue(value)
        self.add_row(label, widget)
        return widget

    def add_text(self, label: str, value: str = "") -> QLineEdit:
        widget = QLineEdit(value)
        self.add_row(label, widget)
        return widget

    def add_bool(self, label: str, checked: bool = False) -> QCheckBox:
        widget = QCheckBox()
        widget.setChecked(checked)
        self.add_row(label, widget)
        return widget

    def make_job(self):
        """Return a pure worker callable, or None for a quick synchronous compute."""
        return None

    def accept(self) -> None:
        if self._active_job is not None:
            return
        try:
            job = self.make_job()
        except Exception as exc:
            QMessageBox.critical(self, "Analysis failed", str(exc))
            return
        if job is None:
            try:
                self.result = self.compute()
            except Exception as exc:
                QMessageBox.critical(self, "Analysis failed", str(exc))
                return
            super().accept()
            return

        from shiboken6 import isValid

        from statstudio.ui.jobs import start_job

        self.setEnabled(False)

        def completed(result) -> None:
            if not isValid(self):
                return
            self._active_job = None
            self.result = self.finish(result)
            self.setEnabled(True)
            QDialog.accept(self)

        def failed(message: str, details: str) -> None:
            if not isValid(self):
                return
            self._active_job = None
            self.setEnabled(True)
            QMessageBox.critical(self, "Analysis failed", f"{message}\n\n{details}".strip())

        def cancelled() -> None:
            if not isValid(self):
                return
            self._active_job = None
            self.setEnabled(True)

        self._active_job = start_job(
            self,
            self.windowTitle(),
            job,
            on_result=completed,
            on_error=failed,
            on_cancelled=cancelled,
        )

    def reject(self) -> None:
        if self._active_job is not None:
            return
        super().reject()

    def show_help(self) -> None:
        from statstudio.ui.dialogs.help_topics import dialog_help_topic, open_help

        open_help(self, dialog_help_topic(self))

    def compute(self) -> Any:
        raise NotImplementedError

    def require_table(self) -> DataTable:
        if self.table is None:
            raise ValueError("No data table selected.")
        return self.table

    def finish(self, result):
        if hasattr(result, "source_table"):
            result.source_table = self.table.name if self.table else ""
        return result

    def apply_kind(self, kind: str) -> None:
        """Select the sub-analysis that produced a saved report, when applicable."""

    def apply_params(self, params: dict[str, Any] | None) -> None:
        for key, value in (params or {}).items():
            widget = getattr(self, key, None)
            if widget is None:
                for suffix in ("_combo", "_spin", "_check", "_edit", "_text", "_list"):
                    candidate = getattr(self, f"{key}{suffix}", None)
                    if candidate is not None:
                        widget = candidate
                        break
            if widget is None:
                continue
            if isinstance(widget, QComboBox):
                if value is None:
                    index = widget.findData(None)
                else:
                    index = widget.findData(value)
                    if index < 0:
                        index = widget.findText(str(value))
                if index >= 0:
                    widget.setCurrentIndex(index)
                continue
            if value is None:
                continue
            if isinstance(widget, CheckList):
                widget.check_all(False)
                selected = {str(item) for item in value} if isinstance(value, (list, tuple, set)) else {str(value)}
                for index in range(widget.count()):
                    item = widget.item(index)
                    if item.text() in selected:
                        item.setCheckState(Qt.CheckState.Checked)
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.setValue(value)
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QLineEdit):
                widget.setText(str(value))


def text_value(widget: QLineEdit) -> str:
    return widget.text().strip()


def combo_value(widget: QComboBox) -> str | None:
    data = widget.currentData()
    return None if data is None else str(data)


def show_frame(parent: QWidget | None, title: str, frame, message: str = "") -> None:
    from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

    from statstudio.core import dtypes
    from statstudio.core.table import coerce_frame

    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.resize(820, 480)
    layout = QVBoxLayout(dialog)
    if message:
        layout.addWidget(QLabel(message))
    frame = coerce_frame(frame) if frame is not None else None
    if frame is None or frame.height == 0:
        layout.addWidget(QLabel("No rows."))
    else:
        display = frame.head(100)
        table = QTableWidget(display.height, len(display.columns))
        table.setHorizontalHeaderLabels([str(c) for c in display.columns])
        for row in range(display.height):
            values = display.row(row)
            for col in range(len(display.columns)):
                value = values[col]
                text = "" if dtypes.is_missing(value) else (f"{value:.6g}" if isinstance(value, float) else str(value))
                table.setItem(row, col, QTableWidgetItem(text))
        table.resizeColumnsToContents()
        layout.addWidget(table)
    close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    close.rejected.connect(dialog.reject)
    close.accepted.connect(dialog.accept)
    layout.addWidget(close)
    dialog.exec()
