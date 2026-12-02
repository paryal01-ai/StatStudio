from __future__ import annotations

import math
from typing import Any

import polars as pl
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont

from statstudio.core import dtypes
from statstudio.core.table import DataTable, format_value


class DataFrameModel(QAbstractTableModel):
    cell_edited = Signal(object, str, object, object)  # row_id, column, old, new
    structure_changed = Signal(object)  # snapshot before auto-created rows/columns
    sort_changed = Signal(list, list)  # previous sort spec, new sort spec

    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(parent)
        self.table = table
        self._frame = pl.DataFrame()
        self._row_ids: list[Any] = []
        self._columns: list[str] = []
        self._virtual_rows = 100
        self._virtual_cols = 10
        self.refresh()

    def refresh(self) -> None:
        self.beginResetModel()
        self.table.prune_row_states()
        self._frame = self.table.display_df()
        self._row_ids = self.table.display_row_ids()
        self._columns = [c for c in self.table.columns if c not in self.table.hidden_columns]
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else self._frame.height + self._virtual_rows

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._columns) + self._virtual_cols

    def _can_edit_virtual(self) -> bool:
        return not self.table.row_filter and not self.table.sort_spec and not self.table.hidden_columns

    def expand_rows(self, count: int = 200) -> None:
        start = self.rowCount()
        self.beginInsertRows(QModelIndex(), start, start + count - 1)
        self._virtual_rows += count
        self.endInsertRows()

    def expand_columns(self, count: int = 10) -> None:
        start = self.columnCount()
        self.beginInsertColumns(QModelIndex(), start, start + count - 1)
        self._virtual_cols += count
        self.endInsertColumns()

    def flags(self, index: QModelIndex):
        flags = super().flags(index)
        if not index.isValid():
            return flags
        if index.row() >= self._frame.height or index.column() >= len(self._columns):
            if self._can_edit_virtual():
                flags |= Qt.ItemFlag.ItemIsEditable
            return flags
        spec = self.table.specs.get(self._columns[index.column()])
        if spec is None or not spec.formula:
            flags |= Qt.ItemFlag.ItemIsEditable
        return flags

    def ensure_columns(self, col: int) -> bool:
        if not self._can_edit_virtual() or col < len(self._columns):
            return False
        for _ in range(col - len(self._columns) + 1):
            base = f"Column {len(self.table.columns) + 1}"
            name = base
            suffix = 2
            while name in self.table.columns:
                name = f"{base} ({suffix})"
                suffix += 1
            self.table.insert_column(name, [None] * self.table.data.height)
        self.refresh()
        return True

    def _materialize(self, row: int, col: int) -> tuple[Any, str] | None:
        if not self._can_edit_virtual():
            return None
        if col >= len(self._columns):
            if not self.ensure_columns(col):
                return None
        if row >= self._frame.height:
            self.table.ensure_rows(row + 1)
        self.refresh()
        if row >= self._frame.height or col >= len(self._columns):
            return None
        return self._row_ids[row], self._columns[col]

    def _parse(self, column: str, text: str) -> Any:
        series = self.table.data[column]
        dtype = series.dtype
        if dtypes.is_temporal(dtype):
            if not text:
                return None
            return pl.Series([text]).str.to_datetime(strict=False).item()
        if dtypes.is_integer(dtype):
            if not text:
                return None
            try:
                return int(text)
            except ValueError:
                return float(text)
        if dtypes.is_numeric(dtype):
            return float(text) if text else None
        return text

    def setData(self, index: QModelIndex, value: Any, role: int = Qt.ItemDataRole.EditRole) -> bool:
        if role != Qt.ItemDataRole.EditRole or not index.isValid():
            return False
        row, col = index.row(), index.column()
        structure_before = None
        if row >= self._frame.height or col >= len(self._columns):
            structure_before = self.table.copy()
            materialized = self._materialize(row, col)
            if materialized is None:
                return False
            label, column = materialized
            row = self._row_ids.index(label)
            col = self._columns.index(column)
        column = self._columns[col]
        spec = self.table.specs.get(column)
        if spec is not None and spec.formula:
            return False
        label = self._row_ids[row]
        text = str(value).strip() if value is not None else ""
        try:
            parsed = self._parse(column, text)
        except Exception:
            return False
        old = self._frame[column][row]
        if dtypes.is_integer(self.table.data[column].dtype) and isinstance(parsed, float):
            if math.isnan(parsed):
                return False
            if parsed.is_integer():
                parsed = int(parsed)
        self.table.set_cells([(label, column, parsed)], parse=False)
        self.table.formula_errors.pop(column, None)
        self.refresh()
        if structure_before is not None:
            self.structure_changed.emit(structure_before)
        else:
            self.cell_edited.emit(label, column, old, parsed)
        return True

    def set_cell(self, row_id: Any, column: str, value: Any) -> bool:
        if column not in self.table.columns or row_id not in self._row_ids:
            return False
        self.table.set_cells([(row_id, column, value)], parse=False)
        self.refresh()
        return True

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        row, col = index.row(), index.column()
        if row < 0 or col < 0:
            return None
        if row >= self._frame.height or col >= len(self._columns):
            if role == Qt.ItemDataRole.DisplayRole:
                return ""
            return None
        column = self._columns[col]
        value = self._frame[column][row]
        row_id = self._row_ids[row]
        state = self.table.row_state(row_id)
        color = state.get("color")
        if role == Qt.ItemDataRole.DisplayRole:
            spec = self.table.specs.get(column)
            return format_value(spec, value)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            if dtypes.is_numeric(self._frame.schema[column]):
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.BackgroundRole:
            if self.table.formula_errors.get(column):
                return QBrush(QColor("#fde8e8"))
            if state.get("excluded"):
                return QBrush(QColor("#ececec"))
            if color:
                return QBrush(QColor(color))
        if role == Qt.ItemDataRole.ForegroundRole:
            if state.get("excluded") or state.get("hidden"):
                return QBrush(QColor("#999999"))
        if role == Qt.ItemDataRole.FontRole and state.get("hidden"):
            font = QFont()
            font.setItalic(True)
            return font
        if role == Qt.ItemDataRole.AccessibleTextRole:
            spec = self.table.specs.get(column)
            text = format_value(spec, value)
            state_bits = []
            if state.get("label"):
                state_bits.append(f"label {state['label']}")
            if state.get("excluded"):
                state_bits.append("excluded")
            if state.get("hidden"):
                state_bits.append("hidden")
            suffix = f", {', '.join(state_bits)}" if state_bits else ""
            return f"{column} row {row_id}: {text}{suffix}"
        if role == Qt.ItemDataRole.ToolTipRole:
            spec = self.table.specs.get(column)
            pieces = [f"Row {row_id}"]
            if spec:
                pieces.append(f"{column} ({spec.modeling_type})")
                if spec.units:
                    pieces.append(f"Units: {spec.units}")
                if spec.formula:
                    pieces.append(f"Formula: {spec.formula}")
                    pieces.append("Edit the formula in the formula bar; calculated cells are read-only.")
                if spec.notes:
                    pieces.append(spec.notes)
            error = self.table.formula_errors.get(column)
            if error:
                pieces.append(f"Formula error: {error}")
            if state.get("label"):
                pieces.append(f"Label: {state['label']}")
            if state.get("excluded"):
                pieces.append("Excluded from analyses")
            if state.get("hidden"):
                pieces.append("Hidden from plots")
            return "\n".join(pieces)
        return None

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if role == Qt.ItemDataRole.DisplayRole:
            if orientation == Qt.Orientation.Horizontal:
                if 0 <= section < len(self._columns):
                    name = self._columns[section]
                    return f"(!) {name}" if self.table.formula_errors.get(name) else name
                if section >= len(self._columns):
                    return f"Column {len(self.table.columns) + section - len(self._columns) + 1}"
            if orientation == Qt.Orientation.Vertical and section >= 0:
                if section >= self._frame.height:
                    return str(section + 1)
                row_id = self._row_ids[section]
                state = self.table.row_state(row_id)
                marks = []
                if state.get("excluded"):
                    marks.append("E")
                if state.get("hidden"):
                    marks.append("H")
                return f"{section + 1} {''.join(marks)}".strip()
        if role == Qt.ItemDataRole.ToolTipRole and orientation == Qt.Orientation.Vertical:
            if 0 <= section < self._frame.height:
                row_id = self._row_ids[section]
                state = self.table.row_state(row_id)
                pieces = [f"Row {row_id}"]
                if state.get("label"):
                    pieces.append(f"Label: {state['label']}")
                if state.get("excluded"):
                    pieces.append("Excluded from analyses")
                if state.get("hidden"):
                    pieces.append("Hidden from plots")
                return "\n".join(pieces)
        if role == Qt.ItemDataRole.ToolTipRole and orientation == Qt.Orientation.Horizontal:
            if 0 <= section < len(self._columns):
                name = self._columns[section]
                spec = self.table.specs.get(name)
                if self.table.formula_errors.get(name):
                    return f"{name}: formula error: {self.table.formula_errors[name]}"
                if spec:
                    return f"{spec.name}: {spec.modeling_type} ({spec.data_type})"
        return None

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        if self._frame.height == 0 or column < 0 or column >= len(self._columns):
            return
        self.apply_sort([(self._columns[column], order == Qt.SortOrder.AscendingOrder)])

    def apply_sort(self, spec: list[tuple[str, bool]]) -> None:
        previous = list(self.table.sort_spec)
        self.table.sort_by(spec)
        self.refresh()
        self.sort_changed.emit(previous, list(spec))

    def column_name(self, section: int) -> str | None:
        if 0 <= section < len(self._columns):
            return self._columns[section]
        return None

    def row_ids(self, rows: list[int]) -> list[Any]:
        return [self._row_ids[row] for row in rows if 0 <= row < self._frame.height]

    def frame(self) -> pl.DataFrame:
        return self._frame
