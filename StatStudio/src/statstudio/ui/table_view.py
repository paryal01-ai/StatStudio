from __future__ import annotations

from PySide6.QtCore import QItemSelection, QItemSelectionModel, QModelIndex, QPoint, Qt, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication, QHeaderView, QMenu, QTableView, QToolTip, QWidget

from statstudio.core import dtypes
from statstudio.core.table import DataTable
from statstudio.ui.table_model import DataFrameModel


class ColumnHeaderView(QHeaderView):
    column_clicked = Signal(int)
    column_double_clicked = Signal(int)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            section = self.logicalIndexAt(event.position().toPoint())
            if section >= 0:
                self.column_clicked.emit(section)
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        section = self.logicalIndexAt(event.position().toPoint())
        if section >= 0:
            self.column_double_clicked.emit(section)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class DataTableView(QTableView):
    column_properties_requested = Signal(str)
    rename_column_requested = Signal(str)
    delete_column_requested = Signal(str)
    hide_column_requested = Signal(str)
    move_column_requested = Signal(str, int)
    unhide_columns_requested = Signal()
    find_replace_requested = Signal()
    exclude_rows_requested = Signal(list)
    include_rows_requested = Signal(list)
    clear_exclusions_requested = Signal()
    hide_rows_requested = Signal(list)
    unhide_rows_requested = Signal(list)
    label_rows_requested = Signal(list)
    color_rows_requested = Signal(list, str)
    marker_rows_requested = Signal(list, str)
    clear_row_states_requested = Signal()
    duplicate_rows_requested = Signal(list)
    delete_rows_requested = Signal(list)
    create_subset_requested = Signal()
    selection_changed = Signal(list)
    cell_edited = Signal(object, str, object, object)
    sort_changed = Signal(list, list)

    def __init__(self, table: DataTable, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.table = table
        self.data_model = DataFrameModel(table, self)
        self.data_model.cell_edited.connect(self.cell_edited)
        self.data_model.sort_changed.connect(self.sort_changed)
        header = ColumnHeaderView(Qt.Orientation.Horizontal, self)
        self.setHorizontalHeader(header)
        header.column_clicked.connect(self._header_clicked)
        header.column_double_clicked.connect(self._header_double_clicked)
        self.setModel(self.data_model)
        saved_sort = list(table.sort_spec)
        was_modified = table.modified
        self.setSortingEnabled(True)
        header.blockSignals(True)
        try:
            if saved_sort and saved_sort[0][0] in self.data_model.table.columns:
                column, ascending = saved_sort[0]
                header.setSortIndicator(
                    self.data_model._columns.index(column) if column in self.data_model._columns else -1,
                    Qt.SortOrder.AscendingOrder if ascending else Qt.SortOrder.DescendingOrder,
                )
            else:
                header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        finally:
            header.blockSignals(False)
        table.sort_spec = saved_sort
        table.modified = was_modified
        self.data_model.refresh()
        self.setSelectionBehavior(QTableView.SelectionBehavior.SelectItems)
        self.setSelectionMode(QTableView.SelectionMode.ExtendedSelection)
        self.selectionModel().selectionChanged.connect(self._emit_selection_changed)
        self.setAlternatingRowColors(True)
        self.setWordWrap(False)
        self.verticalHeader().setDefaultSectionSize(23)
        self.horizontalHeader().setStretchLastSection(True)
        self.horizontalHeader().setDefaultSectionSize(130)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        self.verticalScrollBar().valueChanged.connect(self._expand_rows_near_end)
        self.horizontalScrollBar().valueChanged.connect(self._expand_columns_near_end)

    def _header_clicked(self, section: int) -> None:
        self.select_column(section)

    def select_column(self, section: int) -> None:
        if section < 0:
            return
        if section >= len(self.data_model._columns):
            before = self.data_model.table.copy()
            if not self.data_model.ensure_columns(section):
                return
            self.data_model.structure_changed.emit(before)
        rows = len(self.data_model.frame())
        selection = QItemSelection()
        if rows:
            selection.select(
                self.data_model.index(0, section),
                self.data_model.index(rows - 1, section),
            )
            self.selectionModel().select(
                selection,
                QItemSelectionModel.SelectionFlag.ClearAndSelect,
            )
        self.selectionModel().setCurrentIndex(
            self.data_model.index(0, section),
            QItemSelectionModel.SelectionFlag.NoUpdate,
        )
        self.scrollTo(self.data_model.index(0, section))

    def _header_double_clicked(self, section: int) -> None:
        column = self.data_model.column_name(section)
        if column is not None:
            self.column_properties_requested.emit(column)
            return
        before = self.data_model.table.copy()
        if self.data_model.ensure_columns(section):
            self.data_model.structure_changed.emit(before)
            column = self.data_model.column_name(section)
            if column is not None:
                self.column_properties_requested.emit(column)
    def _expand_rows_near_end(self, value: int) -> None:
        bar = self.verticalScrollBar()
        if bar.maximum() > 0 and value >= bar.maximum() - 2:
            self.data_model.expand_rows()

    def _expand_columns_near_end(self, value: int) -> None:
        bar = self.horizontalScrollBar()
        if bar.maximum() > 0 and value >= bar.maximum() - 2:
            self.data_model.expand_columns()

    def refresh(self) -> None:
        self.data_model.refresh()

    def copy_selection(self, *, include_headers: bool = False) -> None:
        ranges = self.selectionModel().selection()
        if not ranges:
            return
        blocks: list[str] = []
        for selection in ranges:
            rows = range(selection.top(), selection.bottom() + 1)
            columns = range(selection.left(), selection.right() + 1)
            lines: list[str] = []
            if include_headers:
                headers = [
                    str(self.data_model.headerData(column, Qt.Orientation.Horizontal) or "")
                    for column in columns
                ]
                lines.append("\t".join(headers))
            for row in rows:
                cells = []
                for column in columns:
                    index = self.data_model.index(row, column)
                    cells.append(str(self.data_model.data(index, Qt.ItemDataRole.DisplayRole) or ""))
                lines.append("\t".join(cells))
            blocks.append("\n".join(lines))
        text = "\n".join(blocks)
        if text:
            QApplication.clipboard().setText(text)
            QToolTip.showText(self.viewport().mapToGlobal(self.viewport().rect().center()), "Copied", self)

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection()
            event.accept()
            return
        super().keyPressEvent(event)

    def selected_rows(self) -> list[int]:
        return sorted({index.row() for index in self.selectionModel().selectedIndexes()})

    def selected_row_ids(self) -> list[object]:
        return self.data_model.row_ids(self.selected_rows())

    def _emit_selection_changed(self, *_args) -> None:
        self.selection_changed.emit(self.selected_row_ids())

    def _select_row_positions(self, rows: list[int]) -> None:
        if not rows:
            return
        selection = QItemSelection()
        last_column = self.data_model.columnCount() - 1
        for row in rows:
            left = self.data_model.index(row, 0)
            right = self.data_model.index(row, last_column)
            selection.select(left, right)
        self.selectionModel().select(
            selection,
            QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
        )
        self.scrollTo(self.data_model.index(rows[0], 0))

    def select_rows_by_id(self, row_ids) -> None:
        wanted = set(row_ids)
        rows = [position for position, row_id in enumerate(self.data_model._row_ids) if row_id in wanted]
        self._select_row_positions(rows)

    def select_all_rows(self) -> None:
        self._select_row_positions(list(range(self.data_model.frame().height)))

    def select_rows_matching(self, column: str, value: object) -> None:
        frame = self.data_model.frame()
        if column not in frame.columns:
            return
        series = frame[column]
        if dtypes.is_missing(value):
            mask = series.is_null()
        else:
            try:
                mask = series == value
            except Exception:
                return
        rows = [position for position, flag in enumerate(mask.fill_null(False).to_list()) if bool(flag)]
        self._select_row_positions(rows)

    def _cell_value(self, index: QModelIndex) -> tuple[str, object] | None:
        column = self.data_model.column_name(index.column())
        frame = self.data_model.frame()
        if column is None or column not in frame.columns or not 0 <= index.row() < len(frame):
            return None
        return column, frame[column].iloc[index.row()]

    def _show_context_menu(self, position: QPoint) -> None:
        index = self.indexAt(position)
        if index.isValid() and not self.selectionModel().isSelected(index):
            self.selectionModel().select(
                index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect,
            )
        menu = QMenu(self)
        if index.isValid():
            column = self.data_model.column_name(index.column())
            if column:
                menu.addAction("Column Properties...", lambda: self.column_properties_requested.emit(column))
                menu.addAction("Rename Column...", lambda: self.rename_column_requested.emit(column))
                menu.addAction("Move Column Left", lambda: self.move_column_requested.emit(column, -1))
                menu.addAction("Move Column Right", lambda: self.move_column_requested.emit(column, 1))
                menu.addAction("Hide Column", lambda: self.hide_column_requested.emit(column))
                menu.addAction("Delete Column", lambda: self.delete_column_requested.emit(column))
                menu.addSeparator()
            cell = self._cell_value(index)
            if cell is not None:
                cell_column, cell_value = cell
                menu.addAction(
                    "Select Rows Matching This Value",
                    lambda c=cell_column, v=cell_value: self.select_rows_matching(c, v),
                )
            menu.addAction("Select All Rows", self.select_all_rows)
            menu.addAction("Copy Selection", self.copy_selection)
            menu.addAction("Copy Selection with Headers", lambda: self.copy_selection(include_headers=True))
            menu.addSeparator()
        menu.addAction("Find && Replace...", lambda: self.find_replace_requested.emit())
        menu.addAction("Unhide All Columns", lambda: self.unhide_columns_requested.emit())
        menu.addSeparator()
        rows = self.selected_row_ids()
        if rows:
            menu.addAction("Create Subset from Selected Rows", lambda: self.create_subset_requested.emit())
            menu.addSeparator()
            menu.addAction("Duplicate Selected Rows", lambda: self.duplicate_rows_requested.emit(rows))
            menu.addAction("Delete Selected Rows", lambda: self.delete_rows_requested.emit(rows))
            menu.addSeparator()
            menu.addAction("Exclude Selected Rows", lambda: self.exclude_rows_requested.emit(rows))
            menu.addAction("Include Selected Rows", lambda: self.include_rows_requested.emit(rows))
            menu.addAction("Hide Selected Rows", lambda: self.hide_rows_requested.emit(rows))
            menu.addAction("Unhide Selected Rows", lambda: self.unhide_rows_requested.emit(rows))
            menu.addAction("Label Selected Rows...", lambda: self.label_rows_requested.emit(rows))
            colors = menu.addMenu("Color Selected Rows")
            from statstudio.core.table import ROW_COLORS

            for name, value in zip(
                ["Red", "Blue", "Green", "Purple", "Orange", "Yellow", "Brown", "Gray"], ROW_COLORS
            ):
                colors.addAction(name, lambda v=value, r=rows: self.color_rows_requested.emit(r, v))
            colors.addAction("Clear", lambda r=rows: self.color_rows_requested.emit(r, ""))
            markers = menu.addMenu("Marker Selected Rows")
            from statstudio.core.table import ROW_MARKERS

            for marker in ROW_MARKERS:
                markers.addAction(marker.title(), lambda m=marker, r=rows: self.marker_rows_requested.emit(r, m))
            markers.addAction("Clear", lambda r=rows: self.marker_rows_requested.emit(r, ""))
        menu.addSeparator()
        menu.addAction("Clear All Row States", lambda: self.clear_row_states_requested.emit())
        menu.exec(self.viewport().mapToGlobal(position))
