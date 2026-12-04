from __future__ import annotations

import io
import tempfile
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import polars as pl
from typing import Callable

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.widgets import RectangleSelector
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QFont, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from statstudio.core import dtypes, scripting
from statstudio.io.export import export_dataframe
from statstudio.plots.registry import build_figure
from statstudio.stats.results import AnalysisResult, ResultTable, figure_png_base64
from statstudio.ui import icons
from statstudio.ui.dialogs.plot_dialog import PlotEditDialog
from statstudio.ui.plot_interaction import (
    describe_row,
    filtered_plot_data,
    hit_test,
    ids_for_event,
    ids_for_indices,
    ids_in_rect,
)
from statstudio.ui.profiler_widget import InteractiveProfilerWidget
from statstudio.ui.window_controls import WindowControls


_PREDICTIVE_ANALYSIS_TYPES = {
    "predictive",
    "cart",
    "random_forest",
    "neural",
    "naive_bayes",
    "svm",
    "xgboost",
    "automl",
}


def _with_suffix(path: str, suffix: str) -> str:
    target = Path(path)
    return str(target if target.suffix else target.with_suffix(suffix))


def _export_button(parent: QWidget, entries: list[tuple[str, Callable[[], None]]]) -> QToolButton:
    button = QToolButton(parent)
    button.setText("Export")
    icons.set_button_icon(button, "export")
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    menu = QMenu(button)
    for label, slot in entries:
        action = menu.addAction(label)
        action.triggered.connect(slot)
    button.setMenu(menu)
    return button


def _python_prelude(table_name: str | None, code: str) -> str:
    lines = [scripting.import_prelude()]
    if table_name and "table" in code:
        lines.extend(
            [
                "try:",
                "    table",
                "except NameError:",
                "    try:",
                "        sdk",
                "    except NameError as exc:",
                "        raise RuntimeError('Provide table = load_table(...) or run in the StatStudio console.') from exc",
                f"    table = sdk.dataset({table_name!r}).copy()",
            ]
        )
    return "\n".join(lines) + "\n\n"


def _frame_tsv(frame: pl.DataFrame) -> str:
    display = frame.clone()
    expressions = []
    for column in display.columns:
        if dtypes.is_float(display.schema[column]):
            values = [
                "" if dtypes.is_missing(value) else f"{value:.6g}"
                for value in display[column].to_list()
            ]
            expressions.append(pl.Series(column, values, dtype=pl.Utf8))
    if expressions:
        display = display.with_columns(expressions)
    return display.write_csv(separator="\t")


class CopyableTableWidget(QTableWidget):
    """Read-only summary table with selectable cells and clipboard support."""

    def __init__(
        self,
        frame: pl.DataFrame,
        full_frame: pl.DataFrame | None = None,
        parent: QWidget | None = None,
        title: str = "Table",
        sortable: bool = True,
    ) -> None:
        super().__init__(frame.height, len(frame.columns), parent)
        self.frame = frame
        self.copy_frame = full_frame if full_frame is not None else frame
        self.title = title
        self.setHorizontalHeaderLabels([str(column) for column in frame.columns])
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
        self.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for row in range(frame.height):
            values = frame.row(row)
            for col in range(len(frame.columns)):
                value = values[col]
                if dtypes.is_missing(value):
                    text = ""
                elif isinstance(value, float):
                    text = f"{value:.6g}"
                else:
                    text = str(value)
                self.setItem(row, col, QTableWidgetItem(text))
        self.verticalHeader().setVisible(False)
        self.setWordWrap(False)
        self.setSortingEnabled(sortable)
        self._apply_compact_font()
        self.fit_to_contents()

    def _apply_compact_font(self) -> None:
        font = QFont(self.font())
        point_size = font.pointSizeF()
        if point_size <= 0:
            point_size = QApplication.font().pointSizeF()
        if point_size > 0:
            font.setPointSizeF(max(8.0, point_size - 0.5))
            self.setFont(font)
            self.horizontalHeader().setFont(font)

    def fit_to_contents(self) -> None:
        self.resizeColumnsToContents()
        self.resizeRowsToContents()
        height = self.horizontalHeader().height() + 2 * self.frameWidth()
        height += sum(self.rowHeight(row) for row in range(self.rowCount()))
        self.setFixedHeight(height)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def _selection_text(self) -> str:
        blocks: list[str] = []
        for selection in self.selectedRanges():
            rows = range(selection.topRow(), selection.bottomRow() + 1)
            columns = range(selection.leftColumn(), selection.rightColumn() + 1)
            lines = []
            for row in rows:
                cells = []
                for column in columns:
                    item = self.item(row, column)
                    cells.append(item.text() if item is not None else "")
                lines.append("\t".join(cells))
            blocks.append("\n".join(lines))
        return "\n".join(blocks)

    def copy_selection(self) -> None:
        text = self._selection_text()
        if not text:
            return
        QApplication.clipboard().setText(text)
        QToolTip.showText(QCursor.pos(), "Selected cells copied", self)

    def copy_all(self) -> None:
        QApplication.clipboard().setText(_frame_tsv(self.copy_frame))
        QToolTip.showText(QCursor.pos(), "Table copied", self)

    def export_csv(self) -> None:
        self._export_table("CSV (*.csv)", ".csv")

    def export_excel(self) -> None:
        self._export_table("Excel (*.xlsx)", ".xlsx")

    def _export_table(self, file_filter: str, suffix: str) -> None:
        safe_title = "".join(
            character if character.isalnum() or character in " -_" else "_"
            for character in self.title
        ).strip() or "table"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Table",
            f"{safe_title}{suffix}",
            file_filter,
        )
        if not path:
            return
        try:
            export_dataframe(self.copy_frame, path)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection()
            event.accept()
            return
        super().keyPressEvent(event)

    def build_context_menu(self) -> QMenu:
        menu = QMenu(self)
        copy_selected = menu.addAction("Copy Selected Cells")
        copy_selected.setEnabled(bool(self.selectedRanges()))
        copy_selected.triggered.connect(self.copy_selection)
        copy_all = menu.addAction("Copy Table")
        copy_all.triggered.connect(self.copy_all)
        menu.addSeparator()
        export_csv = menu.addAction("Export Table as CSV...")
        export_csv.triggered.connect(self.export_csv)
        export_excel = menu.addAction("Export Table as Excel...")
        export_excel.triggered.connect(self.export_excel)
        menu.addSeparator()
        select_all = menu.addAction("Select All")
        select_all.triggered.connect(self.selectAll)
        return menu

    def contextMenuEvent(self, event) -> None:  # type: ignore[override]
        self.build_context_menu().exec(event.globalPos())


def _refresh_layout_chain(widget: QWidget) -> None:
    """Propagate a size-hint change through nested splitters/layouts.

    A plot canvas is wrapped in several layout containers inside a scroll
    area.  Changing its fixed size updates local geometries, but Qt does not
    always recompute the scroll area's content size until an ancestor is
    explicitly invalidated.  Without this the first horizontal resize leaves
    the canvas clipped and no scrollbar appears.
    """
    current: QWidget | None = widget
    while current is not None:
        current.updateGeometry()
        current = current.parentWidget()


def _ensure_handle_visible(widget: QWidget) -> None:
    """Scroll the enclosing report so a resize handle stays reachable."""
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QScrollArea):
            parent.ensureWidgetVisible(widget, 24, 24)
            return
        parent = parent.parentWidget()


class PlotResizeHandle(QWidget):
    """Thin draggable handle that changes a plot canvas's height."""

    def __init__(self, target: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._target = target
        self._start_y: float | None = None
        self._start_height = 0
        self.setFixedHeight(8)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setToolTip("Drag to resize this plot")
        self.setStyleSheet("background:#e4e8ee; border-radius:3px;")

    def apply_height(self, height: int) -> None:
        height = max(180, min(1600, int(height)))
        self._target.setFixedHeight(height)
        _refresh_layout_chain(self._target)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._start_y = event.globalPosition().y()
            self._start_height = self._target.height()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._start_y is None:
            super().mouseMoveEvent(event)
            return
        delta = event.globalPosition().y() - self._start_y
        self.apply_height(self._start_height + delta)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if self._start_y is not None:
            self._start_y = None
            _ensure_handle_visible(self)
        super().mouseReleaseEvent(event)


class PlotWidthHandle(QWidget):
    """Thin draggable handle that changes a plot canvas's width."""

    def __init__(self, target: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._target = target
        self._start_x: float | None = None
        self._start_width = 0
        self.setFixedWidth(8)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setToolTip("Drag to resize this plot horizontally")
        self.setStyleSheet("background:#e4e8ee; border-radius:3px;")

    def apply_width(self, width: int) -> None:
        width = max(320, min(4000, int(width)))
        self._target.setFixedWidth(width)
        try:
            self._target._statstudio_fixed_width = width
        except Exception:
            pass
        _refresh_layout_chain(self._target)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._start_x = event.globalPosition().x()
            self._start_width = self._target.width()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._start_x is None:
            super().mouseMoveEvent(event)
            return
        delta = event.globalPosition().x() - self._start_x
        self.apply_width(self._start_width + delta)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if self._start_x is not None:
            self._start_x = None
            _ensure_handle_visible(self)
        super().mouseReleaseEvent(event)


class ReportView(QWidget):
    minimize_requested = Signal()
    maximize_requested = Signal()
    delete_requested = Signal()

    def __init__(
        self,
        result: AnalysisResult,
        rerun: Callable[[], None] | None = None,
        parent: QWidget | None = None,
        linked_selection: Callable[[list], None] | None = None,
        code: str = "",
        table=None,
        report_changed: Callable[[], None] | None = None,
        column_switcher: Callable[[], None] | None = None,
        local_filter: str = "",
        create_subset: Callable[[], None] | None = None,
        defer_plots: bool = False,
        save_predictions: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.result = result
        self.rerun = rerun
        self.linked_selection = linked_selection
        self.code = code
        self.table = table
        self.report_changed = report_changed
        self.column_switcher = column_switcher
        self.local_filter = local_filter
        self.create_subset = create_subset
        self.defer_plots = defer_plots
        self.save_predictions = save_predictions
        self.minimize_plots = getattr(result, "analysis_type", "") in _PREDICTIVE_ANALYSIS_TYPES
        self._render_queue: list[dict] = []
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(0)
        self._render_timer.timeout.connect(self._render_next_queued)
        self._figures = []
        self._plot_views: list[dict] = []
        self._plot_base: dict[int, tuple] = {}
        self._last_selection: tuple[str, list] | None = None
        self._table_sections: dict[int, QWidget] = {}
        self.filter_edit: QLineEdit | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.header = QFrame()
        self.header.setObjectName("documentHeader")
        toolbar = QHBoxLayout(self.header)
        toolbar.setContentsMargins(9, 4, 6, 4)
        toolbar.setSpacing(7)
        self.title_label = QLabel(result.title)
        self.title_label.setObjectName("documentTitle")
        toolbar.addWidget(self.title_label)
        help_button = QPushButton("Help")
        icons.set_button_icon(help_button, "help")
        help_button.setProperty("quiet", "true")
        help_button.setToolTip("Open help for this analysis")
        help_button.clicked.connect(self._show_help)
        toolbar.addWidget(help_button)
        if any(plot.data is not None and plot.kind != "profiler" for plot in result.plots):
            self.filter_edit = QLineEdit()
            self.filter_edit.setPlaceholderText('Filter plots, e.g. col("x") > 5')
            self.filter_edit.setClearButtonEnabled(True)
            self.filter_edit.setText(local_filter)
            self.filter_edit.returnPressed.connect(self._apply_filter_from_edit)
            toolbar.addWidget(self.filter_edit, 1)
            apply_button = QPushButton("Apply Filter")
            apply_button.clicked.connect(self._apply_filter_from_edit)
            toolbar.addWidget(apply_button)
            clear_button = QPushButton("Clear")
            clear_button.setProperty("quiet", "true")
            clear_button.clicked.connect(lambda: self.set_local_filter(""))
            toolbar.addWidget(clear_button)
        toolbar.addStretch(1)
        if rerun:
            rerun_button = QPushButton("Re-run")
            rerun_button.clicked.connect(rerun)
            toolbar.addWidget(rerun_button)
        if column_switcher:
            switch_button = QPushButton("Column Switcher")
            switch_button.clicked.connect(column_switcher)
            toolbar.addWidget(switch_button)
        if getattr(result, "deferred_plots", None):
            add_plot_button = QPushButton("Add Plot...")
            add_plot_button.setToolTip("Add another diagnostic plot from this analysis")
            add_plot_button.clicked.connect(self._add_deferred_plot)
            toolbar.addWidget(add_plot_button)
        if getattr(result, "prediction_session", None) is not None and save_predictions:
            predictions_button = QPushButton("Save Predictions...")
            predictions_button.setToolTip("Save predictions for the prepared rows as a new data table")
            predictions_button.clicked.connect(save_predictions)
            toolbar.addWidget(predictions_button)
        if code:
            copy_button = QPushButton("Copy Python")
            copy_button.clicked.connect(self.copy_python)
            toolbar.addWidget(copy_button)
            save_button = QPushButton("Save Python")
            save_button.clicked.connect(self.export_python)
            toolbar.addWidget(save_button)
        toolbar.addWidget(
            _export_button(
                self,
                [
                    ("HTML...", self.export_html),
                    ("Interactive HTML...", self.export_interactive_html),
                    ("PDF...", self.export_pdf),
                    ("Plots...", self.export_plots),
                    ("Word...", self.export_word),
                ],
            )
        )
        self.window_controls = WindowControls()
        self.window_controls.minimize_requested.connect(self.minimize_requested.emit)
        self.window_controls.maximize_requested.connect(self.maximize_requested.emit)
        self.window_controls.delete_requested.connect(self.delete_requested.emit)
        toolbar.addWidget(self.window_controls)
        layout.addWidget(self.header)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(16, 10, 16, 20)
        self.content_layout.setSpacing(8)
        self.scroll.setWidget(self.content)
        layout.addWidget(self.scroll, 1)
        self._render()
        if local_filter:
            self.set_local_filter(local_filter, silent=True)
        from statstudio.ui.dialogs.help_topics import analysis_help_topic, install_context_help

        install_context_help(self, analysis_help_topic(result))

    def _show_help(self) -> None:
        from statstudio.ui.dialogs.help_topics import analysis_help_topic, open_help

        open_help(self, analysis_help_topic(self.result))

    def _apply_filter_from_edit(self) -> None:
        if self.filter_edit is not None:
            self.set_local_filter(self.filter_edit.text())

    def set_local_filter(self, expression: str, silent: bool = False) -> bool:
        expression = (expression or "").strip()
        prepared: list[tuple] = []
        errors: list[str] = []
        for plot in self.result.plots:
            if plot.kind == "profiler":
                continue
            base = self._plot_base.get(id(plot))
            if base is None:
                continue
            try:
                data, ids = filtered_plot_data(base[0], base[1], expression)
            except Exception as exc:
                errors.append(f"{plot.title or plot.kind.title()}: {exc}")
                continue
            prepared.append((plot, data, ids))
        if errors:
            if not silent:
                QMessageBox.critical(self, "Filter", "\n".join(errors))
            return False
        for plot, data, ids in prepared:
            plot.data = data
            plot.row_ids = ids
        self.local_filter = expression
        if self.filter_edit is not None and self.filter_edit.text() != expression:
            self.filter_edit.setText(expression)
        self.refresh()
        if self.report_changed is not None:
            self.report_changed()
        return True

    def base_row_ids(self, plot) -> list | None:
        base = self._plot_base.get(id(plot))
        if base is None or base[1] is None:
            return None
        return list(base[1])

    def _render(self) -> None:
        if self.result.source_table:
            source = QLabel(f"Data table: {self.result.source_table}")
            source.setStyleSheet("color:#5a6270;")
            self.content_layout.addWidget(source)
        if self.result.summary:
            summary = QLabel(self.result.summary)
            summary.setWordWrap(True)
            summary.setStyleSheet("background:#f4f6f8;border-left:4px solid #3c78b4;padding:8px;")
            summary.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
                | Qt.TextInteractionFlag.TextSelectableByKeyboard
            )
            summary.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            formula = self._formula_from_summary(self.result.summary)
            summary.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            summary.customContextMenuRequested.connect(
                lambda position, label=summary, text=formula: self._show_summary_context_menu(
                    label, position, text
                )
            )
            self._append_content(summary)
        self._table_sections = {}
        panel_plot_ids = {id(panel.plot) for panel in self.result.panels if panel.plot is not None}
        for panel in self.result.panels:
            self._add_panel(panel)
        for index, table in enumerate(self.result.tables):
            if not table.include_in_report or not table.include_in_view:
                continue
            self._add_table(table, index)
        for plot in self.result.plots:
            if id(plot) in panel_plot_ids:
                continue
            self._add_plot(plot, defer=self.defer_plots)
        if self.minimize_plots and self._plot_views and not any(plot.kind == "importance" for plot in self.result.plots):
            first = self._plot_views[0]
            if first.get("collapsed"):
                first["collapsed"] = False
                first["plot"].collapsed = False
                first["plot"].include_in_report = True
                self._apply_collapsed(first)
        if self.result.notes:
            note = QLabel(self.result.notes)
            note.setWordWrap(True)
            note.setStyleSheet("color:#5a6270;")
            self._append_content(note)
        self.content_layout.addStretch(1)

    @staticmethod
    def _formula_from_summary(summary: str) -> str:
        marker = "Formula:"
        if marker not in summary:
            return ""
        return summary.split(marker, 1)[1].strip()

    def build_summary_context_menu(self, label: QLabel, formula: str) -> QMenu:
        menu = QMenu(label)
        menu.addAction(
            "Copy Summary",
            lambda: QApplication.clipboard().setText(self.result.summary),
        )
        if formula:
            menu.addAction("Copy Formula", lambda: self._copy_formula(formula))
        return menu

    def _show_summary_context_menu(self, label: QLabel, position, formula: str) -> None:
        self.build_summary_context_menu(label, formula).exec(label.mapToGlobal(position))

    def _copy_formula(self, formula: str) -> None:
        QApplication.clipboard().setText(formula)
        QToolTip.showText(QCursor.pos(), "Formula copied", self)

    def _append_content(self, widget: QWidget) -> None:
        if self.content_layout.count() and self.content_layout.itemAt(self.content_layout.count() - 1).spacerItem() is not None:
            self.content_layout.insertWidget(self.content_layout.count() - 1, widget)
        else:
            self.content_layout.addWidget(widget)

    def refresh(self) -> None:
        """Rebuild the report content from the current result (e.g. after switching columns)."""
        self._render_timer.stop()
        self._render_queue = []
        for figure, _canvas in self._figures:
            try:
                import matplotlib.pyplot as plt

                plt.close(figure)
            except Exception:
                pass
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for entry in self._plot_views:
            for key in ("bins_timer", "bubble_timer"):
                timer = entry.get(key)
                if timer is not None:
                    timer.stop()
                    timer.deleteLater()
        self._figures = []
        self._plot_views = []
        self._render()

    def add_result_plots(self, result: AnalysisResult) -> None:
        for plot in result.plots:
            self.result.plots.append(plot)
            self._add_plot(plot)
        if self.report_changed is not None:
            self.report_changed()

    def _add_table(self, table: ResultTable, index: int) -> None:
        section = QWidget()
        section_layout = QVBoxLayout(section)
        section_layout.setContentsMargins(0, 0, 0, 0)
        section_layout.setSpacing(4)
        heading = QLabel(table.title)
        heading.setFont(QFont("", 11, QFont.Weight.Bold))
        section_layout.addWidget(heading)
        if table.notes:
            note = QLabel(table.notes)
            note.setWordWrap(True)
            note.setStyleSheet("color:#5a6270;")
            section_layout.addWidget(note)

        frame = table.frame
        if frame is None or frame.height == 0:
            empty = QLabel("No rows.")
            empty.setStyleSheet("color:#777777;")
            section_layout.addWidget(empty)
        else:
            display = frame.head(500)
            widget = CopyableTableWidget(
                display,
                full_frame=frame,
                title=table.title,
            )
            section_layout.addWidget(widget)
            if frame.height > display.height:
                note = QLabel(
                    f"Showing first {display.height} of {frame.height} rows in this view; "
                    "right-click the table to copy or export the full data."
                )
                note.setStyleSheet("color:#777777;")
                section_layout.addWidget(note)

        self._table_sections[index] = section
        self._append_content(section)

    def _add_panel(self, panel) -> None:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        heading = QLabel(panel.title)
        heading.setFont(QFont("", 11, QFont.Weight.Bold))
        layout.addWidget(heading)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        frame = panel.table.frame if panel.table is not None else None
        if frame is not None and frame.height:
            table = CopyableTableWidget(
                frame.head(500),
                full_frame=frame,
                title=panel.title,
                sortable=False,
            )
            table.horizontalHeader().setStretchLastSection(False)
            splitter.addWidget(table)
        if panel.plot is not None:
            splitter.addWidget(self._build_plot(panel.plot, defer=self.defer_plots))
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([300, 760])
        layout.addWidget(splitter)
        self._append_content(container)

    def _table_name(self) -> str:
        return getattr(self.table, "name", "") or getattr(self.result, "source_table", "") or ""

    def _plot_extents(self, plot) -> tuple[list, list]:
        base = self._plot_base.get(id(plot))
        if base is not None:
            return base[0], (base[1] if base[1] is not None else [])
        data = plot.data
        if data is None:
            return [], []
        return data, (list(plot.row_ids) if plot.row_ids is not None else [])

    def _add_plot(self, plot, *, defer: bool = False) -> None:
        outer = self._build_plot(plot, defer=defer)
        self._append_content(outer)

    def _build_plot(self, plot, *, defer: bool = False) -> QWidget:
        if plot.data is not None and plot.kind != "profiler" and id(plot) not in self._plot_base:
            self._plot_base[id(plot)] = (
                plot.data.clone(),
                list(plot.row_ids) if plot.row_ids is not None else None,
            )
        outer = QWidget()
        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)
        heading_row = QHBoxLayout()
        toggle = QToolButton()
        if self.minimize_plots:
            if plot.collapsed is None:
                plot.collapsed = (plot.kind != "importance") or not plot.include_in_report
            plot.include_in_report = not bool(plot.collapsed)
        collapsed_default = self.minimize_plots and bool(plot.collapsed)
        if self.minimize_plots:
            toggle.setText("+" if collapsed_default else "-")
            toggle.setToolTip("Expand or collapse this plot and include or exclude it from exports")
        else:
            toggle.setText("-" if plot.include_in_report else "+")
            toggle.setToolTip("Include or exclude this plot from the exported report")
        title = QLabel(plot.title or plot.kind.title())
        title.setFont(QFont("", 11, QFont.Weight.Bold))
        heading_row.addWidget(toggle)
        heading_row.addWidget(title)
        heading_row.addStretch(1)

        bins_spin = QSpinBox()
        bins_spin.setRange(0, 500)
        bins_spin.setToolTip("Histogram bins (0 = automatic)")
        bins_slider = QSlider(Qt.Orientation.Horizontal)
        bins_slider.setRange(0, 500)
        bins_slider.setFixedWidth(110)
        bins_label = QLabel("Bins")
        heading_row.addWidget(bins_label)
        heading_row.addWidget(bins_spin)
        heading_row.addWidget(bins_slider)

        bubble_label = QLabel("Bubble size")
        bubble_slider = QSlider(Qt.Orientation.Horizontal)
        bubble_slider.setRange(25, 400)
        bubble_slider.setSingleStep(5)
        bubble_slider.setFixedWidth(90)
        bubble_slider.setToolTip("Bubble size scale")
        bubble_value = QLabel("100%")
        heading_row.addWidget(bubble_label)
        heading_row.addWidget(bubble_slider)
        heading_row.addWidget(bubble_value)

        brush_button = QToolButton()
        brush_button.setText("Brush Selection")
        brush_button.setCheckable(True)
        brush_button.setToolTip("Drag a box on the plot to select its points (Brush Selection)")
        heading_row.addWidget(brush_button)
        reset_button = QPushButton("Reset View")
        reset_button.setToolTip("Restore the default 3D camera")
        heading_row.addWidget(reset_button)
        edit_button = QPushButton("Edit")
        edit_button.setToolTip("Type axis ranges, scales, labels and other plot settings")
        heading_row.addWidget(edit_button)
        outer_layout.addLayout(heading_row)

        body = QWidget()
        details = QWidget()
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(6, 4, 6, 4)
        details_layout.setSpacing(4)
        hint_label = QLabel()
        hint_label.setWordWrap(True)
        hint_label.setStyleSheet("color:#5a6270;")
        y1_points_check = QCheckBox("Y1 points")
        y1_line_check = QCheckBox("Y1 line")
        y1_row = QHBoxLayout()
        y1_row.addWidget(y1_points_check)
        y1_row.addWidget(y1_line_check)
        y1_row.addStretch(1)
        y2_points_check = QCheckBox("Y2 points")
        y2_line_check = QCheckBox("Y2 line")
        y2_row = QHBoxLayout()
        y2_row.addWidget(y2_points_check)
        y2_row.addWidget(y2_line_check)
        y2_row.addStretch(1)
        subset_button = QPushButton("Create Subset")
        subset_button.setToolTip("Create a new table from the rows selected in this plot")
        subset_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        subset_row = QHBoxLayout()
        subset_row.addWidget(subset_button)
        subset_row.addStretch(1)
        details_layout.addWidget(hint_label)
        details_layout.addLayout(y1_row)
        details_layout.addLayout(y2_row)
        details_layout.addLayout(subset_row)
        details_layout.addStretch(1)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(body)
        splitter.addWidget(details)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([520, 260])
        outer_layout.addWidget(splitter)

        entry = {
            "plot": plot,
            "figure": None,
            "canvas": None,
            "body": body,
            "details": details,
            "splitter": splitter,
            "toggle": toggle,
            "title_label": title,
            "selector": None,
            "brush_button": brush_button,
            "reset_button": reset_button,
            "edit_button": edit_button,
            "bins_spin": bins_spin,
            "bins_slider": bins_slider,
            "bins_label": bins_label,
            "bubble_slider": bubble_slider,
            "bubble_label": bubble_label,
            "bubble_value": bubble_value,
            "y1_points_check": y1_points_check,
            "y1_line_check": y1_line_check,
            "y2_points_check": y2_points_check,
            "y2_line_check": y2_line_check,
            "hint_label": hint_label,
            "subset_button": subset_button,
            "selected_count": 0,
            "collapsed": collapsed_default,
            "rendered": False,
            "syncing": False,
            "_selection_artists": [],
        }
        entry["bins_timer"] = QTimer(self)
        entry["bins_timer"].setSingleShot(True)
        entry["bins_timer"].setInterval(150)
        entry["bins_timer"].timeout.connect(lambda e=entry: self._apply_bins(e))
        entry["bubble_timer"] = QTimer(self)
        entry["bubble_timer"].setSingleShot(True)
        entry["bubble_timer"].setInterval(120)
        entry["bubble_timer"].timeout.connect(lambda e=entry: self._apply_bubble_scale(e))

        brush_button.toggled.connect(lambda checked, e=entry: self._toggle_brush(e, checked))
        reset_button.clicked.connect(lambda _=False, e=entry: self._reset_3d(e))
        edit_button.clicked.connect(lambda _=False, p=plot: self._edit_plot(p))
        if self.minimize_plots:
            toggle.clicked.connect(lambda _=False, e=entry: self._toggle_collapsed(e))
        else:
            toggle.clicked.connect(lambda _=False, p=plot, b=body, t=toggle: self._toggle_plot(p, b, t))
        bins_spin.valueChanged.connect(lambda value, e=entry: self._bin_control_changed(e, value, source="spin"))
        bins_slider.valueChanged.connect(lambda value, e=entry: self._bin_control_changed(e, value, source="slider"))
        bubble_slider.valueChanged.connect(lambda value, e=entry: self._bubble_control_changed(e, value))
        y1_points_check.toggled.connect(lambda _checked, e=entry: self._y1_control_changed(e))
        y1_line_check.toggled.connect(lambda _checked, e=entry: self._y1_control_changed(e))
        y2_points_check.toggled.connect(lambda _checked, e=entry: self._y2_control_changed(e))
        y2_line_check.toggled.connect(lambda _checked, e=entry: self._y2_control_changed(e))
        if self.create_subset is not None:
            subset_button.clicked.connect(lambda _=False, p=plot: self._request_subset(p))
        else:
            subset_button.hide()

        self._plot_views.append(entry)
        if collapsed_default:
            self._hide_until_rendered(entry)
        elif defer:
            self._show_render_placeholder(entry)
            self._render_queue.append(entry)
            self._render_timer.start()
        else:
            self._render_plot_body(entry)
        self._update_details(entry)
        if self.minimize_plots:
            self._apply_collapsed(entry)
        return outer

    def _hide_until_rendered(self, entry: dict) -> None:
        for key in ("bins_label", "bins_spin", "bins_slider", "bubble_label", "bubble_slider", "bubble_value"):
            entry[key].hide()
        for key in ("brush_button", "reset_button", "y1_points_check", "y1_line_check", "y2_points_check", "y2_line_check"):
            entry[key].hide()

    def _show_render_placeholder(self, entry: dict) -> None:
        body = entry["body"]
        layout = body.layout()
        if layout is None:
            layout = QVBoxLayout(body)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        placeholder = QLabel("Rendering plot...")
        placeholder.setStyleSheet("color:#5a6270; padding:12px;")
        layout.addWidget(placeholder)
        self._hide_until_rendered(entry)

    @staticmethod
    def _has_entry(entries: list[dict], entry: dict) -> bool:
        return any(item is entry for item in entries)

    def _ensure_rendered(self, entry: dict) -> None:
        if entry.get("rendered") or not self._has_entry(self._plot_views, entry):
            return
        if self._has_entry(self._render_queue, entry):
            return
        self._show_render_placeholder(entry)
        self._render_queue.append(entry)
        self._render_timer.start()

    def _render_next_queued(self) -> None:
        while self._render_queue:
            entry = self._render_queue.pop(0)
            if not self._has_entry(self._plot_views, entry):
                continue
            if self.minimize_plots and entry.get("collapsed") and not entry.get("rendered"):
                continue
            self._render_plot_body(entry)
            self._update_details(entry)
            if self.minimize_plots:
                self._apply_collapsed(entry)
            if self._render_queue:
                self._render_timer.start()
            return

    def _canvas_row(self, target: QWidget, body: QWidget) -> tuple[QWidget, PlotWidthHandle]:
        row = QWidget(body)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)
        row_layout.addWidget(target, 1)
        handle = PlotWidthHandle(target, body)
        row_layout.addWidget(handle, 0)
        return row, handle

    def _render_plot_body(self, entry: dict) -> None:
        plot = entry["plot"]
        body = entry["body"]
        entry["rendered"] = True
        brush_was_active = entry["brush_button"].isChecked()
        old_width_handle = entry.get("width_handle")
        fixed_width = None
        if old_width_handle is not None:
            fixed_width = getattr(old_width_handle._target, "_statstudio_fixed_width", None)
        entry["width_handle"] = None
        layout = body.layout()
        if layout is None:
            layout = QVBoxLayout(body)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
        old_figure = entry.get("figure")
        old_canvas = entry.get("canvas")
        if old_canvas is not None and old_canvas.height() > 0:
            entry["plot_height"] = old_canvas.height()
        entry["_selection_artists"] = []
        entry["profiler_widget"] = None
        entry["resize_handle"] = None
        old_selector = entry.get("selector")
        if old_selector is not None:
            try:
                old_selector.set_active(False)
                old_selector.disconnect_events()
            except Exception:
                pass
            entry["selector"] = None
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        if old_figure is not None:
            try:
                import matplotlib.pyplot as plt

                plt.close(old_figure)
            except Exception:
                pass
            self._figures = [item for item in self._figures if item[0] is not old_figure]

        session = getattr(self.result, "profiler_session", None)
        if plot.kind == "profiler" and session is not None:
            try:
                profiler_widget = InteractiveProfilerWidget(session, self)
            except Exception as exc:
                label = QLabel(f"Interactive profiler unavailable: {exc}")
                label.setStyleSheet("color:#a33;")
                layout.addWidget(label)
                entry["figure"] = None
                entry["canvas"] = None
                body.setVisible(plot.include_in_report)
                return
            profiler_widget.changed.connect(
                lambda p=plot, w=profiler_widget: self._profiler_changed(p, w)
            )
            entry["profiler_widget"] = profiler_widget
            entry["figure"] = profiler_widget.figure
            entry["canvas"] = profiler_widget.canvas
            entry["is_3d"] = False
            entry["selector"] = None
            self._attach_plot_context_menu(profiler_widget.canvas, entry)
            self._figures.append((profiler_widget.figure, profiler_widget.canvas))
            profiler_row, profiler_width = self._canvas_row(profiler_widget, body)
            layout.addWidget(profiler_row)
            if fixed_width:
                profiler_width.apply_width(fixed_width)
            entry["width_handle"] = profiler_width
            profiler_handle = PlotResizeHandle(profiler_widget.canvas, body)
            default_height = entry.get("plot_height") or max(340, profiler_widget.canvas.minimumHeight())
            profiler_handle.apply_height(default_height)
            layout.addWidget(profiler_handle)
            entry["resize_handle"] = profiler_handle
            body.setVisible(plot.include_in_report)
            for key in (
                "bins_label",
                "bins_spin",
                "bins_slider",
                "bubble_label",
                "bubble_slider",
                "bubble_value",
                "reset_button",
                "y1_points_check",
                "y1_line_check",
                "y2_points_check",
                "y2_line_check",
                "subset_button",
            ):
                entry[key].setVisible(False)
            entry["brush_button"].setVisible(False)
            entry["brush_button"].setChecked(False)
            return

        try:
            figure = build_figure(plot)
            try:
                plot.png_cache = figure_png_base64(figure)
            except Exception:
                plot.png_cache = None
        except Exception as exc:
            label = QLabel(f"Plot unavailable: {exc}")
            label.setStyleSheet("color:#a33;")
            layout.addWidget(label)
            entry["figure"] = None
            entry["canvas"] = None
            body.setVisible(plot.include_in_report)
            return

        canvas = FigureCanvasQTAgg(figure)
        canvas.setMinimumWidth(320)
        canvas.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        is_3d = bool(figure.axes) and getattr(figure.axes[0], "name", "") == "3d"
        entry["is_3d"] = is_3d
        self._capture_base_colors(figure)
        selector = None
        if plot.data is not None:
            try:
                canvas.mpl_connect(
                    "motion_notify_event",
                    lambda event, f=figure, p=plot, c=canvas: self._hover_event(event, f, p, c),
                )
            except Exception:
                pass
        brushable = self._has_brushable_points(figure)
        if self.linked_selection is not None and plot.data is not None and not is_3d and brushable:
            try:
                canvas.mpl_connect("pick_event", lambda event, p=plot: self._pick(event, p))
            except Exception:
                pass
            try:
                selector = RectangleSelector(
                    figure.axes[0],
                    lambda press, release, p=plot, f=figure: self._brush_selected(press, release, f, p),
                    useblit=False,
                    button=[1],
                    minspanx=3,
                    minspany=3,
                    spancoords="pixels",
                    interactive=True,
                    drag_from_anywhere=True,
                )
                selector.set_active(brush_was_active)
            except Exception:
                selector = None
        if plot.kind == "histogram" and not is_3d:
            try:
                canvas.mpl_connect("scroll_event", lambda event, e=entry: self._wheel_bins(event, e))
            except Exception:
                pass

        layout.addWidget(NavigationToolbar2QT(canvas, body))
        canvas_row, width_handle = self._canvas_row(canvas, body)
        layout.addWidget(canvas_row)
        if fixed_width:
            width_handle.apply_width(fixed_width)
        entry["width_handle"] = width_handle
        resize_handle = PlotResizeHandle(canvas, body)
        default_height = entry.get("plot_height") or max(320, int(canvas.sizeHint().height()) or 340)
        resize_handle.apply_height(default_height)
        layout.addWidget(resize_handle)
        entry["resize_handle"] = resize_handle
        body.setVisible(plot.include_in_report)
        entry["figure"] = figure
        entry["canvas"] = canvas
        entry["selector"] = selector
        self._attach_plot_context_menu(canvas, entry)
        self._figures.append((figure, canvas))
        entry["brush_button"].setVisible(selector is not None)
        entry["subset_button"].setVisible(
            selector is not None and self.create_subset is not None and plot.data is not None
        )
        if selector is None and entry["brush_button"].isChecked():
            entry["brush_button"].setChecked(False)
        entry["reset_button"].setVisible(is_3d)
        entry["bins_label"].setVisible(plot.kind == "histogram")
        entry["bins_spin"].setVisible(plot.kind == "histogram")
        entry["bins_slider"].setVisible(plot.kind == "histogram")
        self._sync_bin_controls(entry)
        bubble_visible = plot.kind == "bubble"
        entry["bubble_label"].setVisible(bubble_visible)
        entry["bubble_slider"].setVisible(bubble_visible)
        entry["bubble_value"].setVisible(bubble_visible)
        self._sync_bubble_control(entry)
        y1_visible = plot.kind in {"scatter", "line"}
        entry["y1_points_check"].setVisible(y1_visible)
        entry["y1_line_check"].setVisible(y1_visible)
        self._sync_y1_controls(entry)
        y2_visible = plot.kind in {"scatter", "line", "bar"} and bool((plot.params or {}).get("y2"))
        entry["y2_points_check"].setVisible(y2_visible)
        entry["y2_line_check"].setVisible(y2_visible)
        self._sync_y2_controls(entry)
        if not is_3d and self._last_selection is not None:
            try:
                self.apply_selection(*self._last_selection)
            except Exception:
                pass

    def _sync_bin_controls(self, entry: dict) -> None:
        plot = entry["plot"]
        value = plot.params.get("bins", "auto")
        try:
            numeric = int(value) if value not in (None, "auto") else 0
        except (TypeError, ValueError):
            numeric = 0
        entry["syncing"] = True
        entry["bins_spin"].setValue(numeric)
        entry["bins_slider"].setValue(numeric)
        entry["syncing"] = False

    def _bin_control_changed(self, entry: dict, value: int, source: str) -> None:
        if entry.get("syncing"):
            return
        entry["syncing"] = True
        if source == "spin":
            entry["bins_slider"].setValue(value)
        else:
            entry["bins_spin"].setValue(value)
        entry["syncing"] = False
        entry["bins_timer"].start()

    def _wheel_bins(self, event, entry: dict) -> None:
        figure = entry.get("figure")
        if figure is None or not figure.axes or getattr(event, "inaxes", None) is not figure.axes[0]:
            return
        step = 1 if getattr(event, "button", None) == "up" else -1
        current = entry["bins_spin"].value()
        if current <= 0:
            current = 10
        entry["bins_spin"].setValue(max(1, current + step))

    def _apply_bins(self, entry: dict) -> None:
        if all(entry is not item for item in self._plot_views):
            return
        value = entry["bins_spin"].value()
        entry["plot"].params["bins"] = value if value > 0 else "auto"
        self._rebuild_plot_view(entry["plot"])

    def _sync_bubble_control(self, entry: dict) -> None:
        plot = entry["plot"]
        try:
            value = int(round(float(plot.params.get("bubble_scale", 1.0)) * 100))
        except (TypeError, ValueError):
            value = 100
        value = max(25, min(400, value))
        entry["syncing"] = True
        entry["bubble_slider"].setValue(value)
        entry["bubble_value"].setText(f"{value}%")
        entry["syncing"] = False

    def _bubble_control_changed(self, entry: dict, value: int) -> None:
        if entry.get("syncing"):
            return
        entry["bubble_value"].setText(f"{value}%")
        entry["bubble_timer"].start()

    def _apply_bubble_scale(self, entry: dict) -> None:
        if all(entry is not item for item in self._plot_views):
            return
        plot = entry["plot"]
        if plot.kind != "bubble":
            return
        scale = entry["bubble_slider"].value() / 100.0
        if abs(scale - 1.0) > 1e-9:
            plot.params["bubble_scale"] = scale
        else:
            plot.params.pop("bubble_scale", None)
        self._rebuild_plot_view(plot)

    def _sync_y1_controls(self, entry: dict) -> None:
        plot = entry["plot"]
        params = plot.params or {}
        entry["syncing"] = True
        entry["y1_points_check"].setChecked(
            bool(params.get("y1_show_points", plot.kind == "scatter"))
        )
        entry["y1_line_check"].setChecked(
            bool(params.get("y1_show_line", plot.kind == "line"))
        )
        entry["syncing"] = False

    def _y1_control_changed(self, entry: dict) -> None:
        if entry.get("syncing"):
            return
        plot = entry["plot"]
        default_line = plot.kind == "line"
        default_points = plot.kind == "scatter"
        points = entry["y1_points_check"].isChecked()
        line = entry["y1_line_check"].isChecked()
        if points != default_points:
            plot.params["y1_show_points"] = points
        else:
            plot.params.pop("y1_show_points", None)
        if line != default_line:
            plot.params["y1_show_line"] = line
        else:
            plot.params.pop("y1_show_line", None)
        self._rebuild_plot_view(plot)

    def _sync_y2_controls(self, entry: dict) -> None:
        params = entry["plot"].params or {}
        entry["syncing"] = True
        entry["y2_points_check"].setChecked(bool(params.get("y2_show_points", True)))
        entry["y2_line_check"].setChecked(bool(params.get("y2_show_line", True)))
        entry["syncing"] = False

    def _y2_control_changed(self, entry: dict) -> None:
        if entry.get("syncing"):
            return
        plot = entry["plot"]
        if not (plot.params or {}).get("y2"):
            return
        if entry["y2_points_check"].isChecked():
            plot.params.pop("y2_show_points", None)
        else:
            plot.params["y2_show_points"] = False
        if entry["y2_line_check"].isChecked():
            plot.params.pop("y2_show_line", None)
        else:
            plot.params["y2_show_line"] = False
        self._rebuild_plot_view(plot)

    def _toggle_brush(self, entry: dict, checked: bool) -> None:
        selector = entry.get("selector")
        if selector is not None:
            selector.set_active(checked)

    def _reset_3d(self, entry: dict) -> None:
        figure = entry.get("figure")
        if not figure or not figure.axes:
            return
        params = entry["plot"].params or {}
        try:
            figure.axes[0].view_init(elev=float(params.get("elev", 22)), azim=float(params.get("azim", -60)))
            entry["canvas"].draw_idle()
        except Exception:
            pass

    def _update_details(self, entry: dict) -> None:
        plot = entry["plot"]
        if entry.get("is_3d"):
            hint = "Drag to rotate · scroll to zoom"
        elif plot.kind == "profiler" and entry.get("profiler_widget") is not None:
            hint = "Drag the red lines, change factor settings, or globally optimize all unlocked factors."
        elif plot.kind == "histogram":
            hint = "Scroll over the plot or drag the slider to change bins."
        elif plot.kind == "bubble":
            hint = "Drag the slider to change the bubble size scale."
        else:
            hint = ""
        entry["hint_label"].setText(hint)
        entry["hint_label"].setVisible(bool(hint))
        subset = entry.get("subset_button")
        if subset is not None:
            subset.setEnabled(self.create_subset is not None and plot.data is not None)
        controls = (
            entry.get("hint_label"),
            entry.get("y1_points_check"),
            entry.get("y1_line_check"),
            entry.get("y2_points_check"),
            entry.get("y2_line_check"),
            subset,
        )
        visible = any(widget is not None and not widget.isHidden() for widget in controls)
        details = entry.get("details")
        if details is not None:
            details.setVisible(visible)
        splitter = entry.get("splitter")
        if splitter is not None:
            changed = entry.get("_details_visible") != visible
            if changed or not entry.get("_details_initialized"):
                splitter.setSizes([520, 260] if visible else [1, 0])
                entry["_details_visible"] = visible
                entry["_details_initialized"] = True

    def _request_subset(self, plot) -> None:
        if self.create_subset is not None:
            self.create_subset()

    def _edit_plot(self, plot) -> None:
        dialog = PlotEditDialog(plot, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result is None:
            return
        title, params = dialog.result
        plot.params = params
        plot.title = title
        self._rebuild_plot_view(plot)
        self._refresh_heading(plot)

    def _sync_replay_plot(self, plot) -> None:
        params = getattr(self.result, "params", None)
        if not isinstance(params, dict):
            return
        replay = params.get("_replay_plots")
        if not isinstance(replay, list):
            return
        index = next(
            (position for position, candidate in enumerate(self.result.plots) if candidate is plot),
            None,
        )
        if index is None or index >= len(replay) or not isinstance(replay[index], dict):
            return
        item = replay[index]
        item["kind"] = plot.kind
        item["params"] = dict(plot.params or {})
        item["title"] = plot.title
        item["include_in_report"] = bool(plot.include_in_report)

    def _refresh_heading(self, plot) -> None:
        for entry in self._plot_views:
            if entry["plot"] is plot:
                entry["title_label"].setText(plot.title or plot.kind.title())
                self._update_details(entry)

    def _profiler_changed(self, plot, widget) -> None:
        entry = next((item for item in self._plot_views if item["plot"] is plot), None)
        try:
            plot.data = widget.snapshot_frame()
            plot.png_cache = None
        except Exception:
            pass
        if entry is not None:
            self._update_details(entry)
        if self.report_changed is not None:
            self.report_changed()

    def _rebuild_plot_view(self, plot) -> None:
        entry = next((item for item in self._plot_views if item["plot"] is plot), None)
        if entry is None:
            return
        base = self._plot_base.get(id(plot))
        if base is not None:
            if self.local_filter:
                try:
                    data, ids = filtered_plot_data(base[0], base[1], self.local_filter)
                    plot.data = data
                    plot.row_ids = ids
                except Exception:
                    pass
            else:
                plot.data = base[0].clone()
                plot.row_ids = list(base[1]) if base[1] is not None else None
                if base[1] is not None:
                    plot.data._statstudio_row_ids = list(base[1])
        plot.png_cache = None
        self._sync_replay_plot(plot)
        pending = self._has_entry(self._render_queue, entry)
        hidden = self.minimize_plots and bool(entry.get("collapsed"))
        if entry.get("rendered") or (not pending and not hidden):
            self._render_plot_body(entry)
        self._refresh_heading(plot)
        if self.minimize_plots:
            self._apply_collapsed(entry)
        if self.report_changed is not None:
            self.report_changed()

    def _add_deferred_plot(self) -> None:
        deferred = list(getattr(self.result, "deferred_plots", []) or [])
        if not deferred:
            return
        titles = [plot.title or plot.kind.title() for plot in deferred]
        selection, ok = QInputDialog.getItem(self, "Add Plot", "Plot to add:", titles, 0, False)
        if not ok or not selection:
            return
        index = titles.index(selection)
        plot = deferred.pop(index)
        self.result.deferred_plots = deferred
        self.result.plots.append(plot)
        self._add_plot(plot)
        if self.report_changed is not None:
            self.report_changed()

    def _toggle_collapsed(self, entry: dict) -> None:
        entry["collapsed"] = not entry.get("collapsed", False)
        plot = entry["plot"]
        plot.collapsed = bool(entry["collapsed"])
        plot.include_in_report = not plot.collapsed
        self._apply_collapsed(entry)
        if self.report_changed is not None:
            self.report_changed()

    def _apply_collapsed(self, entry: dict) -> None:
        collapsed = bool(entry.get("collapsed"))
        splitter = entry.get("splitter")
        if splitter is not None:
            splitter.setVisible(not collapsed)
        body = entry.get("body")
        if body is not None:
            body.setVisible(not collapsed)
        entry["toggle"].setText("+" if collapsed else "-")
        brush = entry.get("brush_button")
        if brush is not None:
            brush.setVisible(not collapsed and entry.get("selector") is not None)
        reset = entry.get("reset_button")
        if reset is not None:
            reset.setVisible(not collapsed and bool(entry.get("is_3d")))
        if not collapsed:
            self._ensure_rendered(entry)

    def _toggle_plot(self, plot, body: QWidget, toggle: QToolButton) -> None:
        plot.include_in_report = not plot.include_in_report
        body.setVisible(plot.include_in_report)
        toggle.setText("-" if plot.include_in_report else "+")
        if self.report_changed is not None:
            self.report_changed()

    def _attach_plot_context_menu(self, canvas, entry: dict) -> None:
        if canvas is None:
            return
        canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        canvas.customContextMenuRequested.connect(
            lambda position, target=canvas, plot_entry=entry: self._show_plot_context_menu(
                target, position, plot_entry
            )
        )

    def build_plot_context_menu(self, canvas, entry: dict) -> QMenu | None:
        figure = entry.get("figure")
        if figure is None:
            return None
        plot = entry["plot"]
        menu = QMenu(canvas)
        menu.addAction("Copy Plot", lambda: self.copy_plot_figure(figure))
        menu.addAction(
            "Export Plot as PNG...",
            lambda: self._export_plot_figure(figure, plot.title or plot.kind.title(), "PNG (*.png)", ".png"),
        )
        menu.addAction(
            "Export Plot as SVG...",
            lambda: self._export_plot_figure(figure, plot.title or plot.kind.title(), "SVG (*.svg)", ".svg"),
        )
        menu.addSeparator()
        menu.addAction("Export All Plots...", self.export_plots)
        return menu

    def _show_plot_context_menu(self, canvas, position, entry: dict) -> None:
        menu = self.build_plot_context_menu(canvas, entry)
        if menu is not None:
            menu.exec(canvas.mapToGlobal(position))

    def _export_plot_figure(self, figure, title: str, file_filter: str, suffix: str) -> None:
        safe_title = "".join(
            character if character.isalnum() or character in " -_" else "_"
            for character in title
        ).strip() or "plot"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Plot",
            f"{safe_title}{suffix}",
            file_filter,
        )
        if not path:
            return
        path = _with_suffix(path, suffix)
        try:
            figure.savefig(path, dpi=180, bbox_inches="tight")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def copy_plot_figure(self, figure) -> None:
        buffer = io.BytesIO()
        try:
            figure.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
            image = QImage.fromData(buffer.getvalue(), "PNG")
            QApplication.clipboard().setPixmap(QPixmap.fromImage(image))
        except Exception as exc:
            QMessageBox.critical(self, "Copy Plot", str(exc))

    def _visible_figures(self) -> list:
        return [entry["figure"] for entry in self._plot_views if entry["plot"].include_in_report and entry["figure"] is not None]

    def _python_text(self) -> str:
        table_name = getattr(self.table, "name", self.result.source_table)
        return _python_prelude(table_name, self.code) + self.code.strip() + "\n"

    def copy_python(self) -> None:
        QApplication.clipboard().setText(self._python_text())

    def export_python(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Python Script", f"{self.result.title}.py", "Python (*.py)")
        if not path:
            return
        try:
            Path(_with_suffix(path, ".py")).write_text(self._python_text(), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def export_html(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Report as HTML", f"{self.result.title}.html", "HTML (*.html)")
        if not path:
            return
        try:
            Path(_with_suffix(path, ".html")).write_text(self.result.to_html(include_plots=True), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def export_interactive_html(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Interactive Report", f"{self.result.title}.html", "HTML (*.html)")
        if not path:
            return
        try:
            Path(_with_suffix(path, ".html")).write_text(self.result.to_html(include_plots=True, interactive=True), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def _mark_selection(self, rows) -> None:
        for entry in self._plot_views:
            entry["selected_count"] = len(rows)
            self._update_details(entry)

    def _pick(self, event, plot) -> None:
        if self.linked_selection is None or plot.data is None:
            return
        rows = ids_for_event(event, plot)
        if rows:
            self._last_selection = (self._table_name(), list(rows))
            self._mark_selection(rows)
            self.linked_selection(rows)

    def _has_brushable_points(self, figure) -> bool:
        for ax in figure.axes:
            for collection in ax.collections:
                if getattr(collection, "_statstudio_row_ids", None):
                    return True
            for patch in ax.patches:
                if getattr(patch, "_statstudio_row_ids", None):
                    return True
        return False

    def _capture_base_colors(self, figure) -> None:
        for ax in figure.axes:
            for collection in ax.collections:
                if getattr(collection, "_statstudio_row_ids", None):
                    try:
                        collection._statstudio_base_colors = np.array(
                            collection.get_facecolor(), dtype=float, copy=True
                        )
                    except Exception:
                        pass

    def _hover_event(self, event, figure, plot, canvas) -> None:
        if plot.data is None or getattr(event, "inaxes", None) is None:
            QToolTip.hideText()
            return
        collection, indices = hit_test(figure, event)
        if collection is None:
            QToolTip.hideText()
            return
        rows = ids_for_indices(collection, plot, indices)
        if not rows:
            QToolTip.hideText()
            return
        QToolTip.showText(QCursor.pos(), describe_row(plot, rows[0]), canvas)

    def _brush_selected(self, press, release, figure, plot) -> None:
        if self.linked_selection is None or plot.data is None:
            return
        try:
            xmin, xmax = press.xdata, release.xdata
            ymin, ymax = press.ydata, release.ydata
        except Exception:
            return
        if None in (xmin, xmax, ymin, ymax):
            return
        axes = getattr(press, "inaxes", None) or figure.axes[0]
        rows = ids_in_rect(figure, plot, xmin, xmax, ymin, ymax, axes=axes)
        if rows:
            self._last_selection = (self._table_name(), list(rows))
            self._mark_selection(rows)
            self.linked_selection(rows)

    def _clear_histogram_overlay(self, entry: dict) -> None:
        for artist in entry.get("_selection_artists", []):
            try:
                artist.remove()
            except Exception:
                pass
        entry["_selection_artists"] = []

    def _apply_histogram_selection(self, entry: dict, selected: set) -> None:
        """Overlay the brushed subset on a histogram (bins cannot be recolored per point)."""
        self._clear_histogram_overlay(entry)
        plot = entry.get("plot")
        figure = entry.get("figure")
        if plot is None or figure is None or not figure.axes:
            return
        if plot.kind != "histogram" or plot.data is None or not selected:
            return
        column = plot.params.get("column") or plot.params.get("x")
        if not column or column not in plot.data.columns:
            return
        values = plot.data[column].cast(pl.Float64, strict=False).to_numpy()
        full = values[~np.isnan(values)]
        if full.size == 0:
            return
        try:
            edges = np.histogram_bin_edges(full, bins=plot.params.get("bins", "auto"))
        except Exception:
            return
        if plot.row_ids is not None and len(plot.row_ids) == plot.data.height:
            row_ids = plot.row_ids
        else:
            row_ids = range(plot.data.height)
        mask = np.array([row_id in selected for row_id in row_ids], dtype=bool)
        subset = values[mask]
        subset = subset[~np.isnan(subset)]
        if subset.size == 0:
            return
        density = bool(plot.params.get("distribution"))
        try:
            heights, _ = np.histogram(subset, bins=edges, density=density)
            bars = figure.axes[0].bar(
                edges[:-1],
                heights,
                width=np.diff(edges),
                align="edge",
                color="#1f4e79",
                alpha=0.6,
                linewidth=0,
                zorder=6,
            )
        except Exception:
            return
        entry["_selection_artists"] = [bars]

    def apply_selection(self, table_name: str, row_ids) -> None:
        source = getattr(self.result, "source_table", "") or ""
        table = getattr(self, "table", None)
        view_table_name = getattr(table, "name", "") if table is not None else ""
        names = {source, view_table_name}
        if table_name and table_name not in names:
            return
        selected = set(row_ids)
        self._last_selection = (table_name, list(row_ids))
        for entry in self._plot_views:
            entry["selected_count"] = len(selected)
            self._update_details(entry)
        for entry in self._plot_views:
            figure = entry.get("figure")
            if figure is not None:
                self._apply_histogram_selection(entry, selected)
                for ax in figure.axes:
                    for collection in ax.collections:
                        ids = getattr(collection, "_statstudio_row_ids", None)
                        base = getattr(collection, "_statstudio_base_colors", None)
                        if not ids or base is None or len(base) == 0:
                            continue
                        colors = np.array(
                            [base[position % len(base)] for position in range(len(ids))],
                            dtype=float,
                        )
                        if selected:
                            for position, row_id in enumerate(ids):
                                if row_id not in selected:
                                    colors[position][:3] = 1.0 - (1.0 - colors[position][:3]) * 0.25
                        try:
                            collection.set_facecolor(colors)
                        except Exception:
                            pass
            canvas = entry.get("canvas")
            if canvas is not None:
                try:
                    canvas.draw_idle()
                except Exception:
                    pass

    def export_plots(self) -> None:
        figures = self._visible_figures()
        if not figures:
            QMessageBox.information(self, "Export Plots", "This report has no visible plots.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Export Plot Images")
        if not folder:
            return
        try:
            root = Path(folder)
            for index, figure in enumerate(figures, start=1):
                figure.savefig(root / f"plot_{index:02d}.png", dpi=150, bbox_inches="tight")
                try:
                    figure.savefig(root / f"plot_{index:02d}.svg", bbox_inches="tight")
                except Exception:
                    pass
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def export_word(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Report as Word", f"{self.result.title}.docx", "Word (*.docx)")
        if not path:
            return
        try:
            from statstudio.io.docx import write_docx

            blocks: list[tuple[str, object]] = []
            if self.result.summary:
                blocks.append(("paragraph", self.result.summary))
            for table in self.result.tables:
                if not table.include_in_report:
                    continue
                blocks.append(("heading", table.title))
                if table.notes:
                    blocks.append(("paragraph", table.notes))
                blocks.append(("table", table.frame))
            figures = self._visible_figures()
            if figures:
                blocks.append(("heading", "Figures"))
                for _ in figures:
                    blocks.append(("image", None))
            write_docx(_with_suffix(path, ".docx"), self.result.title, blocks, figures)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def export_pdf(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Report as PDF", f"{self.result.title}.pdf", "PDF (*.pdf)")
        if not path:
            return
        try:
            from PySide6.QtGui import QTextDocument
            from PySide6.QtPrintSupport import QPrinter

            with tempfile.TemporaryDirectory() as folder:
                visible = [plot for plot in self.result.plots if plot.include_in_report]
                figure_by_plot = {id(entry["plot"]): entry["figure"] for entry in self._plot_views}
                urls = []
                for plot in visible:
                    figure = figure_by_plot.get(id(plot))
                    if figure is None:
                        urls.append("")
                        continue
                    image_path = Path(folder) / f"plot_{len(urls)}.png"
                    figure.savefig(image_path, dpi=130, bbox_inches="tight")
                    urls.append(image_path.as_uri())
                html = self.result.to_html(include_plots=True, plot_urls=urls)
                document = QTextDocument()
                document.setHtml(html)
                printer = QPrinter(QPrinter.PrinterMode.HighResolution)
                printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
                printer.setOutputFileName(_with_suffix(path, ".pdf"))
                document.print_(printer)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))


class _WordHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, object]] = []
        self._table_depth = 0
        self._rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._paragraph: list[str] | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "table":
            if self._table_depth == 0:
                self._rows = []
            self._table_depth += 1
        elif self._table_depth and tag == "tr":
            self._row = []
        elif self._table_depth and tag in {"td", "th"}:
            self._cell = []
        elif not self._table_depth and tag in {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self._paragraph = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "table" and self._table_depth:
            self._table_depth -= 1
            if self._table_depth == 0 and self._rows:
                width = max(len(row) for row in self._rows)
                rows = [row + [""] * (width - len(row)) for row in self._rows]
                if len(rows) > 1:
                    self.blocks.append(
                        ("table", pl.DataFrame(rows[1:], schema=rows[0], orient="row"))
                    )
                elif rows:
                    self.blocks.append(
                        ("table", pl.DataFrame({name: [] for name in rows[0]}))
                    )
        elif self._table_depth and tag == "tr" and self._row is not None:
            if any(cell.strip() for cell in self._row):
                self._rows.append(self._row)
            self._row = None
        elif self._table_depth and tag in {"td", "th"} and self._cell is not None:
            if self._row is not None:
                self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif not self._table_depth and tag in {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6"}:
            if self._paragraph is not None:
                text = " ".join("".join(self._paragraph).split())
                if text:
                    self.blocks.append(("paragraph", text))
            self._paragraph = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)
        elif self._paragraph is not None:
            self._paragraph.append(data)


def _html_word_blocks(html_text: str) -> list[tuple[str, object]]:
    parser = _WordHTMLParser()
    try:
        parser.feed(html_text or "")
        parser.close()
    except Exception:
        return []
    return parser.blocks


class SavedReportView(QWidget):
    minimize_requested = Signal()
    maximize_requested = Signal()
    delete_requested = Signal()

    def __init__(
        self,
        title: str,
        html_text: str,
        parent: QWidget | None = None,
        rerun: Callable[[], None] | None = None,
        code: str = "",
        table_name: str = "",
        interactive_html: Callable[[], str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.html_text = html_text
        self.rerun = rerun
        self.code = code
        self.table_name = table_name
        self.interactive_html = interactive_html
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.header = QFrame()
        self.header.setObjectName("documentHeader")
        toolbar = QHBoxLayout(self.header)
        toolbar.setContentsMargins(9, 4, 6, 4)
        toolbar.setSpacing(7)
        label = QLabel(title)
        label.setObjectName("documentTitle")
        toolbar.addWidget(label)
        help_button = QPushButton("Help")
        icons.set_button_icon(help_button, "help")
        help_button.setProperty("quiet", "true")
        help_button.setToolTip("Open help for saved reports")
        help_button.clicked.connect(self._show_help)
        toolbar.addWidget(help_button)
        toolbar.addStretch(1)
        if rerun:
            rerun_button = QPushButton("Re-run")
            rerun_button.clicked.connect(rerun)
            toolbar.addWidget(rerun_button)
        if code:
            copy_button = QPushButton("Copy Python")
            copy_button.clicked.connect(self.copy_python)
            toolbar.addWidget(copy_button)
            save_button = QPushButton("Save Python")
            save_button.clicked.connect(self.export_python)
            toolbar.addWidget(save_button)
        exports = [("HTML...", self.export_html)]
        if self.interactive_html is not None:
            exports.append(("Interactive HTML...", self.export_interactive_html))
        exports.extend([("PDF...", self.export_pdf), ("Word...", self.export_word)])
        toolbar.addWidget(_export_button(self, exports))
        self.window_controls = WindowControls()
        self.window_controls.minimize_requested.connect(self.minimize_requested.emit)
        self.window_controls.maximize_requested.connect(self.maximize_requested.emit)
        self.window_controls.delete_requested.connect(self.delete_requested.emit)
        toolbar.addWidget(self.window_controls)
        layout.addWidget(self.header)
        self.browser = QTextBrowser()
        self.browser.setHtml(html_text)
        layout.addWidget(self.browser, 1)
        from statstudio.ui.dialogs.help_topics import install_context_help

        install_context_help(self, "reports")

    def _show_help(self) -> None:
        from statstudio.ui.dialogs.help_topics import open_help

        open_help(self, "reports")

    def _python_text(self) -> str:
        return _python_prelude(self.table_name, self.code) + self.code.strip() + "\n"

    def copy_python(self) -> None:
        QApplication.clipboard().setText(self._python_text())

    def export_python(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Python Script", f"{self.title}.py", "Python (*.py)")
        if not path:
            return
        try:
            Path(_with_suffix(path, ".py")).write_text(self._python_text(), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def export_html(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Report as HTML", f"{self.title}.html", "HTML (*.html)")
        if not path:
            return
        try:
            Path(_with_suffix(path, ".html")).write_text(self.html_text, encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def export_interactive_html(self) -> None:
        if self.interactive_html is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Interactive Report",
            f"{self.title}.html",
            "HTML (*.html)",
        )
        if not path:
            return
        try:
            content = self.interactive_html()
            Path(_with_suffix(path, ".html")).write_text(content, encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def _embedded_pngs(self) -> list[bytes]:
        import base64
        import re

        images = []
        for match in re.finditer(r"data:image/png;base64,([A-Za-z0-9+/=\s]+)", self.html_text):
            try:
                images.append(base64.b64decode(match.group(1)))
            except Exception:
                continue
        return images

    def export_word(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Report as Word", f"{self.title}.docx", "Word (*.docx)")
        if not path:
            return
        try:
            from statstudio.io.docx import write_docx

            images = self._embedded_pngs()
            blocks = _html_word_blocks(self.html_text)
            if not blocks:
                blocks = [("paragraph", "Saved StatStudio report.")]
            if images:
                blocks.append(("heading", "Figures"))
            for data in images:
                blocks.append(("image_data", data))
            write_docx(_with_suffix(path, ".docx"), self.title, blocks)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def export_pdf(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Report as PDF", f"{self.title}.pdf", "PDF (*.pdf)")
        if not path:
            return
        try:
            import base64
            import re

            from PySide6.QtGui import QTextDocument
            from PySide6.QtPrintSupport import QPrinter

            with tempfile.TemporaryDirectory() as folder:
                counter = {"value": 0}

                def replace(match):
                    counter["value"] += 1
                    image_path = Path(folder) / f"image_{counter['value']}.png"
                    try:
                        image_path.write_bytes(base64.b64decode(match.group(1)))
                    except Exception:
                        return ""
                    return image_path.as_uri()

                html = re.sub(r"data:image/png;base64,([A-Za-z0-9+/=\s]+)", replace, self.html_text)
                document = QTextDocument()
                document.setHtml(html)
                printer = QPrinter(QPrinter.PrinterMode.HighResolution)
                printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
                printer.setOutputFileName(_with_suffix(path, ".pdf"))
                document.print_(printer)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
