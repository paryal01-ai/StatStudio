from __future__ import annotations

import contextlib
import importlib
import io
import traceback

import numpy as np
import pandas as pd
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from statstudio.core import transform
from statstudio.core.joins import append_tables, merge_tables
from statstudio.core.project import Project
from statstudio.core.table import DataTable, add_rows
from statstudio.io.file_import import CSVOptions, read_file
from statstudio.io.sample_data import load_sample
from statstudio.io.table_io import load_table
from statstudio.stats.results import AnalysisResult, PlotSpec


class _LazyModule:
    """Resolve a heavy package only when a script actually uses it."""

    def __init__(self, name: str) -> None:
        self._name = name

    def _module(self):
        return importlib.import_module(self._name)

    def __getattr__(self, name: str):
        return getattr(self._module(), name)

    def __repr__(self) -> str:
        return f"<lazy module {self._name!r}>"


class ConsoleSDK:
    """Small scripting API exposing the StatStudio automation surface."""

    def __init__(self, console: "PythonConsole") -> None:
        self._console = console

    def datasets(self) -> list[str]:
        return [table.name for table in self._console.project.tables]

    def dataset(self, name: str):
        return self._console.project.get_table(name)

    def analyses(self) -> list[str]:
        return [report.title for report in self._console.project.reports]

    def reports(self) -> list[str]:
        return self.analyses()

    def history(self) -> list[str]:
        return list(self._console.history)

    def journal(self) -> list[str]:
        return [entry.title for entry in self._console.project.journal]

    def run(self, code: str) -> str:
        return self._console.execute(code)

    def show(self, result: AnalysisResult):
        """Open an AnalysisResult in a report window."""
        if not isinstance(result, AnalysisResult):
            raise TypeError("sdk.show expects an AnalysisResult returned by an analysis.")
        window = self._console.window()
        show_result = getattr(window, "show_result", None)
        if not callable(show_result):
            raise RuntimeError("The report window is unavailable in this context.")
        return show_result(result)

    def new_dataset(self, name: str = "Dataset"):
        table = DataTable(pd.DataFrame(), name)
        window = self._console.window()
        if hasattr(window, "_add_table"):
            return window._add_table(table)
        self._console.project.add_table(table)
        return table


class PythonConsole(QWidget):
    def __init__(self, project: Project, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project = project
        self.history: list[str] = []
        self._history_pos = 0
        self.namespace: dict[str, object] = {}
        self.sdk = ConsoleSDK(self)
        self._reset_namespace()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(QFont("monospace", 9))
        self.output.setPlainText(
            "StatStudio Python console\n"
            "Available: project, tables(), stats, plots, pd, np, sdk\n"
            "Persistent namespace: variables defined here carry across runs.\n"
            "Example: sdk.datasets()  |  result = stats.descriptive.describe(tables()[0].analysis_df(), ['Height'])\n"
            "Display a result: sdk.show(result)\n"
        )
        layout.addWidget(self.output, 1)
        input_row = QHBoxLayout()
        input_row.addWidget(QLabel(">>>"))
        self.input = QPlainTextEdit()
        self.input.setFont(QFont("monospace", 9))
        self.input.setMaximumHeight(72)
        self.input.setPlaceholderText("Enter Python code. Ctrl+Enter to run.")
        self.input.installEventFilter(self)
        input_row.addWidget(self.input, 1)
        run_button = QPushButton("Run")
        run_button.clicked.connect(self.run_code)
        input_row.addWidget(run_button)
        layout.addLayout(input_row)
        from statstudio.ui.dialogs.help_topics import install_context_help

        install_context_help(self, "python-console")

    def _reset_namespace(self) -> None:
        self.namespace = {
            "project": self.project,
            "tables": lambda: self.project.tables,
            "stats": _LazyModule("statstudio.stats"),
            "plots": _LazyModule("statstudio.plots"),
            "pd": pd,
            "np": np,
            "sdk": self.sdk,
            "transform": transform,
            "merge_tables": merge_tables,
            "append_tables": append_tables,
            "read_file": read_file,
            "CSVOptions": CSVOptions,
            "load_sample": load_sample,
            "load_table": load_table,
            "DataTable": DataTable,
            "add_rows": add_rows,
            "PlotSpec": PlotSpec,
        }

    def set_project(self, project: Project) -> None:
        self.project = project
        self._reset_namespace()

    def eventFilter(self, obj, event):
        if obj is self.input and event.type() == QEvent.Type.KeyPress:
            control = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            if event.key() == Qt.Key.Key_Return and control:
                self.run_code()
                return True
            if control and event.key() == Qt.Key.Key_Up and self.history:
                self._history_pos = min(len(self.history), self._history_pos + 1)
                self.input.setPlainText(self.history[-self._history_pos])
                return True
            if control and event.key() == Qt.Key.Key_Down:
                self._history_pos = max(0, self._history_pos - 1)
                self.input.setPlainText(self.history[-self._history_pos] if self._history_pos else "")
                return True
        return super().eventFilter(obj, event)

    def _execute(self, code: str) -> tuple[str, bool]:
        code = code.strip()
        if not code:
            return "", True
        buffer = io.StringIO()
        self.history.append(code)
        self._history_pos = 0
        self.namespace["project"] = self.project
        ok = True
        try:
            with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                try:
                    result = eval(compile(code, "<console>", "eval"), self.namespace)
                except SyntaxError:
                    exec(compile(code, "<console>", "exec"), self.namespace)
                    result = None
                if result is not None:
                    print(repr(result))
        except Exception:
            ok = False
            buffer.write(traceback.format_exc())
        return buffer.getvalue().rstrip(), ok

    def execute(self, code: str) -> str:
        return self._execute(code)[0]

    def run_script(self, code: str, table: DataTable | None = None) -> tuple[str, bool]:
        sentinel = object()
        previous_table = self.namespace.get("table", sentinel)
        previous_tables = self.namespace.get("_tables", sentinel)
        self.namespace["_tables"] = {
            item.name: (item if table is not None and item is table else item.copy())
            for item in self.project.tables
        }
        if table is not None:
            self.namespace["table"] = table
        try:
            self.output.appendPlainText(">>> [script]")
            text, ok = self._execute(code)
            if text:
                self.output.appendPlainText(text)
            if ok:
                from statstudio.core.runtime import sync_tables

                sync_tables(self.project, self.namespace, table)
            return text, ok
        finally:
            if previous_table is sentinel:
                self.namespace.pop("table", None)
            else:
                self.namespace["table"] = previous_table
            if previous_tables is sentinel:
                self.namespace.pop("_tables", None)
            else:
                self.namespace["_tables"] = previous_tables

    def run_script_with_table(self, code: str, table: DataTable) -> tuple[str, bool]:
        return self.run_script(code, table=table)

    def run_code(self) -> None:
        code = self.input.toPlainText()
        if not code.strip():
            return
        self.output.appendPlainText(f">>> {code}")
        text, _ok = self._execute(code)
        if text:
            self.output.appendPlainText(text)
        self.input.clear()
