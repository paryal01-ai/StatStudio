from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from statstudio.core import scripting
from statstudio.core.project import Project
from statstudio.core.table import DataTable
from statstudio.io.table_io import TABLE_SUFFIX, save_table
from statstudio.ui.console import PythonConsole
from statstudio.ui.dialogs.window import IndependentDialog


def _unique_script_name(project: Project, name: str) -> str:
    base = name.strip() or "Recorded script"
    if base not in project.scripts:
        return base
    index = 2
    while f"{base} ({index})" in project.scripts:
        index += 1
    return f"{base} ({index})"


class _CodeDialog(IndependentDialog):
    def __init__(self, title: str, code: str, project: Project, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 620)
        self.project = project
        self.code = code
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(title))
        self.editor = QPlainTextEdit()
        self.editor.setFont(QFont("monospace", 9))
        self.editor.setPlainText(code)
        layout.addWidget(self.editor, 1)
        buttons = QHBoxLayout()
        copy_button = QPushButton("Copy")
        copy_button.clicked.connect(self._copy)
        buttons.addWidget(copy_button)
        save_button = QPushButton("Save to Scripts")
        save_button.clicked.connect(self._save_to_scripts)
        buttons.addWidget(save_button)
        export_button = QPushButton("Export .py")
        export_button.clicked.connect(self._export)
        buttons.addWidget(export_button)
        buttons.addStretch(1)
        help_button = QPushButton("Help")
        from statstudio.ui.dialogs.help_topics import dialog_help_topic, install_context_help, open_help

        help_button.clicked.connect(lambda: open_help(self, dialog_help_topic(self)))
        buttons.addWidget(help_button)
        install_context_help(self)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        close.accepted.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)

    def _copy(self) -> None:
        QApplication.clipboard().setText(self.editor.toPlainText())

    def _save_to_scripts(self) -> None:
        name = _unique_script_name(self.project, self.windowTitle())
        self.project.scripts[name] = self.editor.toPlainText()
        window = self.window()
        if hasattr(window, "_mark_project_dirty"):
            window._mark_project_dirty()
        QMessageBox.information(self, "Save Script", f"Saved script {name!r} in the project.")

    def _export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Python", f"{self.windowTitle()}.py", "Python (*.py)")
        if not path:
            return
        try:
            Path(path).write_text(self.editor.toPlainText(), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))


class TableScriptsDialog(IndependentDialog):
    def __init__(self, table: DataTable, project: Project, console: PythonConsole, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Linked Scripts - {table.name}")
        self.resize(900, 620)
        self.table = table
        self.project = project
        self.console = console
        self._job = None
        layout = QVBoxLayout(self)
        content = QHBoxLayout()
        side = QVBoxLayout()
        side.addWidget(QLabel("Scripts linked to this table"))
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._show_current)
        side.addWidget(self.list, 1)
        content.addLayout(side, 1)
        right = QVBoxLayout()
        self.preview = QPlainTextEdit()
        self.preview.setFont(QFont("monospace", 9))
        self.preview.setReadOnly(True)
        right.addWidget(self.preview, 1)
        actions = QHBoxLayout()
        copy_button = QPushButton("Copy")
        copy_button.clicked.connect(self._copy)
        save_button = QPushButton("Save to Scripts")
        save_button.clicked.connect(self._save)
        run_button = QPushButton("Run")
        run_button.clicked.connect(self._run)
        export_button = QPushButton("Export .py")
        export_button.clicked.connect(self._export)
        delete_button = QPushButton("Delete")
        delete_button.clicked.connect(self._delete)
        for button in (copy_button, save_button, run_button, export_button, delete_button):
            actions.addWidget(button)
        actions.addStretch(1)
        right.addLayout(actions)
        content.addLayout(right, 2)
        layout.addLayout(content)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        close.accepted.connect(self.accept)
        from statstudio.ui.dialogs.help_topics import add_help_button, install_context_help

        add_help_button(close, self)
        install_context_help(self)
        layout.addWidget(close)
        self.refresh()

    def _current(self):
        row = self.list.currentRow()
        if row < 0 or row >= len(self.table.scripts):
            return None
        return self.table.scripts[row]

    def refresh(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for script in self.table.scripts:
            self.list.addItem(script.name)
        self.list.blockSignals(False)
        if self.table.scripts:
            self.list.setCurrentRow(0)
        else:
            self.preview.clear()

    def _show_current(self, index: int) -> None:
        script = self._current()
        self.preview.setPlainText(script.code if script else "")

    def _copy(self) -> None:
        script = self._current()
        if script:
            prelude = (
                scripting.import_prelude()
                + "\n"
                + "try:\n"
                + "    table\n"
                + "except NameError as exc:\n"
                + "    raise RuntimeError('Provide table = load_table(...) before running this linked script.') from exc\n"
                + "_tables = {table.name: table}\n\n"
            )
            QApplication.clipboard().setText(prelude + scripting.linked_script_body(script))

    def _save(self) -> None:
        script = self._current()
        if script is None:
            return
        name = _unique_script_name(self.project, script.name)
        self.project.scripts[name] = scripting.linked_script_body(script)
        window = self.window()
        if hasattr(window, "_mark_project_dirty"):
            window._mark_project_dirty()
        QMessageBox.information(self, "Save Script", f"Saved script {name!r} in the project.")

    def _run(self) -> None:
        script = self._current()
        if script is None or self._job is not None:
            return
        if QMessageBox.question(self, "Run Linked Script", "Run this recorded script against the current table?") != QMessageBox.StandardButton.Yes:
            return
        window = self.window()
        console_dock = getattr(self.console.window(), "console_dock", None)
        if console_dock is not None:
            console_dock.show()
            console_dock.raise_()
        from statstudio.ui.jobs import start_job
        from statstudio.ui.script_jobs import run_script_isolated

        code = scripting.linked_script_body(script)
        project = self.project
        table = self.table
        self.console.history.append(code)
        self.console.output.appendPlainText(">>> [linked script]")

        def completed(outcome) -> None:
            self._job = None
            if outcome.output:
                self.console.output.appendPlainText(outcome.output)
            apply = getattr(window, "apply_script_outcome", None)
            if outcome.ok and callable(apply):
                apply(outcome, table)
            if hasattr(window, "_mark_project_dirty"):
                window._mark_project_dirty()

        def failed(message: str, details: str) -> None:
            self._job = None
            self.console.output.appendPlainText(f"{message}\n{details}")

        def cancelled() -> None:
            self._job = None
            self.console.output.appendPlainText("Linked script cancelled.")

        self._job = start_job(
            self,
            "Running Linked Script",
            lambda token, progress: run_script_isolated(project, code, table),
            on_result=completed,
            on_error=failed,
            on_cancelled=cancelled,
        )

    def _export(self) -> None:
        script = self._current()
        if script is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Python", f"{script.name}.py", "Python (*.py)")
        if not path:
            return
        prelude = (
            scripting.import_prelude()
            + "\n"
            + f"table = load_table(r{str(Path(path).with_suffix(TABLE_SUFFIX))!r})\n"
            + "_tables = {table.name: table}\n\n"
        )
        try:
            table_path = Path(path).with_suffix(TABLE_SUFFIX)
            save_table(self.table, table_path)
            Path(path).write_text(prelude + scripting.linked_script_body(script), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def _delete(self) -> None:
        script = self._current()
        if script is None:
            return
        if QMessageBox.question(self, "Delete Script", f"Delete linked script {script.name!r}?") != QMessageBox.StandardButton.Yes:
            return
        self.table.scripts.remove(script)
        self.refresh()


class JournalDialog(_CodeDialog):
    def __init__(self, project: Project, parent: QWidget | None = None) -> None:
        super().__init__("Analysis Journal", scripting.cumulative_script(project, str(project.path or "")), project, parent)
