from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from statstudio.core.project import Project
from statstudio.ui import icons
from statstudio.ui.console import PythonConsole


class ScriptsPanel(QWidget):
    """A small script manager persisted inside the project file."""

    project_changed = Signal()

    def __init__(self, project: Project, console: PythonConsole, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project = project
        self.console = console
        self._job = None
        self._dirty = False
        self._loading = False
        self._current_name = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        top = QHBoxLayout()
        top.addWidget(QLabel("Script"))
        self.combo = QComboBox()
        self.combo.currentIndexChanged.connect(self._switch_script)
        top.addWidget(self.combo, 1)
        self.dirty_label = QLabel("Modified")
        self.dirty_label.setObjectName("statusBadge")
        self.dirty_label.setToolTip("This script has unsaved changes.")
        self.dirty_label.setVisible(False)
        top.addWidget(self.dirty_label)
        new_button = QToolButton()
        icons.set_button_icon(new_button, "plus")
        new_button.setToolTip("New script")
        new_button.setAutoRaise(True)
        new_button.clicked.connect(self._new)
        top.addWidget(new_button)
        import_button = QToolButton()
        icons.set_button_icon(import_button, "import")
        import_button.setToolTip("Import a Python script from a file into this project.")
        import_button.setAutoRaise(True)
        import_button.clicked.connect(self._import)
        top.addWidget(import_button)
        save_button = QToolButton()
        icons.set_button_icon(save_button, "save")
        save_button.setToolTip("Save the current script")
        save_button.setAutoRaise(True)
        save_button.clicked.connect(self._save)
        top.addWidget(save_button)
        run_button = QToolButton()
        icons.set_button_icon(run_button, "check")
        run_button.setToolTip("Run the current script")
        run_button.setAutoRaise(True)
        run_button.clicked.connect(self._run)
        top.addWidget(run_button)
        delete_button = QToolButton()
        icons.set_button_icon(delete_button, "trash")
        delete_button.setToolTip("Delete the current script")
        delete_button.setAutoRaise(True)
        delete_button.clicked.connect(self._delete)
        top.addWidget(delete_button)
        layout.addLayout(top)
        self.editor = QPlainTextEdit()
        self.editor.setFont(QFont("monospace", 9))
        self.editor.setPlaceholderText("Write Python here. Use sdk.datasets(), stats, plots, project, tables().")
        self.editor.textChanged.connect(self._mark_dirty)
        layout.addWidget(self.editor, 1)
        self.refresh()
        from statstudio.ui.dialogs.help_topics import install_context_help

        install_context_help(self, "scripts-panel")

    def set_project(self, project: Project) -> None:
        if self._dirty and self._current_name:
            self.project.scripts[self._current_name] = self.editor.toPlainText()
            self._set_clean()
        self.project = project
        self.refresh()

    def refresh(self) -> None:
        if self._dirty and self._current_name:
            self.project.scripts[self._current_name] = self.editor.toPlainText()
            self._set_clean()
        current = self.combo.currentText()
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems(sorted(self.project.scripts.keys()))
        self.combo.blockSignals(False)
        if current and current in self.project.scripts:
            self.combo.setCurrentText(current)
        elif self.combo.count():
            self.combo.setCurrentIndex(0)
        self._load_current(self.combo.currentText())

    def _mark_dirty(self) -> None:
        if not self._loading:
            self._dirty = True
            self.dirty_label.setVisible(True)
            self.project_changed.emit()

    def _set_clean(self) -> None:
        self._dirty = False
        self.dirty_label.setVisible(False)

    def _switch_script(self, index: int) -> None:
        if self._dirty and self._current_name:
            self.project.scripts[self._current_name] = self.editor.toPlainText()
            self._set_clean()
        self._load_current(self.combo.currentText() if index >= 0 else "")

    def _load_current(self, name: str) -> None:
        self._current_name = name
        self._loading = True
        if name and name in self.project.scripts:
            self.editor.setPlainText(self.project.scripts[name])
        elif not name:
            self.editor.clear()
        self._loading = False
        self._set_clean()

    def _new(self) -> None:
        name, ok = QInputDialog.getText(self, "New Script", "Script name")
        if not ok or not name.strip():
            return
        name = name.strip()
        if name in self.project.scripts:
            QMessageBox.warning(self, "New Script", "A script with that name already exists.")
            return
        self.project.scripts[name] = ""
        self.refresh()
        self.project_changed.emit()
        index = self.combo.findText(name)
        if index >= 0:
            self.combo.setCurrentIndex(index)
        self.editor.clear()

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Script",
            "",
            "Python scripts (*.py);;All files (*)",
        )
        if not path:
            return
        try:
            text = Path(path).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                text = Path(path).read_text(encoding="latin-1")
            except Exception as exc:
                QMessageBox.critical(self, "Import Script", f"Could not read the file:\n{exc}")
                return
        except Exception as exc:
            QMessageBox.critical(self, "Import Script", f"Could not read the file:\n{exc}")
            return
        name = Path(path).stem.strip() or "Imported Script"
        if name in self.project.scripts:
            replace = QMessageBox.question(
                self,
                "Import Script",
                f"A script named {name!r} already exists. Replace it?",
            )
            if replace != QMessageBox.StandardButton.Yes:
                return
        self.project.scripts[name] = text
        self.refresh()
        self.project_changed.emit()
        index = self.combo.findText(name)
        if index >= 0:
            self.combo.setCurrentIndex(index)
        self._current_name = name
        self._set_clean()
        self.console.output.appendPlainText(f"Imported script {name!r} from {path}")

    def _save(self) -> None:
        text = self.editor.toPlainText()
        name = self.combo.currentText().strip()
        if not name:
            self._new()
            name = self.combo.currentText().strip()
            if not name:
                return
            self.editor.setPlainText(text)
        self.project.scripts[name] = self.editor.toPlainText()
        self._current_name = name
        self._set_clean()
        self.project_changed.emit()
        self.console.output.appendPlainText(f"Saved script {name!r}")

    def _run(self) -> None:
        code = self.editor.toPlainText()
        if not code.strip() or self._job is not None:
            return
        window = self.console.window()
        console_dock = getattr(window, "console_dock", None)
        if console_dock is not None:
            console_dock.show()
            console_dock.raise_()
        table = None
        active = getattr(window, "_active_table_view", None)
        if callable(active):
            view = active()
            table = getattr(view, "table", None)
        from statstudio.ui.jobs import start_job
        from statstudio.ui.script_jobs import run_script_isolated

        project = self.project
        self.console.history.append(code)
        self.console.output.appendPlainText(">>> [script]")

        def completed(outcome) -> None:
            self._job = None
            if outcome.output:
                self.console.output.appendPlainText(outcome.output)
            if not outcome.ok:
                self.console.output.appendPlainText("Script failed; see the traceback above.")
            apply = getattr(window, "apply_script_outcome", None)
            if outcome.ok and callable(apply):
                apply(outcome, table)
            elif hasattr(window, "_mark_project_dirty"):
                window._mark_project_dirty()

        def failed(message: str, details: str) -> None:
            self._job = None
            self.console.output.appendPlainText(f"{message}\n{details}")
            if hasattr(window, "_log"):
                window._log("Script failed; see the Python console for details.")

        def cancelled() -> None:
            self._job = None
            self.console.output.appendPlainText("Script cancelled.")

        self._job = start_job(
            self,
            "Running Script",
            lambda token, progress: run_script_isolated(project, code, table),
            on_result=completed,
            on_error=failed,
            on_cancelled=cancelled,
        )

    def _delete(self) -> None:
        name = self.combo.currentText().strip()
        if not name:
            return
        if QMessageBox.question(self, "Delete Script", f"Delete script {name!r}?") != QMessageBox.StandardButton.Yes:
            return
        self.project.scripts.pop(name, None)
        self._set_clean()
        self.editor.clear()
        self.refresh()
        self.project_changed.emit()
