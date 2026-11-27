from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from statstudio.ui.dialogs.window import IndependentDialog


class CommandPaletteDialog(IndependentDialog):
    def __init__(self, actions, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Command Palette")
        self.resize(620, 400)
        self.actions = [action for action in actions if action.text() and not action.isSeparator()]
        layout = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Type a command, menu path, or shortcut…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        layout.addWidget(self.search)
        self.list = QListWidget()
        self.list.setIconSize(self.list.iconSize())
        self.list.itemActivated.connect(self._run)
        layout.addWidget(self.list, 1)
        self._filter("")
        self.search.setFocus()

    def _filter(self, text: str) -> None:
        tokens = [token for token in text.strip().lower().split() if token]
        self.list.clear()
        for action in self.actions:
            label = action.text()
            shortcut = action.shortcut().toString()
            path = str(action.property("menu_path") or "")
            haystack = f"{label} {shortcut} {path}".lower()
            if tokens and not all(token in haystack for token in tokens):
                continue
            suffix = f"    {shortcut}" if shortcut else ""
            item = QListWidgetItem(f"{label}{suffix}")
            if path:
                item.setToolTip(path)
                item.setData(Qt.ItemDataRole.UserRole + 1, path)
            item.setData(Qt.ItemDataRole.UserRole, action)
            icon = action.icon()
            if not icon.isNull():
                item.setIcon(icon)
            self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)

    def _run(self, item: QListWidgetItem) -> None:
        action = item.data(Qt.ItemDataRole.UserRole)
        self.accept()
        if action is not None:
            action.trigger()
