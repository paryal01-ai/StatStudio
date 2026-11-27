from __future__ import annotations

import re

from PySide6.QtCore import QStringListModel, Qt
from PySide6.QtGui import QColor, QFont, QSyntaxHighlighter, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QCompleter, QPlainTextEdit, QWidget

from statstudio.core.formula_catalog import FORMULA_ENTRIES

FUNCTION_NAMES = {entry.name for entry in FORMULA_ENTRIES} | {"col", "Q"}


def completion_model(table_columns: list[str]) -> tuple[QStringListModel, dict[str, str]]:
    """Build the autocomplete model and the text inserted for each completion."""
    displays = sorted(FUNCTION_NAMES | set(table_columns), key=str.lower)
    insert_map = {column: f'col("{column}")' for column in table_columns}
    insert_map.update({entry.name: f"{entry.name}(" for entry in FORMULA_ENTRIES})
    insert_map.setdefault("col", "col(")
    insert_map.setdefault("Q", "Q(")
    return QStringListModel(displays), insert_map


class FormulaHighlighter(QSyntaxHighlighter):
    def __init__(self, document) -> None:
        super().__init__(document)
        self._function = QTextCharFormat()
        self._function.setForeground(QColor("#1f5f9e"))
        self._function.setFontWeight(QFont.Weight.Bold)
        self._column = QTextCharFormat()
        self._column.setForeground(QColor("#7a3f9d"))
        self._column.setFontWeight(QFont.Weight.Bold)
        self._number = QTextCharFormat()
        self._number.setForeground(QColor("#b06a00"))
        self._string = QTextCharFormat()
        self._string.setForeground(QColor("#2e7d32"))
        self._comment = QTextCharFormat()
        self._comment.setForeground(QColor("#7a828c"))
        self._comment.setFontItalic(True)

    def highlightBlock(self, text: str) -> None:  # noqa: N802 - Qt override
        for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", text):
            name = match.group(1)
            if name in FUNCTION_NAMES:
                start = match.start(1)
                self.setFormat(start, len(name), self._column if name in {"col", "Q"} else self._function)
        for match in re.finditer(r"\b\d+(?:\.\d+)?\b", text):
            self.setFormat(match.start(), match.end() - match.start(), self._number)
        for match in re.finditer(r'"[^"]*"', text):
            self.setFormat(match.start(), match.end() - match.start(), self._string)
        comment = re.search(r"#.*$", text)
        if comment:
            self.setFormat(comment.start(), len(text) - comment.start(), self._comment)


class FormulaTextEdit(QPlainTextEdit):
    """Plain-text formula editor with Ctrl+Space autocomplete for functions and columns."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._completer: QCompleter | None = None
        self._insert_map: dict[str, str] = {}

    def set_completer(self, completer: QCompleter, insert_map: dict[str, str] | None = None) -> None:
        self._completer = completer
        if insert_map is not None:
            self._insert_map = insert_map
        completer.setWidget(self)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.activated.connect(self._insert_completion)

    def _word_under_cursor(self) -> str:
        cursor = self.textCursor()
        cursor.select(QTextCursor.SelectionType.WordUnderCursor)
        return cursor.selectedText()

    def _insert_completion(self, completion: str) -> None:
        if self._completer is None:
            return
        insertion = self._insert_map.get(completion, completion)
        cursor = self.textCursor()
        prefix_length = len(self._completer.completionPrefix())
        if prefix_length:
            cursor.movePosition(QTextCursor.MoveOperation.Left, QTextCursor.MoveMode.KeepAnchor, prefix_length)
        cursor.insertText(insertion)
        self.setTextCursor(cursor)

    def _update_completion(self) -> None:
        if self._completer is None:
            return
        prefix = self._word_under_cursor()
        if not prefix:
            self._completer.popup().hide()
            return
        self._completer.setCompletionPrefix(prefix)
        if self._completer.completionCount() == 0:
            self._completer.popup().hide()
            return
        rect = self.cursorRect()
        popup = self._completer.popup()
        rect.setWidth(popup.sizeHintForColumn(0) + popup.verticalScrollBar().sizeHint().width() + 24)
        self._completer.complete(rect)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._completer is not None and self._completer.popup().isVisible():
            if event.key() in (
                Qt.Key.Key_Enter,
                Qt.Key.Key_Return,
                Qt.Key.Key_Escape,
                Qt.Key.Key_Tab,
                Qt.Key.Key_Backtab,
            ):
                event.ignore()
                return
        if event.key() == Qt.Key.Key_Space and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._update_completion()
            event.accept()
            return
        super().keyPressEvent(event)
        self._update_completion()
