from __future__ import annotations

import base64
import html
import re
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from statstudio.core.project import Project, ReportRecord
from statstudio.ui.dialogs.window import IndependentDialog

_TEMPLATES = {
    "clean": "body{font-family:Arial,Helvetica,sans-serif;font-size:13px;color:#20242a;background:#fff;padding:24px;} h1{font-size:22px;} h2{font-size:16px;border-bottom:1px solid #d8dde4;padding-bottom:3px;} .cover{text-align:center;margin:80px 0 40px 0;} table.data{border-collapse:collapse;} table.data th,table.data td{border:1px solid #d8dde4;padding:4px 8px;}",
    "compact": "body{font-family:Arial,Helvetica,sans-serif;font-size:12px;color:#20242a;padding:12px;} h1{font-size:18px;} h2{font-size:14px;margin:12px 0 4px 0;} .cover{margin:30px 0;} table.data{border-collapse:collapse;font-size:11px;} table.data th,table.data td{border:1px solid #ccd3dc;padding:2px 5px;}",
    "branded": "body{font-family:Georgia,serif;font-size:13px;color:#1c2530;padding:28px;} h1{font-size:24px;color:#1f4e79;} h2{font-size:16px;color:#1f4e79;border-bottom:2px solid #1f4e79;padding-bottom:3px;} .cover{text-align:center;margin:90px 0 50px 0;border-top:4px solid #1f4e79;border-bottom:4px solid #1f4e79;padding:30px 0;} table.data{border-collapse:collapse;} table.data th,table.data td{border:1px solid #9fb6cd;padding:4px 8px;}",
}


def _body_content(document: str) -> str:
    match = re.search(r"<body[^>]*>(.*)</body>", document, re.IGNORECASE | re.DOTALL)
    return match.group(1) if match else document


def _strip_tags(document: str) -> list[str]:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", document, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</(p|h1|h2|div|tr|table)>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    lines = [html.unescape(line).strip() for line in text.splitlines()]
    return [line for line in lines if line]


class ReportComposerDialog(IndependentDialog):
    def __init__(
        self,
        project: Project,
        parent: QWidget | None = None,
        html_resolver: Callable[[ReportRecord], str] | None = None,
        interactive_resolver: Callable[[ReportRecord], str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.project = project
        self.html_resolver = html_resolver
        self.interactive_resolver = interactive_resolver
        self.setWindowTitle("Report Composer")
        self.resize(720, 560)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select and order analyses for the combined report. Drag items to reorder."))

        self.list = QListWidget()
        self.list.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        for record in project.reports:
            item = QListWidgetItem(record.title)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, record)
            self.list.addItem(item)
        layout.addWidget(self.list, 1)

        buttons = QHBoxLayout()
        for text, slot in (("Select all", lambda: self._check_all(True)), ("Select none", lambda: self._check_all(False)), ("Move up", lambda: self._move(-1)), ("Move down", lambda: self._move(1))):
            button = QPushButton(text)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.title_edit = self._line("Report title", "StatStudio Report")
        self.author_edit = self._line("Author", "")
        self.subtitle_edit = self._line("Subtitle", "")
        from PySide6.QtWidgets import QComboBox

        self.template_combo = QComboBox()
        self.template_combo.addItems(list(_TEMPLATES.keys()))
        self._row(layout, "Template", self.template_combo)

        action_row = QHBoxLayout()
        export_html = QPushButton("Build & Export HTML")
        export_html.clicked.connect(self.export_html)
        export_interactive = QPushButton("Build & Export Interactive HTML")
        export_interactive.clicked.connect(self.export_interactive_html)
        export_word = QPushButton("Build & Export Word")
        export_word.clicked.connect(self.export_word)
        action_row.addWidget(export_html)
        action_row.addWidget(export_interactive)
        action_row.addWidget(export_word)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        close.accepted.connect(self.accept)
        from statstudio.ui.dialogs.help_topics import add_help_button, install_context_help

        add_help_button(close, self)
        install_context_help(self)
        action_row.addWidget(close)
        layout.addLayout(action_row)

    def _line(self, label: str, default: str):
        from PySide6.QtWidgets import QLineEdit

        edit = QLineEdit(default)
        self._row(self.layout(), label, edit)
        return edit

    def _row(self, layout, label: str, widget) -> None:
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        row.addWidget(widget, 1)
        layout.addLayout(row)

    def _check_all(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for index in range(self.list.count()):
            self.list.item(index).setCheckState(state)

    def _move(self, direction: int) -> None:
        row = self.list.currentRow()
        if row < 0:
            return
        target = row + direction
        if target < 0 or target >= self.list.count():
            return
        item = self.list.takeItem(row)
        self.list.insertItem(target, item)
        self.list.setCurrentRow(target)

    def _selected(self) -> list[ReportRecord]:
        records = []
        for index in range(self.list.count()):
            item = self.list.item(index)
            if item.checkState() == Qt.CheckState.Checked:
                records.append(item.data(Qt.ItemDataRole.UserRole))
        return records

    def _record_html(self, record: ReportRecord, interactive: bool = False) -> str:
        resolver = self.interactive_resolver if interactive else self.html_resolver
        if resolver is not None:
            try:
                return resolver(record)
            except Exception:
                pass
        return record.html

    def build_html(self, interactive: bool = False) -> str:
        records = self._selected()
        if not records:
            raise ValueError("Select at least one analysis.")
        title = self.title_edit.text().strip() or "Report"
        author = self.author_edit.text().strip()
        subtitle = self.subtitle_edit.text().strip()
        template = self.template_combo.currentText()
        style = _TEMPLATES.get(template, _TEMPLATES["clean"])
        parts = ["<html><head><meta charset='utf-8'>", f"<style>{style}</style></head><body>"]
        parts.append("<div class='cover'>")
        parts.append(f"<h1>{html.escape(title)}</h1>")
        if subtitle:
            parts.append(f"<h2>{html.escape(subtitle)}</h2>")
        if author:
            parts.append(f"<p>{html.escape(author)}</p>")
        parts.append("</div>")
        for record in records:
            parts.append(f"<h2>{html.escape(record.title)}</h2>")
            parts.append(_body_content(self._record_html(record, interactive)))
        parts.append("</body></html>")
        return "".join(parts)

    def export_html(self) -> None:
        self._export_html(interactive=False)

    def export_interactive_html(self) -> None:
        self._export_html(interactive=True)

    def _export_html(self, interactive: bool) -> None:
        from PySide6.QtWidgets import QFileDialog

        try:
            content = self.build_html(interactive=interactive)
        except Exception as exc:
            QMessageBox.warning(self, "Report Composer", str(exc))
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Report", "StatStudio-report.html", "HTML (*.html)")
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(".html")
        try:
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def export_word(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        from statstudio.io.docx import write_docx

        records = self._selected()
        if not records:
            QMessageBox.warning(self, "Report Composer", "Select at least one analysis.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Report", "StatStudio-report.docx", "Word (*.docx)")
        if not path:
            return
        path = str(Path(path) if Path(path).suffix else Path(path).with_suffix(".docx"))
        blocks: list[tuple[str, object]] = []
        for record in records:
            document = self._record_html(record)
            blocks.append(("heading", record.title))
            for line in _strip_tags(document):
                blocks.append(("paragraph", line))
            for encoded in re.findall(r"data:image/png;base64,([A-Za-z0-9+/=\s]+)", document):
                try:
                    blocks.append(("image_data", base64.b64decode(encoded)))
                except Exception:
                    continue
        try:
            write_docx(
                path,
                self.title_edit.text().strip() or "StatStudio Report",
                blocks,
                author=self.author_edit.text().strip(),
                subtitle=self.subtitle_edit.text().strip(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
