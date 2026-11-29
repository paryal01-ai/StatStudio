from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.ui.main_window import MainWindow

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def _top_menu(window: MainWindow, label: str):
    action = next(
        item for item in window.menuBar().actions()
        if item.text().replace("&", "") == label
    )
    menu = action.menu()
    menu._keep_action = action
    return menu


def _submenu(menu, label: str):
    action = next(item for item in menu.actions() if item.text() == label)
    submenu = action.menu()
    submenu._keep_action = action
    return submenu


def _labels(menu) -> list[str]:
    return [action.text() for action in menu.actions() if not action.isSeparator()]


def test_edit_menu_is_grouped(app):
    window = MainWindow(Project())
    try:
        edit = _top_menu(window, "Edit")
        assert "Columns" in _labels(edit)
        assert "Rows" in _labels(edit)
        columns = _labels(_submenu(edit, "Columns"))
        assert columns == [
            "Rename Column...",
            "Column Properties...",
            "Column Manager...",
            "Hide Column...",
            "Delete Column...",
            "Unhide All Columns",
        ]
        rows = _labels(_submenu(edit, "Rows"))
        assert rows == [
            "Duplicate Selected Rows",
            "Delete Selected Rows",
            "Hide Selected Rows",
            "Exclude Selected Rows",
            "Clear Exclusions",
        ]
        assert "Paste..." in _labels(edit)
        assert "Paste with Column Names..." in _labels(edit)
        assert "Find and Replace..." in _labels(edit)
        assert "Filter Rows..." in _labels(edit)
        assert "Clear Filter" in _labels(edit)
        assert "Multi-Column Sort..." in _labels(edit)
    finally:
        window.close()


def test_tables_menu_is_grouped(app):
    window = MainWindow(Project())
    try:
        tables = _top_menu(window, "Tables")
        labels = _labels(tables)
        assert labels[:3] == ["Rename Table...", "Duplicate Table...", "Delete Table"]
        assert "Rows" in labels
        assert "Columns" in labels
        assert "Combine / Reshape" in labels
        assert "Linked Scripts..." in labels
        assert "Grouped Summary..." not in labels

        rows = _labels(_submenu(tables, "Rows"))
        assert rows == ["Add Rows...", "Create Subset from Selected Rows"]

        columns = _labels(_submenu(tables, "Columns"))
        assert columns == [
            "Add Column...",
            "New Formula Column...",
            "Recode Column...",
            "Replace Missing Values...",
            "Standardize Columns...",
            "Box-Cox Transform...",
            "Rank Column...",
            "Bin Column...",
            "Text to Columns...",
            "Subset Columns...",
        ]

        combine = _labels(_submenu(tables, "Combine / Reshape"))
        assert combine == [
            "Merge / Join...",
            "Append Tables...",
            "Split Table...",
            "Stack Columns...",
            "Unstack Column...",
            "Transpose Table",
        ]
    finally:
        window.close()


def test_command_palette_collects_nested_menu_actions(app, monkeypatch):
    import statstudio.ui.main_window as main_window

    captured: dict[str, list[str]] = {}

    class FakePalette:
        def __init__(self, actions, parent=None):
            captured["labels"] = [action.text() for action in actions]

        def exec(self):
            return 0

    monkeypatch.setattr(main_window, "CommandPaletteDialog", FakePalette)
    window = MainWindow(Project())
    try:
        window._show_command_palette()
        assert "Box-Cox Transform..." in captured["labels"]
        assert "Column Properties..." in captured["labels"]
        assert "Hide Selected Rows" in captured["labels"]
    finally:
        window.close()


def test_help_topics_use_grouped_menu_paths():
    data = json.loads((ROOT / "src" / "statstudio" / "resources" / "help_topics.json").read_text())
    text = json.dumps(data)
    for old in [
        "Edit > Rename Column",
        "Edit > Column Properties",
        "Edit > Hide Selected Rows",
        "Tables > Add Column",
        "Tables > Split Table",
        "Tables > Grouped Summary",
    ]:
        assert old not in text
    for new in [
        "Edit > Columns > Rename Column",
        "Edit > Rows > Hide Selected Rows",
        "Tables > Columns > Add Column",
        "Tables > Rows > Add Rows",
        "Tables > Combine / Reshape > Split Table",
        "Analyze > Quality > SPC > Control Charts",
        "Analyze > Quality > Capability > Process Capability",
        "Analyze > Quality > Gage R&R",
    ]:
        assert new in text


def test_quality_menu_is_split_into_platform_submenus(app):
    window = MainWindow(Project())
    try:
        analyze = _top_menu(window, "Analyze")
        quality = _submenu(analyze, "Quality")
        assert _labels(quality) == [
            "SPC",
            "Capability",
            "Gage R&&R",
            "Pareto Chart...",
            "Variance Components...",
            "Power and Sample Size...",
        ]
        assert _labels(_submenu(quality, "SPC")) == ["Control Charts..."]
        assert _labels(_submenu(quality, "Capability")) == [
            "Process Capability...",
            "Process Screening...",
        ]
        assert _labels(_submenu(quality, "Gage R&&R")) == [
            "Gage R&&R...",
            "Attribute Agreement...",
        ]

        assert window.commands["analyze.quality"].path == (
            "Analyze",
            "Quality",
            "SPC",
            "Control Charts...",
        )
        assert window.commands["analyze.capability"].path == (
            "Analyze",
            "Quality",
            "Capability",
            "Process Capability...",
        )
        assert window.commands["analyze.gage-rr"].path == (
            "Analyze",
            "Quality",
            "Gage R&R",
            "Gage R&R...",
        )
        assert window.commands["analyze.attribute-agreement"].path == (
            "Analyze",
            "Quality",
            "Gage R&R",
            "Attribute Agreement...",
        )
        assert window.commands["analyze.pareto"].path == (
            "Analyze",
            "Quality",
            "Pareto Chart...",
        )
        assert window.commands["analyze.process-screening"].path == (
            "Analyze",
            "Quality",
            "Capability",
            "Process Screening...",
        )
    finally:
        window.close()
