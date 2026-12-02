from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import polars as pl
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.core.table import DataTable
from statstudio.ui import icons, recent, theme
from statstudio.ui.analysis_hub import AnalysisHubDialog
from statstudio.ui.main_window import MainWindow

_SETTINGS_KEYS = (
    recent.RECENT_PROJECTS_KEY,
    recent.RECENT_COMMANDS_KEY,
    recent.FAVORITE_COMMANDS_KEY,
    theme.THEME_KEY,
)


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


@pytest.fixture
def clean_settings(app):
    settings = QSettings(theme.SETTINGS_ORGANIZATION, theme.SETTINGS_APPLICATION)
    previous = {key: settings.value(key) for key in _SETTINGS_KEYS}
    previous_theme = theme.current_theme()
    for key in _SETTINGS_KEYS:
        settings.remove(key)
    settings.sync()
    yield settings
    for key, value in previous.items():
        if value is None:
            settings.remove(key)
        else:
            settings.setValue(key, value)
    settings.sync()
    theme.apply_theme(app, previous_theme)


def test_theme_round_trip_and_toggle(app, clean_settings):
    window = MainWindow(Project())
    try:
        window._set_theme("dark")
        assert theme.current_theme() == "dark"
        assert theme.load_saved_theme() == "dark"
        assert window._dark_action.isChecked()
        assert window._theme_toggle_action.text() == "Switch to Light Theme"
        assert not window._theme_button.icon().isNull()

        window._toggle_theme()
        assert theme.current_theme() == "light"
        assert theme.load_saved_theme() == "light"
        assert window._light_action.isChecked()
        assert window._theme_toggle_action.text() == "Switch to Dark Theme"
    finally:
        window.close()


def test_recent_projects_commands_and_favorites(clean_settings, tmp_path):
    first = tmp_path / "First.sst"
    second = tmp_path / "Second.sst"
    first.write_text("", encoding="utf-8")
    second.write_text("", encoding="utf-8")

    recent.remember_project(first)
    recent.remember_project(second)
    recent.remember_project(first)
    paths = recent.recent_projects()
    assert paths[0] == str(first.resolve())
    assert paths[1] == str(second.resolve())
    assert paths.count(str(first.resolve())) == 1

    recent.forget_project(first)
    assert str(first.resolve()) not in recent.recent_projects()

    recent.remember_command("analyze.ttest")
    recent.remember_command("graph.builder")
    assert recent.recent_commands()[:2] == ["graph.builder", "analyze.ttest"]
    assert recent.toggle_favorite("analyze.ttest")
    assert "analyze.ttest" in recent.favorite_commands()
    assert not recent.toggle_favorite("analyze.ttest")
    assert "analyze.ttest" not in recent.favorite_commands()


def test_icon_catalog_covers_shell_glyphs(app):
    for name in (
        "home",
        "open",
        "import",
        "export",
        "save",
        "table",
        "graph",
        "analyze",
        "report",
        "search",
        "command",
        "quality",
        "doe",
        "script",
        "sun",
        "moon",
        "pin",
        "help",
        "console",
        "log",
    ):
        assert not icons.icon(name).isNull()
    assert not icons.action_icon("check").isNull()


def test_home_hub_and_workspace_navigation(app, clean_settings):
    window = MainWindow(Project())
    try:
        assert window.central_stack.currentWidget() is window.home
        for command_id in (
            "file.open-project",
            "file.new-table",
            "file.import",
            "graph.builder",
            "tools.report-composer",
            "view.command-palette",
            "analyze.descriptive",
            "analyze.ttest",
            "analyze.anova",
            "analyze.regression",
            "analyze.quality",
            "doe.custom",
        ):
            assert command_id in window.commands

        dialog = AnalysisHubDialog(window.commands, window)
        try:
            dialog.show()
            app.processEvents()
            assert dialog.parentWidget() is None
            assert dialog.windowFlags() & Qt.WindowType.Window
            assert dialog.windowHandle() is not None
            assert dialog.windowHandle().transientParent() is None
            categories = [dialog.categories.item(index).text() for index in range(dialog.categories.count())]
            assert categories[:3] == ["All commands", "Favorites", "Recent"]
            assert {"Data", "Compare", "Model", "Quality", "DOE", "Graphs", "Reports", "Scripting"} <= set(categories)
            dialog.search.setText("control chart")
            assert dialog._matching()[0].id == "analyze.quality"
            dialog.search.setText("definitely not a command")
            assert dialog._matching() == []
        finally:
            dialog.close()

        table = DataTable(pl.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]}), "Shell")
        window._add_table(table)
        assert window.central_stack.currentWidget() is window.workspace
        window._close_all_views()
        window.mdi.closeAllSubWindows()
        app.processEvents()
        assert window.central_stack.currentWidget() is window.home
    finally:
        window.close()


def test_theme_change_refreshes_home_and_documents(app, clean_settings):
    window = MainWindow(Project())
    try:
        window._set_theme("dark")
        assert window.home.drop_zone.icon_label.pixmap() is not None
        for card in window.home._action_cards:
            assert card.image_label.pixmap() is not None
        table = DataTable(pl.DataFrame({"x": [1, 2, 3]}), "Theme")
        window._add_table(table)
        assert not window._theme_button.icon().isNull()
        window._toggle_theme()
        assert theme.current_theme() == "light"
    finally:
        window.close()
