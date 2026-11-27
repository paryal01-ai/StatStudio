from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

SETTINGS_ORGANIZATION = "StatStudio"
SETTINGS_APPLICATION = "StatStudio"
THEME_KEY = "appearance/theme"
VALID_THEMES = ("light", "dark")


@dataclass(frozen=True)
class ThemeColors:
    name: str
    background: str
    surface: str
    surface_alt: str
    chrome: str
    chrome_alt: str
    border: str
    border_strong: str
    text: str
    text_muted: str
    text_subtle: str
    accent: str
    accent_hover: str
    accent_pressed: str
    accent_soft: str
    accent_text: str
    success: str
    warning: str
    danger: str
    selection: str
    selection_text: str


LIGHT = ThemeColors(
    name="light",
    background="#f4f6f9",
    surface="#ffffff",
    surface_alt="#f8fafc",
    chrome="#eef2f7",
    chrome_alt="#e5ebf2",
    border="#d8dee7",
    border_strong="#c2cbd6",
    text="#1f2937",
    text_muted="#5f6b7a",
    text_subtle="#8792a2",
    accent="#2f6fed",
    accent_hover="#245ed0",
    accent_pressed="#1d4fb0",
    accent_soft="#e8f0ff",
    accent_text="#ffffff",
    success="#1f8a5b",
    warning="#a86a10",
    danger="#b42318",
    selection="#dbe8ff",
    selection_text="#12284f",
)

DARK = ThemeColors(
    name="dark",
    background="#14181f",
    surface="#1b212b",
    surface_alt="#202733",
    chrome="#202733",
    chrome_alt="#27303d",
    border="#313b4a",
    border_strong="#435064",
    text="#e6ebf2",
    text_muted="#a6b2c1",
    text_subtle="#7f8b9c",
    accent="#5b9bff",
    accent_hover="#76abff",
    accent_pressed="#4388ef",
    accent_soft="#20324f",
    accent_text="#08111f",
    success="#4ac38b",
    warning="#f0b45b",
    danger="#ff7b72",
    selection="#29466f",
    selection_text="#f2f7ff",
)

_THEMES = {"light": LIGHT, "dark": DARK}
_active = "light"


def theme_colors(name: str | None = None) -> ThemeColors:
    return _THEMES.get(name or _active, LIGHT)


def current_theme() -> str:
    return _active


def is_dark(name: str | None = None) -> bool:
    return theme_colors(name).name == "dark"


def settings() -> QSettings:
    return QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION)


def load_saved_theme() -> str:
    value = str(settings().value(THEME_KEY, "light") or "light").lower()
    return value if value in VALID_THEMES else "light"


def save_theme(name: str) -> None:
    if name in VALID_THEMES:
        settings().setValue(THEME_KEY, name)


def _palette(colors: ThemeColors) -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(colors.background))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(colors.text))
    palette.setColor(QPalette.ColorRole.Base, QColor(colors.surface))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(colors.surface_alt))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(colors.surface))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(colors.text))
    palette.setColor(QPalette.ColorRole.Text, QColor(colors.text))
    palette.setColor(QPalette.ColorRole.Button, QColor(colors.chrome))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(colors.text))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(colors.danger))
    palette.setColor(QPalette.ColorRole.Link, QColor(colors.accent))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(colors.selection))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(colors.selection_text))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(colors.text_subtle))
    palette.setColor(QPalette.ColorRole.Mid, QColor(colors.border))
    palette.setColor(QPalette.ColorRole.Dark, QColor(colors.border_strong))
    palette.setColor(QPalette.ColorRole.Light, QColor(colors.surface))
    for group in (QPalette.ColorGroup.Disabled,):
        palette.setColor(group, QPalette.ColorRole.Text, QColor(colors.text_subtle))
        palette.setColor(group, QPalette.ColorRole.WindowText, QColor(colors.text_subtle))
        palette.setColor(group, QPalette.ColorRole.ButtonText, QColor(colors.text_subtle))
    return palette


def _font() -> QFont:
    font = QFont()
    font.setFamilies(["Inter", "Segoe UI", "Noto Sans", "DejaVu Sans", "Sans Serif"])
    font.setPointSize(10)
    return font


def stylesheet(name: str | None = None) -> str:
    c = theme_colors(name)
    return f"""
QMainWindow, QDialog, QWidget#homePage {{
    background: {c.background};
    color: {c.text};
}}
QWidget {{
    color: {c.text};
}}
QLabel {{
    background: transparent;
}}
QLabel[role="muted"], QLabel#mutedLabel {{
    color: {c.text_muted};
}}
QLabel[role="subtle"] {{
    color: {c.text_subtle};
}}
QLabel[role="h2"] {{
    font-size: 17px;
    font-weight: 700;
}}
QLabel[role="h3"] {{
    font-size: 14px;
    font-weight: 700;
}}
QLabel[role="heroTitle"] {{
    font-size: 30px;
    font-weight: 700;
}}
QLabel[role="heroSubtitle"] {{
    font-size: 14px;
    color: {c.text_muted};
}}
QLabel[role="eyebrow"] {{
    color: {c.accent};
    font-size: 11px;
    font-weight: 700;
}}
QLabel#documentTitle {{
    font-size: 13px;
    font-weight: 700;
}}
QLabel#documentMeta {{
    color: {c.text_muted};
    font-size: 11px;
}}
QLabel#statusBadge {{
    background: {c.accent_soft};
    color: {c.accent};
    border-radius: 7px;
    padding: 1px 7px;
    font-size: 10px;
    font-weight: 700;
}}
QMenuBar {{
    background: {c.chrome};
    border-bottom: 1px solid {c.border};
    padding: 2px 4px;
}}
QMenuBar::item {{
    background: transparent;
    padding: 5px 9px;
    border-radius: 4px;
}}
QMenuBar::item:selected, QMenuBar::item:pressed {{
    background: {c.accent_soft};
    color: {c.text};
}}
QMenu {{
    background: {c.surface};
    border: 1px solid {c.border};
    padding: 5px;
}}
QMenu::item {{
    padding: 6px 28px 6px 24px;
    border-radius: 4px;
    background: transparent;
}}
QMenu::item:selected {{
    background: {c.accent_soft};
    color: {c.text};
}}
QMenu::item:disabled {{
    color: {c.text_subtle};
}}
QMenu::separator {{
    height: 1px;
    background: {c.border};
    margin: 5px 8px;
}}
QToolBar {{
    background: {c.chrome};
    border: none;
    border-bottom: 1px solid {c.border};
    spacing: 2px;
    padding: 2px 6px;
}}
QToolBar QToolButton {{
    padding: 3px 6px;
}}
QToolBar::separator {{
    width: 1px;
    background: {c.border};
    margin: 5px 6px;
}}
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 4px 7px;
    color: {c.text};
}}
QToolButton:hover {{
    background: {c.surface};
    border-color: {c.border};
}}
QToolButton:pressed, QToolButton:checked {{
    background: {c.accent_soft};
    border-color: {c.accent};
}}
QToolButton:disabled {{
    color: {c.text_subtle};
}}
QToolButton[windowControl="true"] {{
    padding: 2px;
    border-radius: 4px;
}}
QToolButton[windowControl="true"]:hover {{
    background: {c.accent_soft};
    border-color: transparent;
}}
QPushButton {{
    background: {c.surface};
    border: 1px solid {c.border_strong};
    border-radius: 6px;
    padding: 5px 12px;
    min-height: 20px;
    color: {c.text};
}}
QPushButton:hover {{
    background: {c.surface_alt};
    border-color: {c.accent};
}}
QPushButton:pressed {{
    background: {c.chrome_alt};
}}
QPushButton:disabled {{
    color: {c.text_subtle};
    border-color: {c.border};
}}
QPushButton[primary="true"] {{
    background: {c.accent};
    color: {c.accent_text};
    border-color: {c.accent};
    font-weight: 700;
}}
QPushButton[primary="true"]:hover {{
    background: {c.accent_hover};
    border-color: {c.accent_hover};
}}
QPushButton[primary="true"]:pressed {{
    background: {c.accent_pressed};
    border-color: {c.accent_pressed};
}}
QPushButton[quiet="true"], QPushButton[role="link"] {{
    background: transparent;
    border-color: transparent;
    color: {c.accent};
    text-align: left;
    padding: 3px 4px;
}}
QPushButton[quiet="true"]:hover, QPushButton[role="link"]:hover {{
    background: {c.accent_soft};
    border-color: transparent;
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit, QTextBrowser {{
    background: {c.surface};
    border: 1px solid {c.border_strong};
    border-radius: 5px;
    padding: 4px 7px;
    selection-background-color: {c.selection};
    selection-color: {c.selection_text};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QPlainTextEdit:focus, QTextEdit:focus, QTextBrowser:focus {{
    border-color: {c.accent};
}}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    background: {c.chrome};
    color: {c.text_subtle};
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox QAbstractItemView {{
    background: {c.surface};
    border: 1px solid {c.border};
    selection-background-color: {c.accent_soft};
    selection-color: {c.text};
}}
QAbstractItemView {{
    background: {c.surface};
    border: 1px solid {c.border};
    alternate-background-color: {c.surface_alt};
    selection-background-color: {c.selection};
    selection-color: {c.selection_text};
    outline: 0;
}}
QTreeView, QListView, QTableView {{
    background: {c.surface};
    border: 1px solid {c.border};
    border-radius: 6px;
}}
QTreeView::item, QListView::item, QTableView::item {{
    padding: 3px 4px;
}}
QTreeView::item:hover, QListView::item:hover, QTableView::item:hover {{
    background: {c.surface_alt};
}}
QHeaderView::section {{
    background: {c.chrome};
    color: {c.text_muted};
    border: none;
    border-right: 1px solid {c.border};
    border-bottom: 1px solid {c.border};
    padding: 5px 7px;
    font-weight: 700;
}}
QTableView QTableCornerButton::section {{
    background: {c.chrome};
    border: 1px solid {c.border};
}}
QTabWidget::pane {{
    border: 1px solid {c.border};
    border-radius: 6px;
    background: {c.surface};
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {c.text_muted};
    border: 1px solid transparent;
    padding: 6px 12px;
    margin-right: 2px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
}}
QTabBar::tab:selected {{
    background: {c.surface};
    color: {c.text};
    border-color: {c.border};
    border-bottom-color: {c.surface};
}}
QTabBar::tab:hover {{
    color: {c.text};
    background: {c.surface_alt};
}}
QDockWidget {{
    color: {c.text};
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
}}
QDockWidget::title {{
    background: {c.chrome};
    border-bottom: 1px solid {c.border};
    padding: 6px 8px;
    font-weight: 700;
}}
QFrame[card="true"], QWidget[card="true"] {{
    background: {c.surface};
    border: 1px solid {c.border};
    border-radius: 10px;
}}
QFrame#documentHeader {{
    background: {c.chrome};
    border-bottom: 1px solid {c.border};
}}
QFrame#subToolbar {{
    background: {c.surface_alt};
    border-bottom: 1px solid {c.border};
}}
QFrame#questionCard {{
    background: {c.surface};
    border: 1px solid {c.border};
    border-left: 4px solid {c.accent};
    border-radius: 8px;
}}
QFrame#homeHero {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 {c.accent_soft}, stop:0.55 {c.surface}, stop:1 {c.surface_alt});
    border: 1px solid {c.border};
    border-radius: 14px;
}}
QFrame#dropZone {{
    background: {c.surface_alt};
    border: 1px dashed {c.border_strong};
    border-radius: 10px;
}}
QFrame#dropZone[dragActive="true"] {{
    border: 2px solid {c.accent};
    background: {c.accent_soft};
}}
QFrame#emptyState {{
    background: {c.surface_alt};
    border: 1px dashed {c.border};
    border-radius: 10px;
}}
QProgressBar {{
    background: {c.chrome};
    border: 1px solid {c.border};
    border-radius: 4px;
    text-align: center;
    min-height: 8px;
}}
QProgressBar::chunk {{
    background: {c.accent};
    border-radius: 3px;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 12px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {c.border_strong};
    min-height: 26px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical:hover {{
    background: {c.text_subtle};
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 12px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {c.border_strong};
    min-width: 26px;
    border-radius: 4px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0;
    height: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}
QStatusBar {{
    background: {c.chrome};
    border-top: 1px solid {c.border};
    color: {c.text_muted};
}}
QStatusBar QLabel {{
    color: {c.text_muted};
    padding: 0 6px;
}}
QStatusBar::item {{
    border: none;
}}
QToolTip {{
    background: {c.surface};
    color: {c.text};
    border: 1px solid {c.border_strong};
    padding: 4px 6px;
}}
QGroupBox {{
    border: 1px solid {c.border};
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 8px;
    font-weight: 700;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
    color: {c.text_muted};
}}
QCheckBox, QRadioButton {{
    spacing: 6px;
}}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 15px;
    height: 15px;
}}
QSplitter::handle {{
    background: {c.border};
}}
QMdiArea {{
    background: {c.background};
}}
QMdiSubWindow {{
    background: {c.surface};
    border: 1px solid {c.border};
}}
""" + _component_styles(c)


def apply_theme(app: QApplication, name: str | None = None) -> str:
    global _active
    selected = name if name in VALID_THEMES else _active
    _active = selected
    app.setStyle("Fusion")
    app.setPalette(_palette(theme_colors(selected)))
    app.setFont(_font())
    app.setStyleSheet(stylesheet(selected))
    try:
        from statstudio.ui.icons import set_icon_theme

        set_icon_theme(selected)
    except Exception:
        pass
    return selected

# Additional component styles are appended here to keep the token block readable.
def _component_styles(colors: ThemeColors) -> str:
    c = colors
    return f"""
QFrame[cardAction="true"] {{
    background: {c.surface};
    border: 1px solid {c.border};
    border-radius: 9px;
}}
QFrame[cardAction="true"]:hover, QFrame[cardAction="true"][active="true"] {{
    background: {c.accent_soft};
    border-color: {c.accent};
}}
QFrame[cardAction="true"] QLabel {{
    background: transparent;
}}
QPushButton[recentProject="true"] {{
    text-align: left;
    background: transparent;
    border: 1px solid transparent;
    padding: 7px 9px;
}}
QPushButton[recentProject="true"]:hover {{
    background: {c.surface_alt};
    border-color: {c.border};
}}
QPushButton[sample="true"] {{
    background: {c.surface_alt};
    border-color: {c.border};
    text-align: left;
    padding: 7px 10px;
}}
QPushButton[sample="true"]:hover {{
    background: {c.accent_soft};
    border-color: {c.accent};
}}
QPushButton[commandChip="true"] {{
    background: {c.surface_alt};
    border-color: {c.border};
    border-radius: 12px;
    padding: 3px 10px;
}}
QPushButton[commandChip="true"]:hover {{
    background: {c.accent_soft};
    border-color: {c.accent};
}}
QListWidget#hubCategories {{
    background: {c.chrome};
    border: 1px solid {c.border};
    border-radius: 7px;
    padding: 4px;
}}
QListWidget#hubCategories::item {{
    padding: 7px 9px;
    border-radius: 5px;
}}
QListWidget#hubCategories::item:selected {{
    background: {c.accent_soft};
    color: {c.text};
}}
QTreeWidget#hubCommands {{
    border: 1px solid {c.border};
    border-radius: 7px;
}}
QTreeWidget#hubCommands::item {{
    padding: 5px 4px;
}}
QLineEdit#hubSearch {{
    min-height: 24px;
    font-size: 14px;
    padding: 6px 10px;
}}
QLabel#emptyStateTitle {{
    font-size: 15px;
    font-weight: 700;
}}
"""
