from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("MPLBACKEND", "QtAgg")

from PySide6.QtCore import QLibraryInfo, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QProgressDialog

from statstudio import plugins
from statstudio.ui import theme

ICON_PATH = Path(__file__).parent / "resources" / "logo.png"


def application_icon() -> QIcon:
    return QIcon(str(ICON_PATH))


def _configure_qt_platform() -> None:
    if not sys.platform.startswith("linux") or os.environ.get("QT_QPA_PLATFORM"):
        return
    if os.environ.get("XDG_SESSION_TYPE") != "wayland" and not os.environ.get("WAYLAND_DISPLAY"):
        return

    plugin_dir = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)) / "platforms"
    if any(plugin_dir.glob("libqwayland*.so")):
        return
    if (plugin_dir / "libqxcb.so").is_file():
        os.environ["QT_QPA_PLATFORM"] = "xcb"


def _discover_plugins() -> None:
    thread = threading.Thread(target=plugins.registry.discover, name="statstudio-plugins", daemon=True)
    thread.start()


def main() -> None:
    _configure_qt_platform()
    app = QApplication(sys.argv)
    app.setApplicationName("StatStudio")
    app.setOrganizationName("StatStudio")
    app.setDesktopFileName("statstudio")
    app.setStyle("Fusion")
    theme.apply_theme(app, theme.load_saved_theme())
    icon = application_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    progress = QProgressDialog("Starting StatStudio...", "", 0, 100)
    progress.setWindowTitle("StatStudio")
    progress.setCancelButton(None)
    progress.setWindowFlag(Qt.WindowType.SplashScreen, True)
    progress.setMinimumDuration(0)
    progress.setValue(10)
    app.processEvents()

    from statstudio.core.project import Project
    from statstudio.ui.main_window import MainWindow

    progress.setLabelText("Loading the workspace...")
    progress.setValue(55)
    app.processEvents()
    window = MainWindow(Project())
    if not icon.isNull():
        window.setWindowIcon(icon)
    progress.setLabelText("Opening the project...")
    progress.setValue(85)
    app.processEvents()
    window.show()
    progress.setValue(100)
    progress.close()
    _discover_plugins()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
