from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QToolButton, QWidget

from statstudio.ui import icons


class WindowControls(QWidget):
    """Minimize/maximize/close window controls for MDI documents.

    The minimize button closes the view without deleting, the middle button
    toggles maximize/restore, and the X button deletes the underlying document.
    """

    minimize_requested = Signal()
    maximize_requested = Signal()
    delete_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        self.minimize_button = QToolButton()
        icons.set_button_icon(self.minimize_button, "minimize")
        self.minimize_button.setToolTip("Close view; the table stays in the project")
        self.minimize_button.setProperty("windowControl", "true")
        self.minimize_button.setAutoRaise(True)
        self.minimize_button.clicked.connect(self.minimize_requested.emit)
        layout.addWidget(self.minimize_button)

        self.maximize_button = QToolButton()
        self._maximized = False
        icons.set_button_icon(self.maximize_button, "maximize")
        self.maximize_button.setToolTip("Maximize")
        self.maximize_button.setProperty("windowControl", "true")
        self.maximize_button.setAutoRaise(True)
        self.maximize_button.clicked.connect(self.maximize_requested.emit)
        layout.addWidget(self.maximize_button)

        self.delete_button = QToolButton()
        icons.set_button_icon(self.delete_button, "trash")
        self.delete_button.setToolTip("Delete this table or report")
        self.delete_button.setProperty("windowControl", "true")
        self.delete_button.setAutoRaise(True)
        self.delete_button.clicked.connect(self.delete_requested.emit)
        layout.addWidget(self.delete_button)

    def set_maximized(self, maximized: bool) -> None:
        self._maximized = maximized
        icons.set_button_icon(self.maximize_button, "restore" if maximized else "maximize")
        self.maximize_button.setToolTip("Restore" if maximized else "Maximize")
