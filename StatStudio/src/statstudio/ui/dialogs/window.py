from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QWidget


class IndependentDialog(QDialog):
    """A dialog that is a normal top-level window instead of a transient child.

    XWayland window managers can group transient dialogs with their parent,
    which makes moving the dialog move the whole application and can reject
    minimize requests. Keeping the owner only for placement avoids that
    transient relationship while still opening the dialog over its owner.
    """

    def __init__(
        self,
        owner: QWidget | None = None,
        *,
        window_type: Qt.WindowType = Qt.WindowType.Dialog,
    ) -> None:
        super().__init__(None)
        self._owner_widget = owner
        self._placed = False
        self.setWindowFlags(
            window_type
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowCloseButtonHint
        )

    def showEvent(self, event) -> None:  # type: ignore[override]
        if not self._placed and self._place_over_owner():
            self._placed = True
        super().showEvent(event)

    def _place_over_owner(self) -> bool:
        owner = self._owner_widget
        if owner is None:
            return False
        try:
            from shiboken6 import isValid

            if not isValid(owner) or not owner.isVisible():
                return False
            geometry = owner.window().frameGeometry()
            screen = owner.screen()
            bounds = screen.availableGeometry() if screen is not None else geometry
        except RuntimeError:
            return False
        width = self.width()
        height = self.height()
        x = geometry.center().x() - width // 2
        y = geometry.center().y() - height // 2
        x = max(bounds.left(), min(x, bounds.right() - width + 1))
        y = max(bounds.top(), min(y, bounds.bottom() - height + 1))
        self.move(x, y)
        return True
