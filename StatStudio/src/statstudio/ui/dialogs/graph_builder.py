from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from statstudio.ui.dialogs.base import ColumnDropZone


class GraphBuilderCanvas(QWidget):
    """Live graph preview with drag targets arranged around the axes."""

    roles_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 380)
        self._host = QWidget(self)
        self._host_layout = QVBoxLayout(self._host)
        self._host_layout.setContentsMargins(0, 0, 0, 0)
        self._host_layout.setSpacing(0)
        self.x_zone = ColumnDropZone("X", multi=True, parent=self)
        self.y_zone = ColumnDropZone("Y", multi=True, parent=self)
        self.y2_zone = ColumnDropZone("Y2", parent=self)
        self.group_zone = ColumnDropZone("Color", parent=self)
        self.size_zone = ColumnDropZone("Size", parent=self)
        self.shape_zone = ColumnDropZone("Shape", parent=self)
        self._zones = {
            "x": self.x_zone,
            "y": self.y_zone,
            "y2": self.y2_zone,
            "group": self.group_zone,
            "size": self.size_zone,
            "shape": self.shape_zone,
        }
        for zone in self._zones.values():
            zone.columns_changed.connect(self._zones_changed)
        self.status_label = QLabel(self)
        self.status_label.setStyleSheet(
            "QLabel { color: #a33; background: rgba(255, 255, 255, 220); padding: 3px 6px; border-radius: 4px; }"
        )
        self.status_label.setWordWrap(True)
        self.status_label.hide()
        layout = QGridLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setHorizontalSpacing(6)
        layout.setVerticalSpacing(4)
        layout.addWidget(self.group_zone, 0, 0)
        layout.addWidget(self.size_zone, 0, 1, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.shape_zone, 0, 2)
        layout.addWidget(self.y_zone, 1, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._host, 1, 1)
        layout.addWidget(self.y2_zone, 1, 2, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.x_zone, 2, 1, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.status_label, 3, 0, 1, 3)
        layout.setColumnStretch(1, 1)
        layout.setRowStretch(1, 1)
        self.y_zone.setFixedWidth(170)
        self.y2_zone.setFixedWidth(170)
        self.x_zone.setMinimumWidth(240)
        self.x_zone.setMaximumWidth(520)
        self.group_zone.setMinimumWidth(120)
        self.group_zone.setMaximumWidth(200)
        self.size_zone.setMinimumWidth(90)
        self.size_zone.setMaximumWidth(160)
        self.shape_zone.setMinimumWidth(90)
        self.shape_zone.setMaximumWidth(160)
        self._canvas: FigureCanvasQTAgg | None = None
        self.set_figure(self._placeholder_figure())

    def _placeholder_figure(self) -> Figure:
        figure = Figure(figsize=(5.2, 3.8))
        axis = figure.add_subplot(111)
        axis.axis("off")
        axis.text(
            0.5,
            0.5,
            "Drag columns onto X, Y, Color, Size or Shape",
            ha="center",
            va="center",
            color="#7b8594",
            fontsize=11,
        )
        return figure

    def set_figure(self, figure: Figure) -> FigureCanvasQTAgg:
        if self._canvas is not None:
            old_figure = self._canvas.figure
            self._host_layout.removeWidget(self._canvas)
            self._canvas.setParent(None)
            self._canvas.deleteLater()
            if old_figure is not figure:
                try:
                    import matplotlib.pyplot as plt

                    plt.close(old_figure)
                except Exception:
                    pass
        canvas = FigureCanvasQTAgg(figure)
        canvas.setMinimumHeight(280)
        self._host_layout.addWidget(canvas)
        canvas.show()
        self._canvas = canvas
        canvas.draw_idle()
        return canvas

    def show_placeholder(self) -> None:
        self.set_figure(self._placeholder_figure())

    def set_status(self, message: str = "") -> None:
        self.status_label.setText(message)
        self.status_label.setVisible(bool(message))

    def set_role_visible(self, role: str, visible: bool) -> None:
        zone = self._zones.get(role)
        if zone is not None:
            zone.setVisible(visible)

    def role_columns(self, role: str) -> list[str]:
        zone = self._zones.get(role)
        return zone.columns() if zone is not None else []

    def role_column(self, role: str) -> str | None:
        zone = self._zones.get(role)
        return zone.column() if zone is not None else None

    def set_role_columns(self, role: str, columns) -> None:
        zone = self._zones.get(role)
        if zone is not None:
            zone.set_columns(columns)

    def set_allowed_columns(self, columns) -> None:
        allowed = {str(column) for column in columns}
        for zone in self._zones.values():
            zone.allowed_columns = allowed

    def _zones_changed(self, *_args) -> None:
        self.roles_changed.emit()
