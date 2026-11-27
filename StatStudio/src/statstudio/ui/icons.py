from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractButton

from statstudio.ui.theme import theme_colors

_theme_name = "light"


def set_icon_theme(name: str) -> None:
    global _theme_name
    _theme_name = "dark" if name == "dark" else "light"
    _icon.cache_clear()


def _default_color() -> str:
    return theme_colors(_theme_name).text_muted


@lru_cache(maxsize=512)
def _icon(name: str, color: str, size: int) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    scale = size / 24.0
    painter.scale(scale, scale)
    pen = QPen(QColor(color))
    pen.setWidthF(1.8)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    _draw(name, painter, color)
    painter.end()
    return QIcon(pixmap)


def icon(name: str, color: str | None = None, size: int = 24) -> QIcon:
    return _icon(name, color or _default_color(), size)


def action_icon(name: str) -> QIcon:
    result = QIcon()
    for size in (16, 20, 24, 32):
        result.addPixmap(icon(name, size=size).pixmap(size, size))
    return result


def set_button_icon(button: QAbstractButton, name: str) -> None:
    button.setProperty("themeIconName", name)
    button.setIcon(action_icon(name))


def refresh_button_icons(root) -> None:
    for button in root.findChildren(QAbstractButton):
        name = button.property("themeIconName")
        if name:
            button.setIcon(action_icon(str(name)))


def _draw(name: str, p: QPainter, color: str) -> None:
    if name == "home":
        p.drawPolyline([QPointF(3, 11), QPointF(12, 3.5), QPointF(21, 11)])
        p.drawRect(QRectF(5.5, 10, 13, 10.5))
        p.drawRect(QRectF(10, 14.5, 4, 6))
    elif name == "open":
        p.drawPolyline(
            [
                QPointF(3, 7),
                QPointF(3, 19),
                QPointF(21, 19),
                QPointF(21, 8),
                QPointF(11, 8),
                QPointF(9, 5),
                QPointF(3, 5),
                QPointF(3, 7),
            ]
        )
    elif name == "import":
        p.drawPolyline([QPointF(12, 4), QPointF(12, 15)])
        p.drawPolyline([QPointF(7.5, 11), QPointF(12, 15.5), QPointF(16.5, 11)])
        p.drawPolyline([QPointF(4, 15.5), QPointF(4, 20), QPointF(20, 20), QPointF(20, 15.5)])
    elif name == "export":
        p.drawPolyline([QPointF(12, 15.5), QPointF(12, 4.5)])
        p.drawPolyline([QPointF(7.5, 9), QPointF(12, 4.5), QPointF(16.5, 9)])
        p.drawPolyline([QPointF(4, 15.5), QPointF(4, 20), QPointF(20, 20), QPointF(20, 15.5)])
    elif name == "save":
        p.drawRect(QRectF(4, 4, 16, 16))
        p.drawRect(QRectF(7, 4, 9, 6))
        p.drawRect(QRectF(7, 13, 10, 7))
    elif name == "table":
        p.drawRect(QRectF(3.5, 5, 17, 14))
        p.drawLine(QPointF(3.5, 9.5), QPointF(20.5, 9.5))
        p.drawLine(QPointF(3.5, 14.5), QPointF(20.5, 14.5))
        p.drawLine(QPointF(9.5, 5), QPointF(9.5, 19))
        p.drawLine(QPointF(15.5, 5), QPointF(15.5, 19))
    elif name == "graph":
        p.drawPolyline([QPointF(4, 3.5), QPointF(4, 20), QPointF(21, 20)])
        p.drawPolyline(
            [
                QPointF(7, 15),
                QPointF(10.5, 11),
                QPointF(14, 13),
                QPointF(20, 6.5),
            ]
        )
        p.drawEllipse(QPointF(20, 6.5), 1.6, 1.6)
    elif name == "analyze":
        p.drawLine(QPointF(8, 3.5), QPointF(16, 3.5))
        p.drawPolyline(
            [
                QPointF(9.5, 3.5),
                QPointF(9.5, 9.5),
                QPointF(4.5, 18.5),
                QPointF(5.5, 20.5),
                QPointF(18.5, 20.5),
                QPointF(19.5, 18.5),
                QPointF(14.5, 9.5),
                QPointF(14.5, 3.5),
            ]
        )
        p.drawEllipse(QPointF(10.5, 17), 1.2, 1.2)
        p.drawEllipse(QPointF(14, 18.6), 0.9, 0.9)
    elif name == "report":
        p.drawRect(QRectF(5, 3, 14, 18))
        p.drawLine(QPointF(8.5, 8), QPointF(15.5, 8))
        p.drawLine(QPointF(8.5, 12), QPointF(15.5, 12))
        p.drawLine(QPointF(8.5, 16), QPointF(13, 16))
    elif name == "search":
        p.drawEllipse(QRectF(4, 4, 12, 12))
        p.drawLine(QPointF(14.5, 14.5), QPointF(20, 20))
    elif name == "command":
        p.drawRect(QRectF(3.5, 5, 17, 14))
        p.drawPolyline([QPointF(7, 10), QPointF(9.5, 12), QPointF(7, 14)])
        p.drawLine(QPointF(12.5, 14), QPointF(17, 14))
    elif name == "formula":
        font = QFont()
        font.setPointSize(10)
        font.setItalic(True)
        font.setBold(True)
        p.setFont(font)
        p.drawText(QRectF(2, 3, 20, 18), Qt.AlignmentFlag.AlignCenter, "fx")
    elif name == "filter":
        p.drawPolyline(
            [
                QPointF(3.5, 4.5),
                QPointF(20.5, 4.5),
                QPointF(14, 12),
                QPointF(14, 19),
                QPointF(10, 21),
                QPointF(10, 12),
                QPointF(3.5, 4.5),
            ]
        )
    elif name == "plus":
        p.drawLine(QPointF(12, 4), QPointF(12, 20))
        p.drawLine(QPointF(4, 12), QPointF(20, 12))
    elif name == "quality":
        p.drawPolyline(
            [
                QPointF(12, 3),
                QPointF(19.5, 6),
                QPointF(19.5, 11),
                QPointF(18, 15),
                QPointF(12, 21),
                QPointF(6, 15),
                QPointF(4.5, 11),
                QPointF(4.5, 6),
                QPointF(12, 3),
            ]
        )
        p.drawPolyline([QPointF(8, 12), QPointF(11, 15), QPointF(16.5, 9)])
    elif name == "doe":
        for center in (QPointF(6, 6), QPointF(18, 6), QPointF(12, 18)):
            p.drawEllipse(center, 2, 2)
        p.drawLine(QPointF(8, 7), QPointF(16, 7))
        p.drawLine(QPointF(7, 8), QPointF(11, 16))
        p.drawLine(QPointF(17, 8), QPointF(13, 16))
    elif name == "script":
        p.drawPolyline([QPointF(9, 6), QPointF(4.5, 12), QPointF(9, 18)])
        p.drawPolyline([QPointF(15, 6), QPointF(19.5, 12), QPointF(15, 18)])
        p.drawLine(QPointF(13.5, 4.5), QPointF(10.5, 19.5))
    elif name == "sun":
        p.drawEllipse(QPointF(12, 12), 4, 4)
        for start, end in (
            (QPointF(12, 2.5), QPointF(12, 5)),
            (QPointF(12, 19), QPointF(12, 21.5)),
            (QPointF(2.5, 12), QPointF(5, 12)),
            (QPointF(19, 12), QPointF(21.5, 12)),
            (QPointF(5.3, 5.3), QPointF(7, 7)),
            (QPointF(17, 17), QPointF(18.7, 18.7)),
            (QPointF(5.3, 18.7), QPointF(7, 17)),
            (QPointF(17, 7), QPointF(18.7, 5.3)),
        ):
            p.drawLine(start, end)
    elif name == "moon":
        path = QPainterPath()
        path.moveTo(15.5, 3.5)
        path.cubicTo(8.5, 5.5, 8.5, 18.5, 15.5, 20.5)
        path.cubicTo(10.5, 17.5, 10.5, 6.5, 15.5, 3.5)
        p.drawPath(path)
    elif name == "minimize":
        p.drawLine(QPointF(6, 12), QPointF(18, 12))
    elif name == "maximize":
        p.drawRect(QRectF(5.5, 5.5, 13, 13))
    elif name == "restore":
        p.drawRect(QRectF(4.5, 8.5, 11, 11))
        p.drawPolyline([QPointF(8, 8), QPointF(8, 4.5), QPointF(19.5, 4.5), QPointF(19.5, 16), QPointF(16, 16)])
    elif name == "trash":
        p.drawLine(QPointF(5, 7), QPointF(19, 7))
        p.drawPolyline([QPointF(9, 7), QPointF(9, 4.5), QPointF(15, 4.5), QPointF(15, 7)])
        p.drawPolyline([QPointF(6.5, 8.5), QPointF(7.5, 20.5), QPointF(16.5, 20.5), QPointF(17.5, 8.5)])
        p.drawLine(QPointF(10, 11), QPointF(10, 17.5))
        p.drawLine(QPointF(14, 11), QPointF(14, 17.5))
    elif name == "pin":
        points = [
            QPointF(12, 3.5),
            QPointF(14.3, 9),
            QPointF(20.5, 9.5),
            QPointF(15.8, 13.5),
            QPointF(17.3, 20),
            QPointF(12, 16.5),
            QPointF(6.7, 20),
            QPointF(8.2, 13.5),
            QPointF(3.5, 9.5),
            QPointF(9.7, 9),
            QPointF(12, 3.5),
        ]
        p.drawPolyline(points)
    elif name == "console":
        p.drawRect(QRectF(3, 5, 18, 14))
        p.drawPolyline([QPointF(7, 9.5), QPointF(10, 12), QPointF(7, 14.5)])
        p.drawLine(QPointF(12.5, 15), QPointF(17, 15))
    elif name == "log":
        p.drawRect(QRectF(5, 3.5, 14, 17))
        for y in (8, 12, 16):
            p.drawLine(QPointF(8.5, y), QPointF(15.5, y))
    elif name == "help":
        p.drawEllipse(QRectF(3.5, 3.5, 17, 17))
        font = QFont()
        font.setPointSize(11)
        font.setBold(True)
        p.setFont(font)
        p.drawText(QRectF(3.5, 2.5, 17, 17), Qt.AlignmentFlag.AlignCenter, "?")
    elif name == "check":
        p.drawPolyline([QPointF(4.5, 12.5), QPointF(9.5, 17.5), QPointF(20, 6.5)])
    elif name == "dot":
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(12, 12), 4, 4)
    else:
        p.drawEllipse(QRectF(4, 4, 16, 16))
