from __future__ import annotations

import math
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from statstudio.stats.profiler import ProfilerGoal, ProfilerSession
from statstudio.ui.jobs import start_job


class InteractiveProfilerWidget(QWidget):
    changed = Signal()

    def __init__(self, session: ProfilerSession, parent: QWidget | None = None, points: int | None = None) -> None:
        super().__init__(parent)
        self.session = session
        self.points = max(3, int(points or session.points or 9))
        self.factors = list(session.factors)
        self._axes: dict[Any, str] = {}
        self._lines: dict[str, Any] = {}
        self._markers: dict[str, Any] = {}
        self._dots: dict[str, Any] = {}
        self._controls: dict[str, Any] = {}
        self._locks: dict[str, QToolButton] = {}
        self._dragging: str | None = None
        self._syncing = False
        self.goal_combo: QComboBox | None = None
        self.low_spin: QDoubleSpinBox | None = None
        self.high_spin: QDoubleSpinBox | None = None
        self.target_spin: QDoubleSpinBox | None = None
        self.optimize_button: QPushButton | None = None
        self.status_label: QLabel | None = None
        self._columns = min(3, max(1, len(self.factors)))
        self._rows = max(1, math.ceil(len(self.factors) / self._columns))
        self._build()
        self._redraw()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        top = QHBoxLayout()
        hint = QLabel(
            "Drag the red lines, change factor settings, or globally optimize all unlocked factors."
        )
        hint.setStyleSheet("color:#5a6270;")
        self.value_label = QLabel()
        self.value_label.setStyleSheet("font-weight:600;")
        reset = QPushButton("Reset")
        reset.clicked.connect(self.reset)
        top.addWidget(hint)
        top.addStretch(1)
        top.addWidget(self.value_label)
        top.addWidget(reset)
        layout.addLayout(top)

        if not self.factors:
            empty = QLabel("No factors are available for profiling.")
            empty.setStyleSheet("color:#a33;")
            layout.addWidget(empty)
            self.figure = Figure(figsize=(6, 2))
            self.canvas = FigureCanvasQTAgg(self.figure)
            layout.addWidget(self.canvas)
            return

        width = max(7.0, self._columns * 3.2)
        height = max(3.2, self._rows * 2.7)
        self.figure = Figure(figsize=(width, height))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(max(300, self._rows * 220))
        self.canvas.setMinimumWidth(420)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.canvas, 1)
        self._build_optimization_panel(layout)

        controls = QGridLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setHorizontalSpacing(8)
        controls.setVerticalSpacing(4)

        for index, factor in enumerate(self.factors):
            axis = self.figure.add_subplot(self._rows, self._columns, index + 1)
            self._axes[axis] = factor.name
            axis.set_title(factor.name, fontsize=10, fontweight="bold")
            axis.set_ylabel(self.session.response_label, fontsize=8)
            axis.tick_params(labelsize=8)
            axis.grid(True, alpha=0.22)
            profile = self.session.profile(factor.name, self.points)
            line, = axis.plot(
                profile["x"],
                profile["y"],
                color="#1f4e79",
                marker="o",
                markersize=4,
                linewidth=2,
            )
            marker = axis.axvline(
                profile["current"],
                color="#c0392b",
                linewidth=2,
                zorder=5,
            )
            dot, = axis.plot([], [], marker="o", color="#c0392b", markersize=6, zorder=6)
            self._lines[factor.name] = line
            self._markers[factor.name] = marker
            self._dots[factor.name] = dot

            if factor.kind == "continuous":
                axis.set_xlim(factor.low, factor.high)
                span = factor.high - factor.low
                control = QDoubleSpinBox()
                control.setRange(factor.low, factor.high)
                control.setDecimals(6 if span and span < 10 else 4)
                control.setSingleStep(max(span / 100.0, 10 ** (-control.decimals())))
                control.setValue(float(factor.current))
                control.valueChanged.connect(
                    lambda value, name=factor.name: self._control_changed(name, value)
                )
            else:
                axis.set_xticks(range(len(factor.levels)))
                labels = factor.levels or [str(factor.current)]
                axis.set_xticklabels(
                    labels,
                    rotation=30 if any(len(label) > 5 for label in labels) else 0,
                )
                if len(labels) > 1:
                    axis.set_xlim(-0.35, len(labels) - 0.65)
                else:
                    axis.set_xlim(-0.5, 0.5)
                control = QComboBox()
                control.addItems(factor.levels)
                if factor.current in factor.levels:
                    control.setCurrentText(str(factor.current))
                control.currentTextChanged.connect(
                    lambda value, name=factor.name: self._control_changed(name, value)
                )

            self._controls[factor.name] = control
            lock = QToolButton()
            lock.setText("Lock")
            lock.setCheckable(True)
            lock.setToolTip("Prevent this factor from being changed")
            lock.toggled.connect(lambda checked, name=factor.name: self._lock_toggled(name, checked))
            self._locks[factor.name] = lock

            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)
            row_layout.addWidget(control, 1)
            row_layout.addWidget(lock)
            controls.addWidget(row, index // self._columns, index % self._columns)

        layout.addLayout(controls)
        self.figure.subplots_adjust(
            left=0.09,
            right=0.98,
            top=0.9,
            bottom=0.16,
            hspace=0.55,
            wspace=0.32,
        )
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self._update_value_label()

    def _build_optimization_panel(self, layout: QVBoxLayout) -> None:
        panel = QWidget()
        grid = QGridLayout(panel)
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)

        title = QLabel("Optimize Response")
        title.setStyleSheet("font-weight:600;")
        grid.addWidget(title, 0, 0)

        self.status_label = QLabel()
        self.status_label.setStyleSheet("color:#5a6270;")
        grid.addWidget(self.status_label, 0, 1, 1, 5)

        goal_caption = QLabel("Goal")
        self.goal_combo = QComboBox()
        self.goal_combo.addItems(["Maximize", "Minimize", "Target", "Within range"])

        self.low_spin = QDoubleSpinBox()
        self.high_spin = QDoubleSpinBox()
        self.target_spin = QDoubleSpinBox()
        for spin in (self.low_spin, self.high_spin, self.target_spin):
            spin.setRange(-1e12, 1e12)
            spin.setDecimals(6)
            spin.setKeyboardTracking(False)

        self.optimize_button = QPushButton("Optimize Response")
        self.optimize_button.setToolTip(
            "Globally optimize all unlocked factors for the selected response goal"
        )

        resolved = self.session.resolved_goal(self.session.response_goal)
        default_low, default_high = self.session.prediction_bounds(self.points)
        low = resolved.low if resolved.low is not None else default_low
        high = resolved.high if resolved.high is not None else default_high
        current = self.session.current_prediction()
        target = resolved.target
        if target is None:
            target = current if np.isfinite(current) else (low + high) / 2.0
        labels = {
            "maximize": "Maximize",
            "minimize": "Minimize",
            "target": "Target",
            "within": "Within range",
        }
        self.goal_combo.setCurrentText(labels.get(resolved.goal, "Maximize"))
        self.low_spin.setValue(float(low))
        self.high_spin.setValue(float(high))
        self.target_spin.setValue(float(target))
        span = high - low
        step = max(abs(span) / 100.0, 1e-6)
        for spin in (self.low_spin, self.high_spin, self.target_spin):
            spin.setSingleStep(step)

        grid.addWidget(goal_caption, 1, 0)
        grid.addWidget(self.goal_combo, 1, 1)
        grid.addWidget(QLabel("Low"), 1, 2)
        grid.addWidget(self.low_spin, 1, 3)
        grid.addWidget(QLabel("High"), 1, 4)
        grid.addWidget(self.high_spin, 1, 5)
        grid.addWidget(QLabel("Target"), 2, 0)
        grid.addWidget(self.target_spin, 2, 1)
        grid.addWidget(self.optimize_button, 2, 2, 1, 4)

        self.goal_combo.currentTextChanged.connect(self._goal_changed)
        self.optimize_button.clicked.connect(self._optimize_response)
        self._goal_changed(self.goal_combo.currentText())
        layout.addWidget(panel)

    def _goal_key(self) -> str:
        text = self.goal_combo.currentText() if self.goal_combo is not None else "Maximize"
        return {
            "Maximize": "maximize",
            "Minimize": "minimize",
            "Target": "target",
            "Within range": "within",
        }.get(text, "maximize")

    def _current_goal(self) -> ProfilerGoal:
        return ProfilerGoal(
            self._goal_key(),
            self.low_spin.value() if self.low_spin is not None else None,
            self.high_spin.value() if self.high_spin is not None else None,
            self.target_spin.value() if self.target_spin is not None else None,
        )

    def _goal_changed(self, _text: str) -> None:
        goal = self._goal_key()
        if self.target_spin is not None:
            self.target_spin.setEnabled(goal == "target")
        if self.low_spin is not None:
            self.low_spin.setEnabled(goal == "within")
        if self.high_spin is not None:
            self.high_spin.setEnabled(goal == "within")
        self._update_status_label()

    def _optimize_response(self) -> None:
        goal = self._current_goal()
        if goal.goal == "target" and goal.target is None:
            self._show_status("Optimize Response: enter a target value", error=True)
            return
        if goal.goal == "within" and (
            goal.low is None or goal.high is None or goal.high <= goal.low
        ):
            self._show_status("Optimize Response: enter low < high", error=True)
            return
        if self.optimize_button is not None:
            self.optimize_button.setEnabled(False)

        def restore() -> None:
            if self.optimize_button is not None:
                self.optimize_button.setEnabled(True)

        def finished(_result) -> None:
            restore()
            self._sync_controls()
            self._redraw()
            self.changed.emit()

        def failed(message: str, _details: str) -> None:
            restore()
            self._show_status(f"Optimize Response: {message}", error=True)

        def cancelled() -> None:
            restore()

        start_job(
            self,
            "Optimizing Response",
            lambda token, progress: self.session.optimize_response(goal),
            on_result=finished,
            on_error=failed,
            on_cancelled=cancelled,
        )

    def _control_changed(self, name: str, value: Any) -> None:
        if self._syncing:
            return
        if self.session.set_value(name, value):
            self._sync_controls()
            self._redraw()
            self.changed.emit()

    def _lock_toggled(self, name: str, checked: bool) -> None:
        factor = self.session.factor(name)
        factor.locked = bool(checked)
        control = self._controls.get(name)
        if control is not None:
            control.setEnabled(not checked)

    def _on_press(self, event) -> None:
        if getattr(event, "button", None) != 1:
            return
        name = self._axes.get(getattr(event, "inaxes", None))
        if name is None or event.xdata is None:
            return
        factor = self.session.factor(name)
        if factor.locked:
            return
        self._dragging = name
        self._set_from_x(name, float(event.xdata))

    def _on_motion(self, event) -> None:
        if self._dragging is None or event.xdata is None:
            return
        self._set_from_x(self._dragging, float(event.xdata))

    def _on_release(self, _event) -> None:
        self._dragging = None

    def _set_from_x(self, name: str, value: float) -> None:
        factor = self.session.factor(name)
        if factor.kind == "categorical":
            if not factor.levels:
                return
            index = int(round(value))
            index = min(len(factor.levels) - 1, max(0, index))
            value = factor.levels[index]
        if self.session.set_value(name, value):
            self._sync_controls()
            self._redraw()
            self.changed.emit()

    def _sync_controls(self) -> None:
        self._syncing = True
        try:
            for name, control in self._controls.items():
                factor = self.session.factor(name)
                if isinstance(control, QDoubleSpinBox):
                    control.setValue(float(factor.current))
                elif isinstance(control, QComboBox):
                    control.setCurrentText(str(factor.current))
                control.setEnabled(not factor.locked)
        finally:
            self._syncing = False

    def _redraw(self) -> None:
        if not self.factors:
            self.canvas.draw_idle()
            return
        profiles: dict[str, dict[str, Any]] = {}
        all_values: list[float] = []
        for factor in self.factors:
            profile = self.session.profile(factor.name, self.points)
            profiles[factor.name] = profile
            all_values.extend(float(value) for value in profile["y"] if np.isfinite(value))
            self._lines[factor.name].set_data(profile["x"], profile["y"])
            marker = self._markers[factor.name]
            marker.set_xdata([profile["current"], profile["current"]])
        current = self.session.current_prediction()
        if np.isfinite(current):
            all_values.append(float(current))
        if all_values:
            low = min(all_values)
            high = max(all_values)
            if high <= low:
                padding = max(abs(low) * 0.05, 1e-9)
            else:
                padding = (high - low) * 0.06
            low -= padding
            high += padding
        else:
            low, high = 0.0, 1.0
        for factor in self.factors:
            axis = next(ax for ax, name in self._axes.items() if name == factor.name)
            axis.set_ylim(low, high)
            profile = profiles[factor.name]
            self._dots[factor.name].set_data([profile["current"]], [current])
        self._update_value_label(current)
        self._update_status_label()
        self.canvas.draw_idle()

    def _update_value_label(self, current: float | None = None) -> None:
        value = self.session.current_prediction() if current is None else current
        self.value_label.setText(f"{self.session.response_label}: {value:.6g}")

    def _show_status(self, text: str, error: bool = False) -> None:
        if self.status_label is None:
            return
        self.status_label.setText(text)
        self.status_label.setStyleSheet("color:#a33;" if error else "color:#5a6270;")

    def _update_status_label(self) -> None:
        value = self.session.current_prediction()
        if np.isfinite(value):
            self._show_status(f"Predicted response: {value:.6g}")
        else:
            self._show_status("Predicted response: —")

    def set_factor_value(self, name: str, value: Any) -> bool:
        if not self.session.set_value(name, value):
            return False
        self._sync_controls()
        self._redraw()
        self.changed.emit()
        return True

    def reset(self) -> None:
        self.session.reset()
        self._sync_controls()
        self._redraw()
        self.changed.emit()

    def snapshot_frame(self):
        return self.session.snapshot_frame(self.points)
