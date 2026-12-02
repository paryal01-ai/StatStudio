from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import polars as pl
import pytest
from PySide6.QtWidgets import QApplication

from statstudio.core.table import DataTable
from statstudio.stats import regression
from statstudio.ui.profiler_widget import InteractiveProfilerWidget
from statstudio.ui.reports.report_view import ReportView


def _wait_for(app, predicate, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


@pytest.fixture
def profiler_result(sample_frame):
    frame = sample_frame.clone()
    frame = frame.with_columns(
        (pl.col("y") + (pl.col("group") == "B").cast(pl.Float64) * 2.0).alias("y2")
    )
    result = regression.prediction_profiler(
        frame,
        "y2",
        ["x", "group"],
        model_type="Linear",
        points=7,
        interactions=True,
    )
    table = DataTable(frame, "Sample")
    return result, table


def test_widget_updates_value_and_snapshot(app, profiler_result):
    result, _table = profiler_result
    widget = InteractiveProfilerWidget(result.profiler_session)
    initial = result.profiler_session.current_prediction()
    assert widget.set_factor_value("x", 12.0)
    assert result.profiler_session.current_prediction() != initial
    assert "Predicted" in widget.value_label.text()
    assert widget.snapshot_frame()["Predicted"].is_not_null().all()
    widget.close()


def test_widget_categorical_and_reset(app, profiler_result):
    result, _table = profiler_result
    widget = InteractiveProfilerWidget(result.profiler_session)
    original_group = result.profiler_session.factor("group").current
    assert widget.set_factor_value("group", "B" if original_group != "B" else "A")
    assert result.profiler_session.factor("group").current != original_group
    widget.reset()
    assert result.profiler_session.factor("group").current == original_group
    widget.close()


def test_widget_lock_and_axis_drag(app, profiler_result):
    result, _table = profiler_result
    widget = InteractiveProfilerWidget(result.profiler_session)
    factor = result.profiler_session.factor("x")
    widget._lock_toggled("x", True)
    before = factor.current
    assert not widget.set_factor_value("x", before + 1.0)
    widget._lock_toggled("x", False)
    axis = next(axis for axis, name in widget._axes.items() if name == "x")

    target = factor.low + (factor.high - factor.low) * 0.75

    class Event:
        button = 1
        inaxes = axis
        xdata = target

    widget._on_press(Event())
    widget._on_release(Event())
    assert factor.current == pytest.approx(target)
    widget.close()


def test_widget_globally_optimizes_response(app, profiler_result):
    result, _table = profiler_result
    widget = InteractiveProfilerWidget(result.profiler_session)
    initial = result.profiler_session.current_prediction()
    initial_x = result.profiler_session.factor("x").current
    changes = []
    widget.changed.connect(lambda: changes.append(True))
    assert widget.goal_combo is not None
    assert widget.goal_combo.currentText() == "Maximize"
    assert widget.optimize_button is not None
    assert widget.optimize_button.text() == "Optimize Response"

    widget.goal_combo.setCurrentText("Target")
    assert widget.target_spin.isEnabled()
    assert not widget.low_spin.isEnabled()
    widget.goal_combo.setCurrentText("Within range")
    assert widget.low_spin.isEnabled()
    assert widget.high_spin.isEnabled()
    widget.goal_combo.setCurrentText("Maximize")
    assert not widget.target_spin.isEnabled()
    assert not widget.low_spin.isEnabled()
    assert not widget.high_spin.isEnabled()

    widget.optimize_button.click()
    assert _wait_for(app, lambda: bool(changes))
    assert result.profiler_session.current_prediction() != initial
    assert result.profiler_session.factor("x").current != initial_x
    assert "Predicted response:" in widget.status_label.text()
    widget.close()


def test_report_view_embeds_interactive_profiler(app, profiler_result):
    result, table = profiler_result
    view = ReportView(result, table=table)
    entry = next(item for item in view._plot_views if item["plot"].kind == "profiler")
    widget = entry.get("profiler_widget")
    assert isinstance(widget, InteractiveProfilerWidget)
    old = entry["plot"].data.clone()
    widget.set_factor_value("x", float(result.profiler_session.factor("x").current) + 0.5)
    assert entry["plot"].png_cache is None
    assert entry["plot"].data.height == old.height
    assert not np.array_equal(entry["plot"].data["Predicted"].to_numpy(), old["Predicted"].to_numpy())
    optimized = entry["plot"].data.clone()
    widget.optimize_button.click()
    assert _wait_for(
        app,
        lambda: not np.array_equal(
            entry["plot"].data["Predicted"].to_numpy(),
            optimized["Predicted"].to_numpy(),
        ),
    )
    view.close()
