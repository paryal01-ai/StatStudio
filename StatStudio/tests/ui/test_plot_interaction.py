from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from PySide6.QtWidgets import QApplication

from statstudio.core.table import DataTable
from statstudio.plots.registry import build_figure
from statstudio.stats.results import AnalysisResult, PlotSpec
from statstudio.ui.plot_interaction import describe_row, hit_test, ids_in_rect
from statstudio.ui.reports.report_view import ReportView


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def _scatter_view(app, frame, row_ids, linked=None):
    result = AnalysisResult(title="Plot", analysis_type="plot")
    result.plots.append(PlotSpec("scatter", {"x": "x", "y": "y"}, data=frame, row_ids=row_ids))
    view = ReportView(result, linked_selection=linked or (lambda rows: None))
    return view, result


def test_describe_row_uses_label_and_coordinates():
    frame = pl.DataFrame({"x": [1.0], "y": [2.0]}, index=[7])
    spec = PlotSpec(
        "scatter",
        {"x": "x", "y": "y"},
        data=frame,
        row_ids=[7],
        row_styles={7: {"label": "Sample A"}},
    )
    text = describe_row(spec, 7)
    assert "Sample A" in text
    assert "x=1.0" in text
    assert "y=2.0" in text


def test_ids_in_rect_uses_artist_row_ids(app):
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]}, index=[4, 5, 6])
    view, result = _scatter_view(app, frame, [4, 5, 6])
    try:
        figure = view._figures[0][0]
        assert ids_in_rect(figure, result.plots[0], 1.5, 2.5, 1.5, 2.5) == [5]
    finally:
        view.deleteLater()


def test_brush_selected_reports_rows(app):
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]}, index=[4, 5, 6])
    selected: list = []
    view, result = _scatter_view(app, frame, [4, 5, 6], selected.extend)
    try:
        figure = view._figures[0][0]
        press = SimpleNamespace(xdata=0.5, ydata=0.5)
        release = SimpleNamespace(xdata=2.5, ydata=2.5)
        view._brush_selected(press, release, figure, result.plots[0])
        assert selected == [4, 5]
    finally:
        view.deleteLater()


def test_hit_test_finds_point_under_cursor(app):
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]}, index=[4, 5, 6])
    view, result = _scatter_view(app, frame, [4, 5, 6])
    try:
        figure = view._figures[0][0]
        axes = figure.axes[0]
        x_display, y_display = axes.transData.transform((2.0, 2.0))
        event = SimpleNamespace(inaxes=axes, x=x_display, y=y_display)
        collection, indices = hit_test(figure, event)
        assert collection is not None
        assert indices == [1]
    finally:
        view.deleteLater()


def test_apply_selection_dims_unselected_points(app):
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]}, index=[4, 5, 6])
    view, result = _scatter_view(app, frame, [4, 5, 6])
    try:
        figure = view._figures[0][0]
        collection = figure.axes[0].collections[0]
        base = collection.get_facecolor()[0][:3]
        view.apply_selection("", [5])
        colors = collection.get_facecolor()
        assert np.allclose(colors[1][:3], base)
        assert not np.allclose(colors[0][:3], base)
        assert colors[0][:3].mean() > base.mean()
        view.apply_selection("", [])
        colors = collection.get_facecolor()
        assert np.allclose(colors[0][:3], base)
    finally:
        view.deleteLater()


def test_linked_selection_updates_tables_and_plots(app, sample_table):
    from statstudio.core.project import Project
    from statstudio.ui.main_window import MainWindow

    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        frame = sample_table.plot_df()
        result = AnalysisResult(title="Scatter", analysis_type="plot", source_table=sample_table.name)
        result.plots.append(PlotSpec("scatter", {"x": "x", "y": "y"}, data=frame, row_ids=list(frame.index)))
        view = ReportView(result, linked_selection=lambda rows: None, table=sample_table)
        window.report_views.append(view)
        row_id = frame.index[0]
        window._linked_selection(sample_table.name, [row_id])
        table_view = window.table_views[sample_table]
        assert row_id in table_view.selected_row_ids()
        collection = view._figures[0][0].axes[0].collections[0]
        colors = collection.get_facecolor()
        base = np.array(collection._statstudio_base_colors)[0][:3]
        position = list(result.plots[0].row_ids).index(row_id)
        assert np.allclose(colors[position][:3], base)
        assert any(color[:3].mean() > base.mean() for color in colors)
        view.deleteLater()
    finally:
        window.close()


def test_brush_keeps_plot_active_and_selects_rows(app, sample_table):
    from statstudio.core.project import Project
    from statstudio.ui.main_window import MainWindow

    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        frame = sample_table.plot_df()
        result = AnalysisResult(title="Scatter", analysis_type="plot", source_table=sample_table.name)
        result.plots.append(PlotSpec("scatter", {"x": "x", "y": "y"}, data=frame, row_ids=list(frame.index)))
        window._show_plot_result(sample_table, result)
        page = window._plot_pages_for_table(sample_table)[-1]
        assert window._active_document() is page
        row_id = frame.index[0]
        window._linked_selection(sample_table.name, [row_id])
        assert window._active_document() is page
        assert row_id in window.table_views[sample_table].selected_row_ids()
    finally:
        window.close()


def test_selection_overlays_histogram(app):
    frame = pl.DataFrame({"v": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]}, index=[10, 11, 12, 13, 14, 15, 16, 17])
    result = AnalysisResult(title="Hist", analysis_type="plot")
    result.plots.append(PlotSpec("histogram", {"column": "v", "bins": 4}, data=frame, row_ids=list(frame.index)))
    view = ReportView(result, linked_selection=lambda rows: None)
    try:
        entry = view._plot_views[0]
        assert entry["_selection_artists"] == []
        view.apply_selection("", [10, 11])
        assert entry["_selection_artists"]
        heights = [bar.get_height() for bar in entry["_selection_artists"][0]]
        assert sum(heights) == 2
        view.apply_selection("", [])
        assert entry["_selection_artists"] == []
    finally:
        view.deleteLater()


def test_ids_in_rect_selects_histogram_bins(app):
    frame = pl.DataFrame({"v": [1.0, 1.1, 1.9, 2.1, 2.9, 3.1, 3.2, 4.0]})
    row_ids = list(range(10, 18))
    spec = PlotSpec("histogram", {"column": "v", "bins": [0, 1, 2, 3, 4, 5]}, data=frame, row_ids=row_ids)
    figure = build_figure(spec)
    assert ids_in_rect(figure, spec, 0.5, 1.95, -100, 100) == [10, 11, 12]
    assert ids_in_rect(figure, spec, 2.5, 3.5, -100, 100) == [13, 14, 15, 16]


def test_ids_in_rect_selects_bars(app):
    frame = pl.DataFrame(
        {
            "cat": ["u", "u", "v", "v", "w", "w", "u", "v"],
            "y": [1.0, 2.0, 1.5, 3.0, 2.5, 4.0, 3.5, 5.0],
        }
    )
    row_ids = list(range(100, 108))
    spec = PlotSpec("bar", {"x": "cat", "y": "y"}, data=frame, row_ids=row_ids)
    figure = build_figure(spec)
    assert sorted(ids_in_rect(figure, spec, -0.5, 1.5, -100, 100)) == [100, 101, 102, 103, 106, 107]


def test_ids_in_rect_selects_negative_bars(app):
    frame = pl.DataFrame({"cat": ["a", "b"], "y": [-3.0, 2.0]})
    spec = PlotSpec("bar", {"x": "cat", "y": "y"}, data=frame, row_ids=[10, 11])
    figure = build_figure(spec)
    assert ids_in_rect(figure, spec, -0.5, 0.5, -4, -0.5) == [10]
    assert ids_in_rect(figure, spec, 0.5, 1.5, 0, 3) == [11]


def test_ids_in_rect_selects_box_groups(app):
    frame = pl.DataFrame({"x": [1.0, 1.1, 1.9, 2.1, 2.9, 3.1, 3.2, 4.0], "g": ["a", "a", "a", "b", "b", "b", "b", "a"]})
    row_ids = list(range(100, 108))
    spec = PlotSpec(
        "box", {"column": "x", "group": "g", "show_points": False}, data=frame, row_ids=row_ids
    )
    figure = build_figure(spec)
    assert ids_in_rect(figure, spec, 0.5, 1.5, -100, 100) == [100, 101, 102, 107]


def test_brush_on_histogram_reports_rows(app):
    frame = pl.DataFrame({"v": [1.0, 1.1, 1.9, 2.1, 2.9, 3.1, 3.2, 4.0]})
    row_ids = list(range(10, 18))
    selected: list = []
    table = DataTable(frame, "T")
    result = AnalysisResult(title="Hist", analysis_type="plot", source_table="T")
    result.plots.append(
        PlotSpec("histogram", {"column": "v", "bins": [0, 1, 2, 3, 4, 5]}, data=frame, row_ids=row_ids)
    )
    view = ReportView(result, table=table, linked_selection=selected.extend)
    try:
        entry = view._plot_views[0]
        assert not entry["brush_button"].isHidden()
        assert "Brush Selection" in entry["brush_button"].text()
        press = SimpleNamespace(xdata=0.5, ydata=-100)
        release = SimpleNamespace(xdata=1.95, ydata=100)
        view._brush_selected(press, release, entry["figure"], result.plots[0])
        assert selected == [10, 11, 12]
    finally:
        view.deleteLater()
