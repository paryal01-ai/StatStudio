from __future__ import annotations

from types import SimpleNamespace

import polars as pl
import pytest
from PySide6.QtWidgets import QApplication, QSizePolicy

from statstudio.core.project import Project, ReportRecord
from statstudio.core.table import DataTable
from statstudio.plots.registry import build_figure
from statstudio.stats import quality
from statstudio.stats.results import AnalysisResult, PlotSpec
from statstudio.ui.dialogs.plot_dialog import PlotDialog, PlotEditDialog
from statstudio.ui.main_window import MainWindow
from statstudio.ui.reports.report_view import ReportView


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def _histogram_view(app, changes=None):
    frame = pl.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]})
    table = DataTable(frame, "T")
    result = AnalysisResult(title="Hist", analysis_type="plot", source_table="T")
    result.plots.append(PlotSpec("histogram", {"column": "v"}, title="Hist", data=frame, row_ids=list(frame.index)))
    view = ReportView(result, table=table, report_changed=(lambda: changes.append(1)) if changes is not None else None)
    return view, result, frame


def test_plot_context_menu_has_copy_and_export(app):
    view, _result, _frame = _histogram_view(app)
    try:
        entry = view._plot_views[0]
        menu = view.build_plot_context_menu(entry["canvas"], entry)
        assert menu is not None
        texts = [action.text() for action in menu.actions()]
        assert "Copy Plot" in texts
        assert "Export Plot as PNG..." in texts
        assert "Export Plot as SVG..." in texts
        assert "Export All Plots..." in texts
        assert "Copy Plot" not in [button.text() for button in view.findChildren(type(entry["reset_button"]))]
    finally:
        view.deleteLater()


def test_plot_uses_splitter_and_preferred_size_policy(app):
    view, _result, _frame = _histogram_view(app)
    try:
        entry = view._plot_views[0]
        assert entry["splitter"].count() == 2
        assert entry["canvas"].sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Preferred
    finally:
        view.deleteLater()


def test_plot_has_horizontal_resize_handle(app):
    view, _result, _frame = _histogram_view(app)
    try:
        entry = view._plot_views[0]
        handle = entry["width_handle"]
        assert handle is not None
        assert not hasattr(entry["canvas"], "_statstudio_fixed_width")
        handle.apply_width(900)
        assert entry["canvas"].minimumWidth() == 900
        assert entry["canvas"].maximumWidth() == 900
        assert entry["canvas"]._statstudio_fixed_width == 900
        old_canvas = entry["canvas"]
        view._render_plot_body(entry)
        rebuilt = entry["canvas"]
        assert rebuilt is not old_canvas
        assert getattr(rebuilt, "_statstudio_fixed_width", None) == 900
    finally:
        view.deleteLater()


def test_horizontal_resize_updates_scroll_area_and_repeats(app):
    view, _result, _frame = _histogram_view(app)
    try:
        view.resize(640, 480)
        view.show()
        app.processEvents()
        entry = view._plot_views[0]
        handle = entry["width_handle"]
        canvas = entry["canvas"]
        handle.apply_width(1200)
        app.processEvents()
        assert canvas.width() == 1200
        assert view.scroll.horizontalScrollBar().maximum() > 0
        handle.apply_width(1500)
        app.processEvents()
        assert canvas.width() == 1500
        assert view.content.minimumSizeHint().width() >= 1500
    finally:
        view.close()
        view.deleteLater()


def test_details_splitter_resize_survives_detail_updates(app):
    view, _result, _frame = _histogram_view(app)
    try:
        view.resize(1400, 700)
        view.show()
        app.processEvents()
        entry = view._plot_views[0]
        splitter = entry["splitter"]
        splitter.setSizes([400, 900])
        app.processEvents()
        resized = splitter.sizes()
        view._update_details(entry)
        app.processEvents()
        assert splitter.sizes() == resized
    finally:
        view.close()
        view.deleteLater()


def test_bins_slider_updates_plot_and_reports_change(app):
    changes: list = []
    view, result, _frame = _histogram_view(app, changes)
    try:
        entry = view._plot_views[0]
        assert not entry["bins_spin"].isHidden()
        entry["bins_spin"].setValue(6)
        view._apply_bins(entry)
        assert result.plots[0].params["bins"] == 6
        assert changes
    finally:
        view.deleteLater()


def test_scroll_wheel_changes_bins(app):
    view, _result, _frame = _histogram_view(app)
    try:
        entry = view._plot_views[0]
        event = SimpleNamespace(inaxes=entry["figure"].axes[0], button="up")
        view._wheel_bins(event, entry)
        assert entry["bins_spin"].value() > 0
    finally:
        view.deleteLater()


def test_edit_dialog_returns_all_settings(app):
    frame = pl.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    plot = PlotSpec("scatter", {"x": "x", "y": "y"}, title="Old", data=frame, row_ids=[0, 1])
    dialog = PlotEditDialog(plot)
    try:
        dialog.title_edit.setText("New")
        dialog.y_min_edit.setText("2")
        dialog.y_max_edit.setText("9")
        dialog.x_scale_combo.setCurrentText("Log")
        dialog.ref_lines_edit.setText("3.5")
        dialog.accept()
        title, params = dialog.result
        assert title == "New"
        assert params["y_min"] == 2.0
        assert params["y_max"] == 9.0
        assert params["x_scale"] == "log"
        assert params["ref_lines"] == [3.5]
    finally:
        dialog.deleteLater()


def test_create_subset_from_linked_selection(app, sample_table):
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        rows = list(sample_table.data.index[:5])
        window._linked_selection(sample_table.name, rows)
        window._create_subset_from_selection()
        subset = window.project.find_table("Sample Subset")
        assert subset is not None
        assert len(subset.data) == 5
    finally:
        window.close()


def test_report_defers_extra_plots_and_adds_on_demand(app, sample_table, monkeypatch):
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        frame = sample_table.plot_df()
        result = AnalysisResult(title="Fit", analysis_type="fit_y_by_x", source_table=sample_table.name)
        for kind in ("residual_order", "actual_predicted", "scatter", "qq"):
            result.plots.append(PlotSpec(kind, {}, data=frame, row_ids=list(frame.index)))
        view = window.show_result(result)
        assert [plot.kind for plot in view.result.plots] == ["scatter"]
        assert len(view.result.deferred_plots) == 3
        monkeypatch.setattr(
            "statstudio.ui.reports.report_view.QInputDialog.getItem",
            lambda *args, **kwargs: ("Actual_Predicted", True),
        )
        view._add_deferred_plot()
        assert [plot.kind for plot in view.result.plots] == ["scatter", "actual_predicted"]
        assert len(view.result.deferred_plots) == 2
    finally:
        window.close()


def test_3d_plot_has_no_brush_and_reset_view(app):
    frame = pl.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0], "z": [5.0, 6.0]})
    result = AnalysisResult(title="3D", analysis_type="plot")
    result.plots.append(PlotSpec("scatter3d", {"x": "x", "y": "y", "z": "z"}, data=frame, row_ids=[0, 1]))
    view = ReportView(
        result,
        linked_selection=lambda rows: None,
        create_subset=lambda: None,
    )
    try:
        entry = view._plot_views[0]
        assert entry["selector"] is None
        assert entry["brush_button"].isHidden()
        assert entry["subset_button"].isHidden()
        entry["figure"].axes[0].view_init(elev=44, azim=12)
        view._reset_3d(entry)
        assert abs(entry["figure"].axes[0].elev - 22) < 1e-6
    finally:
        view.deleteLater()


def test_plot_roles_start_empty_and_replay_can_reset(app, sample_table):
    dialog = PlotDialog(sample_table, default_kind="scatter")
    try:
        for zone in (
            dialog.x_zone,
            dialog.y_zone,
            dialog.y2_zone,
            dialog.z_zone,
            dialog.size_zone,
            dialog.group_zone,
            dialog.shape_zone,
            dialog.facet_zone,
            dialog.row_zone,
            dialog.column_zone,
            dialog.category_zone,
            dialog.count_zone,
            dialog.columns_zone,
        ):
            assert zone.columns() == []
        dialog.apply_params({"kind": "scatter", "x": "x", "y": None})
        assert dialog.x_zone.column() == "x"
        assert dialog.y_zone.column() is None
        dialog.apply_params({"kind": "scatter", "x": "x", "y": "y"})
        assert dialog.y_zone.column() == "y"
    finally:
        dialog.deleteLater()


def test_multi_y_generates_one_plot_per_column(app, sample_table):
    dialog = PlotDialog(sample_table, default_kind="scatter")
    try:
        dialog.x_zone.set_column("x")
        dialog.y_zone.set_columns(["y", "z"])
        result = dialog.compute()
        assert [plot.params["y"] for plot in result.plots] == ["y", "z"]
        assert result.plots[0].title.endswith("— y")
        assert result.plots[1].title.endswith("— z")
        assert result.params["y_columns"] == ["y", "z"]
        restored = PlotDialog(sample_table, default_kind="scatter")
        try:
            restored.apply_params({"kind": "scatter", "x": "x", "y": "y", "y_columns": ["y", "z"]})
            assert restored.x_zone.column() == "x"
            assert restored.y_zone.columns() == ["y", "z"]
        finally:
            restored.deleteLater()
    finally:
        dialog.deleteLater()


def test_box_shows_all_points_with_row_ids(app):
    frame = pl.DataFrame({"v": [1.0, 2.0, 3.0, float("nan"), 5.0]}, index=[10, 20, 30, 40, 50])
    spec = PlotSpec("box", {"column": "v"}, data=frame, row_ids=list(frame.index))
    figure = build_figure(spec)
    collections = [
        collection
        for ax in figure.axes
        for collection in ax.collections
        if getattr(collection, "_statstudio_row_ids", None)
    ]
    assert len(collections) == 1
    assert collections[0]._statstudio_row_ids == [10, 20, 30, 50]
    assert len(collections[0].get_offsets()) == 4


def test_box_points_can_be_disabled_from_editor(app):
    frame = pl.DataFrame({"v": [1.0, 2.0, 3.0]})
    plot = PlotSpec("box", {"column": "v", "show_points": False}, data=frame, row_ids=[0, 1, 2])
    dialog = PlotEditDialog(plot)
    try:
        assert not dialog.show_points_check.isChecked()
        dialog.show_points_check.setChecked(True)
        dialog.accept()
        assert "show_points" not in dialog.result[1]
    finally:
        dialog.deleteLater()


def test_subset_button_keeps_fixed_width(app):
    frame = pl.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    table = DataTable(frame, "T")
    result = AnalysisResult(title="Scatter", analysis_type="plot", source_table="T")
    result.plots.append(PlotSpec("scatter", {"x": "x", "y": "y"}, data=frame, row_ids=[0, 1]))
    view = ReportView(
        result,
        table=table,
        linked_selection=lambda rows: None,
        create_subset=lambda: None,
    )
    try:
        button = view._plot_views[0]["subset_button"]
        assert button.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Fixed
        assert not button.isHidden()
    finally:
        view.deleteLater()


def test_brush_uses_pixels_and_survives_rebuild(app):
    frame = pl.DataFrame({"x": [0.001, 0.002, 0.003], "y": [0.001, 0.002, 0.003]})
    result = AnalysisResult(title="Scatter", analysis_type="plot", source_table="T")
    plot = PlotSpec("scatter", {"x": "x", "y": "y"}, data=frame, row_ids=[0, 1, 2])
    result.plots.append(plot)
    selected: list = []
    view = ReportView(result, linked_selection=selected.extend)
    try:
        entry = view._plot_views[0]
        selector = entry["selector"]
        assert selector is not None
        assert selector.spancoords == "pixels"
        assert selector.minspanx == 3
        entry["brush_button"].setChecked(True)
        assert selector.get_active()
        press = SimpleNamespace(xdata=0.0015, ydata=0.0015, inaxes=entry["figure"].axes[0])
        release = SimpleNamespace(xdata=0.0025, ydata=0.0025, inaxes=entry["figure"].axes[0])
        view._brush_selected(press, release, entry["figure"], plot)
        assert selected == [1]
        old = entry["selector"]
        view._rebuild_plot_view(plot)
        new = entry["selector"]
        assert new is not old
        assert entry["brush_button"].isChecked()
        assert new.get_active()
    finally:
        view.deleteLater()


def test_control_chart_keeps_paired_range_plot_visible(app):
    frame = pl.DataFrame(
        {
            "Subgroup": [f"S{i // 3}" for i in range(12)],
            "Measure": [10, 11, 9, 10, 12, 10, 9, 10, 11, 11, 13, 10],
        }
    )
    table = DataTable(frame, "SPC")
    result = quality.spc_chart(frame, "Measure", "xbar_r", subgroup="Subgroup")
    result.source_table = table.name
    window = MainWindow(Project())
    try:
        window._add_table(table)
        view = window.show_result(result)
        assert [plot.title for plot in view.result.plots] == ["X-bar Chart (XBAR_R)", "Range Chart"]
        assert view.result.deferred_plots == []
    finally:
        window.close()


def test_defer_extra_plots_keeps_preferred_primary():
    frame = pl.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    result = AnalysisResult(title="Fit", analysis_type="fit_y_by_x")
    for kind in ("residual_order", "actual_predicted", "scatter", "qq"):
        result.plots.append(PlotSpec(kind, {}, data=frame))
    result.defer_extra_plots(["scatter", "box"])
    assert [plot.kind for plot in result.plots] == ["scatter"]
    assert [plot.kind for plot in result.deferred_plots] == ["residual_order", "actual_predicted", "qq"]


def test_plot_dialog_drop_zone_accepts_drag_without_dropdown(app, sample_table):
    from PySide6.QtCore import QMimeData, QPointF, Qt
    from PySide6.QtGui import QDropEvent
    from PySide6.QtWidgets import QComboBox

    dialog = PlotDialog(sample_table, default_kind="scatter")
    try:
        assert not isinstance(dialog.x_zone, QComboBox)
        mime = QMimeData()
        mime.setText("x")
        event = QDropEvent(
            QPointF(1, 1),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        dialog.x_zone.dropEvent(event)
        assert event.isAccepted()
        assert dialog.x_zone.columns() == ["x"]
    finally:
        dialog.deleteLater()


def test_plot_dialog_multiple_x_and_y_emit_single_pair_plots(app, sample_table):
    dialog = PlotDialog(sample_table, default_kind="scatter")
    try:
        dialog.x_zone.set_columns(["x", "z"])
        dialog.y_zone.set_columns(["y", "subgroup"])
        result = dialog.compute()
        assert len(result.plots) == 4
        assert [(plot.params["x"], plot.params["y"]) for plot in result.plots] == [
            ("x", "y"),
            ("x", "subgroup"),
            ("z", "y"),
            ("z", "subgroup"),
        ]
        assert result.params["x_columns"] == ["x", "z"]
        assert result.params["y_columns"] == ["y", "subgroup"]
    finally:
        dialog.deleteLater()


def test_plot_dialog_dual_y_uses_right_axis_zone(app, sample_table):
    dialog = PlotDialog(sample_table, default_kind="line")
    try:
        dialog.x_zone.set_column("time")
        dialog.y_zone.set_column("x")
        dialog.y2_zone.set_column("z")
        params = dialog.compute().plots[0].params
        assert params["x"] == "time"
        assert params["y"] == "x"
        assert params["y2"] == "z"
    finally:
        dialog.deleteLater()


def test_plot_dialog_auto_kind_infers_scatter(app, sample_table):
    dialog = PlotDialog(sample_table)
    try:
        assert dialog.kind_combo.currentData() == "Auto"
        dialog.x_zone.set_column("x")
        dialog.y_zone.set_column("y")
        assert dialog._current_kind() == "scatter"
        assert len(dialog.compute().plots) == 1
    finally:
        dialog.deleteLater()


def test_graph_builder_bubble_supports_color_and_size(app, sample_table):
    dialog = PlotDialog(sample_table, default_kind="bubble")
    try:
        dialog.x_zone.set_column("x")
        dialog.y_zone.set_column("y")
        dialog.group_zone.set_column("group")
        dialog.size_zone.set_column("z")
        params = dialog.compute().plots[0].params
        assert params["group"] == "group"
        assert params["size"] == "z"
    finally:
        dialog.deleteLater()


def test_bubble_slider_updates_scale_and_reports_change(app):
    frame = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "y": [2.0, 3.0, 4.0],
            "size": [1.0, 2.0, 3.0],
            "group": ["A", "B", "C"],
        }
    )
    table = DataTable(frame, "T")
    result = AnalysisResult(title="Bubble", analysis_type="plot", source_table="T")
    result.plots.append(
        PlotSpec("bubble", {"x": "x", "y": "y", "size": "size", "group": "group"}, data=frame)
    )
    changes: list = []
    view = ReportView(result, table=table, report_changed=lambda: changes.append(1))
    try:
        entry = view._plot_views[0]
        assert not entry["bubble_slider"].isHidden()
        entry["bubble_slider"].setValue(200)
        view._apply_bubble_scale(entry)
        assert result.plots[0].params["bubble_scale"] == 2.0
        assert changes
    finally:
        view.deleteLater()


def test_edit_dialog_manages_bubble_scale_and_y2_modes(app):
    frame = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "y": [2.0, 3.0, 4.0],
            "z": [3.0, 4.0, 5.0],
            "size": [1.0, 2.0, 3.0],
        }
    )
    bubble = PlotEditDialog(
        PlotSpec("bubble", {"x": "x", "y": "y", "size": "size", "group": "z"}, data=frame)
    )
    try:
        assert not bubble.bubble_scale_container.isHidden()
        bubble.bubble_scale_slider.setValue(200)
        bubble.accept()
        assert bubble.result[1]["bubble_scale"] == 2.0
    finally:
        bubble.deleteLater()

    scatter = PlotEditDialog(
        PlotSpec("scatter", {"x": "x", "y": "y", "y2": "z"}, data=frame)
    )
    try:
        assert not scatter.y2_points_check.isHidden()
        scatter.y2_points_check.setChecked(False)
        scatter.accept()
        assert scatter.result[1]["y2_show_points"] is False
        assert "y2_show_line" not in scatter.result[1]
    finally:
        scatter.deleteLater()


def test_report_y2_controls_toggle_points(app):
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 3.0, 4.0], "z": [3.0, 4.0, 5.0]})
    table = DataTable(frame, "T")
    result = AnalysisResult(title="Scatter", analysis_type="plot", source_table="T")
    plot = PlotSpec("scatter", {"x": "x", "y": "y", "y2": "z"}, data=frame)
    result.plots.append(plot)
    view = ReportView(result, table=table)
    try:
        entry = view._plot_views[0]
        assert not entry["y2_points_check"].isHidden()
        entry["y2_points_check"].setChecked(False)
        assert plot.params["y2_show_points"] is False
        secondary = entry["figure"].axes[1]
        assert secondary.lines[0].get_marker() == "None"
    finally:
        view.deleteLater()


def test_report_y1_controls_toggle_line(app):
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 3.0, 4.0]})
    table = DataTable(frame, "T")
    result = AnalysisResult(title="Scatter", analysis_type="plot", source_table="T")
    plot = PlotSpec("scatter", {"x": "x", "y": "y"}, data=frame)
    result.plots.append(plot)
    view = ReportView(result, table=table)
    try:
        entry = view._plot_views[0]
        assert not entry["y1_line_check"].isHidden()
        entry["y1_line_check"].setChecked(True)
        assert plot.params["y1_show_line"] is True
        assert entry["figure"].axes[0].lines
    finally:
        view.deleteLater()


def test_edit_dialog_manages_y1_series_and_label_sizes(app):
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 3.0, 4.0], "z": [3.0, 4.0, 5.0]})
    dialog = PlotEditDialog(PlotSpec("scatter", {"x": "x", "y": "y", "y2": "z"}, data=frame))
    try:
        assert not dialog.y1_points_check.isHidden()
        dialog.y1_line_check.setChecked(True)
        dialog.y1_color_button.set_color("#123456")
        dialog.y1_line_width_spin.setValue(2.4)
        dialog.x_label_size_spin.setValue(18)
        dialog.y_label_size_spin.setValue(14)
        dialog.accept()
        params = dialog.result[1]
        assert params["y1_show_line"] is True
        assert params["y1_color"] == "#123456"
        assert params["y1_line_width"] == 2.4
        assert params["x_label_size"] == 18
        assert params["y_label_size"] == 14
    finally:
        dialog.deleteLater()


def test_edit_dialog_manages_tick_sizes_and_rotation(app):
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 3.0, 4.0]})
    dialog = PlotEditDialog(
        PlotSpec("scatter", {"x": "x", "y": "y", "x_tick_rotation": 45}, data=frame)
    )
    try:
        assert dialog.x_tick_rotation_spin.isEnabled()
        assert dialog.x_tick_rotation_spin.value() == 45
        dialog.x_tick_size_spin.setValue(13)
        dialog.y_tick_size_spin.setValue(11)
        dialog.x_tick_rotation_spin.setValue(-30)
        dialog.accept()
        params = dialog.result[1]
        assert params["x_tick_size"] == 13
        assert params["y_tick_size"] == 11
        assert params["x_tick_rotation"] == -30
    finally:
        dialog.deleteLater()

    automatic = PlotEditDialog(PlotSpec("scatter", {"x": "x", "y": "y"}, data=frame))
    try:
        assert automatic.x_tick_rotation_auto.isChecked()
        assert not automatic.x_tick_rotation_spin.isEnabled()
        automatic.x_tick_rotation_auto.setChecked(False)
        automatic.x_tick_rotation_spin.setValue(0)
        automatic.accept()
        assert automatic.result[1]["x_tick_rotation"] == 0
    finally:
        automatic.deleteLater()

    restored = PlotEditDialog(
        PlotSpec("scatter", {"x": "x", "y": "y", "x_tick_rotation": 30}, data=frame)
    )
    try:
        restored.x_tick_rotation_auto.setChecked(True)
        restored.accept()
        assert "x_tick_rotation" not in restored.result[1]
    finally:
        restored.deleteLater()


def test_scatter_line_overlay_keeps_brush_selector(app, sample_table):
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        dialog = PlotDialog(sample_table, default_kind="scatter")
        dialog.x_zone.set_column("x")
        dialog.y_zone.set_column("y")
        result = dialog.compute()
        result.plots[0].params["y1_show_line"] = True
        window._show_plot_result(sample_table, result)
        page = window._plot_pages_for_table(sample_table)[-1]
        entry = page._plot_views[0]
        assert entry["selector"] is not None
        assert entry["figure"].axes[0].lines
        dialog.deleteLater()
    finally:
        window.close()


def test_graph_builder_scatter_supports_color(app, sample_table):
    dialog = PlotDialog(sample_table, default_kind="scatter")
    try:
        dialog.x_zone.set_column("x")
        dialog.y_zone.set_column("y")
        dialog.group_zone.set_column("group")
        assert dialog.compute().plots[0].params["group"] == "group"
    finally:
        dialog.deleteLater()


def test_box_dialog_maps_categorical_x_and_value_y(app, sample_table):
    dialog = PlotDialog(sample_table, default_kind="box")
    try:
        dialog.x_zone.set_column("group")
        dialog.y_zone.set_column("y")
        params = dialog.compute().plots[0].params
        assert params["x"] == "group"
        assert params["column"] == "y"
        assert "group" not in params
        figure = build_figure(dialog.compute().plots[0])
        labels = {label.get_text() for label in figure.axes[0].get_xticklabels()}
        assert {"A", "B", "C"} <= labels
    finally:
        dialog.deleteLater()


def test_box_dialog_replays_legacy_group_and_column_params(app, sample_table):
    dialog = PlotDialog(sample_table, default_kind="box")
    try:
        dialog.apply_params({"kind": "box", "column": "y", "group": "group"})
        assert dialog.x_zone.column() == "group"
        assert dialog.y_zone.column() == "y"
        params = dialog.compute().plots[0].params
        assert params["x"] == "group"
        assert params["column"] == "y"
    finally:
        dialog.deleteLater()


def test_plot_dialog_filters_hidden_roles_after_kind_switch(app, sample_table):
    dialog = PlotDialog(sample_table, default_kind="scatter3d")
    try:
        dialog.x_zone.set_column("x")
        dialog.y_zone.set_column("y")
        dialog.z_zone.set_column("z")
        dialog.kind_combo.setCurrentText("Histogram")
        assert "z" not in dialog._live_roles()
        result = dialog.compute()
        assert result.plots[0].params.get("column") == "x"
        assert "z" not in result.plots[0].params
    finally:
        dialog.deleteLater()


def test_bar_dialog_supports_secondary_axis_and_error_values(app, sample_table):
    dialog = PlotDialog(sample_table, default_kind="bar")
    try:
        dialog.x_zone.set_column("group")
        dialog.y_zone.set_column("y")
        dialog.y2_zone.set_column("z")
        dialog.error_zone.set_column("x")
        params = dialog.compute().plots[0].params
        assert params["y2"] == "z"
        assert params["error_column"] == "x"
        figure = build_figure(dialog.compute().plots[0])
        assert len(figure.axes) >= 2
        assert len(figure.axes[1].lines[0].get_xdata()) == 3
    finally:
        dialog.deleteLater()


def test_more_variable_roles_are_under_plot(app, sample_table):
    dialog = PlotDialog(sample_table, default_kind="scatter")
    try:
        assert dialog._tabs.count() == 1
        page = dialog._tabs.widget(0)
        assert page.isAncestorOf(dialog.z_zone)
        assert page.isAncestorOf(dialog.error_zone)
        dialog.show()
        app.processEvents()
        assert page.isAncestorOf(dialog._more_scroll)
        assert dialog._more_scroll.y() > dialog.canvas.y()
        assert dialog._more_scroll.width() > 500
    finally:
        dialog.deleteLater()


def test_edit_dialog_preserves_bar_error_column(app):
    frame = pl.DataFrame(
        {"group": ["A", "A", "B", "B"], "y": [1.0, 2.0, 3.0, 4.0], "error": [0.1, 0.2, 0.3, 0.4]}
    )
    dialog = PlotEditDialog(PlotSpec("bar", {"x": "group", "y": "y", "error": "error"}, data=frame))
    try:
        assert not dialog.error_column_combo.isHidden()
        assert dialog.error_column_combo.currentData() == "error"
        dialog.accept()
        _title, params = dialog.result
        assert params["error_column"] == "error"
        assert "error" not in params
    finally:
        dialog.deleteLater()


def test_edit_dialog_manages_kind_specific_controls(app):
    hist = pl.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    hist_dialog = PlotEditDialog(PlotSpec("histogram", {"column": "v"}, data=hist))
    try:
        assert not hist_dialog.distribution_combo.isHidden()
        hist_dialog.distribution_combo.setCurrentText("Normal")
        hist_dialog.accept()
        _title, params = hist_dialog.result
        assert params["scipy_distribution"] == "norm"
        assert len(params["fit_args"]) == 2
    finally:
        hist_dialog.deleteLater()

    corr = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 4.0, 5.0]})
    corr_dialog = PlotEditDialog(PlotSpec("correlation_heatmap", {"columns": ["a", "b"]}, data=corr))
    try:
        assert not corr_dialog.method_combo.isHidden()
        corr_dialog.method_combo.setCurrentText("spearman")
        corr_dialog.accept()
        assert corr_dialog.result[1]["method"] == "spearman"
    finally:
        corr_dialog.deleteLater()

    var = pl.DataFrame({"x": [1.0, 2.0, 3.0], "g": ["A", "A", "B"]})
    var_dialog = PlotEditDialog(PlotSpec("variability", {"x": ["g"], "y": "x"}, data=var))
    try:
        assert not var_dialog.variability_error_combo.isHidden()
        var_dialog.variability_error_combo.setCurrentText("95% CI")
        var_dialog.accept()
        assert var_dialog.result[1]["error"] == "ci"
    finally:
        var_dialog.deleteLater()


def test_scatter_plot_page_shows_brush_button(app, sample_table):
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        dialog = PlotDialog(sample_table, default_kind="scatter")
        dialog.x_zone.set_column("x")
        dialog.y_zone.set_column("y")
        window._show_plot_result(sample_table, dialog.compute())
        page = window._plot_pages_for_table(sample_table)[-1]
        entry = page._plot_views[0]
        assert entry["selector"] is not None
        assert not entry["brush_button"].isHidden()
    finally:
        window.close()


def test_legacy_spc_plot_params_still_include_paired_range_chart(app):
    frame = pl.DataFrame(
        {
            "Subgroup": [f"S{i // 3}" for i in range(12)],
            "Measure": [10, 11, 9, 10, 12, 10, 9, 10, 11, 11, 13, 10],
        }
    )
    table = DataTable(frame, "SPC")
    result = quality.spc_chart(frame, "Measure", "xbar_r", subgroup="Subgroup")
    result.source_table = table.name
    record = ReportRecord(
        title=result.title,
        html="",
        kind="control_chart",
        source_table=table.name,
        params={
            "plot_params": [
                {
                    "kind": "control_chart",
                    "title": "X-bar Chart (XBAR_R)",
                    "params": {},
                    "include_in_report": True,
                }
            ]
        },
    )
    window = MainWindow(Project())
    try:
        window._add_table(table)
        window._apply_recomputed_record(record, result)
        assert [plot.title for plot in result.plots] == ["X-bar Chart (XBAR_R)", "Range Chart"]
    finally:
        window.close()


def test_rebuild_plot_clears_stale_png_cache(app):
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})
    result = AnalysisResult(title="Scatter", analysis_type="plot", source_table="T")
    plot = PlotSpec("scatter", {"x": "x", "y": "y"}, data=frame, row_ids=[0, 1, 2])
    plot.png_cache = "stale"
    result.plots.append(plot)
    view = ReportView(result)
    try:
        view._rebuild_plot_view(plot)
        assert plot.png_cache != "stale"
        assert plot.png_cache and plot.png_cache.startswith("iVBOR")
    finally:
        view.deleteLater()
