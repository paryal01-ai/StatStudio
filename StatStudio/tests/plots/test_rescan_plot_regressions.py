from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

from statstudio.plots.registry import build_figure
from statstudio.stats.results import PlotSpec


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    return pd.DataFrame(
        {
            "x": rng.normal(size=40),
            "y": rng.normal(size=40),
            "group": np.repeat(["a", "b"], 20),
            "shape": np.tile(["p", "q"], 20),
            "error": rng.uniform(0.1, 0.5, 40),
        }
    )


def test_density_constant_values_falls_back_without_error():
    frame = pd.DataFrame({"x": [5.0] * 10, "group": ["a"] * 5 + ["b"] * 5})
    assert build_figure(PlotSpec("density", {"column": "x", "group": "group"}, data=frame)) is not None
    assert build_figure(PlotSpec("density", {"column": "x"}, data=frame)) is not None


def test_doe_contour_rejects_non_numeric_factors():
    frame = pd.DataFrame(
        {"x": ["Low", "High", "Low", "High"], "y": ["Low", "Low", "High", "High"], "z": [1, 2, 3, 4]}
    )
    with pytest.raises(ValueError):
        build_figure(PlotSpec("doe_contour", {"x": "x", "y": "y", "z": "z"}, data=frame))


def test_doe_contour_renders_numeric_grid():
    frame = pd.DataFrame({"x": [1, 1, 2, 2], "y": [1, 2, 1, 2], "z": [1.0, 2.0, 3.0, 4.0]})
    assert build_figure(PlotSpec("doe_contour", {"x": "x", "y": "y", "z": "z"}, data=frame)) is not None


def test_bubble_uses_shape_role_in_legend():
    frame = _frame()
    figure = build_figure(
        PlotSpec("bubble", {"x": "x", "y": "y", "group": "group", "shape": "shape"}, data=frame)
    )
    assert figure.axes[0].get_legend() is not None


def test_bubble_scale_changes_sizes_and_numeric_color_adds_colorbar():
    frame = pd.DataFrame(
        {
            "x": np.arange(20, dtype=float),
            "y": np.arange(20, dtype=float),
            "size": np.arange(1, 21, dtype=float),
            "color": np.linspace(0, 1, 20),
        }
    )
    base = build_figure(
        PlotSpec("bubble", {"x": "x", "y": "y", "size": "size", "group": "color"}, data=frame)
    )
    scaled = build_figure(
        PlotSpec(
            "bubble",
            {"x": "x", "y": "y", "size": "size", "group": "color", "bubble_scale": 2.0},
            data=frame,
        )
    )
    base_sizes = base.axes[0].collections[0].get_sizes()
    scaled_sizes = scaled.axes[0].collections[0].get_sizes()
    np.testing.assert_allclose(scaled_sizes, base_sizes * 2)
    assert len(base.axes) >= 2
    assert base.axes[1].get_ylabel() == "color"


@pytest.mark.parametrize(
    ("show_points", "show_line"),
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_scatter_secondary_axis_supports_points_and_line(show_points, show_line):
    frame = pd.DataFrame({"x": np.arange(6), "y": np.arange(6), "y2": np.arange(6) * 10})
    figure = build_figure(
        PlotSpec(
            "scatter",
            {
                "x": "x",
                "y": "y",
                "y2": "y2",
                "y2_show_points": show_points,
                "y2_show_line": show_line,
            },
            data=frame,
        )
    )
    secondary = figure.axes[1]
    if not show_points and not show_line:
        assert not secondary.get_visible()
        return
    line = secondary.lines[0]
    assert (line.get_marker() == "o") is show_points
    assert (str(line.get_linestyle()).lower() != "none") is show_line


@pytest.mark.parametrize(
    ("show_points", "show_line"),
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_line_primary_series_supports_points_and_line(show_points, show_line):
    frame = pd.DataFrame({"x": np.arange(6), "y": np.arange(6) ** 2})
    figure = build_figure(
        PlotSpec(
            "line",
            {
                "x": "x",
                "y": "y",
                "y1_show_points": show_points,
                "y1_show_line": show_line,
            },
            data=frame,
        )
    )
    if not show_points and not show_line:
        assert not figure.axes[0].lines
        return
    line = figure.axes[0].lines[0]
    assert (line.get_marker() == "o") is show_points
    assert (str(line.get_linestyle()).lower() != "none") is show_line


def test_scatter_y1_line_keeps_brushable_collection_and_custom_color():
    frame = pd.DataFrame(
        {"x": np.arange(6), "y": np.arange(6) ** 2, "group": ["A", "A", "B", "B", "C", "C"]}
    )
    figure = build_figure(
        PlotSpec(
            "scatter",
            {
                "x": "x",
                "y": "y",
                "group": "group",
                "y1_show_line": True,
                "y1_color": "#123456",
            },
            data=frame,
            row_ids=list(frame.index),
        )
    )
    collections = [
        collection
        for collection in figure.axes[0].collections
        if getattr(collection, "_statstudio_row_ids", None)
    ]
    assert collections
    assert sum(len(collection.get_offsets()) for collection in collections) == len(frame)
    expected = to_rgba("#123456")[:3]
    for collection in collections:
        assert all(np.allclose(rgba[:3], expected) for rgba in collection.get_facecolor())
    assert figure.axes[0].lines
    assert all(line.get_color() == "#123456" for line in figure.axes[0].lines)


def test_y2_styles_are_applied():
    frame = pd.DataFrame({"x": np.arange(4), "y": np.arange(4), "y2": np.arange(4) * 2})
    figure = build_figure(
        PlotSpec(
            "scatter",
            {
                "x": "x",
                "y": "y",
                "y2": "y2",
                "y2_color": "#abcdef",
                "y2_line_width": 3.0,
                "y2_marker_size": 7,
            },
            data=frame,
        )
    )
    line = figure.axes[1].lines[0]
    assert line.get_color() == "#abcdef"
    assert line.get_linewidth() == 3.0
    assert line.get_markersize() == 7


def test_axis_title_sizes_apply_to_primary_and_secondary():
    frame = pd.DataFrame({"x": np.arange(4), "y": np.arange(4), "y2": np.arange(4) * 2})
    figure = build_figure(
        PlotSpec(
            "scatter",
            {
                "x": "x",
                "y": "y",
                "y2": "y2",
                "x_label_size": 18,
                "y_label_size": 15,
            },
            data=frame,
        )
    )
    assert figure.axes[0].xaxis.label.get_fontsize() == 18
    assert figure.axes[0].yaxis.label.get_fontsize() == 15
    assert figure.axes[1].yaxis.label.get_fontsize() == 15


def test_tick_label_sizes_and_rotation_apply_to_all_axes():
    frame = pd.DataFrame({"x": np.arange(4), "y": np.arange(4), "y2": np.arange(4) * 2})
    figure = build_figure(
        PlotSpec(
            "scatter",
            {
                "x": "x",
                "y": "y",
                "y2": "y2",
                "x_tick_size": 13,
                "y_tick_size": 11,
                "x_tick_rotation": 90,
            },
            data=frame,
        )
    )
    for label in figure.axes[0].get_xticklabels():
        assert label.get_fontsize() == 13
        assert label.get_rotation() == 90
        assert label.get_horizontalalignment() == "center"
    for axis in figure.axes:
        assert all(label.get_fontsize() == 11 for label in axis.get_yticklabels())


def test_explicit_zero_tick_rotation_overrides_plot_default():
    frame = pd.DataFrame({"y": np.arange(6), "group": ["a", "b"] * 3})
    default = build_figure(PlotSpec("box", {"column": "y", "group": "group"}, data=frame))
    assert all(label.get_rotation() == 45 for label in default.axes[0].get_xticklabels())
    override = build_figure(
        PlotSpec("box", {"column": "y", "group": "group", "x_tick_rotation": 0}, data=frame)
    )
    assert all(label.get_rotation() == 0 for label in override.axes[0].get_xticklabels())


def test_bar_with_error_column_and_outside_legend_renders():
    frame = _frame()
    figure = build_figure(
        PlotSpec(
            "bar",
            {"x": "group", "y": "y", "group": "shape", "error": "error", "legend_position": "Outside right"},
            data=frame,
        )
    )
    assert figure.axes[0].get_legend() is not None


def test_secondary_axis_label_is_not_overwritten():
    frame = pd.DataFrame({"x": np.arange(6), "y": np.arange(6), "y2": np.arange(6) * 10})
    figure = build_figure(
        PlotSpec("line", {"x": "x", "y": "y", "y2": "y2", "y_label": "Primary"}, data=frame)
    )
    assert figure.axes[0].get_ylabel() == "Primary"
    assert figure.axes[1].get_ylabel() == "y2"


def test_weibull_zero_scale_skips_fit_line():
    figure = build_figure(
        PlotSpec(
            "weibull_plot",
            {"time": [1, 2, 3, 4], "censored": [0, 0, 1, 0], "shape": 1.0, "scale": 0.0},
        )
    )
    assert figure is not None


def test_acf_pacf_plot_without_values_is_graceful():
    assert build_figure(PlotSpec("acf_pacf", {})) is not None


def test_bayes_forest_missing_columns_is_graceful():
    assert build_figure(PlotSpec("bayes_forest", {}, data=pd.DataFrame({"Term": ["a"]}))) is not None

def _gapped_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "x": np.arange(6, dtype=float),
            "y": np.arange(6, dtype=float) * 10,
            "level": ["a", "b", "a", "b", "a", "b"],
            "group": ["g1", "g2", "g1", "g2", "g1", "g2"],
            "z": np.arange(6, dtype=float) * 100,
        },
        index=[0, 2, 5, 7, 8, 9],
    )
    return frame


def test_area_keeps_rows_with_non_contiguous_index():
    frame = _gapped_frame()
    figure = build_figure(PlotSpec("area", {"x": "x", "y": "y"}, data=frame))
    line = figure.axes[0].lines[0]
    np.testing.assert_allclose(line.get_xdata(), frame["x"].to_numpy())
    np.testing.assert_allclose(line.get_ydata(), frame["y"].to_numpy())


def test_dotplot_keeps_rows_with_non_contiguous_index():
    frame = _gapped_frame()
    figure = build_figure(PlotSpec("dotplot", {"x": "level", "y": "y"}, data=frame))
    offsets = figure.axes[0].collections[0].get_offsets()
    assert len(offsets) == len(frame)


def test_scatter3d_group_alignment_with_non_contiguous_index():
    frame = _gapped_frame()
    figure = build_figure(
        PlotSpec("scatter3d", {"x": "x", "y": "y", "z": "z", "group": "group"}, data=frame)
    )
    total = 0
    for collection in figure.axes[0].collections:
        label = collection.get_label()
        x_values = np.asarray(collection._offsets3d[0])
        expected = frame.loc[frame["group"] == label, "x"].to_numpy()
        np.testing.assert_allclose(np.sort(x_values), np.sort(expected))
        total += len(x_values)
    assert total == len(frame)


def test_line3d_group_alignment_with_non_contiguous_index():
    frame = _gapped_frame()
    figure = build_figure(
        PlotSpec("line3d", {"x": "x", "y": "y", "z": "z", "group": "group"}, data=frame)
    )
    total = 0
    for line in figure.axes[0].lines:
        label = line.get_label()
        x_values, _, _ = line.get_data_3d()
        expected = frame.loc[frame["group"] == label, "x"].to_numpy()
        np.testing.assert_allclose(np.sort(x_values), np.sort(expected))
        total += len(x_values)
    assert total == len(frame)
