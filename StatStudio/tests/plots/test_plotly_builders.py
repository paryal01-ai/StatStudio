from __future__ import annotations

import polars as pl
import pytest

pytest.importorskip("plotly")

from statstudio.plots.plotly_builders import build_plotly_figure
from statstudio.stats.results import AnalysisResult, PlotSpec


@pytest.mark.parametrize(
    ("kind", "params"),
    [
        ("scatter", {"x": "x", "y": "y", "group": "group"}),
        ("line", {"x": "x", "y": "y"}),
        ("bar", {"x": "group", "y": "y"}),
        ("histogram", {"column": "x"}),
        ("box", {"column": "y", "group": "group"}),
        ("violin", {"column": "y", "group": "group"}),
        ("strip", {"column": "y", "group": "group"}),
        ("bubble", {"x": "x", "y": "y", "size": "z", "group": "group"}),
        ("area", {"x": "x", "y": "y"}),
        ("heatmap", {"x": "group", "y": "flag", "z": "y"}),
        ("correlation_heatmap", {"columns": ["x", "y", "z"]}),
        ("scatter3d", {"x": "x", "y": "y", "z": "z"}),
    ],
)
def test_native_plotly_builders_produce_traces(sample_frame, kind, params):
    figure = build_plotly_figure(PlotSpec(kind, params, data=sample_frame))
    assert figure is not None
    assert len(figure.data) > 0


def test_histogram_interactive_html_uses_native_plotly(sample_frame):
    result = AnalysisResult(title="Histogram", analysis_type="plot")
    result.plots.append(PlotSpec("histogram", {"column": "x"}, data=sample_frame))
    html = result.to_html(interactive=True)
    assert "Plotly.newPlot" in html


def test_heatmap_interactive_html_is_not_blank(sample_frame):
    result = AnalysisResult(title="Heatmap", analysis_type="plot")
    result.plots.append(PlotSpec("heatmap", {"x": "group", "y": "flag", "z": "y"}, data=sample_frame))
    html = result.to_html(interactive=True)
    assert "Plotly.newPlot" in html
    assert '"type":"heatmap"' in html.replace(" ", "")


def test_box_plotly_shows_all_points_with_row_labels(sample_frame):
    first = 0
    spec = PlotSpec(
        "box",
        {"column": "y", "group": "group"},
        data=sample_frame,
        row_ids=list(range(sample_frame.height)),
        row_styles={first: {"label": "First row"}},
    )
    figure = build_plotly_figure(spec)
    traces = [trace for trace in figure.data if trace.type == "box"]
    assert traces
    assert all(trace.boxpoints == "all" for trace in traces)
    labels = {
        row[1]
        for trace in traces
        for row in (trace.customdata or [])
        if row is not None
    }
    assert "First row" in labels


def test_box_plotly_uses_x_category(sample_frame):
    figure = build_plotly_figure(PlotSpec("box", {"column": "y", "x": "group"}, data=sample_frame))
    names = {trace.name for trace in figure.data if trace.type == "box"}
    assert names == {"A", "B", "C"}


def test_bar_plotly_supports_secondary_axis_and_error_values(sample_frame):
    figure = build_plotly_figure(
        PlotSpec(
            "bar",
            {"x": "group", "y": "y", "y2": "z", "error_column": "x"},
            data=sample_frame,
        )
    )
    assert any(getattr(trace, "yaxis", None) == "y2" for trace in figure.data)
    assert any(trace.type == "bar" and trace.error_y.array is not None for trace in figure.data)


def test_scatter_hover_carries_row_labels(sample_frame):
    first = 0
    spec = PlotSpec(
        "scatter",
        {"x": "x", "y": "y"},
        data=sample_frame,
        row_ids=list(range(sample_frame.height)),
        row_styles={first: {"label": "First row"}},
    )
    figure = build_plotly_figure(spec)
    assert figure.data[0].customdata[0][1] == "First row"


def test_bubble_plotly_scales_sizes_and_uses_numeric_color(sample_frame):
    base = build_plotly_figure(
        PlotSpec("bubble", {"x": "x", "y": "y", "size": "z", "group": "x"}, data=sample_frame)
    )
    scaled = build_plotly_figure(
        PlotSpec(
            "bubble",
            {"x": "x", "y": "y", "size": "z", "group": "x", "bubble_scale": 2.0},
            data=sample_frame,
        )
    )
    import numpy as np

    np.testing.assert_allclose(
        np.asarray(scaled.data[0].marker.size, dtype=float),
        np.asarray(base.data[0].marker.size, dtype=float) * 2,
    )
    assert base.data[0].marker.showscale is True
    assert base.data[0].marker.colorbar.title.text == "x"


@pytest.mark.parametrize(
    ("show_points", "show_line", "expected"),
    [
        (True, True, "lines+markers"),
        (True, False, "markers"),
        (False, True, "lines"),
        (False, False, None),
    ],
)
def test_plotly_secondary_axis_supports_points_and_line(sample_frame, show_points, show_line, expected):
    figure = build_plotly_figure(
        PlotSpec(
            "scatter",
            {
                "x": "x",
                "y": "y",
                "y2": "z",
                "y2_show_points": show_points,
                "y2_show_line": show_line,
            },
            data=sample_frame,
        )
    )
    secondary = [trace for trace in figure.data if getattr(trace, "yaxis", None) == "y2"]
    if expected is None:
        assert not secondary
    else:
        assert secondary[0].mode == expected


@pytest.mark.parametrize(
    ("show_points", "show_line", "expected"),
    [
        (True, True, "lines+markers"),
        (True, False, "markers"),
        (False, True, "lines"),
        (False, False, None),
    ],
)
def test_plotly_primary_series_supports_points_and_line(
    sample_frame, show_points, show_line, expected
):
    figure = build_plotly_figure(
        PlotSpec(
            "scatter",
            {
                "x": "x",
                "y": "y",
                "y1_show_points": show_points,
                "y1_show_line": show_line,
            },
            data=sample_frame,
        )
    )
    primary = [trace for trace in figure.data if getattr(trace, "yaxis", None) != "y2"]
    if expected is None:
        assert not primary
    else:
        assert primary[0].mode == expected


def test_plotly_series_styles_and_axis_title_sizes(sample_frame):
    figure = build_plotly_figure(
        PlotSpec(
            "scatter",
            {
                "x": "x",
                "y": "y",
                "y2": "z",
                "y1_color": "#123456",
                "y1_line_width": 3.0,
                "y2_color": "#abcdef",
                "y2_line_width": 2.5,
                "y2_marker_size": 8,
                "x_label_size": 18,
                "y_label_size": 16,
            },
            data=sample_frame,
        )
    )
    assert figure.data[0].line.color == "#123456"
    assert figure.data[0].line.width == 3.0
    secondary = [trace for trace in figure.data if getattr(trace, "yaxis", None) == "y2"][0]
    assert secondary.line.color == "#abcdef"
    assert secondary.line.width == 2.5
    assert secondary.marker.size == 8
    assert figure.layout.xaxis.title.font.size == 18
    assert figure.layout.yaxis.title.font.size == 16


def test_plotly_tick_sizes_and_rotation(sample_frame):
    figure = build_plotly_figure(
        PlotSpec(
            "scatter",
            {"x": "x", "y": "y", "x_tick_size": 12, "y_tick_size": 10, "x_tick_rotation": 90},
            data=sample_frame,
        )
    )
    assert figure.layout.xaxis.tickfont.size == 12
    assert figure.layout.yaxis.tickfont.size == 10
    assert figure.layout.xaxis.tickangle == 90


def test_plotly_3d_tick_sizes(sample_frame):
    figure = build_plotly_figure(
        PlotSpec(
            "scatter3d",
            {"x": "x", "y": "y", "z": "z", "x_tick_size": 12, "y_tick_size": 10},
            data=sample_frame,
        )
    )
    assert figure.layout.scene.xaxis.tickfont.size == 12
    assert figure.layout.scene.yaxis.tickfont.size == 10


def test_plotly_area_respects_grouping(sample_frame):
    figure = build_plotly_figure(
        PlotSpec("area", {"x": "x", "y": "y", "group": "group"}, data=sample_frame)
    )
    names = {trace.name for trace in figure.data}
    assert names == {"A", "B", "C"}


def test_plotly_heatmap_coerces_numeric_strings(sample_frame):
    frame = sample_frame.with_columns(
        pl.col("y").round(2).cast(pl.String).alias("z_text")
    )
    figure = build_plotly_figure(
        PlotSpec("heatmap", {"x": "group", "y": "flag", "z": "z_text"}, data=frame)
    )
    assert figure.data[0].z is not None


def test_plotly_correlation_heatmap_uses_precomputed_matrix(sample_frame):
    matrix = {"Variable": ["a", "b"], "a": [1.0, 0.5], "b": [0.5, 1.0]}
    figure = build_plotly_figure(
        PlotSpec("correlation_heatmap", {"matrix": matrix}, data=sample_frame)
    )
    trace = figure.data[0]
    assert list(trace.x) == ["a", "b"]
    assert list(trace.y) == ["a", "b"]


def test_plotly_strip_has_group_tick_labels(sample_frame):
    figure = build_plotly_figure(
        PlotSpec("strip", {"column": "y", "group": "group"}, data=sample_frame)
    )
    assert list(figure.layout.xaxis.ticktext) == ["A", "B", "C"]
