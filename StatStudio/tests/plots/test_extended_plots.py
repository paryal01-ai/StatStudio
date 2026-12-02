from __future__ import annotations

import numpy as np
import polars as pl

from statstudio.plots.registry import build_figure
from statstudio.stats import survival
from statstudio.stats.results import PlotSpec


def test_extended_plot_builders(sample_frame):
    importance = pl.DataFrame({"Variable": ["x", "y", "z"], "Importance": [0.5, 0.3, 0.2]})
    specs = [
        PlotSpec("density", {"column": "x", "group": "group"}, data=sample_frame),
        PlotSpec("importance", {"variable": "Variable", "importance": "Importance"}, data=importance),
        PlotSpec("confusion", {"labels": ["A", "B"], "matrix": [[5, 1], [2, 7]]}),
        PlotSpec("model_comparison", {"model": "Model", "score": "Score"}, data=pl.DataFrame({"Model": ["a", "b"], "Score": [0.8, 0.9]})),
        PlotSpec("interaction_grouped", {"x": "group", "y": "x", "group": "flag"}, data=sample_frame),
        PlotSpec("weibull_plot", {"time": [1, 2, 3, 4, 5], "censored": [False, False, True, False, False], "shape": 1.5, "scale": 3.0}),
        PlotSpec(
            "components_of_variation",
            {"category": "Component", "value": "Contribution %"},
            data=pl.DataFrame({"Component": ["A", "B", "Error"], "Contribution %": [50.0, 30.0, 20.0]}),
        ),
    ]
    for spec in specs:
        assert build_figure(spec).axes


def test_weibull_result_plot(sample_frame):
    result = survival.weibull_aft(sample_frame, "time", "event")
    for plot in result.plots:
        assert build_figure(plot).axes


def test_violin_strip_and_diagnostics(sample_frame):
    for kind in ["violin", "strip"]:
        assert build_figure(PlotSpec(kind, {"column": "x", "group": "group"}, data=sample_frame)).axes
    frame = pl.DataFrame(
        {
            "Fitted": [1.0, 2.0, 3.0],
            "Residual": [0.1, -0.2, 0.05],
            "Observation": [1, 2, 3],
            "StdResidual": [0.2, -0.4, 0.1],
            "Leverage": [0.2, 0.3, 0.5],
            "Cooks": [0.01, 0.02, 0.5],
            "SqrtAbsStdResidual": [0.45, 0.63, 0.32],
        }
    )
    from statstudio.plots.registry import build_figure as build

    for kind in ["residual_order", "scale_location", "leverage", "cooks_distance"]:
        assert build(PlotSpec(kind, {}, data=frame)).axes


def test_normal_overlay_scales_with_bins():
    import numpy as np
    import polars as pl

    frame = pl.DataFrame({"x": np.arange(1, 21)})
    peaks = []
    for bins in (5, 30):
        figure = build_figure(PlotSpec("histogram", {"column": "x", "bins": bins, "normal_overlay": True}, data=frame))
        peaks.append(float(figure.axes[0].get_lines()[-1].get_ydata().max()))
    assert peaks[0] > peaks[1] * 3


def test_strip_labels_include_missing():
    frame = pl.DataFrame({"y": [1, 2, 3, 4], "g": ["b", "a", "b", None]})
    figure = build_figure(PlotSpec("strip", {"column": "y", "group": "g"}, data=frame))
    labels = [label.get_text() for label in figure.axes[0].get_xticklabels()]
    assert labels == ["a", "b", "Missing"]


def test_control_chart_limits_align_with_observations():
    frame = pl.DataFrame({"Observation": [1, 2, 3], "Value": [1, 2, 3], "Center": [2, 2, 2], "UCL": [3, 3, 3], "LCL": [1, 1, 1]})
    figure = build_figure(PlotSpec("control_chart", {"x": "Observation", "value": "Value", "center": "Center", "ucl": "UCL", "lcl": "LCL"}, data=frame))
    assert figure.axes[0].get_lines()[0].get_xdata().tolist() == [1.0, 2.0, 3.0]


def test_control_chart_nests_x_columns_and_draws_spec_limits():
    frame = pl.DataFrame(
        {
            "Observation": [1, 2, 3, 4],
            "Value": [1.0, 3.0, 2.0, 4.0],
            "Center": [2.5, 2.5, 2.5, 2.5],
            "UCL": [5.0, 5.0, 5.0, 5.0],
            "LCL": [0.0, 0.0, 0.0, 0.0],
            "Run Date": pl.Series(
                ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"]
            ).str.to_datetime(),
            "Run": [1, 2, 1, 2],
        }
    )
    spec = PlotSpec(
        "control_chart",
        {
            "x": "Observation",
            "value": "Value",
            "center": "Center",
            "ucl": "UCL",
            "lcl": "LCL",
            "x_columns": ["Run Date", "Run"],
            "x_title": "Run Date / Run",
            "lsl": 0.5,
            "usl": 4.5,
        },
        data=frame,
    )
    axis = build_figure(spec).axes[0]
    assert [label.get_text() for label in axis.get_xticklabels()] == [
        "2026-01-01 / 1",
        "2026-01-01 / 2",
        "2026-01-02 / 1",
        "2026-01-02 / 2",
    ]
    assert axis.get_xlabel() == "Run Date / Run"
    limits = sorted(
        (line for line in axis.get_lines() if line.get_color() == "#2563eb"),
        key=lambda line: line.get_ydata()[0],
    )
    assert len(limits) == 2
    lsl_line, usl_line = limits
    assert list(lsl_line.get_ydata()) == [0.5, 0.5]
    assert list(usl_line.get_ydata()) == [4.5, 4.5]
    assert lsl_line.get_ydata()[0] < usl_line.get_ydata()[0]
    assert lsl_line.get_color() == "#2563eb"
    assert usl_line.get_color() == "#2563eb"
    assert lsl_line.get_linestyle() == "-"
    assert usl_line.get_linestyle() == "-"
    annotations = {text.get_text() for text in axis.texts}
    assert {"LSL 0.5", "USL 4.5"} <= annotations
    assert axis.get_legend() is None
    ucl_line = next(line for line in axis.get_lines() if list(line.get_ydata()) == [5.0, 5.0])
    lcl_line = next(line for line in axis.get_lines() if list(line.get_ydata()) == [0.0, 0.0])
    assert ucl_line.get_color() == "#dc2626"
    assert lcl_line.get_color() == "#dc2626"
    assert ucl_line.get_linestyle() == "-"
    assert lcl_line.get_linestyle() == "-"


def test_control_chart_uses_a_single_x_column_for_positions():
    frame = pl.DataFrame(
        {
            "Value": [1.0, 2.0, 1.5],
            "Center": [1.5, 1.5, 1.5],
            "UCL": [3.0, 3.0, 3.0],
            "LCL": [0.0, 0.0, 0.0],
            "Run": [10, 20, 30],
        }
    )
    spec = PlotSpec(
        "control_chart",
        {"value": "Value", "center": "Center", "ucl": "UCL", "lcl": "LCL", "x": "Value", "x_columns": ["Run"]},
        data=frame,
    )
    axis = build_figure(spec).axes[0]
    assert axis.get_xlabel() == "Run"
    assert axis.get_lines()[0].get_xdata().tolist() == [10.0, 20.0, 30.0]


def test_pareto_sorts_and_computes_cumulative():
    frame = pl.DataFrame({"cat": ["a", "b", "c"], "n": [2, 5, 3]})
    figure = build_figure(PlotSpec("pareto", {"category": "cat", "count": "n"}, data=frame))
    heights = [patch.get_height() for patch in figure.axes[0].patches]
    assert heights == [5, 3, 2]
    assert figure.axes[1].get_lines()[0].get_ydata().tolist() == [50.0, 80.0, 100.0]


def test_mosaic_widths_reflect_column_totals():
    frame = pl.DataFrame({"row": ["a", "a", "b", "b", "b"], "col": ["x", "x", "y", "y", "y"]})
    figure = build_figure(PlotSpec("mosaic", {"row": "row", "column": "col"}, data=frame))
    widths = [patch.get_width() for patch in figure.axes[0].patches]
    assert np.isclose(widths[0], 0.4)
    assert np.isclose(widths[-1], 0.6)


def test_variability_chart_renders_points_means_and_error_bars(sample_frame):
    spec = PlotSpec(
        "variability",
        {"x": "group", "y": "x", "group": "flag", "error": "sd"},
        title="Variability",
        data=sample_frame,
    )
    figure = build_figure(spec)
    ax = figure.axes[0]
    assert ax.get_title() == "Variability"
    assert ax.get_xlabel() == "group"
    assert ax.get_ylabel() == "x"
    assert len(ax.collections) > 0
    assert len(ax.lines) > 0


def test_variability_chart_supports_error_modes_and_missing_groups(sample_frame):
    data = sample_frame.with_columns(
        pl.when(pl.int_range(pl.len()) < 3)
        .then(None)
        .otherwise(pl.col("group"))
        .alias("group")
    )
    for mode in ("sd", "se", "ci", "range", "none"):
        figure = build_figure(PlotSpec("variability", {"x": "group", "y": "x", "group": "flag", "error": mode}, data=data))
        assert figure.axes[0].get_title()


def test_three_d_scatter_renders_grouped_axes(sample_frame):
    spec = PlotSpec(
        "scatter3d",
        {"x": "x", "y": "y", "z": "z", "group": "group", "size": "x"},
        title="3D Scatter",
        data=sample_frame,
    )
    figure = build_figure(spec)
    ax = figure.axes[0]
    assert ax.name == "3d"
    assert ax.get_title() == "3D Scatter"
    assert ax.get_xlabel() == "x"
    assert ax.get_ylabel() == "y"
    assert ax.get_zlabel() == "z"
    assert len(ax.collections) == sample_frame["group"].n_unique()


def test_three_d_scatter_handles_empty_and_unassigned_data(sample_frame):
    empty = build_figure(PlotSpec("scatter3d", {"x": "x", "y": "y", "z": "z"}, data=sample_frame.head(0)))
    assert empty.axes[0].name == "3d"
    unassigned = build_figure(PlotSpec("scatter3d", {"x": "x"}, data=sample_frame))
    assert unassigned.axes[0].name == "3d"


def test_generic_contour_and_surface_plots_render_grids():
    xs = [1, 2, 3, 1, 2, 3, 1, 2, 3]
    ys = [1, 1, 1, 2, 2, 2, 3, 3, 3]
    zs = [value * 2 for value in xs]
    data = pl.DataFrame({"x": xs, "y": ys, "z": zs})
    contour = build_figure(PlotSpec("contour", {"x": "x", "y": "y", "z": "z"}, data=data))
    assert len(contour.axes) >= 2
    surface = build_figure(PlotSpec("surface", {"x": "x", "y": "y", "z": "z"}, data=data))
    assert surface.axes[0].name == "3d"


def test_bubble_area_dot_pie_parallel_and_heatmap_plots(sample_frame):
    specs = [
        PlotSpec("bubble", {"x": "x", "y": "y", "size": "z", "group": "group"}, data=sample_frame),
        PlotSpec("area", {"x": "x", "y": "y", "group": "group"}, data=sample_frame),
        PlotSpec("dotplot", {"x": "group", "y": "x", "group": "flag"}, data=sample_frame),
        PlotSpec("pie", {"category": "group"}, data=sample_frame),
        PlotSpec("parallel_coordinates", {"columns": ["x", "y", "z"], "group": "group"}, data=sample_frame),
        PlotSpec("heatmap", {"x": "group", "y": "flag", "z": "x"}, data=sample_frame),
    ]
    for spec in specs:
        figure = build_figure(spec)
        ax = figure.axes[0]
        assert ax is not None
        if spec.kind == "pie":
            assert len(ax.patches) > 0
        elif spec.kind == "heatmap":
            assert len(figure.axes) >= 2
        else:
            assert len(ax.lines) > 0 or len(ax.collections) > 0
    pie = build_figure(PlotSpec("pie", {"category": "group", "count": "x"}, data=sample_frame))
    assert len(pie.axes[0].patches) > 0


def test_three_d_line_plot_renders_grouped_trajectories(sample_frame):
    figure = build_figure(PlotSpec("line3d", {"x": "x", "y": "y", "z": "z", "group": "group"}, data=sample_frame))
    ax = figure.axes[0]
    assert ax.name == "3d"
    assert len(ax.lines) == sample_frame["group"].n_unique()


def test_generic_contour_and_surface_handle_scattered_data(sample_frame):
    contour = build_figure(PlotSpec("contour", {"x": "x", "y": "y", "z": "z"}, data=sample_frame))
    assert contour.axes[0].collections
    surface = build_figure(PlotSpec("surface", {"x": "x", "y": "y", "z": "z"}, data=sample_frame))
    assert surface.axes[0].name == "3d"


def test_variability_chart_nests_multiple_x_columns(sample_frame):
    spec = PlotSpec(
        "variability",
        {"x": ["group", "flag"], "y": "x", "group": "subgroup", "error": "sd"},
        title="Nested variability",
        data=sample_frame,
    )
    figure = build_figure(spec)
    axis = figure.axes[0]
    labels = [label.get_text() for label in axis.get_xticklabels()]
    expected = sample_frame[["group", "flag"]].unique()
    assert axis.get_xlabel() == "group / flag"
    assert len(labels) == expected.height
    assert all(" / " in label for label in labels)
    assert all(label.get_rotation() == 90 for label in axis.get_xticklabels())
