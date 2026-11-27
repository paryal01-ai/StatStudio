from __future__ import annotations


from statstudio.plots.registry import BUILDERS, build_figure
from statstudio.stats import descriptive, hypothesis, regression
from statstudio.stats.results import PlotSpec


def test_plot_builders(sample_frame):
    specs = [
        PlotSpec("histogram", {"column": "x"}, data=sample_frame),
        PlotSpec("box", {"column": "x", "group": "group"}, data=sample_frame),
        PlotSpec("scatter", {"x": "x", "y": "y", "group": "group"}, data=sample_frame),
        PlotSpec("line", {"x": "x", "y": "y"}, data=sample_frame.sort_values("x")),
        PlotSpec("correlation_heatmap", {"columns": ["x", "y", "z"]}, data=sample_frame),
        PlotSpec("pairplot", {"columns": ["x", "y", "z"]}, data=sample_frame),
        PlotSpec("mosaic", {"row": "group", "column": "flag"}, data=sample_frame),
    ]
    for spec in specs:
        figure = build_figure(spec)
        assert figure.axes


def test_box_accepts_categorical_x(sample_frame):
    figure = build_figure(PlotSpec("box", {"column": "y", "x": "group"}, data=sample_frame))
    labels = {label.get_text() for label in figure.axes[0].get_xticklabels()}
    assert {"A", "B", "C"} <= labels


def test_bar_secondary_axis_aligns_with_categories(sample_frame):
    figure = build_figure(
        PlotSpec(
            "bar",
            {"x": "group", "y": "y", "y2": "z", "error_column": "x"},
            data=sample_frame,
        )
    )
    assert len(figure.axes) >= 2
    assert len(figure.axes[1].lines[0].get_xdata()) == 3


def test_analysis_plots(sample_frame):
    for result in [
        descriptive.describe(sample_frame, ["x", "y"], "group"),
        hypothesis.anova_oneway(sample_frame, "x", "group"),
        regression.linear_regression(sample_frame, "y", ["x", "z"]),
    ]:
        for plot in result.plots:
            assert build_figure(plot).axes


def test_registry_has_core_plots():
    for kind in ["histogram", "scatter", "box", "line", "bar", "doe_contour", "survival", "qq"]:
        assert kind in BUILDERS
