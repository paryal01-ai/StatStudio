from __future__ import annotations

import numpy as np
import pandas as pd

from statstudio.plots.plotly_builders import build_plotly_figure
from statstudio.plots.registry import build_figure
from statstudio.stats.results import PlotSpec


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [10.0, 12.0, 14.0, 16.0, 18.0],
            "y": [100.0, 105.0, 103.0, 108.0, 110.0],
            "z": [1.0, 2.0, 3.0, 4.0, 5.0],
            "group": ["a", "a", "b", "b", "b"],
        }
    )


def test_scatter_limits_follow_data():
    figure = build_figure(PlotSpec("scatter", {"x": "x", "y": "y"}, data=_frame()))
    lower, upper = figure.axes[0].get_ylim()
    assert lower > 0
    assert lower < 100.0 < upper


def test_bar_limits_do_not_force_zero():
    figure = build_figure(PlotSpec("bar", {"x": "group", "y": "y"}, data=_frame()))
    lower, _upper = figure.axes[0].get_ylim()
    assert lower > 0


def test_histogram_limits_follow_counts():
    values = np.repeat(np.arange(5, dtype=float), 5)
    frame = pd.DataFrame({"v": values})
    figure = build_figure(PlotSpec("histogram", {"column": "v", "bins": 4}, data=frame))
    lower, _upper = figure.axes[0].get_ylim()
    assert lower > 0


def test_user_axis_limits_override_auto_limits():
    figure = build_figure(
        PlotSpec("scatter", {"x": "x", "y": "y", "y_min": 101, "y_max": 104}, data=_frame())
    )
    assert figure.axes[0].get_ylim() == (101.0, 104.0)


def test_partial_user_limit_keeps_auto_upper_bound():
    figure = build_figure(PlotSpec("scatter", {"x": "x", "y": "y", "y_min": 101}, data=_frame()))
    lower, upper = figure.axes[0].get_ylim()
    assert lower == 101.0
    assert upper > 104.0


def test_user_log_scale():
    figure = build_figure(PlotSpec("scatter", {"x": "x", "y": "y", "y_scale": "log"}, data=_frame()))
    assert figure.axes[0].get_yscale() == "log"


def test_plotly_scatter3d_uses_real_column_names():
    figure = build_plotly_figure(PlotSpec("scatter3d", {"x": "x", "y": "y", "z": "z"}, data=_frame()))
    assert figure.layout.scene.xaxis.title.text == "x"
    assert figure.layout.scene.yaxis.title.text == "y"
    assert figure.layout.scene.zaxis.title.text == "z"


def test_plotly_scatter3d_respects_axis_titles():
    figure = build_plotly_figure(
        PlotSpec(
            "scatter3d",
            {"x": "x", "y": "y", "z": "z", "x_label": "Height", "y_label": "Weight", "z_label": "Age"},
            data=_frame(),
        )
    )
    assert figure.layout.scene.xaxis.title.text == "Height"
    assert figure.layout.scene.yaxis.title.text == "Weight"
    assert figure.layout.scene.zaxis.title.text == "Age"


def test_plotly_ranges_follow_data():
    figure = build_plotly_figure(PlotSpec("scatter", {"x": "x", "y": "y"}, data=_frame()))
    assert figure.layout.xaxis.range is not None
    assert figure.layout.yaxis.range is not None
    assert figure.layout.yaxis.range[0] > 0
