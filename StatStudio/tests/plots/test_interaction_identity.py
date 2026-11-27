from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba

from statstudio.plots.registry import build_figure
from statstudio.stats.results import PlotSpec


def test_scatter_attaches_custom_row_ids():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]}, index=[10, 11, 12])
    spec = PlotSpec("scatter", {"x": "x", "y": "y"}, data=frame, row_ids=[10, 11, 12])
    figure = build_figure(spec)
    collection = figure.axes[0].collections[0]
    assert list(collection._statstudio_row_ids) == [10, 11, 12]


def test_grouped_scatter_ids_cover_every_point():
    frame = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0], "y": [4.0, 5.0, 6.0, 7.0], "g": ["a", "a", "b", "b"]},
        index=[5, 6, 7, 8],
    )
    spec = PlotSpec("scatter", {"x": "x", "y": "y", "group": "g"}, data=frame)
    figure = build_figure(spec)
    ids: list = []
    for collection in figure.axes[0].collections:
        ids.extend(collection._statstudio_row_ids)
    assert sorted(ids) == [5, 6, 7, 8]


def test_bubble_preserves_row_ids_after_missing_value_drop():
    frame = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0], "y": [4.0, 5.0, np.nan, 7.0], "g": ["a", "a", "b", "b"]},
        index=[5, 6, 7, 8],
    )
    spec = PlotSpec("bubble", {"x": "x", "y": "y", "group": "g"}, data=frame)
    figure = build_figure(spec)
    ids: list = []
    for collection in figure.axes[0].collections:
        ids.extend(collection._statstudio_row_ids)
    assert sorted(ids) == [5, 6, 8]


def test_row_styles_override_point_color():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})
    spec = PlotSpec(
        "scatter",
        {"x": "x", "y": "y"},
        data=frame,
        row_ids=[0, 1, 2],
        row_styles={1: {"color": "#ff0000"}},
    )
    figure = build_figure(spec)
    colors = np.asarray(figure.axes[0].collections[0].get_facecolor())
    assert np.allclose(colors[1][:3], to_rgba("#ff0000")[:3])
    assert not np.allclose(colors[0][:3], to_rgba("#ff0000")[:3])
