from __future__ import annotations

import pandas as pd

from statstudio.plots.registry import build_figure
from statstudio.stats.results import PlotSpec


def test_sixpack_and_profiler_plots(sample_frame):
    spec = PlotSpec("sixpack", {"column": "x", "lsl": 0, "usl": 20, "target": 10}, data=sample_frame)
    assert len(build_figure(spec).axes) == 6
    profiler = pd.DataFrame({"Factor": ["A"] * 5, "Level": [0, 1, 2, 3, 4], "Predicted": [1, 2, 3, 2, 1]})
    figure = build_figure(PlotSpec("profiler", {"factor": "Factor", "level": "Level", "predicted": "Predicted"}, data=profiler))
    assert figure.axes


def test_scatter_shape_and_annotations(sample_frame):
    figure = build_figure(
        PlotSpec(
            "scatter",
            {"x": "x", "y": "y", "group": "group", "shape": "flag", "annotations": [{"x": 10, "y": 20, "text": "note"}]},
            data=sample_frame,
        )
    )
    assert figure.axes[0].texts
