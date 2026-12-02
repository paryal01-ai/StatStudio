from __future__ import annotations

import numpy as np
import polars as pl

from statstudio.plots.registry import BUILDERS, build_figure
from statstudio.stats.results import PlotSpec


def test_bayesian_plot_builders():
    trace = pl.DataFrame(
        {
            "Parameter": ["Mean"] * 40,
            "Chain": [0] * 20 + [1] * 20,
            "Draw": list(range(20)) * 2,
            "Value": np.r_[np.linspace(0, 1, 20), np.linspace(1, 0, 20)],
        }
    )
    forest = pl.DataFrame({"Term": ["A", "B"], "Mean": [1.0, 2.0], "HDI Low": [0.5, 1.2], "HDI High": [1.5, 2.8]})
    caterpillar = pl.DataFrame(
        {"Group": ["A", "B", "C"], "Mean": [2.0, 1.0, 3.0], "HDI Low": [1.5, 0.4, 2.4], "HDI High": [2.6, 1.5, 3.7]}
    )
    ppc = pl.DataFrame(
        {
            "Index": [1, 2, 3, 4],
            "Observed": [1.0, 2.0, 2.5, 3.0],
            "Predicted": [1.1, 1.9, 2.6, 3.1],
            "Lower": [0.5, 1.4, 2.0, 2.6],
            "Upper": [1.6, 2.4, 3.2, 3.6],
        }
    )
    specs = [
        PlotSpec("bayes_trace", {"parameters": ["Mean"]}, data=trace),
        PlotSpec("bayes_posterior", {"parameters": ["Mean"]}, data=trace),
        PlotSpec("bayes_forest", {}, data=forest),
        PlotSpec("bayes_caterpillar", {"reference": 2.0}, data=caterpillar),
        PlotSpec("bayes_ppc", {}, data=ppc),
    ]
    for spec in specs:
        assert spec.kind in BUILDERS
        assert build_figure(spec).axes
