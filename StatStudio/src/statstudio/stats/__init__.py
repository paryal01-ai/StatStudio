from __future__ import annotations

import importlib

from statstudio.stats.results import AnalysisResult, PlotSpec, ResultTable

_MODULES = {
    "bayesian",
    "bayesian_optimization",
    "correlation",
    "custom_doe",
    "desirability",
    "descriptive",
    "distributions",
    "doe",
    "hypothesis",
    "multivariate",
    "optimal_doe",
    "power",
    "predictive",
    "quality",
    "regression",
    "simulator",
    "survival",
    "timeseries",
    "tolerance",
    "variance_components",
}


def __getattr__(name: str):
    if name in _MODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULES})


__all__ = ["AnalysisResult", "PlotSpec", "ResultTable", *_MODULES]
