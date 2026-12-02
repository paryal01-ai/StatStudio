from __future__ import annotations

import polars as pl
import pytest
from matplotlib.figure import Figure

from statstudio import plugins
from statstudio.core.table import DataTable
from statstudio.plots.registry import build_figure
from statstudio.stats.results import AnalysisResult, PlotSpec


def test_plugin_registry_runs_analysis_and_plot():
    registry = plugins.PluginRegistry()

    def run(context):
        return AnalysisResult(title="Plugin", analysis_type="plugin.analysis", params=dict(context.params))

    registry.register_analysis(plugins.AnalysisPlugin(id="test.analysis", label="Test Analysis", run=run))

    def build(spec):
        figure = Figure()
        figure.add_subplot(111).plot([0, 1], [1, 0])
        return figure

    kind = "test.plot.registry"
    plugins.registry.plots.pop(kind, None)
    plugins.registry.register_plot(plugins.PlotPlugin(kind=kind, label="Test Plot", build=build))
    table = DataTable(pl.DataFrame({"x": [1.0, 2.0]}), "T")
    try:
        result = registry.run_analysis("test.analysis", table, {"columns": ["x"]})
        assert result.analysis_type == "plugin.analysis"
        figure = build_figure(PlotSpec(kind, {}, data=table.plot_df()))
        assert figure.axes
    finally:
        plugins.registry.plots.pop(kind, None)


def test_plugin_registry_rejects_duplicates():
    registry = plugins.PluginRegistry()
    plugin = plugins.AnalysisPlugin(id="test.duplicate", label="A", run=lambda context: AnalysisResult("A", analysis_type="a"))
    registry.register_analysis(plugin)
    with pytest.raises(ValueError):
        registry.register_analysis(plugin)


def test_discovery_retries_after_metadata_failure(monkeypatch):
    registry = plugins.PluginRegistry()
    state = {"failed": False}

    def fake_entry_points(group):
        if group == "statstudio.analyses" and not state["failed"]:
            state["failed"] = True
            raise RuntimeError("metadata backend unavailable")
        return []

    monkeypatch.setattr(plugins.importlib.metadata, "entry_points", fake_entry_points)
    registry.discover()
    assert registry.discovered is False
    assert registry.errors
    registry.discover()
    assert registry.discovered is True
    assert registry.errors == []
