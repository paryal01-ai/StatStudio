from __future__ import annotations

import importlib.metadata

import numpy as np
import pandas as pd
import pytest
from PySide6.QtWidgets import QApplication, QDialog

from statstudio import plugins
from statstudio.core import scripting
from statstudio.core.project import Project, ReportRecord
from statstudio.core.runtime import AutomationSession
from statstudio.io import odbc
from statstudio.plots.registry import build_figure
from statstudio.stats import bayesian, hypothesis, quality, survival, timeseries
from statstudio.stats.results import AnalysisResult
from statstudio.ui.dialogs.report_composer import ReportComposerDialog
from statstudio.ui.reports import report_view as report_view_module
from statstudio.ui.reports.report_view import ReportView


def _app():
    return QApplication.instance() or QApplication([])


def test_plot_edit_updates_replay_parameters(monkeypatch):
    _app()
    replay = [
        {
            "kind": "histogram",
            "params": {"column": "a", "x_label": "Original"},
            "title": "Histogram",
        }
    ]
    result = AnalysisResult(
        title="Graph",
        analysis_type="plot",
        source_table="T",
        params={"_replay_plots": replay},
    )
    result.add_plot(
        "histogram",
        {"column": "a", "x_label": "Original"},
        title="Histogram",
        data=pd.DataFrame({"a": [1.0, 2.0, 3.0]}),
    )

    class FakeDialog:
        result = ("Edited Title", {"column": "a", "x_label": "Edited label"})

        def __init__(self, plot, parent=None):
            del plot, parent

        def exec(self):
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(report_view_module, "PlotEditDialog", FakeDialog)
    view = ReportView(result)
    view._edit_plot(result.plots[0])
    code = scripting.analysis_code(result)
    assert "Edited label" in code
    assert replay[0]["title"] == "Edited Title"
    view.deleteLater()


def test_bayesian_numeric_event_level_is_respected():
    frame = pd.DataFrame(
        {
            "y": [0, 1, 0, 1, 0, 1, 0, 1],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        }
    )
    work, encoded, levels = bayesian._clean_binary(frame, "y", ["x"], event_level="0")
    assert levels == ["1", "0"]
    assert encoded.tolist() == [1, 0, 1, 0, 1, 0, 1, 0]
    assert work["y"].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="Event level"):
        bayesian._clean_binary(frame, "y", ["x"], event_level="2")


def test_odbc_driver_is_escaped():
    profile = odbc.OdbcProfile(
        name="Test",
        use_dsn=False,
        driver="Evil};UID=root;",
        server="localhost",
    )
    connection = profile.connection_string()
    assert "DRIVER={Evil}};UID=root;}" in connection
    assert "DRIVER={Evil};UID=root;" not in connection


def test_odbc_failed_health_check_closes_connection(monkeypatch):
    closed: list[str] = []

    class FakeCursor:
        def execute(self, query):
            del query
            raise RuntimeError("boom")

        def close(self):
            closed.append("cursor")

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

        def close(self):
            closed.append("connection")

    monkeypatch.setattr(odbc, "connect", lambda profile, timeout=15: FakeConnection())
    ok, message = odbc.test_connection(odbc.OdbcProfile(name="Test", use_dsn=False, driver="X"))
    assert not ok
    assert "boom" in message
    assert "connection" in closed


def test_project_close_clears_connections():
    project = Project()
    project.connections.append({"name": "Saved"})
    project.close()
    assert project.connections == []


def test_boxcox_capability_plot_uses_transformed_scale():
    frame = pd.DataFrame({"x": np.linspace(1.0, 20.0, 40)})
    result = quality.capability(frame, "x", lsl=0.0, usl=30.0, nonnormal="boxcox")
    row = result.tables[0].frame.iloc[0]
    capability = next(plot for plot in result.plots if plot.kind == "capability")
    assert capability.params["boxcox_lambda"] == pytest.approx(row["Box-Cox Lambda"])
    assert capability.params["lsl"] == pytest.approx(-1.0 / float(row["Box-Cox Lambda"]))
    figure = build_figure(capability)
    assert figure.axes[0].lines


def test_time_series_rejects_missing_values_and_gaps():
    frame = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0]})
    with pytest.raises(ValueError, match="missing values"):
        timeseries.time_series_summary(frame, "x")

    index = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05"])
    gapped = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}, index=index)
    with pytest.raises(ValueError, match="gaps"):
        timeseries.time_series_summary(gapped, "x")

    regular = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}, index=pd.date_range("2024-01-01", periods=4))
    assert timeseries.time_series_summary(regular, "x").tables


def test_interval_censored_rejects_exact_zero_times():
    frame = pd.DataFrame({"lower": [0.0, 1.0, 2.0, 3.0], "upper": [0.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="positive"):
        survival.interval_censored_weibull(frame, "lower", "upper")


def test_reliability_zero_failures_validates_inputs():
    with pytest.raises(ValueError, match="positive whole number"):
        survival.reliability_zero_failures(10.0, units=1.5)
    with pytest.raises(ValueError, match="positive"):
        survival.reliability_zero_failures(float("nan"), units=2)


def test_equivalence_test_validates_alpha():
    frame = pd.DataFrame(
        {
            "value": [1.0, 2.0, 3.0, 4.0, 1.1, 2.1, 3.1, 4.1],
            "group": ["a"] * 4 + ["b"] * 4,
        }
    )
    with pytest.raises(ValueError, match="Alpha"):
        hypothesis.equivalence_test(frame, "value", "group", margin=1.0, alpha=1.5)


def test_plot_definitions_block_until_discovery_finishes(monkeypatch):
    registry = plugins.PluginRegistry()
    observed: list[bool] = []

    class FakeEntry:
        name = "fake"

        def load(self):
            observed.append(registry.discovered)
            return plugins.AnalysisPlugin(id="fake", label="Fake", run=lambda context: None)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [FakeEntry()] if group == "statstudio.analyses" else [])
    definitions = registry.plot_definitions()
    assert definitions == {}
    assert observed == [False]
    assert registry.discovered is True


def test_automation_save_requires_a_path():
    session = AutomationSession(Project())
    with pytest.raises(ValueError, match="path"):
        session.save()


def test_report_composer_supports_interactive_html(monkeypatch):
    _app()
    project = Project()
    project.add_report(ReportRecord(title="Summary", html="<html><body>static</body></html>"))
    dialog = ReportComposerDialog(
        project,
        html_resolver=lambda record: "<html><body>static</body></html>",
        interactive_resolver=lambda record: "<html><body>interactive</body></html>",
    )
    html = dialog.build_html(interactive=True)
    assert "interactive" in html
    dialog.deleteLater()
