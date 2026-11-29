from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from matplotlib.lines import Line2D
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from statstudio.core import scripting
from statstudio.core.project import Project, ProjectFileError
from statstudio.core.table import DataTable
from statstudio.io import odbc
from statstudio.io.table_io import TableFileError, load_table
from statstudio.plots.diagnostics import weibull_plot
from statstudio.plots.registry import build_figure
from statstudio.stats import distributions, predictive, quality
from statstudio.stats.results import AnalysisResult, PlotSpec
from statstudio.ui.dialogs.advanced_dialogs import ToleranceSampleSizeDialog
from statstudio.ui.dialogs.stats_dialogs import LeveneDialog
from statstudio.ui.main_window import MainWindow


def _app():
    return QApplication.instance() or QApplication([])


def _table() -> DataTable:
    return DataTable(
        pd.DataFrame(
            {
                "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "b": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                "group": ["x", "y", "x", "y", "x", "y"],
            }
        ),
        "T",
    )


def test_rename_journal_keeps_old_table_reference():
    _app()
    window = MainWindow(Project())
    table = _table()
    window._add_table(table, operation="sample", journal_params={"sample": "Sample"})
    window._rename_table_to(table, "Renamed")
    entry = window.project.journal[-1]
    assert entry.operation == "rename_table"
    assert "_tables.pop('T')" in entry.code
    assert "_tables.pop('Renamed')" not in entry.code
    assert "_tables.pop('T')" in scripting.cumulative_script(window.project)
    window.close()


def test_saved_analysis_dialogs_include_levene_and_tolerance_sample_size():
    _app()
    window = MainWindow(Project())
    assert window._dialog_for_analysis("levene") is LeveneDialog
    assert window._dialog_for_analysis("tolerance_sample_size") is ToleranceSampleSizeDialog

    levene = LeveneDialog(_table())
    levene.apply_params({"response": "a", "factor": "group"})
    assert levene.response_combo.currentData() == "a"
    assert levene.factor_combo.currentData() == "group"
    levene.deleteLater()

    tolerance = ToleranceSampleSizeDialog(_table())
    tolerance.apply_params(
        {
            "standard_deviation": 2.5,
            "margin": 1.0,
            "coverage": 0.9,
            "confidence": 0.95,
            "sided": "lower",
        }
    )
    assert tolerance.standard_deviation_edit.text() == "2.5"
    assert tolerance.margin_edit.text() == "1"
    assert tolerance.coverage_spin.value() == pytest.approx(90.0)
    assert tolerance.confidence_spin.value() == pytest.approx(95.0)
    assert tolerance.sided_combo.currentText() == "Lower bound"
    tolerance.deleteLater()
    window.close()


def test_plot_report_replay_code_refreshes_after_live_edit():
    _app()
    window = MainWindow(Project())
    table = _table()
    window._add_table(table)
    result = AnalysisResult(
        title="Graph",
        analysis_type="plot",
        source_table=table.name,
        params={"kind": "histogram", "column": "a", "x_label": "Original"},
    )
    result.add_plot("histogram", {"column": "a", "x_label": "Original"}, title="Histogram", data=table.data)
    view = window.show_result(result)
    result.params["x_label"] = "Edited label"
    view.report_changed()
    QTest.qWait(300)
    record = window.project.reports[-1]
    assert "Edited label" in record.code
    assert view.code == record.code
    window.close()


def test_plot_replay_preserves_explicit_row_ids():
    result = AnalysisResult(
        title="Graph",
        analysis_type="plot",
        source_table="T",
        params={
            "kind": "scatter",
            "_replay_plots": [
                {
                    "kind": "scatter",
                    "params": {"x": "x", "y": "y"},
                    "title": "Scatter",
                    "columns": ["x", "y"],
                    "data": [{"x": 1.0, "y": 2.0}],
                    "row_ids": [42],
                }
            ],
        },
    )
    code = scripting.analysis_code(result, "table")
    assert "_data.index = pd.Index(_replay_ids)" in code
    assert "row_ids=_ids" in code


def test_option_aware_plots_apply_reference_lines_and_annotations():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    figure = build_figure(
        PlotSpec(
            "histogram",
            {
                "column": "x",
                "ref_lines": [2.5],
                "ref_lines_x": [1.5],
                "annotations": [{"x": 2.0, "y": 1.0, "text": "note"}],
            },
            data=frame,
        )
    )
    ax = figure.axes[0]
    assert any(isinstance(line, Line2D) for line in ax.lines)
    assert any(text.get_text() == "note" for text in ax.texts)


def test_distribution_aicc_is_nan_when_undefined_and_johnson_sb_accepts_negative_values():
    small = pd.DataFrame({"x": [0.1, 0.2, 0.4, 0.6, 0.8]})
    beta = distributions.fit_distribution(small, "x", "beta", bootstrap_ks=False)
    assert np.isnan(beta.tables[1].frame.set_index("Metric").loc["AICc", "Value"])

    values = pd.DataFrame({"x": np.linspace(-2.0, 3.0, 60)})
    result = distributions.fit_distribution(values, "x", "johnsonsb", bootstrap_ks=False)
    assert result.tables[0].frame["Parameter"].tolist()


def test_distribution_identification_plot_includes_fitted_parameters():
    values = pd.DataFrame({"x": np.random.default_rng(1).normal(size=50)})
    result = distributions.distribution_id(values, "x", ["normal", "lognorm"])
    assert result.plots[0].params.get("fit_args")
    assert len(result.plots[0].params["fit_args"]) >= 2


def test_capability_validates_limits_and_exposes_plot_parameters():
    frame = pd.DataFrame({"x": np.linspace(1.0, 10.0, 40)})
    with pytest.raises(ValueError, match="LSL must be less than USL"):
        quality.capability(frame, "x", lsl=10, usl=5)
    with pytest.raises(ValueError, match="Confidence"):
        quality.capability(frame, "x", lsl=0, usl=11, confidence=1.5)

    result = quality.capability(frame, "x", lsl=0, usl=11, nonnormal="weibull")
    for plot in result.plots[:2]:
        assert plot.params["cp"] == pytest.approx(result.tables[0].frame.iloc[0]["Cp"])
        assert plot.params["cpk"] == pytest.approx(result.tables[0].frame.iloc[0]["Cpk"])
        assert plot.params["scipy_distribution"] == "weibull_min"
        assert plot.params["fit_args"]


def test_control_chart_dispatches_requested_chart_instead_of_falling_back():
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6]})
    c_chart = quality.control_chart(frame, "x", chart="c")
    assert c_chart.params["chart"] == "c"
    assert "C)" in c_chart.title
    with pytest.raises(ValueError, match="sample size"):
        quality.control_chart(frame, "x", chart="p")
    with pytest.raises(ValueError, match="subgroup"):
        quality.control_chart(frame, "x", chart="xbar_s")
    with pytest.raises(ValueError, match="Unsupported"):
        quality.control_chart(frame, "x", chart="not-a-chart")


def test_spc_supports_x_columns_spec_limits_and_nested_titles():
    frame = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "Run Date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02", "2026-01-03", "2026-01-03"]),
            "Run": [1, 2, 1, 2, 1, 2],
            "Subgroup": ["a", "a", "b", "b", "c", "c"],
        }
    )
    result = quality.spc_chart(frame, "x", "imr", lsl=0, usl=7, x_columns=["Run Date", "Run"])
    assert result.params["x_columns"] == ["Run Date", "Run"]
    assert result.params["lsl"] == 0
    assert result.params["usl"] == 7
    assert result.plots[0].params["x_title"] == "Run Date / Run"
    assert result.plots[0].params["x_columns"] == ["Run Date", "Run"]
    assert result.plots[0].params["lsl"] == 0
    assert "lsl" not in result.plots[1].params
    assert "Run Date" in result.tables[0].frame.columns
    subgroup_chart = quality.spc_chart(frame, "x", "xbar_r", subgroup="Subgroup", x_columns=["Run"])
    assert subgroup_chart.plots[0].params["x_title"] == "Subgroup"
    assert "x_columns" not in subgroup_chart.plots[0].params
    with pytest.raises(ValueError, match="LSL must be less than USL"):
        quality.spc_chart(frame, "x", lsl=7, usl=0)
    with pytest.raises(KeyError, match="Missing"):
        quality.spc_chart(frame, "x", x_columns=["Missing"])


def test_predictive_split_avoids_stratifying_rare_classes():
    y = np.array([0] + [1] * 20)
    train, test = predictive._split_indices(len(y), y, 20, 7, True)
    assert len(train) + len(test) == len(y)
    assert len(test) == 5


def test_weibull_plot_aggregates_tied_event_times():
    figure = weibull_plot(
        PlotSpec("weibull", {"time": [1.0, 1.0, 2.0], "censored": [False, False, False]})
    )
    offsets = figure.axes[0].collections[0].get_offsets()
    assert len(offsets) == 1
    assert offsets[0][1] == pytest.approx(np.log(-np.log(1.0 / 3.0)))


def test_malformed_table_payload_raises_table_file_error(tmp_path):
    path = tmp_path / "bad.stbl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "table.json",
            json.dumps({"format": "statstudio-table", "version": 1, "table": []}),
        )
    with pytest.raises(TableFileError, match="not a JSON object"):
        load_table(path)


def test_malformed_project_report_raises_project_file_error(tmp_path):
    path = tmp_path / "bad.sst"
    payload = {
        "format": "statstudio-project",
        "version": 2,
        "tables": [],
        "reports": [{"title": "Bad", "params": []}],
        "scripts": {},
        "journal": [],
        "connections": [],
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("project.json", json.dumps(payload))
    with pytest.raises(ProjectFileError, match="parameters"):
        Project.load(path)


def test_odbc_limits_are_validated_and_zero_is_respected(monkeypatch):
    with pytest.raises(odbc.OdbcError, match="negative"):
        odbc.preview_query(odbc.OdbcProfile(use_dsn=True, dsn="Warehouse"), "SELECT 1", limit=-1)
    with pytest.raises(odbc.OdbcError, match="positive"):
        odbc.import_query(
            odbc.OdbcProfile(use_dsn=True, dsn="Warehouse"),
            "SELECT 1",
            chunk_size=0,
        )

    captured = {}

    def fake_import_query(profile, query, name, row_limit=None):
        captured["row_limit"] = row_limit
        return "table"

    monkeypatch.setattr(odbc, "import_query", fake_import_query)
    odbc.import_table(odbc.OdbcProfile(use_dsn=True, dsn="Warehouse"), "", "items", limit=0)
    assert captured["row_limit"] == 0


def test_manifest_includes_desktop_launcher():
    from pathlib import Path

    manifest = Path(__file__).resolve().parents[1] / "MANIFEST.in"
    assert "*.desktop" in manifest.read_text(encoding="utf-8")
