from __future__ import annotations

import json
import zipfile

import polars as pl
import pytest

from statstudio.core import joins, scripting, transform
from statstudio.core.formulas import formula_dependencies, formula_references_column
from statstudio.core.project import Project
from statstudio.core.runtime import build_namespace, execute_code, sync_tables
from statstudio.core.table import ColumnSpec, DataTable
from statstudio.io import odbc
from statstudio.plots.plotly_builders import _apply_ranges, _ids_for
from statstudio.stats import multivariate, power, regression, survival
from statstudio.stats.results import AnalysisResult, PlotSpec


def test_sdk_dataset_mutation_is_synced_to_project():
    project = Project()
    project.add_table(DataTable(pl.DataFrame({"x": [1, 2]}), "T"))
    namespace = build_namespace(project)
    output, ok = execute_code(
        'sdk.dataset("T").set_cells([(0, "x", 99)], parse=False)',
        namespace,
        capture_errors=True,
    )
    assert ok, output
    sync_tables(project, namespace)
    assert project.find_table("T").data["x"].to_list()[0] == 99


def test_replace_column_recomputes_dependent_formulas():
    table = DataTable(pl.DataFrame({"a": [1.0, 2.0]}), "T")
    table.add_column("b", [0.0, 0.0], spec=ColumnSpec("b", formula='col("a") + 1'))
    table.recompute_formulas()
    table.replace_column("a", [5.0, 6.0])
    assert table.data["b"].tolist() == [6.0, 7.0]


def test_odbc_dsn_extra_credentials_are_scrubbed():
    profile = odbc.OdbcProfile(
        name="DSN",
        use_dsn=True,
        dsn="Warehouse",
        extra="PWD=secret;Encrypt=yes",
    )
    connection = profile.connection_string()
    assert "secret" not in connection
    assert "PWD" not in connection
    assert "Encrypt=yes" in connection


def test_project_save_sanitizes_raw_connection_payloads(tmp_path):
    project = Project(name="Connections")
    project.add_connection(
        {
            "name": "Warehouse",
            "username": "analyst",
            "password": "secret",
            "extra": "PWD=secret;Encrypt=yes",
        }
    )
    path = project.save(tmp_path / "connections.sst")
    with zipfile.ZipFile(path) as archive:
        payload = json.loads(archive.read("project.json"))
    connection = payload["connections"][0]
    assert connection["password"] == ""
    assert "PWD" not in connection["extra"]
    assert "Encrypt=yes" in connection["extra"]


def test_joins_preserve_column_specs():
    left = DataTable(
        pl.DataFrame({"key": [1], "x": [2.0]}),
        "Left",
        specs={"x": ColumnSpec("x", units="mm", notes="left x")},
    )
    right = DataTable(
        pl.DataFrame({"key": [1], "y": [3.0]}),
        "Right",
        specs={"y": ColumnSpec("y", units="s", notes="right y")},
    )
    merged = joins.merge_tables(left, right, on=["key"])
    assert merged.specs["x"].units == "mm"
    assert merged.specs["y"].units == "s"

    appended = joins.append_tables([left, left], "Combined")
    assert appended.specs["x"].units == "mm"


def test_subset_drops_formulas_that_reference_removed_columns():
    table = DataTable(pl.DataFrame({"a": [1.0], "b": [2.0], "c": [0.0]}), "T")
    table.specs["c"] = ColumnSpec("c", formula='col("a") + 1')
    subset = table.subset(columns=["b", "c"])
    assert subset.specs["c"].formula is None
    transformed = transform.subset_columns(table, ["b", "c"])
    assert transformed.specs["c"].formula is None


def test_formula_dependencies_keep_columns_named_like_functions():
    assert formula_dependencies('col("x")', ["x", "mean"]) == {"x"}
    assert formula_dependencies("mean + 1", ["x", "mean"]) == {"mean"}
    assert formula_dependencies('mean(col("x")) + mean', ["x", "mean"]) == {"x", "mean"}
    assert not formula_references_column('mean(col("x"))', "mean")


def test_interval_censored_missing_lower_bounds_are_rejected():
    frame = pl.DataFrame({"lower": [None, None], "upper": [1.0, 2.0]})
    with pytest.raises(ValueError, match="No valid interval"):
        survival.interval_censored_weibull(frame, "lower", "upper")


def test_kaplan_meier_summary_excludes_negative_times():
    frame = pl.DataFrame({"time": [-1, 1, 2], "event": [1, 1, 0]})
    result = survival.kaplan_meier(frame, "time", "event")
    assert result.summary.startswith("2 subjects")


def test_linear_regression_rejects_expanded_design_without_enough_rows():
    frame = pl.DataFrame({"y": [1.0, 2.0, 3.0], "group": ["a", "b", "c"]})
    with pytest.raises(ValueError, match="expanded model"):
        regression.linear_regression(frame, "y", ["group"])


def test_power_and_pca_reject_invalid_inputs():
    with pytest.raises(ValueError, match="Alpha"):
        power.sample_size_t_test(alpha=0)
    with pytest.raises(ValueError, match="components"):
        multivariate.pca(pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]}), n_components=0)


def test_plotly_row_ids_survive_duplicate_indexes():
    data = pl.DataFrame({"x": [1.0, 2.0, 3.0]})
    spec = PlotSpec("scatter", {}, data=data, row_ids=[10, 11, 12])
    assert _ids_for(spec, data, data.index) == [10, 11, 12]


def test_plotly_histogram_ranges_honor_explicit_limits():
    import plotly.graph_objects as go

    figure = go.Figure(go.Histogram(x=[1, 2, 3, 4]))
    _apply_ranges(
        figure,
        PlotSpec("histogram", {"x_min": 2, "x_max": 4, "y_min": 0, "y_max": 3}),
    )
    assert list(figure.layout.xaxis.range) == [2.0, 4.0]
    assert list(figure.layout.yaxis.range) == [0.0, 3.0]


def test_join_rewrites_formula_references_for_suffixes():
    left = DataTable(
        pl.DataFrame({"key": [1], "a": [2.0], "b": [3.0]}),
        "Left",
        specs={"b": ColumnSpec("b", formula='col("a") + 1')},
    )
    right = DataTable(pl.DataFrame({"key": [1], "a": [5.0]}), "Right")
    merged = joins.merge_tables(left, right, on=["key"])
    assert formula_references_column(merged.specs["b"].formula, "a_x")
    assert not formula_references_column(merged.specs["b"].formula, "a")


def test_append_clears_incompatible_formulas():
    first = DataTable(
        pl.DataFrame({"a": [1.0], "b": [2.0]}),
        "First",
        specs={"b": ColumnSpec("b", formula='col("a") + 1')},
    )
    second = DataTable(
        pl.DataFrame({"a": [2.0], "b": [4.0]}),
        "Second",
        specs={"b": ColumnSpec("b", formula='col("a") + 2')},
    )
    appended = joins.append_tables([first, second], "Combined")
    assert appended.specs["b"].formula is None


def test_project_sanitizes_nested_connection_credentials():
    project = Project()
    project.add_connection(
        {
            "name": "Nested",
            "connection_string": "PWD=secret",
            "extra": {"password": "secret"},
            "options": {"connection_string": "PWD=secret"},
        }
    )
    connection = project.connections[0]
    assert connection["connection_string"] == ""
    assert connection["extra"] == ""
    assert connection["options"]["connection_string"] == ""


def test_odbc_import_table_uses_client_side_limit(monkeypatch):
    captured = {}

    def fake_import_query(profile, query, name, row_limit=None):
        captured.update(query=query, name=name, row_limit=row_limit)
        return "table"

    monkeypatch.setattr(odbc, "import_query", fake_import_query)
    result = odbc.import_table(odbc.OdbcProfile(use_dsn=True, dsn="Warehouse"), "dbo", "items", limit=5)
    assert result == "table"
    assert "LIMIT" not in captured["query"]
    assert captured["row_limit"] == 5


def test_cox_rejects_all_negative_survival_times():
    frame = pl.DataFrame({"time": [-1, -2], "event": [1, 0], "x": [1.0, 2.0]})
    with pytest.raises(ValueError, match="non-negative"):
        survival.cox_regression(frame, "time", "event", ["x"])


def test_variance_power_rejects_nonfinite_ratio():
    with pytest.raises(ValueError, match="Variance ratio"):
        power.sample_size_variance(ratio=float("nan"))


def test_cause_specific_logrank_has_replay_code():
    result = AnalysisResult(
        title="Cause-Specific Log-Rank Test",
        analysis_type="cause_specific_logrank",
        params={
            "time": "time",
            "event": "event",
            "group": "group",
            "event_value": 1,
            "competing_value": 2,
        },
    )
    code = scripting.analysis_code(result, "table")
    assert "_cause_specific_logrank" in code
    assert "No replay code" not in code
