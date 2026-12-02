from __future__ import annotations

import json
import zipfile

import polars as pl
import pytest

from statstudio.core import scripting
from statstudio.core.project import JournalEntry, Project, ReportRecord
from statstudio.core.table import DataTable, TableScript
from statstudio.io.table_io import TableFileError, load_table, save_table
from statstudio.stats import descriptive, hypothesis, quality


def test_stbl_roundtrip_preserves_metadata_and_scripts(tmp_path, sample_table):
    sample_table.row_filter = 'col("x") > 5'
    sample_table.scripts.append(TableScript(name="Summary", code="result = 1"))
    path = save_table(sample_table, tmp_path / "sample.stbl")
    loaded = load_table(path)
    assert path.suffix == ".stbl"
    assert loaded.name == sample_table.name
    assert loaded.row_filter == 'col("x") > 5'
    assert loaded.scripts[0].name == "Summary"
    assert loaded.data.equals(sample_table.data)


def test_table_load_rejects_future_version(tmp_path):
    path = tmp_path / "future.stbl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("table.json", json.dumps({"format": "statstudio-table", "version": 999}))
    with pytest.raises(TableFileError):
        load_table(path)


def test_table_save_keeps_existing_file_when_replace_fails(tmp_path, sample_table, monkeypatch):
    path = save_table(sample_table, tmp_path / "atomic.stbl")
    original = path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr("statstudio.io.table_io.os.replace", fail_replace)
    with pytest.raises(OSError):
        save_table(sample_table, path)
    assert path.read_bytes() == original
    assert list(tmp_path.glob(".*.zip.tmp")) == []


def test_project_sst_extension_and_journal_roundtrip(tmp_path, sample_table):
    project = Project(name="Journal", tables=[DataTable(sample_table.data.copy(), sample_table.name)])
    project.add_report(ReportRecord(title="R", html="<p/>", kind="descriptive", code="result = 1"))
    project.add_journal(JournalEntry(kind="analysis", operation="descriptive", title="Summary", code="result = 1"))
    path = project.save(tmp_path / "journal.sst")
    assert path.suffix == ".sst"
    loaded = Project.load(path)
    assert loaded.reports[0].code == "result = 1"
    assert loaded.journal[0].title == "Summary"


def test_non_custom_doe_replay_creates_design():
    spec = {
        "design_type": "Full Factorial",
        "factors": [
            {"name": "A", "low": 0.0, "high": 1.0, "units": ""},
            {"name": "B", "low": 0.0, "high": 1.0, "units": ""},
        ],
        "replicates": 1,
        "centers": 0,
        "randomize": True,
        "seed": 42,
        "resolution": "IV",
        "levels": 3,
        "runs": 8,
        "alpha": None,
        "optimal_runs": 12,
    }
    code = scripting.operation_code("doe_design", {"spec": spec}, [], "Design")
    namespace = {"_tables": {}}
    exec(code, namespace)
    table = namespace["_tables"]["Design"]
    assert len(table.data) == 4
    assert table.metadata["design"]["design_type"] == "Full Factorial"


def test_optimal_and_mixture_doe_replay_creates_designs():
    factors = [
        {"name": "A", "low": 0.0, "high": 1.0, "units": ""},
        {"name": "B", "low": 0.0, "high": 1.0, "units": ""},
    ]
    base = {
        "factors": factors,
        "replicates": 1,
        "centers": 0,
        "randomize": True,
        "seed": 7,
        "resolution": "IV",
        "levels": 3,
        "runs": 8,
        "alpha": None,
        "optimal_runs": 6,
        "criterion": "D",
    }
    for design_type, expected in (("D-Optimal", "D-Optimal"), ("Mixture", "Mixture")):
        spec = dict(base, design_type=design_type)
        code = scripting.operation_code("doe_design", {"spec": spec}, [], "Design")
        namespace = {"_tables": {}}
        exec(code, namespace)
        table = namespace["_tables"]["Design"]
        assert table.metadata["design"]["design_type"] == expected
        assert len(table.data) > 0


def test_generated_analysis_code_runs(sample_table):
    result = descriptive.describe(sample_table.data, ["x", "y"], "group")
    code = scripting.analysis_code(result, "table")
    namespace = {"table": sample_table, "stats": __import__("statstudio.stats", fromlist=["stats"])}
    exec(code, namespace)
    assert namespace["result"].analysis_type == "descriptive"


def test_generated_operation_code_runs(sample_table):
    table = sample_table.copy()
    names = {table.name: table}
    code = scripting.operation_code("filter", {"expression": 'col("x") > 10'}, [table.name], table.name)
    namespace = {"_tables": names, "transform": __import__("statstudio.core.transform", fromlist=["transform"])}
    exec(code, namespace)
    assert table.row_filter == 'col("x") > 10'
    body = scripting.operation_code("add_column", {"name": "double", "data_type": "numeric", "default": 0}, [table.name], table.name)
    exec(body, namespace)
    assert "double" in table.columns


def test_analysis_code_uses_available_parameters(sample_table):
    result = hypothesis.two_sample_t_test(sample_table.data, "x", "flag")
    code = scripting.analysis_code(result, "table")
    assert "stats.hypothesis.two_sample_t_test" in code
    namespace = {"table": sample_table, "stats": __import__("statstudio.stats", fromlist=["stats"])}
    exec(code, namespace)
    assert namespace["result"].analysis_type == "t_test_two"


def test_spc_analysis_code_replays_x_columns_and_limits(sample_table):
    result = quality.spc_chart(sample_table.data, "x", "imr", lsl=5, usl=15, x_columns=["subgroup"])
    code = scripting.analysis_code(result, "table")
    assert "x_columns" in code
    assert "lsl=5" in code
    assert "usl=15" in code
    namespace = {"table": sample_table, "stats": __import__("statstudio.stats", fromlist=["stats"])}
    exec(code, namespace)
    assert namespace["result"].params["x_columns"] == ["subgroup"]
    assert namespace["result"].params["lsl"] == 5
    assert namespace["result"].params["usl"] == 15


def test_add_rows_replay_targets_table_module_function(sample_table):
    code = scripting.operation_code("add_rows", {"count": 2}, [sample_table.name], sample_table.name)
    assert "transform.add_rows" not in code
    assert "add_rows(" in code


def test_bin_replay_preserves_labels():
    code = scripting.operation_code(
        "bin",
        {"column": "x", "bins": 2, "labels": ["low", "high"], "new_name": "x_bin"},
        ["T"],
        "T",
    )
    assert "labels=['low', 'high']" in code


def test_literal_supports_missing_and_timestamps():
    from datetime import datetime

    assert scripting.literal(None) == "None"
    rendered = scripting.literal(datetime(2020, 1, 2))
    assert rendered.startswith("datetime.fromisoformat(")
    namespace = {"datetime": datetime}
    exec(f"value = {rendered}", namespace)
    assert namespace["value"] == datetime(2020, 1, 2)


def test_call_params_keeps_explicit_none(sample_table):
    from statstudio.stats.results import AnalysisResult

    result = AnalysisResult(
        title="Proportion",
        analysis_type="proportion",
        params={"column": "flag", "success": "yes", "null_proportion": 0.5, "group": None},
    )
    code = scripting.analysis_code(result, "table")
    assert "group=None" in code


def test_find_replace_searches_numeric_values_without_zero_suffix():
    import pytest

    from statstudio.core import transform

    table = DataTable(pl.DataFrame({"n": [2.0, 3.0]}), "T")
    assert transform.find_replace(table, ["n"], "2", "20") == 1
    assert table.data["n"].tolist() == [20.0, 3.0]
    integers = DataTable(pl.DataFrame({"n": [2, 3]}), "T")
    with pytest.raises(transform.TransformError):
        transform.find_replace(integers, ["n"], "2", "2.5")


def test_text_to_columns_treats_separator_literally():
    from statstudio.core import transform

    table = DataTable(pl.DataFrame({"s": ["a.b.c", "d.e.f"]}), "T")
    result = transform.text_to_columns(table, "s", ".", new_names=["c1", "c2", "c3"])
    assert result.data["c1"].tolist() == ["a", "d"]
    assert result.data["c3"].tolist() == ["c", "f"]


def test_boxcox_rejects_all_missing_values():
    import numpy as np
    import pytest

    from statstudio.core import transform

    table = DataTable(pl.DataFrame({"n": [np.nan, np.nan]}), "T")
    with pytest.raises(transform.TransformError):
        transform.boxcox_column(table, "n")


def test_rename_column_does_not_rename_function_names():
    from statstudio.core.formulas import rename_column_in_formula

    assert rename_column_in_formula('mean(col("x"))', "mean", "avg") == "mean(col('x'))"
    assert rename_column_in_formula("col('x') + y", "y", "z") == "col('x') + z"


def test_replace_column_rejects_wrong_length():
    import polars as pl
    import pytest

    table = DataTable(pl.DataFrame({"a": [1, 2]}), "T")
    with pytest.raises(ValueError):
        table.replace_column("a", pl.Series([1]))


def test_clipboard_replay_is_source_based():
    from statstudio.core.runtime import build_namespace, execute_code

    code = scripting.operation_code("clipboard", {"text": "a,b\n1,2\n"}, [], "Clip")
    namespace = build_namespace(Project())
    _output, ok = execute_code(code, namespace)
    assert ok
    table = namespace["_tables"]["Clip"]
    assert table.data.shape == (1, 2)
    assert table.columns == ["a", "b"]


def test_odbc_replay_is_source_based():
    code = scripting.operation_code(
        "odbc",
        {"profile": {"name": "Conn", "dsn": "DSN"}, "query": "SELECT * FROM t", "name": "t"},
        [],
        "T",
    )
    assert "OdbcProfile.from_dict" in code
    assert "import_query" in code
    assert "sdk.dataset" not in code


def test_cumulative_script_with_project_path_is_standalone(sample_table, tmp_path):
    project = Project(name="P")
    project.add_table(DataTable(sample_table.data.copy(), sample_table.name))
    project.add_journal(
        JournalEntry(
            kind="data_prep",
            operation="filter",
            result_table=sample_table.name,
            params={"expression": 'col("x") > 0'},
            code=f"_tables[{sample_table.name!r}].set_filter('col(\"x\") > 0')",
        )
    )
    path = project.save(tmp_path / "standalone.sst")
    script = scripting.cumulative_script(project, str(path))
    assert "sdk.dataset" not in script
    namespace = {"__name__": "__main__"}
    exec(compile(script, "<standalone>", "exec"), namespace)
    assert sample_table.name in namespace["_tables"]
    assert len(namespace["_tables"][sample_table.name]) == len(sample_table)


def test_serialized_doe_factor_replay_ignores_computed_keys():
    from statstudio.stats import doe

    factor = doe.Factor("A", 0.0, 10.0, "units")
    spec = {
        "design_type": "Full Factorial",
        "factors": [factor.to_dict()],
        "replicates": 1,
        "centers": 0,
        "randomize": False,
        "seed": 42,
        "resolution": "IV",
        "levels": 3,
        "runs": 8,
        "alpha": None,
        "optimal_runs": 12,
    }
    code = scripting.operation_code("doe_design", {"spec": spec}, [], "Design")
    namespace = {"_tables": {}}
    exec(code, namespace)
    table = namespace["_tables"]["Design"]
    assert table.metadata["design"]["factors"][0]["name"] == "A"
    assert table.data["A"].tolist() == [0.0, 10.0]


def test_runtime_sync_handles_delete_and_rename_and_table_edits():
    from statstudio.core import transform
    from statstudio.core.project import Project
    from statstudio.core.runtime import build_namespace, sync_tables
    from statstudio.core.table import DataTable

    first = DataTable(pl.DataFrame({"a": [1, 2]}), "A")
    second = DataTable(pl.DataFrame({"b": [3, 4]}), "B")
    project = Project(tables=[first, second])
    namespace = build_namespace(project, table=first)
    transform.add_empty_column(namespace["table"], "c", "numeric", 0)
    namespace["_tables"].pop("B")
    namespace["_tables"]["Renamed"] = namespace["_tables"].pop("A")
    namespace["_tables"]["Renamed"].name = "Renamed"
    sync_tables(project, namespace, first)
    assert first.name == "Renamed"
    assert "c" in first.columns
    assert [table.name for table in project.tables] == ["Renamed"]


def test_cli_table_script_keeps_in_place_mutations(tmp_path):
    from statstudio.core.project import Project
    from statstudio.core.runtime import run_script_file
    from statstudio.core.table import DataTable

    table = DataTable(pl.DataFrame({"a": [1, 2]}), "T")
    project = Project(tables=[table])
    script = tmp_path / "edit.py"
    script.write_text("transform.add_empty_column(table, 'b', 'numeric', 0)\n", encoding="utf-8")
    output, ok = run_script_file(project, script, table=table)
    assert ok, output
    assert "b" in table.columns
    assert "b" in project.get_table("T").columns


def test_replay_specs_for_cox_zero_failure_and_multi_response():
    from statstudio.stats.results import AnalysisResult

    cox = AnalysisResult(
        title="Cox",
        analysis_type="cox_regression",
        params={"time": "t", "event": "e", "predictors": ["x"], "event_value": 1, "ties": "efron", "cluster": None},
    )
    assert "stats.survival.cox_regression" in scripting.analysis_code(cox, "table")

    zero = AnalysisResult(
        title="Zero failures",
        analysis_type="reliability_zero_failures",
        params={"test_time": 10.0, "units": 5, "confidence": 0.95, "shape": 1.0},
    )
    zero_code = scripting.analysis_code(zero, "table")
    assert "df=" not in zero_code
    assert "test_time=10.0" in zero_code

    multi = AnalysisResult(
        title="Multi",
        analysis_type="multi_response_optimization",
        params={"responses": ["y1", "y2"], "goals": {"y1": {"goal": "maximize"}}, "order": 2, "starts": 3, "seed": 1},
    )
    multi_code = scripting.analysis_code(multi, "table")
    assert "desirability.multi_response_optimize" in multi_code
    assert "doe.fit_design_model" in multi_code
