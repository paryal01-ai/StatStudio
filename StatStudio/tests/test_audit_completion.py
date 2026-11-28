from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statstudio.core import scripting, transform
from statstudio.core.project import Project
from statstudio.core.runtime import build_namespace, execute_code
from statstudio.core.table import ColumnSpec, DataTable
from statstudio.io import odbc
from statstudio.stats import descriptive, distributions, doe, predictive, quality, survival
from statstudio.stats.results import AnalysisResult


def _execute(code: str, namespace: dict, *, ok: bool = True):
    output, success = execute_code(code, namespace, capture_errors=True)
    assert success is ok, output
    return output


def test_odbc_braced_extra_credentials_are_scrubbed():
    profile = odbc.OdbcProfile(
        name="Braced",
        use_dsn=False,
        driver="SQL Server",
        extra="Encrypt=yes;PWD={secret;tail};TrustServerCertificate=no",
    )
    connection = profile.connection_string()
    assert "Encrypt=yes" in connection
    assert "TrustServerCertificate=no" in connection
    assert "secret" not in connection
    assert "PWD" not in connection
    assert "PWD" not in profile.to_dict()["extra"]


def test_transform_operations_honor_declared_missing_values():
    table = DataTable(
        pd.DataFrame({"x": ["1", "NA", "3", "4"]}),
        "T",
        specs={"x": ColumnSpec("x", data_type="text", modeling_type="nominal", missing_values=["NA"])},
    )
    standardized = table.copy()
    transform.standardize_columns(standardized, ["x"])
    assert standardized.data["x_z"].notna().sum() == 3
    replaced = transform.replace_missing(table, "x", 0)
    assert replaced.data["x"].tolist() == ["1", 0, "3", "4"]


def test_headless_new_dataset_survives_run_and_show_is_compatible():
    project = Project()
    namespace = build_namespace(project)
    sdk = namespace["sdk"]
    output, ok = execute_code('sdk.new_dataset("Created")', namespace, capture_errors=True)
    assert ok, output
    from statstudio.core.runtime import sync_tables

    sync_tables(project, namespace)
    assert project.find_table("Created") is not None
    assert namespace["_tables"]["Created"].columns == ["Column 1"]
    result = AnalysisResult(title="x")
    assert sdk.show(result) is result


def test_duplicate_columns_and_subset_specs_are_preserved():
    table = DataTable(
        pd.DataFrame([[1, 2, 3]], columns=["A", "A", "A_2"]),
        "T",
        specs={"A": ColumnSpec("A", units="mm"), "A_2": ColumnSpec("A_2", units="s")},
    )
    assert len(set(table.columns)) == len(table.columns)
    subset = table.subset(columns=[table.columns[0]])
    assert subset.specs[table.columns[0]].units == "mm"


def test_rename_to_invalid_identifier_uses_col_call_and_cycle_dependents_clear():
    table = DataTable(pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 4.0]}), "T")
    table.add_column("c", [0.0, 0.0], spec=ColumnSpec("c", formula='col("a") + 1'))
    table.rename_column("a", "my x")
    assert "col('my x')" in table.specs["c"].formula
    assert table.recompute_formulas() is True
    assert table.data["c"].tolist() == [2.0, 3.0]
    table.add_column("d", [0.0, 0.0], spec=ColumnSpec("d", formula='col("c") + 1'))
    table.set_formula("c", 'col("d") + col("my x")')
    assert table.data["d"].isna().all()
    assert "Circular" in table.formula_errors["c"] or "depends" in table.formula_errors["d"]


def test_scripting_new_table_cell_paste_and_column_manager_replay():
    namespace = build_namespace(Project())
    _execute(scripting.operation_code("new_table", {}, [], "T"), namespace)
    table = namespace["_tables"]["T"]
    assert table.columns == ["Column 1"]

    _execute(
        scripting.operation_code(
            "cell_edit",
            {"row": 99, "column": "missing", "value": 1},
            ["T"],
            "T",
            source_expression='_tables["T"]',
            target_expression='_tables["T"]',
        ),
        namespace,
        ok=False,
    )

    table.ensure_rows(2)
    frame = pd.DataFrame({"b": [10, 20]})
    _execute(
        scripting.operation_code(
            "paste",
            {
                "records": frame.to_dict(orient="records"),
                "columns": ["b"],
                "start_row": 0,
                "start_col": 1,
                "use_names": True,
            },
            ["T"],
            "T",
            source_expression='_tables["T"]',
            target_expression='_tables["T"]',
        ),
        namespace,
    )
    assert table.data["b"].tolist() == [10, 20]

    changes = {"specs": {"Column 1": {"modeling_type": "nominal"}}, "recodes": {"Column 1": {0: "zero"}}}
    _execute(
        scripting.operation_code(
            "column_manager",
            {"changes": changes},
            ["T"],
            "T",
            source_expression='_tables["T"]',
            target_expression='_tables["T"]',
        ),
        namespace,
    )
    assert table.specs["Column 1"].modeling_type == "nominal"


def test_plot_replay_preserves_multiple_plots_and_facets():
    table = DataTable(pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "g": ["a", "a", "b", "b"]}), "T")
    result = AnalysisResult(
        title="Graph",
        analysis_type="plot",
        params={
            "_replay_plots": [
                {"kind": "histogram", "params": {"column": "x"}, "title": "All"},
                {"kind": "histogram", "params": {"column": "x"}, "title": "A", "facet": "g", "facet_value": "a"},
            ]
        },
    )
    namespace = build_namespace(Project(), table=table)
    _execute(scripting.analysis_code(result, "table"), namespace)
    replay = namespace["result"]
    assert len(replay.plots) == 2
    assert replay.plots[1].data["g"].tolist() == ["a", "a"]


def test_svm_regression_no_longer_passes_random_state():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"x": rng.normal(size=40), "y": rng.normal(size=40)})
    result = predictive.svm_model(frame, "y", ["x"], criterion="regression")
    assert result.tables


def test_quality_one_sided_capability_pareto_laney_and_attribute_repeats():
    frame = pd.DataFrame({"x": np.linspace(1, 10, 20)})
    result = quality.capability(frame, "x", usl=12)
    row = result.tables[0].frame.iloc[0]
    assert row["Cpk"] == pytest.approx((12 - frame["x"].mean()) / (3 * row["Std Dev (Within)"]))

    pareto = quality.pareto_chart(pd.DataFrame({"c": ["a"] * 50 + ["b"] * 30 + ["c"] * 20}), "c", max_categories=2)
    assert pareto.tables[0].frame["Percent"].tolist() == pytest.approx([50.0, 30.0])

    laney = quality.spc_chart(
        pd.DataFrame({"defects": [1, 2, 3, 2], "n": [10, 10, 10, 10]}),
        "defects",
        chart="laney_p",
        sample_size_column="n",
    )
    assert laney.tables

    with pytest.raises(ValueError, match="whole numbers"):
        quality.spc_chart(pd.DataFrame({"defects": [1.5, 2.0]}), "defects", chart="c")

    agreement = quality.attribute_agreement(
        pd.DataFrame(
            {
                "part": [1, 1, 1, 1, 2, 2, 2, 2],
                "appraiser": ["A", "A", "B", "B", "A", "A", "B", "B"],
                "rating": ["ok", "ok", "ok", "no", "ok", "ok", "ok", "ok"],
            }
        ),
        "part",
        "appraiser",
        "rating",
    )
    assert any(table.title == "Within-Appraiser Agreement" for table in agreement.tables)


def test_doe_blocked_model_includes_block_term():
    factors = [doe.Factor("A", 0, 1), doe.Factor("B", 0, 1), doe.Factor("C", 0, 1)]
    table = doe.full_factorial(factors, randomize=False)
    table = doe.assign_blocks(table, 2)
    rng = np.random.default_rng(8)
    table.data["y"] = rng.normal(size=len(table))
    result = doe.analyze_design(table, "y", order=1)
    terms = result.tables[0].frame["Term"].astype(str)
    assert any("Block" in term for term in terms)


def test_descriptive_weighted_frequency_and_append_provenance():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "w": [1.0, 1.0, 1.0, 1.0]})
    result = descriptive.describe(frame, ["x"], weight="w")
    row = result.tables[0].frame.iloc[0]
    assert np.isnan(row["Trimmed Mean"])

    frequency = descriptive.frequency_table(pd.DataFrame({"c": ["(missing)", None, "a"]}), "c")
    labels = frequency.tables[0].frame["c"].astype(str).tolist()
    assert "(missing)" in labels
    assert len(set(labels)) == len(labels)

    left = DataTable(pd.DataFrame({"__source_table__": ["left"], "x": [1]}), "L")
    right = DataTable(pd.DataFrame({"__source_table__": ["right"], "x": [2]}), "R")
    from statstudio.core.joins import append_tables

    appended = append_tables([left, right], "A")
    assert appended.data["__source_table__"].tolist() == ["left", "right"]
    assert "___source_table__" not in appended.columns


def test_survival_interval_distribution_and_time_filters():
    frame = pd.DataFrame(
        {
            "time": [-1.0, 1.0, 2.0, 3.0, 4.0],
            "event": [1, 1, 1, 0, 0],
            "group": ["a", "a", "b", "b", "b"],
        }
    )
    result = survival.logrank_test(frame, "time", "event", "group")
    assert result.tables[0].frame["Observed"].iloc[0] >= 0
    with pytest.raises(ValueError, match="supports Weibull"):
        survival.interval_censored_weibull(
            pd.DataFrame({"lo": [1, 2, 3], "hi": [2, 3, 4]}),
            "lo",
            "hi",
            distribution="exponential",
        )
    assert "loggamma" not in distributions.POSITIVE


def test_txt_export_bom_and_help_claims(tmp_path):
    from statstudio.io.export import export_table
    from statstudio.io.file_import import read_file

    table = DataTable(pd.DataFrame({"a": [1, 2], "b": [3, 4]}), "T")
    path = export_table(table, tmp_path / "out.txt")
    assert "\t" in path.read_text(encoding="utf-8").splitlines()[0]

    csv = tmp_path / "bom.csv"
    csv.write_text("\ufeffa,b\n1,2\n", encoding="utf-8")
    loaded = read_file(csv)
    assert loaded.columns[0] == "a"

    help_text = Path("src/statstudio/resources/help_topics.json").read_text(encoding="utf-8")
    assert 'Returns a copy of a project table' not in help_text
    assert 'column-specific specification limits' not in help_text
    assert 'concordance output for Cox' not in help_text
    assert 'stats.hypothesis.proportion_test(df, \\"Passed\\", success=\\"yes\\", p0=' not in help_text
    json.loads(help_text)


def test_packaging_spec_only_stages_linux_runtime_on_linux():
    spec = Path("packaging/statstudio.spec").read_text(encoding="utf-8")
    assert 'if sys.platform.startswith("linux"):' in spec
    assert "linux_binaries, linux_datas = [], []" in spec
