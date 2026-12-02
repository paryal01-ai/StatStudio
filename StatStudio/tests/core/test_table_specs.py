from __future__ import annotations

import datetime as dt

import polars as pl

from statstudio.core.formulas import find_formula_cycles, formula_evaluation_order
from statstudio.core.table import ColumnSpec, DataTable, format_value


def test_format_value_numeric_and_date_and_bad_format():
    assert format_value(ColumnSpec("x", format=".2f"), 1.234) == "1.23"
    assert format_value(ColumnSpec("d", format="%Y-%m-%d"), dt.date(2024, 1, 2)) == "2024-01-02"
    assert format_value(ColumnSpec("x", format="not-a-format"), 1.234) == " 1.234"


def test_missing_values_apply_to_all_views():
    table = DataTable(pl.DataFrame({"x": [1.0, -999.0, 3.0]}), "T")
    table.set_missing_values("x", [-999.0])
    assert table.data["x"].tolist()[1] == -999.0
    assert table.display_df()["x"].isna().tolist() == [False, True, False]
    assert table.analysis_df()["x"].isna().tolist() == [False, True, False]
    assert table.visible_df()["x"].isna().tolist() == [False, True, False]
    assert table.plot_df()["x"].isna().tolist() == [False, True, False]


def test_formula_dag_orders_dependencies_and_detects_cycles():
    specs = {
        "a": ColumnSpec("a", formula='col("b") + 1'),
        "b": ColumnSpec("b", formula='col("c") + 1'),
        "c": ColumnSpec("c"),
    }
    assert formula_evaluation_order(specs) == ["b", "a"]
    assert find_formula_cycles(specs) == []
    cyclic = {
        "a": ColumnSpec("a", formula='col("b")'),
        "b": ColumnSpec("b", formula='col("a")'),
    }
    assert find_formula_cycles(cyclic) == [["a", "b"]]


def test_cycle_recompute_marks_errors_and_stops_oscillation():
    table = DataTable(pl.DataFrame({"a": [1.0], "b": [1.0]}), "T")
    table.specs["a"].formula = 'col("b") + 1'
    table.specs["b"].formula = 'col("a") + 1'
    table.recompute_formulas()
    assert "Circular formula reference" in table.formula_errors["a"]
    assert table.data["a"].isna().all()
    assert table.data["b"].isna().all()
