from __future__ import annotations
from statstudio.core import dtypes

import numpy as np
import polars as pl
import pytest

from statstudio.core.commands import Command, CommandStack
from statstudio.core.formulas import (
    FormulaError,
    evaluate_formula,
    formula_references_column,
    rename_column_in_formula,
)
from statstudio.core.table import ColumnSpec, DataTable, add_rows
from statstudio.core.transform import delete_rows, find_replace, split_table


def test_logical_not_and_short_circuit():
    frame = pl.DataFrame({"x": [1, 0, 2]})
    assert evaluate_formula(frame, 'not col("x")').tolist() == [False, True, False]
    assert evaluate_formula(frame, "False and (1 / 0)") is False
    assert evaluate_formula(frame, "True or col(\"missing\")") is True


def test_concat_scalar_broadcast_and_row_numbering():
    frame = pl.DataFrame({"s": ["a", "b", "c"]})
    assert evaluate_formula(frame, 'concat("A", col("s"))').tolist() == ["Aa", "Ab", "Ac"]
    assert evaluate_formula(frame, "row()").tolist() == [1, 2, 3]


def test_division_and_membership_semantics():
    frame = pl.DataFrame({"x": [1, 2, 3], "y": [1, None, 3]})
    assert evaluate_formula(frame, 'col("x") / 0').isna().all()
    assert np.isnan(evaluate_formula(frame, "1 / 0"))
    assert evaluate_formula(frame, '2 in col("x")').tolist() == [False, True, False]
    assert evaluate_formula(frame, 'col("y") is None').tolist() == [False, True, False]


def test_string_functions_accept_keywords():
    frame = pl.DataFrame({"s": ["Alpha", "beta"]})
    assert evaluate_formula(frame, 'contains(col("s"), "ALPHA", case=False)').tolist() == [True, False]
    assert evaluate_formula(frame, 'startswith(col("s"), "al", case=False)').tolist() == [True, False]
    with pytest.raises(FormulaError):
        evaluate_formula(frame, 'contains(col("s"), "a", bad=True)')


def test_formula_rename_and_reference_helpers():
    assert rename_column_in_formula('2 * col("x") + x', "x", "x_new") == "2 * col('x_new') + x_new"
    assert formula_references_column('col("x") > 1', "x")
    assert not formula_references_column('col("xx") > 1', "x")


def test_rename_and_drop_update_dependencies():
    table = DataTable(pl.DataFrame({"x": [1, 2, 3]}), "T")
    table.add_column("dbl", pl.Series([2, 4, 6]), spec=ColumnSpec("dbl", formula='2 * col("x")'))
    table.row_filter = 'col("x") > 1'
    table.rename_column("x", "x_new")
    assert "x_new" in table.specs["dbl"].formula
    assert "x_new" in table.row_filter
    table.drop_columns(["x_new"])
    assert table.specs["dbl"].formula is None
    assert table.row_filter is None


def test_add_rows_recomputes_formulas():
    table = DataTable(pl.DataFrame({"a": [1, 2]}), "T")
    table.add_column("b", pl.Series([2, 4]), spec=ColumnSpec("b", formula='col("a") * 2'))
    add_rows(table, 1)
    assert len(table) == 3
    assert not table.data["b"].isna().all()


def test_formula_errors_are_surfaced():
    table = DataTable(pl.DataFrame({"a": [1, 2]}), "T")
    table.add_column("b", pl.Series([1.0, 2.0]), spec=ColumnSpec("b", formula='col("missing") * 2'))
    table.recompute_formulas()
    assert "b" in table.formula_errors
    assert table.data["b"].isna().all()


def test_find_replace_preserves_numeric_dtype_and_formula_columns():
    table = DataTable(pl.DataFrame({"n": [1.0, np.nan, 3.0], "s": ["a", None, "c"]}), "T")
    assert find_replace(table, ["n"], "1", "10") == 1
    assert table.data["n"].tolist()[0] == 10.0
    assert dtypes.is_missing(table.data["n"].to_list()[1])
    assert dtypes.is_float(table.data["n"].dtype)
    assert table.specs["n"].data_type == "numeric"
    table.add_column("calc", pl.Series([2, 4, 6]), spec=ColumnSpec("calc", formula='col("n") * 2'))
    assert find_replace(table, ["calc"], "2", "9") == 0


def test_whole_cell_does_not_match_trailing_newline():
    table = DataTable(pl.DataFrame({"t": ["a\n", "a"]}), "T")
    assert find_replace(table, ["t"], "a", "b", whole_cell=True) == 1
    assert table.data["t"].tolist() == ["a\n", "b"]


def test_delete_rows_deduplicates_ids():
    table = DataTable(pl.DataFrame({"a": [1, 2, 3]}), "T")
    assert delete_rows(table, [0, 0]) == 1
    assert len(table) == 2


def test_split_ignores_unobserved_categories():
    table = DataTable(pl.DataFrame({"g": pl.Series(["a", "a"]).cast(pl.Categorical)}), "T")
    assert [part.name for part in split_table(table, "g")] == ["T g=a"]


def test_command_stack_restores_on_failure():
    stack = CommandStack()

    def fail() -> None:
        raise RuntimeError("boom")

    stack.push(Command("bad", fail, lambda: None))
    with pytest.raises(RuntimeError):
        stack.undo()
    assert stack.can_undo()
    assert not stack.can_redo()


def test_join_rejects_ambiguous_key_arguments():
    from statstudio.core.joins import JoinError, merge_tables

    left = DataTable(pl.DataFrame({"k": [1], "a": [2]}), "L")
    right = DataTable(pl.DataFrame({"k": [1], "b": [3]}), "R")
    with pytest.raises(JoinError):
        merge_tables(left, right, on=["k"], left_on=["k"], right_on=["k"])


def test_logical_and_or_treat_nan_as_missing():
    frame = pl.DataFrame({"x": [1.0, 0.0, np.nan, 2.0], "y": [2.0, 2.0, 2.0, 0.0]})
    result = evaluate_formula(frame, 'col("x") and col("y")')
    assert result.tolist() == [True, False, None, False]
    result = evaluate_formula(frame, 'col("x") or col("y")')
    assert result.tolist() == [True, True, None, True]


def test_if_missing_replaces_nan():
    frame = pl.DataFrame({"x": [1.0, np.nan, None, 2.0]})
    result = evaluate_formula(frame, 'if_missing(col("x"), 0)')
    assert result.tolist() == [1.0, 0.0, 0.0, 2.0]


def test_replace_missing_replaces_nan():
    from statstudio.core.transform import replace_missing

    table = DataTable(pl.DataFrame({"x": [1.0, np.nan, None, 2.0]}), "T")
    replaced = replace_missing(table, "x", 99)
    assert replaced.data["x"].to_list() == [1.0, 99.0, 99.0, 2.0]


def test_add_rows_after_delete_has_no_id_collision():
    table = DataTable(pl.DataFrame({"a": [1, 2, 3, 4, 5]}), "T")
    delete_rows(table, [2])
    add_rows(table, 1)
    ids = table.data._statstudio_row_ids
    assert len(ids) == len(set(ids))


def test_copy_preserves_row_ids_after_delete():
    table = DataTable(pl.DataFrame({"a": [1, 2, 3, 4, 5]}), "T")
    delete_rows(table, [2])
    table.excluded_rows = {4}
    copied = table.copy()
    assert copied.data._statstudio_row_ids == [0, 1, 3, 4]
    assert copied.excluded_rows == {4}
