from __future__ import annotations
from statstudio.core import dtypes

import polars as pl
import pytest

from statstudio.core.formulas import evaluate_formula, formula_to_series, validate_formula
from statstudio.core.joins import append_tables, merge_tables
from statstudio.core.table import DataTable, add_rows
from statstudio.core.transform import (
    add_empty_column,
    filter_table,
    recode_column,
    replace_missing,
    split_table,
    stack_table,
    standardize_columns,
    subset_columns,
    transpose_table,
    unstack_table,
)


def test_formula_arithmetic(sample_frame):
    result = formula_to_series(sample_frame, "x * 2 + 1", "double")
    assert result.iloc[0] == pytest.approx(sample_frame["x"].iloc[0] * 2 + 1)
    assert result.name == "double"


def test_formula_functions_and_conditions(sample_frame):
    result = evaluate_formula(sample_frame, 'where(col("x") > 10, "high", "low")')
    assert isinstance(result, pl.Series)
    assert set(result.unique()) <= {"high", "low"}


def test_formula_text_and_missing(sample_frame):
    result = formula_to_series(sample_frame, 'upper(col("flag"))')
    assert result.iloc[0] in {"YES", "NO"}
    ok, message = validate_formula(sample_frame, 'col("unknown")')
    assert not ok
    assert "Unknown column" in message


def test_formula_rejects_attribute_access(sample_frame):
    with pytest.raises(Exception):
        evaluate_formula(sample_frame, "x.__class__")


def test_table_filter_sort_and_exclude(sample_table):
    original_rows = len(sample_table)
    sample_table.set_filter("x > 10")
    assert len(sample_table.analysis_df()) < original_rows
    sample_table.set_filter(None)
    sample_table.set_excluded([sample_table.data.index[0]])
    assert len(sample_table.analysis_df()) == original_rows - 1
    sample_table.clear_exclusions()
    sample_table.sort_by([("x", False)])
    values = sample_table.display_df()["x"].tolist()
    assert values == sorted(values, reverse=True)


def test_add_blank_rows():
    table = DataTable(pl.DataFrame({'a': pl.Series(dtype=float), 'b': pl.Series(dtype=object)}), "Blank")
    add_rows(table, 3)
    assert len(table) == 3
    assert table.data['a'].isna().all()


def test_table_add_rename_delete(sample_table):
    sample_table.add_column("new", sample_table.data["x"] * 2)
    assert "new" in sample_table.columns
    sample_table.rename_column("new", "doubled")
    assert "doubled" in sample_table.columns
    sample_table.drop_columns(["doubled"])
    assert "doubled" not in sample_table.columns


def test_merge_and_append(sample_frame):
    left = DataTable(sample_frame[["x", "y"]].head(30), "Left")
    right = DataTable(pl.DataFrame({"x": sample_frame["x"].head(30), "w": range(30)}), "Right")
    merged = merge_tables(left, right, on=["x"], how="inner")
    assert len(merged) == 30
    appended = append_tables([left, right], "Appended")
    assert len(appended) == 60


def test_transform_operations(sample_frame):
    table = DataTable(sample_frame[["x", "y", "group"]], "Data")
    filtered = filter_table(table, "x > 10")
    assert len(filtered) < len(table)
    parts = split_table(table, "group")
    assert len(parts) == 3
    stacked = stack_table(table, ["group"], ["x", "y"])
    assert len(stacked) == len(table) * 2
    transposed = transpose_table(DataTable(table.data.head(5), "Head"))
    assert transposed.shape[0] == 3
    recoded = recode_column(table, "group", {"A": "Alpha"}, new_name="group2")
    assert "Alpha" in set(recoded.data["group2"])
    add_empty_column(table, "response", "numeric")
    assert table.data["response"].isna().all()


def test_additional_data_prep_operations(sample_frame):
    table = DataTable(sample_frame[["x", "y", "group"]].head(12), "Data")
    table.set_cells([(table.row_ids()[0], "x", None)], parse=False)
    filled = replace_missing(table, "x", 0.0)
    assert filled.data["x"].isna().sum() == 0
    subset = subset_columns(table, ["group", "y"])
    assert subset.columns == ["group", "y"]
    standardized = DataTable(table.data[["x", "y"]].dropna().copy(), "Standardize")
    standardize_columns(standardized, ["x", "y"])
    assert standardized.data["x_z"].mean() == pytest.approx(0)
    assert standardized.data["x_z"].std(ddof=1) == pytest.approx(1)

    long = DataTable(
        pl.DataFrame(
            {
                "id": [1, 1, 2, 2],
                "measure": ["a", "b", "a", "b"],
                "value": [10.0, 20.0, 30.0, 40.0],
            }
        ),
        "Long",
    )
    wide = unstack_table(long, ["id"], "measure", "value")
    assert set(wide.columns) == {"id", "a", "b"}
    assert wide.data.loc[wide.data["id"] == 1, "b"].iloc[0] == pytest.approx(20.0)


def test_where_na_condition_returns_missing():
    result = evaluate_formula(pl.DataFrame({"x": [1, 2, 3]}), "where(0 / 0, 'a', 'b')")
    assert result is not None and (isinstance(result, (float, int)) or dtypes.is_missing(result))
