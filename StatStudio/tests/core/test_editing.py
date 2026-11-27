from __future__ import annotations

import pandas as pd

from statstudio.core.table import DataTable
from statstudio.core.transform import (
    delete_rows,
    duplicate_rows,
    find_replace,
    move_column,
    unhide_all_columns,
)


def test_duplicate_and_delete_rows(sample_table):
    original = len(sample_table)
    source = sample_table.data.index[0]
    sample_table.set_colors([source], "#ff0000")
    assert duplicate_rows(sample_table, [source]) == 1
    assert len(sample_table) == original + 1
    assert any(colour == "#ff0000" for colour in sample_table.row_colors.values())
    assert delete_rows(sample_table, [sample_table.data.index[-1]]) == 1
    assert len(sample_table) == original


def test_move_column_and_unhide(sample_table):
    columns = list(sample_table.columns)
    assert move_column(sample_table, columns[0], 1)
    assert list(sample_table.columns)[1] == columns[0]
    sample_table.hidden_columns.add(columns[1])
    unhide_all_columns(sample_table)
    assert not sample_table.hidden_columns


def test_find_replace(sample_table):
    table = DataTable(pd.DataFrame({"text": ["alpha", "Beta", "ALPHA"], "n": [1, 2, 3]}), "T")
    assert find_replace(table, ["text"], "alpha", "gamma", match_case=False) == 2
    assert table.data["text"].tolist() == ["gamma", "Beta", "gamma"]
    assert find_replace(table, ["n"], r"2", "20", regex=True) == 1
    assert table.data["n"].tolist() == [1, 20, 3]
