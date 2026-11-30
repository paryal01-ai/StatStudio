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


def test_rename_column_updates_sort_spec():
    table = DataTable(pd.DataFrame({"a": [2, 1], "b": [1, 2]}), "T")
    table.sort_by([("a", True), ("b", False)])
    table.rename_column("a", "c")
    assert table.sort_spec == [("c", True), ("b", False)]


def test_infer_specs_does_not_mutate_caller_objects():
    from statstudio.core.table import ColumnSpec, infer_specs

    spec = ColumnSpec(name="old")
    specs = {"x": spec}
    infer_specs(pd.DataFrame({"x": [1, 2]}), specs)
    assert spec.name == "old"


def test_duplicate_column_dedup_preserves_spec():
    from statstudio.core.table import ColumnSpec

    frame = pd.DataFrame([[1, 2]], columns=["a", "a"])
    table = DataTable(frame, "T", specs={"a": ColumnSpec(name="a", units="kg")})
    assert table.data.columns.tolist() == ["a", "a_2"]
    assert table.specs["a"].units == "kg"
    assert table.specs["a_2"].units == "kg"


def test_row_state_round_trip_preserves_mixed_index_types():
    frame = pd.DataFrame({"x": [1, 2]}, index=[1, "1"])
    table = DataTable(frame, "T")
    table.row_labels[1] = "integer"
    table.row_labels["1"] = "string"
    payload = table.to_payload()
    restored = DataTable.from_payload(frame, payload)
    assert restored.row_labels[1] == "integer"
    assert restored.row_labels["1"] == "string"


def test_sync_tables_keeps_table_renamed_by_name_mutation():
    from statstudio.core.project import Project
    from statstudio.core.runtime import build_namespace, sync_tables

    project = Project()
    table = DataTable(pd.DataFrame({"x": [1, 2]}), "Old")
    project.add_table(table)
    namespace = build_namespace(project)
    namespace["_tables"]["Old"].name = "New"
    sync_tables(project, namespace)
    assert project.find_table("New") is not None
    assert project.find_table("Old") is None
