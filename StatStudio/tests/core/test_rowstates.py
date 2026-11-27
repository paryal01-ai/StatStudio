from __future__ import annotations

import pandas as pd

from statstudio.core.project import Project
from statstudio.core.table import DataTable
from statstudio.core.transform import add_formula_column


def test_row_states_and_plot_df(sample_table):
    first, second = sample_table.data.index[:2]
    sample_table.set_hidden([first])
    sample_table.set_excluded([second])
    sample_table.set_labels([first], "keep an eye on this")
    sample_table.set_colors([first], "#ff0000")
    sample_table.set_markers([first], "square")
    assert first in sample_table.hidden_rows
    assert first not in sample_table.plot_df().index
    assert second not in sample_table.plot_df().index
    assert sample_table.row_state(first)["label"] == "keep an eye on this"
    sample_table.clear_row_states()
    assert not sample_table.hidden_rows


def test_row_state_persistence(tmp_path, sample_table):
    first = sample_table.data.index[0]
    sample_table.set_hidden([first])
    sample_table.set_labels([first], "labelled")
    project = Project(name="Row state project", tables=[sample_table])
    path = project.save(tmp_path / "rows.sst")
    loaded = Project.load(path)
    table = loaded.tables[0]
    assert first in table.hidden_rows
    assert table.row_labels[first] == "labelled"


def test_formula_recompute(sample_table):
    sample_table.add_column("double_x", sample_table.data["x"] * 2)
    add_formula_column(sample_table, "triple", 'col("x") * 3')
    row = sample_table.data.index[0]
    sample_table.data.at[row, "x"] = 100.0
    sample_table.recompute_formulas()
    assert sample_table.data.at[row, "triple"] == 300.0


def test_modeling_types():
    frame = pd.DataFrame({"code": [1, 2, 3, 4], "value": [1.0, 2.0, 3.0, 4.0]})
    table = DataTable(frame, "Coded")
    table.set_modeling_type("code", "nominal")
    typed = table.analysis_df(honor_modeling=True)
    assert not pd.api.types.is_numeric_dtype(typed["code"])
    assert pd.api.types.is_numeric_dtype(typed["value"])


def test_table_duplicate_and_rename():
    frame = pd.DataFrame({"a": [1, 2, 3]})
    project = Project(tables=[DataTable(frame, "One")])
    clone = project.duplicate_table(project.tables[0], "One Copy")
    assert clone.name == "One Copy"
    project.rename_table(clone, "Renamed")
    assert clone.name == "Renamed"


def test_convert_column():
    frame = pd.DataFrame({"code": ["1", "2", "bad", None]})
    table = DataTable(frame, "Convert")
    lost = table.convert_column("code", "numeric")
    assert lost == 1
    assert pd.api.types.is_numeric_dtype(table.data["code"])
    assert table.specs["code"].modeling_type == "continuous"
    table.convert_column("code", "text")
    assert table.specs["code"].modeling_type == "nominal"
