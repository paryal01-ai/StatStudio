from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from statstudio.io.export import atomic_write, export_table


def test_atomic_write_preserves_existing_file_on_failure(tmp_path):
    target = tmp_path / "data.csv"
    target.write_text("old")
    with pytest.raises(RuntimeError):
        atomic_write(target, lambda path: (_ for _ in ()).throw(RuntimeError("boom")))
    assert target.read_text() == "old"
    assert not list(tmp_path.glob(".data-*.csv"))


def test_export_failure_preserves_existing_file(tmp_path, sample_table, monkeypatch):
    target = tmp_path / "data.csv"
    target.write_text("old")
    original = pl.DataFrame.write_csv

    def fail(self, path, *args, **kwargs):
        Path(path).write_text("partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(pl.DataFrame, "write_csv", fail)
    try:
        with pytest.raises(RuntimeError):
            export_table(sample_table, target)
    finally:
        monkeypatch.setattr(pl.DataFrame, "write_csv", original)
    assert target.read_text() == "old"
    assert not list(tmp_path.glob(".data-*.csv"))


def test_atomic_write_reports_missing_directory(tmp_path):
    from statstudio.io.export import ExportError

    target = tmp_path / "missing" / "data.csv"
    with pytest.raises(ExportError, match="Could not create"):
        atomic_write(target, lambda path: path.write_text("x"))


def test_json_export_replaces_non_finite_values(tmp_path, sample_table):
    import json
    import numpy as np

    frame = sample_table.data.copy()
    frame.loc[frame.index[0], "x"] = np.inf
    frame.loc[frame.index[1], "x"] = -np.inf
    from statstudio.core.table import DataTable

    table = DataTable(frame, "T")
    target = export_table(table, tmp_path / "data.json")
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload[0]["x"] is None
    assert payload[1]["x"] is None


def test_xlsm_export_is_rejected(tmp_path, sample_table):
    from statstudio.io.export import ExportError

    with pytest.raises(ExportError, match="xlsm"):
        export_table(sample_table, tmp_path / "data.xlsm")
