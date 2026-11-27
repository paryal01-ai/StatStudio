from __future__ import annotations

from pathlib import Path

import pandas as pd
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
    original = pd.DataFrame.to_csv

    def fail(self, path, *args, **kwargs):
        Path(path).write_text("partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail)
    try:
        with pytest.raises(RuntimeError):
            export_table(sample_table, target)
    finally:
        monkeypatch.setattr(pd.DataFrame, "to_csv", original)
    assert target.read_text() == "old"
    assert not list(tmp_path.glob(".data-*.csv"))
