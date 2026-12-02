from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("MPLBACKEND", "Agg")

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from polars_compat import install  # noqa: E402

install()

from statstudio.core.table import DataTable  # noqa: E402


@pytest.fixture
def sample_frame() -> pl.DataFrame:
    rng = np.random.default_rng(42)
    n = 60
    x = rng.normal(10, 2, n)
    frame = pl.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(0, 1, n),
            "z": rng.normal(5, 1, n),
            "group": rng.choice(["A", "B", "C"], n),
            "flag": rng.choice(["yes", "no"], n),
            "time": rng.exponential(10, n) + 1,
            "event": rng.choice([0, 1], n),
            "subgroup": np.repeat(np.arange(15), 4),
        }
    )
    return frame


@pytest.fixture
def sample_table(sample_frame: pl.DataFrame) -> DataTable:
    return DataTable(sample_frame, "Sample")


@pytest.fixture(autouse=True)
def _no_modal_dialogs(monkeypatch):
    try:
        from PySide6.QtWidgets import QMessageBox
    except Exception:
        return
    monkeypatch.setattr(
        QMessageBox, "information", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    )
    monkeypatch.setattr(
        QMessageBox, "warning", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    )
    monkeypatch.setattr(
        QMessageBox, "critical", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    )
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    )
