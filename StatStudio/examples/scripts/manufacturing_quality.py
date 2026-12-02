from __future__ import annotations

from pathlib import Path

import polars as pl

from statstudio import stats
from statstudio.core.table import DataTable

_tables = globals().get("_tables", {})

table = _tables.get("Manufacturing")
if table is None:
    path = Path(__file__).resolve().parents[1] / "data" / "manufacturing.csv"
    table = DataTable(pl.read_csv(path), "Manufacturing")
    _tables[table.name] = table

result = stats.quality.spc_chart(table.analysis_df(), "Strength", chart="imr")
print(result.summary)

grouped = stats.descriptive.describe(table.analysis_df(), ["Strength", "Defects"], group="Machine")
print(grouped.summary)
