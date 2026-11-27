from __future__ import annotations

from pathlib import Path

import pandas as pd

from statstudio import stats
from statstudio.core.table import DataTable

_tables = globals().get("_tables", {})

table = _tables.get("Gage R&R")
if table is None:
    path = Path(__file__).resolve().parents[1] / "data" / "gage_rr.csv"
    table = DataTable(pd.read_csv(path), "Gage R&R")
    _tables[table.name] = table

result = stats.quality.gage_rr(table.analysis_df(), "Measurement", "Part", "Operator")
print(result.summary)
