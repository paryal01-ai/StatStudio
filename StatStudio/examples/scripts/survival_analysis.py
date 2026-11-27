from __future__ import annotations

from pathlib import Path

import pandas as pd

from statstudio import stats
from statstudio.core.table import DataTable

_tables = globals().get("_tables", {})

table = _tables.get("Survival")
if table is None:
    path = Path(__file__).resolve().parents[1] / "data" / "survival.csv"
    table = DataTable(pd.read_csv(path), "Survival")
    _tables[table.name] = table

result = stats.survival.kaplan_meier(table.analysis_df(), "Time", "Event", group="Group")
print(result.summary)
