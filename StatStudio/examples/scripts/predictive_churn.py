from __future__ import annotations

from pathlib import Path

import pandas as pd

from statstudio import stats
from statstudio.core.table import DataTable

_tables = globals().get("_tables", {})

table = _tables.get("Predictive")
if table is None:
    path = Path(__file__).resolve().parents[1] / "data" / "predictive.csv"
    table = DataTable(pd.read_csv(path), "Predictive")
    _tables[table.name] = table

result = stats.predictive.random_forest(
    table.analysis_df(),
    "Churn",
    ["Age", "Income", "Tenure"],
    criterion="classification",
    trees=250,
    validation=20,
    seed=42,
)
print(result.summary)
