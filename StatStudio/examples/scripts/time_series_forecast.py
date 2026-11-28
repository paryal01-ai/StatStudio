from __future__ import annotations

from pathlib import Path

import pandas as pd

from statstudio import stats
from statstudio.core.table import DataTable

_tables = globals().get("_tables", {})

table = _tables.get("Time Series")
if table is None:
    path = Path(__file__).resolve().parents[1] / "data" / "time_series.csv"
    table = DataTable(pd.read_csv(path), "Time Series")
    _tables[table.name] = table

result = stats.timeseries.time_series_summary(table.analysis_df(), "Sales", period=7)
print(result.summary)

decomposition = stats.timeseries.decomposition(table.analysis_df(), "Sales", period=7)
print(decomposition.summary)

forecast = stats.timeseries.forecast(table.analysis_df(), "Sales", method="auto", period=7, horizon=14)
print(forecast.summary)
print(forecast.tables[0].frame.tail() if forecast.tables else "")
