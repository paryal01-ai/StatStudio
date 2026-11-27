from __future__ import annotations

from pathlib import Path

from statstudio import stats
from statstudio.io.table_io import load_table

_tables = globals().get("_tables", {})

table = _tables.get("Custom DOE")
if table is None:
    path = Path(__file__).resolve().parents[1] / "data" / "custom_doe.stbl"
    table = load_table(path)
    _tables[table.name] = table

result = stats.custom_doe.analyze_custom_design(table, "Strength")
print(result.summary)

defects = stats.custom_doe.analyze_custom_design(table, "Defects")
print(defects.summary)
