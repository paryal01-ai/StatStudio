from __future__ import annotations

from pathlib import Path

import polars as pl

from statstudio import stats
from statstudio.core.table import DataTable

PREDICTORS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

_tables = globals().get("_tables", {})

table = _tables.get("Titanic")
if table is None:
    path = Path(__file__).resolve().parents[1] / "data" / "titanic.csv"
    table = DataTable(pl.read_csv(path), "Titanic")
    _tables[table.name] = table

result = stats.predictive.random_forest(
    table.analysis_df(),
    "Survived",
    PREDICTORS,
    criterion="classification",
    trees=300,
    min_leaf=2,
    validation=20,
    seed=42,
)
print(result.summary)
