from __future__ import annotations

from pathlib import Path

import pandas as pd

from statstudio import stats
from statstudio.core.table import DataTable

FEATURES = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]

_tables = globals().get("_tables", {})

table = _tables.get("Iris")
if table is None:
    path = Path(__file__).resolve().parents[1] / "data" / "iris.csv"
    table = DataTable(pd.read_csv(path), "Iris")
    _tables[table.name] = table

result = stats.multivariate.pca(table.analysis_df(), FEATURES, n_components=2, standardize=True)
print(result.summary)
