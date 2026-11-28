from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine

from statstudio.core.project import Project
from statstudio.core.table import DataTable, TableScript
from statstudio.io.sample_data import load_sample
from statstudio.io.table_io import save_table
from statstudio.stats import custom_doe

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DATA_DIR = EXAMPLES / "data"
PROJECT_DIR = EXAMPLES / "projects"
SCRIPT_DIR = EXAMPLES / "scripts"
TITANIC_SOURCE = ROOT / "validation" / "parity" / "data" / "titanic.csv"

SLUGS = {
    "Manufacturing": "manufacturing",
    "Gage R&R": "gage_rr",
    "Predictive": "predictive",
    "Survival": "survival",
    "Time Series": "time_series",
    "Iris": "iris",
    "Wine": "wine",
    "Breast Cancer": "breast_cancer",
    "Diabetes": "diabetes",
    "Custom DOE": "custom_doe",
    "Titanic": "titanic",
}

PROJECTS = [
    ("manufacturing_quality", "Manufacturing Quality", "Manufacturing", "manufacturing_quality.py"),
    ("gage_rr", "Gage R&R Study", "Gage R&R", "gage_rr.py"),
    ("predictive_churn", "Predictive Churn", "Predictive", "predictive_churn.py"),
    ("survival_analysis", "Survival Analysis", "Survival", "survival_analysis.py"),
    ("time_series_forecast", "Time Series Forecast", "Time Series", "time_series_forecast.py"),
    ("iris_pca", "Iris PCA", "Iris", "iris_pca.py"),
    ("custom_doe", "Custom DOE", "Custom DOE", "custom_doe.py"),
    ("titanic_random_forest", "Titanic Random Forest", "Titanic", "titanic_random_forest.py"),
]


def _sklearn_table(loader, name: str, target: str, labels: list[str] | None = None) -> DataTable:
    bunch = loader(as_frame=True)
    frame = bunch.frame.copy()
    features = [column for column in frame.columns if column != "target"]
    values = frame.pop("target")
    if labels is not None:
        values = values.map(dict(enumerate(labels)))
    frame[target] = values
    table = DataTable(frame[features + [target]], name)
    table.source = f"scikit-learn {loader.__name__} (BSD-3-Clause)"
    if labels is not None:
        table.specs[target].modeling_type = "nominal"
    return table


def _titanic_table() -> DataTable:
    source = TITANIC_SOURCE if TITANIC_SOURCE.exists() else DATA_DIR / "titanic.csv"
    if not source.exists():
        raise FileNotFoundError(f"Titanic source data not found: {source}")
    columns = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    frame = pd.read_csv(source).loc[:, columns].copy()
    frame["Age"] = frame["Age"].fillna(frame["Age"].median())
    frame["Embarked"] = frame["Embarked"].fillna("Unknown")
    table = DataTable(frame, "Titanic")
    table.source = "Kaggle Titanic dataset; cleaned modeling subset"
    for column in ("Survived", "Pclass", "Sex", "Embarked"):
        table.specs[column].modeling_type = "nominal"
    table.specs["Age"].units = "years"
    table.specs["Fare"].units = "fare"
    table.specs["Age"].notes = "Median-imputed for the modeling example."
    table.specs["Embarked"].notes = "Missing values filled with Unknown."
    return table


def _custom_doe_table() -> DataTable:
    factors = [
        custom_doe.CustomFactor("Temperature", role="continuous", low=160, high=200, units="C"),
        custom_doe.CustomFactor("Time", role="continuous", low=10, high=20, units="min"),
        custom_doe.CustomFactor("Material", role="categorical", levels=["A", "B", "C"]),
    ]
    spec = custom_doe.CustomDesignSpec(
        factors=factors,
        responses=[
            custom_doe.ResponseSpec("Strength", goal="Maximize", lower=40, upper=70, units="MPa"),
            custom_doe.ResponseSpec("Defects", goal="Minimize", lower=0, upper=8),
        ],
        terms=custom_doe.default_terms(factors),
        criterion="D",
        runs=18,
        block_size=6,
        seed=17,
        starts=1,
        name="Custom DOE",
    )
    table = custom_doe.build_custom_design(spec)
    rng = np.random.default_rng(77)
    temperature = table.data["Temperature"].to_numpy(dtype=float)
    time = table.data["Time"].to_numpy(dtype=float)
    material = table.data["Material"].astype(str).to_numpy()
    material_effect = np.where(material == "B", 2.0, np.where(material == "C", -1.5, 0.0))
    strength = 50 + 0.20 * (temperature - 180) - 0.55 * (time - 15) + material_effect
    strength += 0.02 * (temperature - 180) * (time - 15) + rng.normal(0, 0.8, len(table))
    defects = 3.0 - 0.035 * (temperature - 180) + 0.08 * (time - 15) - 0.4 * material_effect
    defects = np.clip(defects + rng.normal(0, 0.3, len(table)), 0, None)
    table.data["Strength"] = np.round(strength, 3)
    table.data["Defects"] = np.round(defects, 2)
    table.name = "Custom DOE"
    table.source = "Generated custom D-optimal design"
    return table


def _write_table(table: DataTable) -> None:
    slug = SLUGS[table.name]
    table.data.to_csv(DATA_DIR / f"{slug}.csv", index=False)
    save_table(table, DATA_DIR / f"{slug}.stbl")


def _write_projects(tables: dict[str, DataTable]) -> None:
    for slug, title, table_name, script_name in PROJECTS:
        script = (SCRIPT_DIR / script_name).read_text(encoding="utf-8")
        table = tables[table_name].copy()
        table.scripts.append(TableScript(name=script_name, code=script, role="analysis"))
        project = Project(name=title, tables=[table])
        project.scripts[script_name] = script
        project.save(PROJECT_DIR / f"{slug}.sst")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)

    tables = {
        "Manufacturing": load_sample("Manufacturing"),
        "Gage R&R": load_sample("Gage R&R"),
        "Predictive": load_sample("Predictive"),
        "Survival": load_sample("Survival"),
        "Time Series": load_sample("Time Series"),
        "Iris": _sklearn_table(load_iris, "Iris", "Species", ["setosa", "versicolor", "virginica"]),
        "Wine": _sklearn_table(load_wine, "Wine", "Cultivar", ["class_0", "class_1", "class_2"]),
        "Breast Cancer": _sklearn_table(
            load_breast_cancer,
            "Breast Cancer",
            "Diagnosis",
            ["malignant", "benign"],
        ),
        "Diabetes": _sklearn_table(load_diabetes, "Diabetes", "DiseaseProgression"),
        "Custom DOE": _custom_doe_table(),
        "Titanic": _titanic_table(),
    }

    for name, table in tables.items():
        table.source = table.source or f"Example dataset: {name}"
        _write_table(table)

    _write_projects(tables)
    print(f"Wrote {len(tables)} datasets and {len(PROJECTS)} projects under {EXAMPLES}.")


if __name__ == "__main__":
    main()
