from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from statstudio.core import runtime
from statstudio.core.project import Project
from statstudio.io.table_io import load_table

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
DATA = EXAMPLES / "data"
PROJECTS = EXAMPLES / "projects"
SCRIPTS = EXAMPLES / "scripts"

DATASETS = [
    "manufacturing",
    "gage_rr",
    "predictive",
    "survival",
    "time_series",
    "iris",
    "wine",
    "breast_cancer",
    "diabetes",
    "custom_doe",
    "titanic",
]

PROJECT_SCRIPTS = {
    "manufacturing_quality.sst": ("Manufacturing", "manufacturing_quality.py"),
    "gage_rr.sst": ("Gage R&R", "gage_rr.py"),
    "predictive_churn.sst": ("Predictive", "predictive_churn.py"),
    "survival_analysis.sst": ("Survival", "survival_analysis.py"),
    "time_series_forecast.sst": ("Time Series", "time_series_forecast.py"),
    "iris_pca.sst": ("Iris", "iris_pca.py"),
    "custom_doe.sst": ("Custom DOE", "custom_doe.py"),
    "titanic_random_forest.sst": ("Titanic", "titanic_random_forest.py"),
}


@pytest.mark.parametrize("slug", DATASETS)
def test_example_data_pairs(slug):
    frame = pd.read_csv(DATA / f"{slug}.csv")
    table = load_table(DATA / f"{slug}.stbl")
    assert list(frame.columns) == table.columns
    assert frame.shape == table.shape


@pytest.mark.parametrize("filename,expected", PROJECT_SCRIPTS.items())
def test_example_projects(filename, expected):
    table_name, script_name = expected
    project = Project.load(PROJECTS / filename)
    assert [table.name for table in project.tables] == [table_name]
    assert script_name in project.scripts
    assert [script.name for script in project.tables[0].scripts] == [script_name]


@pytest.mark.parametrize("script", sorted(SCRIPTS.glob("*.py")), ids=lambda path: path.name)
def test_example_scripts_run(script):
    namespace = runtime.build_namespace(Project())
    namespace["__file__"] = str(script)
    output, ok = runtime.execute_code(
        script.read_text(encoding="utf-8"),
        namespace,
        filename=str(script),
        capture_errors=True,
    )
    assert ok, output
    assert namespace["result"].analysis_type


@pytest.mark.parametrize("filename,expected", PROJECT_SCRIPTS.items())
def test_project_scripts_run(filename, expected):
    _table_name, script_name = expected
    project = Project.load(PROJECTS / filename)
    namespace = runtime.build_namespace(project)
    output, ok = runtime.execute_code(
        project.scripts[script_name],
        namespace,
        filename=f"<project:{filename}>",
        capture_errors=True,
    )
    assert ok, output
    assert "result" in namespace


def _run_script(name):
    script = SCRIPTS / name
    namespace = runtime.build_namespace(Project())
    namespace["__file__"] = str(script)
    output, ok = runtime.execute_code(
        script.read_text(encoding="utf-8"),
        namespace,
        filename=str(script),
        capture_errors=True,
    )
    assert ok, output
    return namespace


def test_titanic_random_forest_metrics():
    result = _run_script("titanic_random_forest.py")["result"]
    summary = next(table.frame for table in result.tables if table.title == "Model Summary")
    accuracy = float(summary.loc[summary["Metric"] == "Test Accuracy", "Value"].iloc[0])
    assert accuracy >= 0.65
    assert any(table.title == "Confusion Matrix" for table in result.tables)


def test_titanic_generator_uses_checked_in_fallback(monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("generate_examples_test", EXAMPLES / "generate_examples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "TITANIC_SOURCE", ROOT / "validation" / "missing" / "titanic.csv")
    table = module._titanic_table()
    assert len(table) > 0
    assert "Survived" in table.columns


def test_custom_doe_analysis():
    result = _run_script("custom_doe.py")["result"]
    assert result.analysis_type == "custom_doe_analysis"
    evaluation = next(table.frame for table in result.tables if table.title == "Design Evaluation")
    assert float(evaluation.loc[evaluation["Metric"] == "D-efficiency (%)", "Value"].iloc[0]) > 0
