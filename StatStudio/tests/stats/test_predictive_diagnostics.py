from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from statstudio.stats import predictive


@pytest.fixture()
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 80
    x = rng.normal(10, 2, n)
    z = rng.normal(5, 1, n)
    data = pd.DataFrame(
        {
            "x": x,
            "z": z,
            "y": 2 * x - z + rng.normal(0, 1, n),
            "label": np.where(x + rng.normal(0, 0.5, n) > 10, "high", "low"),
            "multi": rng.choice(["a", "b", "c"], n),
        }
    )
    return data


def _kinds(result) -> set[str]:
    return {plot.kind for plot in result.plots}


def _titles(result) -> set[str]:
    return {table.title for table in result.tables}


def test_binary_classification_diagnostics(frame):
    result = predictive.random_forest(
        frame,
        "label",
        ["x", "z"],
        criterion="classification",
        trees=25,
        validation=20,
        threshold=0.6,
        class_weight="balanced",
    )
    assert {"roc", "pr_curve", "calibration", "confusion", "line"} <= _kinds(result)
    assert {"Classification Report", "Threshold / Cost Table", "Lift / Gain"} <= _titles(result)
    assert result.params["threshold"] == pytest.approx(0.6)
    assert result.params["class_weight"] == "balanced"
    predictions = result.prediction_session.to_frame()
    assert {"Actual", "Prediction", "Probability: high", "Probability: low", "Split"} <= set(predictions.columns)
    assert len(predictions) == len(result.prediction_session.frame)
    assert set(predictions["Split"]) <= {"Train", "Test"}


def test_multiclass_classification_roc(frame):
    result = predictive.cart(
        frame,
        "multi",
        ["x", "z"],
        criterion="classification",
        validation=20,
    )
    assert "roc_ovr" in _kinds(result)
    assert "One-vs-Rest AUC" in _titles(result)
    assert "Threshold / Cost Table" not in _titles(result)
    assert "Lift / Gain" not in _titles(result)
    report = next(table for table in result.tables if table.title == "Classification Report").frame
    assert {"Macro average", "Weighted average"} <= set(report["Class"])


def test_regression_diagnostics_tree_and_partial_dependence(frame):
    result = predictive.cart(frame, "y", ["x", "z"], validation=20)
    assert {"actual_predicted", "residual_fitted", "qq", "residual_order", "tree"} <= _kinds(result)
    assert sum(plot.kind == "partial_dependence" for plot in result.plots) == 2
    tree = next(plot for plot in result.plots if plot.kind == "tree")
    assert tree.data is not None and not tree.data.empty
    summary = next(table for table in result.tables if table.title == "Model Summary").frame
    assert "Train MAPE" in set(summary["Metric"])
    predictions = result.prediction_session.to_frame()
    assert {"Actual", "Prediction", "Residual", "Split"} <= set(predictions.columns)


def test_imputation_and_learning_curve(frame):
    data = frame.copy()
    data.loc[data.index % 9 == 0, "x"] = np.nan
    result = predictive.random_forest(
        data,
        "label",
        ["x", "z"],
        criterion="classification",
        trees=15,
        validation=20,
        imputation="median",
        learning_curve=True,
    )
    assert result.params["imputation"] == "median"
    assert "learning_curve" in _kinds(result)
    assert len(result.prediction_session.frame) > int(data["x"].notna().sum()) - 1


def test_threshold_validation(frame):
    with pytest.raises(ValueError):
        predictive.cart(frame, "label", ["x", "z"], criterion="classification", threshold=1.5)


def test_categorical_imputation_modes():
    rng = np.random.default_rng(5)
    n = 30
    data = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "cat": ["a"] * 15 + ["b"] * 10 + ["c"] * 5,
            "y": rng.normal(size=n),
        }
    )
    data.loc[data.index[:4], "x"] = np.nan
    data.loc[[1, 5], "cat"] = None

    dropped, *_ = predictive._prepare(data, "y", ["x", "cat"], "regression", "drop")
    assert len(dropped) == 25
    assert "(missing)" not in set(dropped["cat"])

    for method in ("mean", "median"):
        prepared, *_ = predictive._prepare(data, "y", ["x", "cat"], "regression", method)
        assert len(prepared) == 30
        assert prepared["x"].isna().sum() == 0
        assert int((prepared["cat"] == "(missing)").sum()) == 2

    for method in ("mode", "hybrid"):
        prepared, *_ = predictive._prepare(data, "y", ["x", "cat"], "regression", method)
        assert len(prepared) == 30
        assert prepared["x"].isna().sum() == 0
        assert "(missing)" not in set(prepared["cat"])
        assert set(prepared.loc[[1, 5], "cat"]) == {"a"}

    hybrid, *_ = predictive._prepare(data, "y", ["x", "cat"], "regression", "hybrid")
    assert float(hybrid["x"].mean()) == pytest.approx(float(data["x"].mean()))
