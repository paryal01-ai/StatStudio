from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from statstudio.stats import encoding, forest_backend, predictive


@pytest.fixture()
def frame() -> pl.DataFrame:
    rng = np.random.default_rng(5)
    n = 60
    x = rng.normal(size=n)
    return pl.DataFrame(
        {
            "x": x,
            "cat": rng.choice(["a", "b", "c"], size=n),
            "y": np.where(x + rng.normal(0, 0.5, n) > 0, "high", "low"),
        }
    )


def test_default_backend_is_sklearn():
    assert predictive.DEFAULT_BACKEND == "sklearn"
    assert isinstance(predictive._model_wrapper("cart", True, {}), DecisionTreeClassifier)
    assert isinstance(
        predictive._model_wrapper("random_forest", True, {"trees": 5}),
        RandomForestClassifier,
    )
    assert isinstance(
        predictive._model_wrapper("xgboost", True, {"rounds": 5}),
        HistGradientBoostingClassifier,
    )


def test_invalid_backend_rejected():
    with pytest.raises(ValueError, match="Backend"):
        predictive._model_wrapper("cart", True, {}, backend="nope")


def test_ydf_backend_rejected_when_unsupported(monkeypatch):
    monkeypatch.setattr(predictive, "ydf_supported", lambda: False)
    with pytest.raises(ValueError, match="YDF is only available on Linux"):
        predictive._model_wrapper("cart", True, {}, backend="ydf")


@pytest.mark.skipif(not forest_backend.supported(), reason="YDF backend unavailable")
def test_ydf_backend_uses_estimator():
    model = predictive._model_wrapper("random_forest", True, {"trees": 5}, backend="ydf")
    assert getattr(model, "is_ydf", False)


def test_tree_defaults_run_with_sklearn(frame):
    result = predictive.random_forest(
        frame, "y", ["x", "cat"], validation=20, trees=10, seed=1
    )
    assert result.params["backend"] == "sklearn"
    assert isinstance(result.prediction_session.model, RandomForestClassifier)
    assert all(spec.encoding != encoding.NONE for spec in result.prediction_session.specs)
