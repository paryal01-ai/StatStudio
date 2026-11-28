from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from statstudio.stats import predictive


def _regression_frame(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    frame = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    frame["y"] = 2.0 * frame["x"] - frame["z"] + rng.normal(scale=0.1, size=n)
    return frame


def _classification_frame(n: int = 20) -> pd.DataFrame:
    frame = _regression_frame(n)
    frame["group"] = np.where(np.arange(n) % 2, "b", "a")
    return frame


@pytest.mark.parametrize("validation", [-1.0, 100.0, 150.0, np.nan, np.inf, -np.inf])
def test_predictive_rejects_invalid_validation_values(validation):
    with pytest.raises(ValueError, match="finite and between"):
        predictive.cart(_regression_frame(), "y", ["x"], validation=validation)


def test_predictive_allows_training_only_validation():
    result = predictive.cart(_regression_frame(), "y", ["x"], validation=0)
    metrics = result.tables[0].frame.set_index("Metric")["Value"]
    assert "Test RMSE" not in metrics


def test_predictive_accepts_high_holdout_when_training_rows_remain():
    result = predictive.cart(_regression_frame(100), "y", ["x"], validation=98)
    metrics = result.tables[0].frame.set_index("Metric")["Value"]
    assert int(metrics["Test N"]) == 98


def test_predictive_rejects_holdout_that_leaves_too_few_training_rows():
    with pytest.raises(ValueError, match="too few training"):
        predictive.cart(_regression_frame(20), "y", ["x"], validation=99.9)


def test_automl_rejects_invalid_fold_count():
    with pytest.raises(ValueError, match="at least two cross-validation folds"):
        predictive.automl(_regression_frame(), "y", ["x"], validation=0, folds=1, rf_trees=5, rounds=5)


def test_automl_requires_two_training_observations_per_class():
    frame = _classification_frame(20)
    with pytest.raises(ValueError, match="two training observations per class"):
        predictive.automl(
            frame,
            "group",
            ["x", "z"],
            criterion="classification",
            validation=90,
            folds=2,
            rf_trees=5,
            rounds=5,
            max_iter=200,
        )


def test_automl_reports_when_no_candidate_can_be_evaluated(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(predictive, "cross_val_score", fail)
    with pytest.raises(ValueError, match="could not evaluate any candidate"):
        predictive.automl(_regression_frame(), "y", ["x"], validation=0, folds=2, rf_trees=5, rounds=5)
