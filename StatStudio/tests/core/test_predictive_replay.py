from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from statstudio.core import scripting
from statstudio.stats import predictive
from statstudio.stats.results import AnalysisResult


@pytest.mark.parametrize(
    ("analysis_type", "params", "fragments"),
    [
        (
            "cart",
            {"response": "y", "predictors": ["x"], "max_depth": None, "min_leaf": 2, "cp": 0.02},
            ("max_depth=None", "min_leaf=2", "cp=0.02"),
        ),
        (
            "random_forest",
            {
                "response": "y",
                "predictors": ["x"],
                "trees": 250,
                "max_features": 3,
                "min_leaf": 2,
                "max_depth": 4,
                "split_criterion": "entropy",
            },
            ("trees=250", "max_features=3", "min_leaf=2", "max_depth=4", "split_criterion='entropy'"),
        ),
        (
            "neural",
            {
                "response": "y",
                "predictors": ["x"],
                "hidden": 8,
                "decay": 0.01,
                "max_iter": 700,
                "activation": "tanh",
                "solver": "adam",
            },
            ("hidden=8", "decay=0.01", "max_iter=700", "activation='tanh'", "solver='adam'"),
        ),
        (
            "svm",
            {"response": "y", "predictors": ["x"], "c": 2.0, "gamma": "auto"},
            ("c=2.0", "gamma='auto'"),
        ),
        (
            "svm",
            {"response": "y", "predictors": ["x"], "c": 2.0, "gamma": 0.5},
            ("c=2.0", "gamma=0.5"),
        ),
        (
            "naive_bayes",
            {"response": "y", "predictors": ["x"], "var_smoothing": 0.001},
            ("var_smoothing=0.001",),
        ),
        (
            "cart",
            {
                "response": "y",
                "predictors": ["x"],
                "imputation": "median",
                "threshold": 0.6,
                "class_weight": "balanced",
                "learning_curve": True,
            },
            ("imputation='median'", "threshold=0.6", "class_weight='balanced'", "learning_curve=True"),
        ),
        (
            "xgboost",
            {
                "response": "y",
                "predictors": ["x"],
                "rounds": 40,
                "max_depth": 2,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample": 0.7,
                "min_child_weight": 3.0,
                "reg_lambda": 2.0,
                "reg_alpha": 0.5,
            },
            (
                "rounds=40",
                "max_depth=2",
                "learning_rate=0.05",
                "subsample=0.8",
                "colsample=0.7",
                "min_child_weight=3.0",
                "reg_lambda=2.0",
                "reg_alpha=0.5",
            ),
        ),
    ],
)
def test_predictive_replay_preserves_model_parameters(analysis_type, params, fragments):
    result = AnalysisResult(title="Model", analysis_type=analysis_type, params=params)
    code = scripting.analysis_code(result, "table")
    for fragment in fragments:
        assert fragment in code


def test_automl_result_and_replay_preserve_all_candidate_parameters():
    rng = np.random.default_rng(7)
    frame = pl.DataFrame(
        {
            "x": rng.normal(size=40),
            "z": rng.normal(size=40),
        }
    )
    frame["y"] = 2.0 * frame["x"] - frame["z"] + rng.normal(scale=0.1, size=40)
    result = predictive.automl(
        frame,
        "y",
        ["x", "z"],
        criterion="regression",
        validation=0,
        folds=2,
        seed=3,
        max_depth=None,
        cp=0.01,
        rf_trees=10,
        rf_max_features=1,
        rf_min_leaf=4,
        rounds=10,
        boost_depth=2,
        learning_rate=0.1,
        hidden=4,
        decay=0.01,
        max_iter=200,
        subsample=0.8,
        colsample=0.7,
        min_child_weight=3.0,
        reg_lambda=2.0,
        reg_alpha=0.5,
        activation="tanh",
        solver="adam",
    )
    assert result.params["rf_min_leaf"] == 4
    assert result.params["max_depth"] is None
    code = scripting.analysis_code(result, "table")
    for fragment in (
        "max_depth=None",
        "cp=0.01",
        "rf_trees=10",
        "rf_max_features=1",
        "rf_min_leaf=4",
        "rounds=10",
        "boost_depth=2",
        "learning_rate=0.1",
        "hidden=4",
        "decay=0.01",
        "max_iter=200",
        "subsample=0.8",
        "colsample=0.7",
        "min_child_weight=3.0",
        "reg_lambda=2.0",
        "reg_alpha=0.5",
        "activation='tanh'",
        "solver='adam'",
    ):
        assert fragment in code


def test_random_forest_replay_accepts_legacy_mtry():
    result = AnalysisResult(
        title="Model",
        analysis_type="random_forest",
        params={"response": "y", "predictors": ["x"], "mtry": 3},
    )
    code = scripting.analysis_code(result, "table")
    assert "mtry=3" in code
