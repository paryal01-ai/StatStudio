from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from statstudio.stats import forest_backend, predictive


@pytest.fixture()
def frame() -> pl.DataFrame:
    rng = np.random.default_rng(11)
    n = 80
    x = rng.normal(10, 2, n)
    z = rng.normal(5, 1, n)
    data = pl.DataFrame(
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
    assert predictions.height == result.prediction_session.frame.height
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
    class_rows = report.filter(pl.col("Class").is_in(["a", "b", "c"]))
    assert class_rows.height == 3
    assert class_rows[["Precision", "Recall", "F1", "Support"]].null_count().to_numpy().sum() == 0
    assert class_rows["Support"].sum() == 16


def test_regression_diagnostics_tree_and_partial_dependence(frame):
    result = predictive.cart(frame, "y", ["x", "z"], validation=20)
    assert {"actual_predicted", "residual_fitted", "qq", "residual_order"} <= _kinds(result)
    assert sum(plot.kind == "partial_dependence" for plot in result.plots) == 2
    summary = next(table for table in result.tables if table.title == "Model Summary").frame
    assert "Train MAPE" in set(summary["Metric"])
    predictions = result.prediction_session.to_frame()
    assert {"Actual", "Prediction", "Residual", "Split"} <= set(predictions.columns)


def test_imputation_and_learning_curve(frame):
    data = frame.clone()
    data = data.with_columns(
        pl.when(pl.int_range(pl.len()) % 9 == 0).then(None).otherwise(pl.col("x")).alias("x")
    )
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
    assert result.params["imputation"] == "median_mode"
    assert "learning_curve" in _kinds(result)
    assert result.prediction_session.frame.height > int(data["x"].is_not_null().sum()) - 1


def test_threshold_validation(frame):
    with pytest.raises(ValueError):
        predictive.cart(frame, "label", ["x", "z"], criterion="classification", threshold=1.5)


def test_categorical_imputation_modes():
    rng = np.random.default_rng(5)
    n = 30
    data = pl.DataFrame(
        {
            "x": rng.normal(size=n),
            "cat": ["a"] * 15 + ["b"] * 10 + ["c"] * 5,
            "y": rng.normal(size=n),
        }
    )
    data = data.with_columns(
        pl.when(pl.int_range(pl.len()) < 4).then(None).otherwise(pl.col("x")).alias("x")
    )
    data = data.with_columns(
        pl.when(pl.int_range(pl.len()).is_in([1, 5])).then(None).otherwise(pl.col("cat")).alias("cat")
    )

    dropped, *_ = predictive._prepare(data, "y", ["x", "cat"], "regression", "drop", model_kind="neural")
    assert dropped.height == 25
    assert "(missing)" not in set(dropped["cat"])

    for method in ("mean", "mean_mode", "median", "median_mode", "mode", "hybrid"):
        prepared, *_ = predictive._prepare(data, "y", ["x", "cat"], "regression", method, model_kind="neural")
        assert prepared.height == 30
        assert prepared["x"].is_null().sum() == 0
        assert "(missing)" not in set(prepared["cat"])
        assert set(prepared["cat"].gather([1, 5])) == {"a"}

    hybrid, *_ = predictive._prepare(data, "y", ["x", "cat"], "regression", "hybrid", model_kind="neural")
    assert float(hybrid["x"].mean()) == pytest.approx(float(data["x"].mean()))


def test_random_forest_rejects_task_incompatible_split_criterion(frame):
    with pytest.raises(ValueError, match="not supported for classification"):
        predictive.random_forest(
            frame,
            "label",
            ["x", "z"],
            criterion="classification",
            split_criterion="squared_error",
            trees=10,
            validation=20,
        )


def test_automodel_regression_cv_scores_use_positive_rmse(frame):
    result = predictive.automl(
        frame,
        "y",
        ["x", "z"],
        validation=20,
        folds=2,
        seed=3,
        rf_trees=10,
        rounds=10,
        max_iter=200,
    )
    comparison = next(table.frame for table in result.tables if table.title == "Model Comparison")
    assert "CV RMSE" in comparison.columns
    assert (comparison["CV RMSE"] >= 0).all()
    best_frame = next(table.frame for table in result.tables if table.title == "Best Model")
    best = dict(zip(best_frame["Metric"].to_list(), best_frame["Value"].to_list()))
    assert best["CV metric"] == "RMSE"
    assert float(best["CV score"]) >= 0
    folds = next(table.frame for table in result.tables if table.title == "Cross-Validation Folds")
    assert (folds["Score"] >= 0).all()
    assert "CV RMSE" in result.summary


def test_saved_predictions_avoid_reserved_column_collisions(frame):
    data = frame.rename({"z": "Prediction"}).clone()
    result = predictive.cart(data, "y", ["x", "Prediction"], validation=20)
    saved = result.prediction_session.to_frame()
    assert len(saved.columns) == len(set(saved.columns))
    assert "Prediction 2" in saved.columns


def test_classification_split_rejects_training_set_missing_a_class():
    y = np.array([0] * 9 + [1])
    with pytest.raises(ValueError, match="training split is missing one or more classes"):
        predictive._split_indices(10, y, 20.0, 1, True)


def test_shap_plots_are_added_collapsed_without_table(frame, monkeypatch):
    import sys
    import types

    fake = types.ModuleType("shap")

    class FakeExplanation:
        def __init__(self, size):
            self.values = np.zeros((size, 2), dtype=float)
            self.base_values = 0.0

    class FakeExplainer:
        def __init__(self, predict_fn, sample):
            self.predict_fn = predict_fn

        def __call__(self, sample):
            return FakeExplanation(len(sample))

    class FakeTreeExplainer:
        expected_value = 0.0

        def __init__(self, model, model_output=None):
            pass

        def shap_values(self, sample):
            return np.zeros((len(sample), 2), dtype=float)

    fake.Explainer = FakeExplainer
    fake.TreeExplainer = FakeTreeExplainer
    monkeypatch.setitem(sys.modules, "shap", fake)

    result = predictive.cart(frame, "y", ["x", "z"], validation=20)
    kinds = {"shap_importance", "shap_summary", "shap_waterfall"}
    shap_plots = [plot for plot in result.plots if plot.kind in kinds]
    assert {plot.kind for plot in shap_plots} == kinds
    assert all(plot.collapsed is True for plot in shap_plots)
    assert all(plot.include_in_report is False for plot in shap_plots)
    waterfall = next(plot for plot in shap_plots if plot.kind == "shap_waterfall")
    assert {"Feature", "SHAP", "Value"} <= set(waterfall.data.columns)
    assert np.isfinite(float(waterfall.params["base_value"]))
    assert "SHAP Importance" not in _titles(result)


def test_shap_waterfall_uses_original_labels_and_values(monkeypatch):
    import sys
    import types

    fake = types.ModuleType("shap")

    class FakeExplanation:
        def __init__(self, size):
            self.values = np.full((size, 2), 0.1, dtype=float)
            self.base_values = 0.0

    class FakeExplainer:
        def __init__(self, predict_fn, sample):
            self.predict_fn = predict_fn

        def __call__(self, sample):
            return FakeExplanation(len(sample))

    class FakeTreeExplainer:
        expected_value = 0.0

        def __init__(self, model, model_output=None):
            pass

        def shap_values(self, sample):
            return np.full((len(sample), 2), 0.1, dtype=float)

    fake.Explainer = FakeExplainer
    fake.TreeExplainer = FakeTreeExplainer
    monkeypatch.setitem(sys.modules, "shap", fake)

    rng = np.random.default_rng(7)
    n = 60
    data = pl.DataFrame(
        {
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "y": rng.choice([0, 1], n),
        }
    )
    result = predictive.cart(data, "y", ["x", "z"], validation=20)
    waterfall = next(plot for plot in result.plots if plot.kind == "shap_waterfall")
    labels = list(waterfall.data["Feature"])
    assert set(labels) == {"x", "z"}
    assert all(isinstance(value, (int, float, np.floating)) for value in waterfall.data["Value"])


def test_model_summary_uses_display_names(frame):
    result = predictive.cart(frame, "y", ["x", "z"], validation=20)
    summary = next(table.frame for table in result.tables if table.title == "Model Summary")
    assert summary.filter(pl.col("Metric") == "Model")["Value"].item(0) == "Decision Tree"

    binary = frame.with_columns((pl.col("x") > pl.col("x").median()).cast(pl.Int64).alias("target"))
    svm_result = predictive.svm_model(binary, "target", ["x", "z"], validation=20)
    svm_summary = next(table.frame for table in svm_result.tables if table.title == "Model Summary")
    assert svm_summary.filter(pl.col("Metric") == "Model")["Value"].item(0) == "Support Vector Machine"


def test_random_forest_max_features_defaults_and_mapping(frame):
    from sklearn.ensemble import RandomForestClassifier

    binary = frame.with_columns((pl.col("x") > pl.col("x").median()).cast(pl.Int64).alias("target"))
    default = predictive.random_forest(binary, "target", ["x", "z"], validation=20, trees=10, seed=1)
    model = default.prediction_session.model
    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 10
    assert model.max_features in {"sqrt", "log2", None} or isinstance(model.max_features, (int, float))

    all_features = predictive.random_forest(
        binary, "target", ["x", "z"], validation=20, trees=10, seed=1, max_features="all"
    )
    assert all_features.prediction_session.model.max_features is None

    fixed = predictive.random_forest(
        binary, "target", ["x", "z"], validation=20, trees=10, seed=1, max_features=1
    )
    assert fixed.prediction_session.model.max_features == 1

    legacy = predictive.random_forest(
        binary, "target", ["x", "z"], validation=20, trees=10, seed=1, mtry=1
    )
    assert legacy.prediction_session.model.max_features == 1


@pytest.mark.skipif(not forest_backend.supported(), reason="YDF backend unavailable")
def test_random_forest_ydf_backend_keeps_backend_params(frame):
    binary = frame.with_columns((pl.col("x") > pl.col("x").median()).cast(pl.Int64).alias("target"))
    result = predictive.random_forest(
        binary, "target", ["x", "z"], validation=20, trees=10, seed=1, backend="ydf"
    )
    model = result.prediction_session.model
    assert getattr(model, "is_ydf", False)
    assert model.params["max_features"] == "auto"
    assert result.params["backend"] == "ydf"


def test_svm_pipeline_scales_features_and_target(frame):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, SVR

    binary = frame.with_columns((pl.col("x") > pl.col("x").median()).cast(pl.Int64).alias("target"))
    classifier = predictive.svm_model(binary, "target", ["x", "z"], validation=20)
    model = classifier.prediction_session.model
    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["scale"], StandardScaler)
    assert isinstance(model.named_steps["model"], SVC)

    regressor = predictive.svm_model(frame, "y", ["x", "z"], validation=20)
    model = regressor.prediction_session.model
    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["scale"], StandardScaler)
    final = model.named_steps["model"]
    assert isinstance(final, TransformedTargetRegressor)
    assert isinstance(final.regressor, SVR)
    assert isinstance(final.transformer, StandardScaler)


def test_target_encoding_cv_caveat_is_reported(frame):
    encodings = [{"column": "multi", "role": "nominal", "encoding": "target"}]
    result = predictive.cart(
        frame.with_columns((pl.col("x") > pl.col("x").median()).cast(pl.Int64).alias("target")),
        "target",
        ["x", "multi"],
        validation=20,
        encodings=encodings,
    )
    assert "optimistic" in result.notes


def test_shap_waterfall_prediction_matches_base_plus_total(monkeypatch):
    import sys
    import types

    fake = types.ModuleType("shap")

    class FakeExplanation:
        def __init__(self, size):
            self.values = np.full((size, 2), 0.2, dtype=float)
            self.base_values = 0.6

    class FakeExplainer:
        def __init__(self, predict_fn, sample):
            self.predict_fn = predict_fn

        def __call__(self, sample):
            return FakeExplanation(len(sample))

    class FakeTreeExplainer:
        expected_value = 0.6

        def __init__(self, model, model_output=None):
            pass

        def shap_values(self, sample):
            return np.full((len(sample), 2), 0.2, dtype=float)

    fake.Explainer = FakeExplainer
    fake.TreeExplainer = FakeTreeExplainer
    monkeypatch.setitem(sys.modules, "shap", fake)

    rng = np.random.default_rng(9)
    n = 60
    data = pl.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n), "y": rng.choice([0, 1], n)})
    result = predictive.cart(data, "y", ["x", "z"], validation=20)
    waterfall = next(plot for plot in result.plots if plot.kind == "shap_waterfall")
    base = float(waterfall.params["base_value"])
    prediction = float(waterfall.params["prediction"])
    total = float(waterfall.data["SHAP"].sum())
    assert base == pytest.approx(0.6)
    assert prediction == pytest.approx(base + total)
