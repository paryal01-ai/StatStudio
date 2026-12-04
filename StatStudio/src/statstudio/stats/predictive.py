from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, learning_curve, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from statstudio.core import dtypes
from statstudio.core.parallel import configured_workers
from statstudio.stats.encoding import (
    NONE,
    ColumnEncoder,
    EncodingSpec,
    fit_encoders,
    resolve_specs,
    transform_frame,
    transform_frame_polars,
)
from statstudio.stats.forest_backend import YDFEstimator, is_tree_kind, supported as ydf_supported
from statstudio.stats.results import AnalysisResult

DEFAULT_PREDICTORS = "__default__"
DEFAULT_BACKEND = "sklearn"
BACKENDS = frozenset({"sklearn", "ydf"})
TREE_DISPLAY_DEPTH = 4

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "cart": "Decision Tree",
    "random_forest": "Random Forest",
    "neural": "Neural Network",
    "svm": "Support Vector Machine",
    "naive_bayes": "Naive Bayes",
    "xgboost": "Gradient Boosting",
    "automl": "Auto Model",
}


@dataclass
class PredictionSession:
    """Fitted predictive model plus the data needed to save predictions."""

    title: str
    response: str
    frame: pl.DataFrame
    encoded: pl.DataFrame | np.ndarray
    model: Any
    feature_names: list[str]
    classification: bool
    label_map: dict[int, str] | None
    threshold: float
    train_idx: np.ndarray
    test_idx: np.ndarray
    grouping: dict[str, list[str]] = field(default_factory=dict)
    encoders: dict[str, ColumnEncoder] = field(default_factory=dict, repr=False)
    specs: list[EncodingSpec] = field(default_factory=list, repr=False)

    def to_frame(self) -> pl.DataFrame:
        def unique_name(base: str, used: set[str]) -> str:
            if base not in used:
                used.add(base)
                return base
            index = 2
            while f"{base} {index}" in used:
                index += 1
            name = f"{base} {index}"
            used.add(name)
            return name

        frame = self.frame.clone()
        used = set(frame.columns)
        actual_name = "Actual"
        if self.response in frame.columns and self.response != actual_name:
            actual_name = unique_name("Actual", used)
            frame = frame.rename({self.response: actual_name})
        split_name = unique_name("Split", used)
        split = np.full(frame.height, "Train", dtype=object)
        if len(self.test_idx):
            split[np.asarray(self.test_idx, dtype=int)] = "Test"
        frame = frame.with_columns(pl.Series(split_name, split))
        prediction_name = unique_name("Prediction", used)
        if self.classification:
            probability = None
            if hasattr(self.model, "predict_proba"):
                try:
                    probability = np.asarray(self.model.predict_proba(self.encoded))
                except Exception:
                    probability = None
            raw_classes = getattr(self.model, "classes_", None)
            if raw_classes is None:
                raw_classes = np.arange(probability.shape[1]) if probability is not None else []
            classes = np.asarray(raw_classes, dtype=int)
            if probability is not None and probability.ndim == 2 and probability.shape[1] == 2 and len(classes) == 2:
                predicted = np.where(probability[:, 1] >= self.threshold, int(classes[1]), int(classes[0]))
            else:
                predicted = np.asarray(self.model.predict(self.encoded)).astype(int)
            display = self.label_map or {}
            frame = frame.with_columns(
                pl.Series(prediction_name, [display.get(int(value), value) for value in predicted], dtype=pl.Object)
            )
            if probability is not None and probability.ndim == 2:
                additions = []
                for index in range(probability.shape[1]):
                    class_id = int(classes[index]) if index < len(classes) else index
                    label = display.get(class_id, str(class_id))
                    additions.append(pl.Series(unique_name(f"Probability: {label}", used), probability[:, index]))
                if additions:
                    frame = frame.with_columns(additions)
        else:
            predicted = np.asarray(self.model.predict(self.encoded), dtype=float)
            frame = frame.with_columns(pl.Series(prediction_name, predicted))
            actual = frame[actual_name].cast(pl.Float64, strict=False).to_numpy()
            residual_name = unique_name("Residual", used)
            frame = frame.with_columns(pl.Series(residual_name, actual - predicted))
        return frame


def _label_text(value: Any) -> str | None:
    if value is None or dtypes.is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return str(int(number)) if number.is_integer() else repr(number)
    return str(value)


def _is_classification(series: pl.Series) -> bool:
    if dtypes.is_boolean(series.dtype):
        return True
    if not dtypes.is_numeric(series.dtype):
        return True
    unique = series.drop_nulls().n_unique()
    if unique == 2:
        return True
    return unique <= 10 and not dtypes.is_float(series.dtype)


def _normalize_imputation(imputation: str | None) -> str:
    value = str(imputation or "drop").strip().lower()
    aliases = {
        "mean": "mean_mode",
        "hybrid": "mean_mode",
        "mode": "mean_mode",
        "median": "median_mode",
    }
    value = aliases.get(value, value)
    if value not in {"drop", "mean_mode", "median_mode"}:
        raise ValueError(
            "Missing-value handling must be Drop rows, Mean + Mode, or Median + Mode."
        )
    return value


def _tree_default_predictor(series: pl.Series) -> bool:
    if dtypes.is_numeric(series.dtype) or dtypes.is_boolean(series.dtype):
        return True
    return int(series.drop_nulls().n_unique()) <= 50


def _normalize_backend(backend: str | None) -> str:
    value = str(backend or DEFAULT_BACKEND).strip().lower()
    if value not in BACKENDS:
        raise ValueError("Backend must be scikit-learn or YDF.")
    if value == "ydf" and not ydf_supported():
        raise ValueError(
            "YDF is only available on Linux with the optional 'ydf' package installed."
        )
    return value


def _prepare(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str] | None,
    criterion: str = "auto",
    imputation: str = "drop",
    validation: float = 0.0,
    seed: int = 42,
    encodings: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    model_kind: str = "cart",
    backend: str = DEFAULT_BACKEND,
) -> tuple[
    pl.DataFrame,
    pl.DataFrame | np.ndarray,
    np.ndarray,
    bool,
    list[str],
    dict[int, str] | None,
    np.ndarray,
    np.ndarray,
    dict[str, ColumnEncoder],
    dict[str, list[str]],
    list[EncodingSpec],
]:
    if response not in df.columns:
        raise KeyError(response)
    backend = _normalize_backend(backend)
    raw_features = backend == "ydf" and is_tree_kind(model_kind)
    if not predictors:
        if is_tree_kind(model_kind):
            predictors = [c for c in df.columns if c != response and _tree_default_predictor(df[c])]
        else:
            numeric = [c for c in df.columns if c != response and dtypes.is_numeric(df[c].dtype)]
            predictors = numeric
    predictors = [p for p in predictors if p != response and p in df.columns]
    if not predictors:
        raise ValueError("Choose at least one predictor.")
    imputation = _normalize_imputation(imputation)
    frame = df.select([response] + predictors)
    frame = frame.drop_nulls(subset=[response])
    if dtypes.is_float(frame.schema[response]):
        frame = frame.filter(frame[response].is_not_nan())
    if criterion == "classification":
        classification = True
    elif criterion == "regression":
        classification = False
    else:
        classification = _is_classification(frame[response])
    label_map: dict[int, str] | None = None
    class_labels: list[str] | None = None
    if classification:
        text_values = [_label_text(value) for value in frame[response].to_list()]
        classes = sorted({value for value in text_values if value is not None})
        mapping = {label: index for index, label in enumerate(classes)}
        label_map = {index: label for label, index in mapping.items()}
        class_labels = [label_map[index] for index in range(len(classes))]
        y_array = np.asarray([mapping.get(value, -1) for value in text_values], dtype=int)
    else:
        y_array = frame[response].cast(pl.Float64, strict=False).to_numpy()
        mask = np.isfinite(y_array)
        frame = frame.filter(pl.Series(mask))
        y_array = y_array[mask]
        if frame.height < 10:
            raise ValueError("At least ten complete numeric response rows are required.")

    specs = resolve_specs(
        frame,
        predictors,
        encodings,
        model_family=model_kind if raw_features else "",
    )
    if raw_features:
        train_idx, test_idx = _split_indices(frame.height, y_array, validation, seed, classification)
        encoders = fit_encoders(
            frame,
            specs,
            train_idx,
            y_array,
            classification=classification,
            class_labels=class_labels,
        )
        is_train = np.zeros(len(frame), dtype=bool)
        is_train[np.asarray(train_idx, dtype=int)] = True
        X, feature_names, grouping = transform_frame_polars(frame, specs, encoders, y_array, is_train)
        return (
            frame,
            X,
            np.asarray(y_array),
            classification,
            feature_names,
            label_map,
            train_idx,
            test_idx,
            encoders,
            grouping,
            specs,
        )
    if any(spec.encoding == NONE for spec in specs):
        raise ValueError(
            "The 'None (no encoding)' option is only available for the YDF tree backend; "
            "choose an encoding for scikit-learn models."
        )
    numeric_predictors = [spec.column for spec in specs if spec.role == "continuous"]
    categorical_predictors = [spec.column for spec in specs if spec.role != "continuous"]

    if imputation == "drop":
        completeness = []
        for predictor in predictors:
            complete = pl.col(predictor).is_not_null()
            if dtypes.is_float(frame.schema[predictor]):
                complete = complete & pl.col(predictor).is_not_nan()
            completeness.append(complete)
        keep = (
            frame.select(pl.all_horizontal(completeness))
            .to_series()
            .to_numpy()
        )
        frame = frame.filter(pl.Series(keep))
        y_array = y_array[keep]
        if frame.height < 10:
            raise ValueError("At least ten complete rows are required.")
        train_idx, test_idx = _split_indices(frame.height, y_array, validation, seed, classification)
    else:
        train_idx, test_idx = _split_indices(frame.height, y_array, validation, seed, classification)
        stats_frame = _take_rows(frame, train_idx) if len(train_idx) else frame
        for predictor in numeric_predictors:
            series = stats_frame[predictor].cast(pl.Float64, strict=False)
            if imputation == "median_mode":
                fill = series.median()
            else:
                fill = series.mean()
            if fill is None or not np.isfinite(fill):
                fill = 0.0
            frame = frame.with_columns(pl.col(predictor).cast(pl.Float64, strict=False).fill_null(fill))
        for predictor in categorical_predictors:
            observed = stats_frame[predictor].drop_nulls()
            if observed.len():
                counts = observed.value_counts(sort=True)
                fill = counts.row(0)[0]
            else:
                fill = None
            if dtypes.is_numeric(frame.schema[predictor]) or dtypes.is_boolean(frame.schema[predictor]):
                frame = frame.with_columns(
                    pl.col(predictor).fill_null(0 if fill is None else fill)
                )
            else:
                text_fill = "(missing)" if fill is None else str(fill)
                frame = frame.with_columns(
                    pl.col(predictor).cast(pl.Utf8, strict=False).fill_null(text_fill)
                )
        if frame.height < 10:
            raise ValueError("At least ten complete rows are required.")

    encoders = fit_encoders(
        frame,
        specs,
        train_idx,
        y_array,
        classification=classification,
        class_labels=class_labels,
    )
    is_train = np.zeros(len(frame), dtype=bool)
    is_train[np.asarray(train_idx, dtype=int)] = True
    X, feature_names, grouping = transform_frame(frame, specs, encoders, y_array, is_train)
    return (
        frame,
        X,
        np.asarray(y_array),
        classification,
        feature_names,
        label_map,
        train_idx,
        test_idx,
        encoders,
        grouping,
        specs,
    )


def _split_indices(n: int, y: np.ndarray, validation: float, seed: int, classification: bool) -> tuple[np.ndarray, np.ndarray]:
    try:
        validation = float(validation)
    except (TypeError, ValueError) as exc:
        raise ValueError("Validation holdout must be finite and between 0 and 100 percent.") from exc
    if not np.isfinite(validation) or not (0 <= validation < 100):
        raise ValueError("Validation holdout must be finite and between 0 and 100 percent.")
    if validation == 0:
        return np.arange(n), np.arange(0)
    test_size = int(np.ceil(validation / 100.0 * n))
    train_size = n - test_size
    if test_size < 1 or train_size < 2:
        raise ValueError(
            "Validation holdout leaves too few training observations; reduce the holdout percentage."
        )
    stratify = None
    if classification:
        counts = np.unique(y, return_counts=True)[1]
        if len(counts) and counts.min() >= 2:
            stratify = y
    train, test = train_test_split(np.arange(n), test_size=validation / 100.0, random_state=seed, stratify=stratify)
    if classification and set(np.unique(y[train])) != set(np.unique(y)):
        raise ValueError(
            "The training split is missing one or more classes; reduce the validation holdout, "
            "change the split seed, or provide more observations."
        )
    return train, test


def _split(X, y: np.ndarray, validation: float, seed: int, classification: bool):
    train, test = _split_indices(len(X), y, validation, seed, classification)
    return _take_rows(X, train), _take_rows(X, test), y[train], y[test]


def _take_rows(X, indices) -> Any:
    """Select rows from a numpy array or polars frame."""
    indices = np.asarray(indices, dtype=int)
    if isinstance(X, pl.DataFrame):
        return X.gather(indices.tolist())
    return X[indices]


def _cv_scores(model, X_train, y_train, splitter, scoring: str, classification: bool) -> np.ndarray:
    """Cross-validation scores for sklearn estimators and YDF adapters."""
    if getattr(model, "is_ydf", False):
        splits = list(splitter.split(np.zeros(len(y_train)), y_train))
        scores: list[float] = []
        for train_index, test_index in splits:
            estimator = YDFEstimator(model.kind, model.classification, model.params)
            estimator.fit(_take_rows(X_train, train_index), y_train[train_index])
            predicted = estimator.predict(_take_rows(X_train, test_index))
            if classification:
                scores.append(float(accuracy_score(y_train[test_index], predicted)))
            else:
                scores.append(-float(np.sqrt(mean_squared_error(y_train[test_index], predicted))))
        return np.asarray(scores, dtype=float)
    return cross_val_score(clone(model), X_train, y_train, cv=splitter, scoring=scoring, n_jobs=configured_workers())


def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classification: bool,
    probability: np.ndarray | None = None,
    probability_matrix: np.ndarray | None = None,
) -> dict[str, float]:
    if classification:
        values = {
            "Accuracy": float(accuracy_score(y_true, y_pred)),
            "Balanced accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "Precision (weighted)": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "Recall (weighted)": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            "F1 (weighted)": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }
        classes = np.unique(y_true)
        if probability_matrix is not None:
            try:
                values["Log loss"] = float(log_loss(y_true, probability_matrix))
            except Exception:
                pass
        if probability is not None and len(classes) == 2:
            try:
                values["ROC AUC"] = float(roc_auc_score(y_true, probability))
            except Exception:
                pass
            try:
                values["Brier score"] = float(brier_score_loss(y_true, probability))
            except Exception:
                pass
        elif probability_matrix is not None and len(classes) > 2:
            try:
                values["ROC AUC (macro)"] = float(
                    roc_auc_score(y_true, probability_matrix, multi_class="ovr", average="macro")
                )
            except Exception:
                pass
        return values
    values = {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R-squared": float(r2_score(y_true, y_pred)),
    }
    try:
        values["MAPE"] = float(mean_absolute_percentage_error(y_true, y_pred))
    except Exception:
        pass
    return values


def _raw_importance(model, feature_names: list[str], X: pl.DataFrame | np.ndarray, y: np.ndarray) -> np.ndarray | None:
    values = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        coef = np.atleast_2d(model.coef_)
        values = np.abs(coef).mean(axis=0)[: len(feature_names)]
    if values is None:
        try:
            from sklearn.inspection import permutation_importance

            outcome = permutation_importance(model, X, y, n_repeats=5, random_state=42)
            values = outcome.importances_mean
        except Exception:
            return None
    values = np.asarray(values, dtype=float).ravel()
    if len(values) != len(feature_names):
        values = values[: len(feature_names)]
    return np.abs(values)


def _group_importance(
    feature_names: list[str],
    values: np.ndarray,
    grouping: Mapping[str, list[str]] | None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    values = np.asarray(values, dtype=float).ravel()
    if len(values) != len(feature_names):
        size = min(len(values), len(feature_names))
        feature_names = feature_names[:size]
        values = values[:size]
    reverse: dict[str, str] = {}
    for feature, columns in (grouping or {}).items():
        for column in columns:
            reverse[column] = feature
    totals: dict[str, float] = {}
    detail_rows: list[dict[str, Any]] = []
    for name, value in zip(feature_names, values):
        feature = reverse.get(name, name)
        magnitude = abs(float(value))
        totals[feature] = totals.get(feature, 0.0) + magnitude
        detail_rows.append({"Variable": feature, "Encoded column": name, "Importance": magnitude})
    grouped = pl.DataFrame(
        {"Variable": list(totals.keys()), "Importance": list(totals.values())}
    ).sort("Importance", descending=True)
    if detail_rows:
        detail = pl.DataFrame(detail_rows).sort("Importance", descending=True)
    else:
        detail = pl.DataFrame(
            {"Variable": [], "Encoded column": [], "Importance": []},
            schema={"Variable": pl.Utf8, "Encoded column": pl.Utf8, "Importance": pl.Float64},
        )
    return grouped, detail


def _importance(
    model,
    feature_names: list[str],
    X: pl.DataFrame | np.ndarray,
    y: np.ndarray,
    grouping: Mapping[str, list[str]] | None = None,
) -> pl.DataFrame:
    values = _raw_importance(model, feature_names, X, y)
    if values is None:
        return pl.DataFrame()
    grouped, _ = _group_importance(feature_names, values, grouping)
    return grouped


def _shap_matrix(
    model, X: pl.DataFrame | np.ndarray, classification: bool, n_classes: int
) -> tuple[np.ndarray, Any, np.ndarray, object] | None:
    try:
        import shap
    except Exception:
        return None
    if isinstance(X, pl.DataFrame):
        if X.height == 0:
            return None
    elif X.size == 0 or len(X) == 0:
        return None
    if getattr(model, "is_ydf", False) and isinstance(X, pl.DataFrame):
        if any(not dtypes.is_numeric(X[column].dtype) for column in X.columns):
            return None
    is_tree = not getattr(model, "is_ydf", False) and (
        hasattr(model, "tree_")
        or model.__class__.__name__
        in {
            "RandomForestClassifier",
            "RandomForestRegressor",
            "XGBClassifier",
            "XGBRegressor",
            "DecisionTreeClassifier",
            "DecisionTreeRegressor",
        }
        or hasattr(model, "get_booster")
    )
    limit = 200 if is_tree else 80
    if len(X) > limit:
        sample_idx = np.unique(np.linspace(0, len(X) - 1, limit).astype(int))
        sample = _take_rows(X, sample_idx)
    else:
        sample_idx = np.arange(len(X))
        sample = X
    try:
        if is_tree:
            if classification and n_classes <= 2:
                try:
                    explainer = shap.TreeExplainer(model, model_output="probability")
                except Exception:
                    explainer = shap.TreeExplainer(model)
            else:
                explainer = shap.TreeExplainer(model)
            raw = explainer.shap_values(sample)
            base_values = getattr(explainer, "expected_value", None)
        else:
            predict_fn = model.predict
            if classification and hasattr(model, "predict_proba"):
                def predict_fn(data, _model=model):
                    probabilities = np.asarray(_model.predict_proba(data), dtype=float)
                    if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
                        return probabilities[:, -1]
                    return probabilities
            explainer_sample = sample.to_numpy() if isinstance(sample, pl.DataFrame) else sample
            explainer = shap.Explainer(predict_fn, explainer_sample)
            explanation = explainer(explainer_sample)
            base_values = getattr(explanation, "base_values", None)
            raw = explanation
    except Exception:
        return None
    if hasattr(raw, "values"):
        raw = raw.values
    if isinstance(raw, list):
        try:
            array = np.stack([np.asarray(item, dtype=float) for item in raw], axis=-1)
        except Exception:
            return None
    else:
        array = np.asarray(raw, dtype=float)
    if array.ndim == 3:
        if array.shape[2] == 1:
            array = array[:, :, 0]
        elif classification and n_classes <= 2 and array.shape[2] >= 2:
            array = array[:, :, 1]
        else:
            return None
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        return None
    return array, sample, sample_idx, base_values


def _shap_prediction(model, sample: np.ndarray, classification: bool) -> tuple[int, float]:
    try:
        if classification and hasattr(model, "predict_proba"):
            probabilities = np.asarray(model.predict_proba(sample), dtype=float)
            if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
                scores = probabilities[:, -1]
            else:
                scores = np.asarray(model.predict(sample), dtype=float).ravel()
        else:
            scores = np.asarray(model.predict(sample), dtype=float).ravel()
    except Exception:
        return 0, float("nan")
    if not len(scores):
        return 0, float("nan")
    index = int(np.argmax(scores if classification else np.abs(scores)))
    return index, float(scores[index])


def _shap_base_for_sample(
    base_values: object,
    index: int,
    sample_count: int,
    classification: bool,
    n_classes: int,
) -> float | None:
    if base_values is None:
        return None
    try:
        values = np.asarray(base_values, dtype=float).ravel()
    except Exception:
        return None
    if values.size == 0:
        return None
    if classification and n_classes <= 2 and values.size <= max(2, n_classes):
        return float(values[-1])
    if values.size == sample_count:
        return float(values[index])
    return float(values[-1])


def _original_shap_value(value: Any) -> Any:
    if value is None:
        return "(missing)"
    try:
        if dtypes.is_missing(value):
            return "(missing)"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return int(number) if number.is_integer() else number
    return str(value)


def _shap_level_label(name: str, original: str) -> str:
    if original == name:
        return name
    level = name[len(original):]
    if level.startswith("_te_"):
        level = level[4:]
    elif level.startswith("_"):
        level = level[1:]
    return f"{original} ({level})" if level else original


def _add_shap(
    result: AnalysisResult,
    model,
    X: pl.DataFrame | np.ndarray,
    feature_names: list[str],
    grouping: Mapping[str, list[str]] | None,
    classification: bool,
    label_map: dict[int, str] | None,
    original_frame: pl.DataFrame | None = None,
) -> None:
    n_classes = len(label_map or {}) if classification else 1
    computed = _shap_matrix(model, X, classification, n_classes)
    if computed is None:
        return
    array, sample, sample_idx, base_values = computed
    width = min(array.shape[1], len(feature_names))
    array = array[:, :width]
    names = feature_names[:width]
    reverse: dict[str, str] = {}
    for feature, columns in (grouping or {}).items():
        for column in columns:
            reverse[column] = feature

    totals: dict[str, float] = {}
    summary_rows: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        feature = reverse.get(name, name)
        column_values = array[:, index]
        net = float(np.mean(np.abs(column_values)))
        totals[feature] = totals.get(feature, 0.0) + net
        for value in column_values:
            summary_rows.append({"Feature": feature, "Level": name, "SHAP": float(value)})
    if not totals:
        return
    importance = pl.DataFrame(
        {"Feature": list(totals.keys()), "Mean |SHAP|": list(totals.values())}
    ).sort("Mean |SHAP|", descending=True)
    result.add_plot(
        "shap_importance",
        {"feature": "Feature", "importance": "Mean |SHAP|"},
        title="SHAP Importance",
        data=importance,
        collapsed=True,
        include_in_report=False,
    )
    summary = pl.DataFrame(summary_rows)
    result.add_plot(
        "shap_summary",
        {"feature": "Feature", "level": "Level", "value": "SHAP"},
        title="SHAP Summary",
        data=summary,
        collapsed=True,
        include_in_report=False,
    )
    sample_matrix = sample.to_numpy() if isinstance(sample, pl.DataFrame) else sample
    index, prediction = _shap_prediction(model, sample, classification)
    base = _shap_base_for_sample(base_values, index, len(sample), classification, n_classes)
    shap_row = np.asarray(array[index, :width], dtype=float)
    total = float(np.sum(shap_row))
    if base is None or not np.isfinite(base):
        base = float(prediction - total) if np.isfinite(prediction) else 0.0
    prediction = float(base + total)
    frame_row = None
    if original_frame is not None and 0 <= index < len(sample_idx):
        row_position = int(sample_idx[index])
        if 0 <= row_position < original_frame.height:
            frame_row = original_frame.row(row_position, named=True)
    feature_labels: list[str] = []
    feature_values: list[Any] = []
    for position, name in enumerate(names):
        original = reverse.get(name, name)
        feature_labels.append(_shap_level_label(name, original))
        if frame_row is not None and original == name and original in original_frame.columns:
            feature_values.append(_original_shap_value(frame_row[original]))
        else:
            feature_values.append(float(sample_matrix[index, position]))
    waterfall = pl.DataFrame(
        {
            "Feature": feature_labels,
            "SHAP": shap_row,
            "Value": feature_values,
        },
        schema_overrides={"Value": pl.Object},
    )
    result.add_plot(
        "shap_waterfall",
        {"base_value": float(base), "prediction": float(prediction)},
        title="SHAP Waterfall",
        data=waterfall,
        collapsed=True,
        include_in_report=False,
    )


def _add_cv_outputs(result: AnalysisResult, scores: np.ndarray) -> None:
    scores = np.asarray(scores, dtype=float)
    if not len(scores):
        return
    frame = pl.DataFrame({"Fold": [f"Fold {index + 1}" for index in range(len(scores))], "Score": scores})
    result.add_table("Cross-Validation Folds", frame)
    result.add_plot("cv_scores", {"x": "Fold", "y": "Score"}, title="Cross-Validation Scores", data=frame)


def _manual_learning_curve(model, X_train, y_train, splitter, classification: bool):
    splits = list(splitter.split(np.zeros(len(y_train)), y_train))
    sizes: list[int] = []
    train_rows: list[list[float]] = []
    validation_rows: list[list[float]] = []
    for fraction in np.linspace(0.2, 1.0, 5):
        size = max(2, int(round(float(fraction) * len(y_train))))
        train_scores: list[float] = []
        validation_scores: list[float] = []
        for train_index, test_index in splits:
            small = train_index[: min(size, len(train_index))]
            if len(small) < 2:
                continue
            estimator = YDFEstimator(model.kind, model.classification, model.params)
            estimator.fit(_take_rows(X_train, small), y_train[small])
            if classification:
                train_scores.append(float(accuracy_score(y_train[small], estimator.predict(_take_rows(X_train, small)))))
                validation_scores.append(float(accuracy_score(y_train[test_index], estimator.predict(_take_rows(X_train, test_index)))))
            else:
                train_scores.append(-float(np.sqrt(mean_squared_error(y_train[small], estimator.predict(_take_rows(X_train, small))))))
                validation_scores.append(-float(np.sqrt(mean_squared_error(y_train[test_index], estimator.predict(_take_rows(X_train, test_index))))))
        if train_scores:
            sizes.append(size)
            train_rows.append(train_scores)
            validation_rows.append(validation_scores)
    if not sizes:
        raise ValueError("empty learning curve")
    return np.asarray(sizes), np.asarray(train_rows), np.asarray(validation_rows)


def _add_learning_curve(
    result: AnalysisResult,
    model,
    X_train: pl.DataFrame | np.ndarray,
    y_train: np.ndarray,
    splitter,
    scoring: str,
    classification: bool,
) -> None:
    if len(X_train) < 10:
        return
    try:
        if getattr(model, "is_ydf", False):
            sizes, train_scores, validation_scores = _manual_learning_curve(
                model, X_train, y_train, splitter, classification
            )
        else:
            sizes, train_scores, validation_scores = learning_curve(
                clone(model),
                X_train,
                y_train,
                cv=splitter,
                scoring=scoring,
                train_sizes=np.linspace(0.2, 1.0, 5),
                n_jobs=configured_workers(),
            )
    except Exception:
        return
    train_scores = np.asarray(train_scores, dtype=float)
    validation_scores = np.asarray(validation_scores, dtype=float)
    if not classification:
        train_scores = -train_scores
        validation_scores = -validation_scores
        label = "RMSE"
    else:
        label = "Accuracy"
    mask = np.isfinite(train_scores.mean(axis=1)) & np.isfinite(validation_scores.mean(axis=1))
    if not np.any(mask):
        return
    frame = pl.DataFrame(
        {
            "Training Size": np.asarray(sizes)[mask],
            "Train": train_scores.mean(axis=1)[mask],
            "Validation": validation_scores.mean(axis=1)[mask],
            "Train Std": train_scores.std(axis=1)[mask],
            "Validation Std": validation_scores.std(axis=1)[mask],
        }
    )
    result.add_plot(
        "learning_curve",
        {"score_label": label},
        title=f"Learning Curve ({label})",
        data=frame,
    )


def _add_partial_dependence(
    result: AnalysisResult,
    model,
    frame: pl.DataFrame,
    X: pl.DataFrame | np.ndarray,
    feature_names: list[str],
    importance: pl.DataFrame,
    predictors: Sequence[str],
    classification: bool,
    labels: int,
) -> None:
    if classification and labels != 2:
        return
    numeric = [p for p in predictors if p in frame.columns and dtypes.is_numeric(frame[p].dtype)]
    if not numeric:
        return
    ranking = (
        importance["Variable"].to_list()
        if importance.height and "Variable" in importance.columns
        else []
    )
    ordered = [name for name in ranking if name in numeric]
    ordered += [name for name in numeric if name not in ordered]
    if isinstance(X, pl.DataFrame):
        if X.height > 2000:
            sample_frame = _take_rows(X, np.linspace(0, X.height - 1, 2000).astype(int))
        else:
            sample_frame = X
        added = 0
        for predictor in ordered:
            if added >= 2:
                break
            column = sample_frame[predictor].cast(pl.Float64, strict=False).to_numpy()
            if not np.isfinite(column).any():
                continue
            low = float(np.nanpercentile(column, 5))
            high = float(np.nanpercentile(column, 95))
            if not np.isfinite(low) or not np.isfinite(high) or low == high:
                continue
            grid = np.linspace(low, high, 25)
            averages = []
            try:
                for value in grid:
                    probe = sample_frame.with_columns(pl.lit(value).alias(predictor))
                    if classification:
                        probability = np.asarray(model.predict_proba(probe))
                        if probability.ndim != 2 or probability.shape[1] != 2:
                            averages = []
                            break
                        averages.append(float(probability[:, 1].mean()))
                    else:
                        averages.append(float(np.asarray(model.predict(probe), dtype=float).mean()))
            except Exception:
                continue
            if len(averages) != len(grid):
                continue
            result.add_plot(
                "partial_dependence",
                {"feature": predictor},
                title=f"Partial Dependence: {predictor}",
                data=pl.DataFrame({"Value": grid, "Average": np.asarray(averages, dtype=float)}),
            )
            added += 1
        return
    if len(X) > 2000:
        sample = X[np.linspace(0, len(X) - 1, 2000).astype(int)]
    else:
        sample = X
    added = 0
    for predictor in ordered:
        if added >= 2:
            break
        indices = [index for index, name in enumerate(feature_names) if name == predictor]
        if len(indices) != 1:
            continue
        index = indices[0]
        column = np.asarray(sample[:, index], dtype=float)
        if not np.isfinite(column).any():
            continue
        low = float(np.nanpercentile(column, 5))
        high = float(np.nanpercentile(column, 95))
        if not np.isfinite(low) or not np.isfinite(high) or low == high:
            continue
        grid = np.linspace(low, high, 25)
        averages = []
        try:
            for value in grid:
                probe = sample.copy()
                probe[:, index] = value
                if classification:
                    probability = np.asarray(model.predict_proba(probe))
                    if probability.ndim != 2 or probability.shape[1] != 2:
                        averages = []
                        break
                    averages.append(float(probability[:, 1].mean()))
                else:
                    averages.append(float(np.asarray(model.predict(probe), dtype=float).mean()))
        except Exception:
            continue
        if len(averages) != len(grid):
            continue
        result.add_plot(
            "partial_dependence",
            {"feature": predictor},
            title=f"Partial Dependence: {predictor}",
            data=pl.DataFrame({"Value": grid, "Average": np.asarray(averages, dtype=float)}),
        )
        added += 1


def _add_tree_plot(
    result: AnalysisResult,
    model,
    feature_names: list[str],
    label_map: dict[int, str] | None,
    classification: bool,
) -> None:
    tree = getattr(model, "tree_", None)
    if tree is None:
        return
    max_depth = TREE_DISPLAY_DEPTH
    positions: dict[int, float] = {}
    counter = [0]
    truncated = [False]

    def assign(node: int, depth: int) -> float:
        left = int(tree.children_left[node])
        right = int(tree.children_right[node])
        if left == -1 or depth >= max_depth:
            if left != -1:
                truncated[0] = True
            position = float(counter[0])
            counter[0] += 1
            positions[node] = position
            return position
        left_position = assign(left, depth + 1)
        right_position = assign(right, depth + 1)
        position = (left_position + right_position) / 2.0
        positions[node] = position
        return position

    root = 0
    assign(root, 0)
    rows: list[dict[str, Any]] = []

    def record(node: int, depth: int, parent: int | None) -> None:
        left = int(tree.children_left[node])
        right = int(tree.children_right[node])
        leaf = left == -1 or depth >= max_depth
        value = np.asarray(tree.value[node]).ravel()
        samples = int(tree.n_node_samples[node])
        class_index = -1
        if leaf:
            if classification and value.size:
                class_index = int(np.argmax(value))
                total = float(value.sum()) or 1.0
                name = (label_map or {}).get(class_index, str(class_index))
                text = f"{name}\n{value[class_index] / total:.2f} · n={samples}"
            else:
                text = f"{value[0]:.4g}\nn={samples}" if value.size else f"n={samples}"
        else:
            feature_index = int(tree.feature[node])
            feature = feature_names[feature_index] if 0 <= feature_index < len(feature_names) else f"feature {feature_index}"
            text = f"{feature}\n≤ {tree.threshold[node]:.4g}\nn={samples}"
        rows.append(
            {
                "Id": node,
                "Parent": parent,
                "X": positions.get(node, 0.0),
                "Y": -float(depth),
                "Label": text,
                "Leaf": int(leaf),
                "Class": class_index,
            }
        )
        if not leaf:
            if left in positions:
                record(left, depth + 1, node)
            if right in positions:
                record(right, depth + 1, node)

    record(root, 0, None)
    data = pl.DataFrame(rows)
    title = f"Decision Tree (top {max_depth} levels)" if truncated[0] else "Decision Tree"
    result.add_plot("tree", {"max_depth": max_depth, "truncated": truncated[0]}, title=title, data=data)


def _add_common_outputs(
    result: AnalysisResult,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classification: bool,
    probability: np.ndarray | None,
    label_map: dict[int, str] | None,
    probability_matrix: np.ndarray | None = None,
) -> None:
    if classification:
        labels = sorted(set(np.asarray(y_true).tolist()) | set(np.asarray(y_pred).tolist()))
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        display = label_map or {int(v): str(v) for v in labels}
        column_labels = [str(display.get(int(v), v)) for v in labels]
        confusion_rows = []
        for row_index, row_label in enumerate(column_labels):
            row_data: dict[str, Any] = {"Actual": row_label}
            for column_index, column_label in enumerate(column_labels):
                row_data[column_label] = int(matrix[row_index, column_index])
            confusion_rows.append(row_data)
        result.add_table("Confusion Matrix", pl.DataFrame(confusion_rows))
        result.add_plot(
            "confusion",
            {"labels": column_labels, "matrix": matrix.tolist()},
            title="Confusion Matrix",
        )
        try:
            report = classification_report(
                y_true,
                y_pred,
                labels=labels,
                target_names=[str(display.get(int(v), v)) for v in labels],
                output_dict=True,
                zero_division=0,
            )
            rows = []
            for label in labels:
                class_label = str(display.get(int(label), label))
                entry = report.get(class_label) or report.get(str(label)) or report.get(label) or {}
                rows.append(
                    {
                        "Class": display.get(int(label), label),
                        "Precision": entry.get("precision", np.nan),
                        "Recall": entry.get("recall", np.nan),
                        "F1": entry.get("f1-score", np.nan),
                        "Support": entry.get("support", np.nan),
                    }
                )
            for key, title in (("macro avg", "Macro average"), ("weighted avg", "Weighted average")):
                entry = report.get(key) or {}
                rows.append(
                    {
                        "Class": title,
                        "Precision": entry.get("precision", np.nan),
                        "Recall": entry.get("recall", np.nan),
                        "F1": entry.get("f1-score", np.nan),
                        "Support": entry.get("support", np.nan),
                    }
                )
            result.add_table("Classification Report", pl.DataFrame(rows))
        except Exception:
            pass
        if probability_matrix is not None and len(display) > 2:
            rows = []
            curves = []
            for index in sorted(display):
                if index >= probability_matrix.shape[1]:
                    continue
                binary = (np.asarray(y_true) == index).astype(int)
                if len(np.unique(binary)) < 2:
                    continue
                try:
                    fpr, tpr, _ = roc_curve(binary, probability_matrix[:, index])
                    auc = float(roc_auc_score(binary, probability_matrix[:, index]))
                except Exception:
                    continue
                label = str(display.get(index, index))
                rows.append({"Class": label, "AUC": auc})
                curves.append({"label": label, "fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": auc})
            if len(curves) >= 2:
                result.add_table("One-vs-Rest AUC", pl.DataFrame(rows))
                result.add_plot(
                    "roc_ovr",
                    {"curves": curves},
                    title="Multiclass ROC (One-vs-Rest)",
                )
    else:
        plot_frame = pl.DataFrame(
            {
                "Actual": y_true,
                "Predicted": y_pred,
                "Residual": np.asarray(y_true) - np.asarray(y_pred),
                "Observation": np.arange(1, len(y_true) + 1),
            }
        )
        result.add_plot("actual_predicted", {"actual": "Actual", "predicted": "Predicted", "identity": True}, title="Actual vs Predicted", data=plot_frame)
        result.add_plot(
            "residual_fitted",
            {"fitted": "Predicted", "residual": "Residual"},
            title="Residuals vs Fitted",
            data=plot_frame,
        )
        result.add_plot("qq", {"column": "Residual"}, title="Normal Q-Q Plot", data=plot_frame)
        result.add_plot(
            "residual_order",
            {},
            title="Residuals vs Observation Order",
            data=plot_frame,
        )
    if classification and probability is not None and len(np.unique(y_true)) == 2:
        probability = np.asarray(probability, dtype=float)
        threshold_rows = []
        for threshold in np.linspace(0.05, 0.95, 19):
            predicted = (probability >= threshold).astype(int)
            tp = int(np.sum((predicted == 1) & (np.asarray(y_true) == 1)))
            tn = int(np.sum((predicted == 0) & (np.asarray(y_true) == 0)))
            fp = int(np.sum((predicted == 1) & (np.asarray(y_true) == 0)))
            fn = int(np.sum((predicted == 0) & (np.asarray(y_true) == 1)))
            threshold_rows.append({
                "Threshold": float(threshold),
                "Accuracy": (tp + tn) / max(1, len(y_true)),
                "Sensitivity": tp / max(1, tp + fn),
                "Specificity": tn / max(1, tn + fp),
                "Precision": tp / max(1, tp + fp),
                "Predicted Positive": int(tp + fp),
            })
        result.add_table("Threshold / Cost Table", pl.DataFrame(threshold_rows))
        try:
            fpr, tpr, _ = roc_curve(y_true, probability)
            result.add_plot(
                "roc",
                {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(roc_auc_score(y_true, probability))},
                title="ROC Curve",
            )
        except Exception:
            pass
        try:
            precision, recall, _ = precision_recall_curve(y_true, probability)
            result.add_plot(
                "pr_curve",
                {
                    "precision": precision.tolist(),
                    "recall": recall.tolist(),
                    "ap": float(average_precision_score(y_true, probability)),
                },
                title="Precision-Recall Curve",
            )
        except Exception:
            pass
        try:
            observed, predicted = calibration_curve(y_true, probability, n_bins=10, strategy="uniform")
            result.add_plot(
                "calibration",
                {
                    "predicted": predicted.tolist(),
                    "observed": observed.tolist(),
                    "brier": float(brier_score_loss(y_true, probability)),
                },
                title="Calibration Curve",
            )
        except Exception:
            pass
        order = np.argsort(-probability)
        actual_sorted = np.asarray(y_true)[order]
        positives = max(1, int(np.sum(actual_sorted == 1)))
        cumulative_gain = np.cumsum(actual_sorted == 1) / positives
        population = np.arange(1, len(actual_sorted) + 1) / len(actual_sorted)
        lift = cumulative_gain / population
        gain_table = pl.DataFrame({"Population Fraction": population, "Cumulative Gain": cumulative_gain, "Lift": lift})
        step = max(1, gain_table.height // 20)
        result.add_table("Lift / Gain", _take_rows(gain_table, np.arange(0, gain_table.height, step)))
        result.add_plot("line", {"x": "Population Fraction", "y": "Cumulative Gain", "y2": "Lift"}, title="Cumulative Gain / Lift", data=gain_table)


def _outcome_table(name: str, train_metrics: dict[str, float], test_metrics: dict[str, float], extra: dict[str, Any] | None = None) -> pl.DataFrame:
    rows = [("Model", name), ("Training N", extra.get("train_n") if extra else None), ("Test N", extra.get("test_n") if extra else None)]
    for key, value in train_metrics.items():
        rows.append((f"Train {key}", value))
    for key, value in test_metrics.items():
        rows.append((f"Test {key}", value))
    if extra:
        for key, value in extra.items():
            if key not in {"train_n", "test_n"}:
                rows.append((key, value))
    return pl.DataFrame(
        {"Metric": [row[0] for row in rows], "Value": [row[1] for row in rows]},
        schema_overrides={"Value": pl.Object},
    )


def _hist_max_features(value: Any) -> float | int | str:
    if value is None:
        return 1.0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"", "auto", "all", "none"}:
            return 1.0
        if text in {"sqrt", "log2"}:
            return text
        try:
            value = float(text)
        except (TypeError, ValueError):
            return 1.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 1.0
    if number <= 0:
        return 1.0
    return min(1.0, number)


def _model_wrapper(
    kind: str,
    classification: bool,
    params: dict[str, Any],
    backend: str = DEFAULT_BACKEND,
):
    backend = _normalize_backend(backend)
    if is_tree_kind(kind):
        if kind == "random_forest":
            split_criterion = params.get("split_criterion")
            allowed = (
                {"gini", "entropy", "log_loss"}
                if classification
                else {"squared_error", "friedman_mse", "absolute_error", "poisson"}
            )
            if split_criterion is not None and split_criterion not in allowed:
                task = "classification" if classification else "regression"
                raise ValueError(f"Split criterion '{split_criterion}' is not supported for {task}.")
        if backend == "ydf":
            return YDFEstimator(kind, classification, params)
        if kind == "cart":
            if classification:
                return DecisionTreeClassifier(
                    max_depth=params.get("max_depth"),
                    min_samples_leaf=params.get("min_leaf", 1),
                    ccp_alpha=params.get("cp", 0.0),
                    class_weight=params.get("class_weight"),
                    random_state=params.get("seed", 42),
                )
            return DecisionTreeRegressor(
                max_depth=params.get("max_depth"),
                min_samples_leaf=params.get("min_leaf", 1),
                ccp_alpha=params.get("cp", 0.0),
                random_state=params.get("seed", 42),
            )
        if kind == "random_forest":
            common: dict[str, Any] = dict(
                n_estimators=max(1, int(params.get("trees", 100) or 100)),
                max_depth=params.get("max_depth"),
                min_samples_leaf=max(1, int(params.get("min_leaf", 1) or 1)),
                random_state=params.get("seed", 42),
                n_jobs=configured_workers(),
            )
            max_features = params.get("max_features", params.get("mtry", "auto"))
            if max_features is None:
                common["max_features"] = None
            elif isinstance(max_features, str):
                text = max_features.strip().lower()
                if text in {"sqrt", "log2"}:
                    common["max_features"] = text
                elif text in {"all", "none", ""}:
                    common["max_features"] = None
                elif text != "auto":
                    try:
                        common["max_features"] = int(text)
                    except ValueError:
                        pass
            else:
                common["max_features"] = max_features
            if classification:
                common["class_weight"] = params.get("class_weight")
            split_criterion = params.get("split_criterion")
            if split_criterion is not None:
                common["criterion"] = split_criterion
            return RandomForestClassifier(**common) if classification else RandomForestRegressor(**common)
        if kind == "xgboost":
            depth = params.get("max_depth")
            if depth is None:
                depth = params.get("boost_depth", 3)
            common = dict(
                max_iter=max(1, int(params.get("rounds", 100) or 100)),
                max_depth=None if depth is None else max(1, int(depth)),
                learning_rate=float(params.get("learning_rate", 0.1)),
                max_features=_hist_max_features(params.get("colsample", 1.0)),
                min_samples_leaf=max(
                    1,
                    int(round(float(params.get("min_child_weight", 1.0) or 1.0))),
                ),
                l2_regularization=max(0.0, float(params.get("reg_lambda", 0.0) or 0.0)),
                random_state=params.get("seed", 42),
            )
            if classification:
                common["class_weight"] = params.get("class_weight")
                return HistGradientBoostingClassifier(**common)
            return HistGradientBoostingRegressor(**common)
    if kind == "svm":
        gamma = params.get("gamma", "scale")
        if isinstance(gamma, (int, float)) and (not np.isfinite(gamma) or gamma <= 0):
            raise ValueError("SVM gamma must be a positive finite number or Scale/Auto.")
        common = dict(C=params.get("c", 1.0), gamma=gamma, random_state=params.get("seed", 42))
        if classification:
            estimator = SVC(**common, probability=True, class_weight=params.get("class_weight"))
        else:
            estimator = TransformedTargetRegressor(
                regressor=SVR(C=common["C"], gamma=common["gamma"]),
                transformer=StandardScaler(),
            )
        return Pipeline([("scale", StandardScaler()), ("model", estimator)])
    if kind == "naive_bayes":
        if not classification:
            raise ValueError("Naive Bayes is available for classification responses only.")
        var_smoothing = float(params.get("var_smoothing", 1e-9))
        if not np.isfinite(var_smoothing) or var_smoothing <= 0:
            raise ValueError("Variance smoothing must be a positive finite number.")
        return GaussianNB(var_smoothing=var_smoothing)
    if kind == "neural":
        common = dict(
            hidden_layer_sizes=(params.get("hidden", 10),),
            alpha=params.get("decay", 0.0001),
            max_iter=max(200, int(params.get("max_iter", 500))),
            random_state=params.get("seed", 42),
            activation=params.get("activation", "logistic"),
            solver=params.get("solver", "lbfgs"),
        )
        scaler = StandardScaler()
        if classification:
            return Pipeline([("scale", scaler), ("model", MLPClassifier(**common))])
        return Pipeline([
            ("scale", scaler),
            ("model", TransformedTargetRegressor(regressor=MLPRegressor(**common), transformer=StandardScaler())),
        ])
    raise ValueError(f"Unknown model: {kind}")


def _run_model(
    kind: str,
    title: str,
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str] | None,
    criterion: str,
    validation: float,
    seed: int,
    params: dict[str, Any],
    extra: dict[str, Any] | None = None,
    imputation: str = "drop",
    threshold: float = 0.5,
    class_weight: str | None = None,
    learning_curve: bool = False,
    encodings: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    backend: str = DEFAULT_BACKEND,
) -> AnalysisResult:
    threshold = _validate_threshold(threshold)
    imputation = _normalize_imputation(imputation)
    backend = _normalize_backend(backend)
    if class_weight not in (None, "balanced"):
        raise ValueError("Class weights must be None or Balanced.")
    (
        frame,
        X,
        y,
        classification,
        feature_names,
        label_map,
        train_idx,
        test_idx,
        encoders,
        grouping,
        specs,
    ) = _prepare(
        df,
        response,
        predictors,
        criterion,
        imputation,
        validation,
        seed,
        encodings=encodings,
        model_kind=kind,
        backend=backend,
    )
    X_train = _take_rows(X, train_idx)
    X_test = _take_rows(X, test_idx)
    y_train, y_test = y[train_idx], y[test_idx]
    model_params = {**params, "seed": seed}
    if class_weight == "balanced":
        if backend == "ydf" and kind == "xgboost":
            if classification and len(np.unique(y_train)) == 2:
                positive = float(np.sum(y_train == 1))
                negative = float(np.sum(y_train == 0))
                if positive > 0:
                    model_params["scale_pos_weight"] = negative / positive
        else:
            model_params["class_weight"] = "balanced"
    model = _model_wrapper(kind, classification, model_params, backend=backend)
    model.fit(X_train, y_train)
    train_matrix = _probability_matrix(model, X_train, classification)
    test_matrix = _probability_matrix(model, X_test, classification)
    train_probability = _positive_probability(train_matrix)
    test_probability = _positive_probability(test_matrix)
    train_pred = _predict_with_threshold(model, X_train, train_matrix, classification, threshold)
    train_metrics = _metrics(y_train, train_pred, classification, train_probability, train_matrix)
    test_metrics: dict[str, float] = {}
    if len(X_test):
        test_pred = _predict_with_threshold(model, X_test, test_matrix, classification, threshold)
        test_metrics = _metrics(y_test, test_pred, classification, test_probability, test_matrix)
    evaluation_X, evaluation_y, evaluation_frame = (X_test, y_test, _take_rows(frame, test_idx)) if len(X_test) else (X_train, y_train, _take_rows(frame, train_idx))
    evaluation_matrix = test_matrix if len(X_test) else train_matrix
    y_pred = _predict_with_threshold(model, evaluation_X, evaluation_matrix, classification, threshold)
    probability = test_probability if len(X_test) else train_probability
    result_params = {
        "response": response,
        "predictors": [spec.column for spec in specs],
        "criterion": criterion,
        "validation": validation,
        "seed": seed,
        "imputation": imputation,
        "threshold": threshold,
        "learning_curve": bool(learning_curve),
        "encodings": [spec.to_dict() for spec in specs],
        "backend": backend,
        **params,
    }
    if class_weight:
        result_params["class_weight"] = class_weight
    result = AnalysisResult(title=title, analysis_type=kind, params=result_params)
    if classification and abs(threshold - 0.5) > 1e-12:
        result.notes = (
            "Holdout metrics use the selected decision threshold. Cross-validation and learning-curve "
            "diagnostics use the default 0.5 threshold."
        )
    if any(spec.encoding == "target" for spec in specs):
        target_note = (
            "Target-encoded features use out-of-fold (leave-one-out) values for training rows and the "
            "full training mapping for holdout rows; cross-validation and learning-curve scores can still "
            "be optimistic for target-encoded predictors."
        )
        result.notes = f"{result.notes} {target_note}".strip() if result.notes else target_note
    result.add_table("Model Summary", _outcome_table(MODEL_DISPLAY_NAMES.get(kind, kind.replace("_", " ").title()), train_metrics, test_metrics, {**(extra or {}), "train_n": len(X_train), "test_n": len(X_test), "Evaluation": "Test holdout" if len(X_test) else "Training", "Predictors": len(specs), "Encoded columns": len(feature_names)}))
    raw_values = _raw_importance(model, feature_names, evaluation_X, evaluation_y)
    importance = pl.DataFrame()
    if raw_values is not None:
        grouped, detail = _group_importance(feature_names, raw_values, grouping)
        importance = grouped
        result.add_table("Variable Importance", grouped)
        result.add_plot("importance", {"variable": "Variable", "importance": "Importance"}, title="Variable Importance", data=grouped)
        if len(detail) > len(grouped):
            result.add_table("Variable Importance Detail", detail, include_in_report=False)
    _add_shap(result, model, evaluation_X, feature_names, grouping, classification, label_map, evaluation_frame)
    splitter = None
    scoring = ""
    try:
        folds = max(2, min(5, len(X_train)))
        if classification:
            folds = max(2, min(folds, int(np.unique(y_train, return_counts=True)[1].min())))
            splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            scoring = "accuracy"
        else:
            splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
            scoring = "neg_root_mean_squared_error"
        scores = _cv_scores(model, X_train, y_train, splitter, scoring, classification)
        display_scores = np.asarray(scores, dtype=float) if classification else -np.asarray(scores, dtype=float)
        metric_label = "Accuracy" if classification else "RMSE"
        result.add_table("Cross-Validation", pl.DataFrame([{"Folds": folds, "Metric": metric_label, "Score": float(np.mean(display_scores)), "Std Dev": float(np.std(display_scores))}]))
        _add_cv_outputs(result, display_scores)
    except Exception:
        splitter = None
    _add_common_outputs(result, evaluation_y, y_pred, classification, probability, label_map, evaluation_matrix)
    if hasattr(model, "tree_"):
        _add_tree_plot(result, model, feature_names, label_map, classification)
    labels = len(label_map or {})
    _add_partial_dependence(
        result,
        model,
        frame,
        X,
        feature_names,
        importance,
        list(frame.columns[1:]),
        classification,
        labels,
    )
    if learning_curve and splitter is not None:
        _add_learning_curve(result, model, X_train, y_train, splitter, scoring, classification)
    result.prediction_session = PredictionSession(
        title=title,
        response=response,
        frame=frame,
        encoded=X,
        model=model,
        feature_names=feature_names,
        classification=classification,
        label_map=label_map,
        threshold=threshold,
        train_idx=np.asarray(train_idx, dtype=int),
        test_idx=np.asarray(test_idx, dtype=int),
        grouping=grouping,
        encoders=encoders,
        specs=specs,
    )
    metric_text = ", ".join(f"{key} = {value:.4g}" for key, value in (test_metrics or train_metrics).items())
    evaluation_label = "held-out test" if len(X_test) else "training"
    result.summary = (
        f"{title} on {len(evaluation_frame)} {evaluation_label} rows "
        f"({len(specs)} predictors, {len(feature_names)} encoded columns). {metric_text}."
    )
    return result


def _validate_threshold(threshold: float) -> float:
    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Classification threshold must be between 0 and 1.") from exc
    if not np.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError("Classification threshold must be between 0 and 1.")
    return value


def _probability_matrix(model, X: np.ndarray, classification: bool) -> np.ndarray | None:
    if not classification or not hasattr(model, "predict_proba"):
        return None
    try:
        matrix = np.asarray(model.predict_proba(X), dtype=float)
    except Exception:
        return None
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        return None
    return matrix


def _positive_probability(matrix: np.ndarray | None) -> np.ndarray | None:
    if matrix is not None and matrix.shape[1] == 2:
        return matrix[:, 1]
    return None


def _predict_with_threshold(
    model,
    X: np.ndarray,
    matrix: np.ndarray | None,
    classification: bool,
    threshold: float,
) -> np.ndarray:
    if classification and matrix is not None and matrix.shape[1] == 2:
        classes = np.asarray(getattr(model, "classes_", [0, 1]), dtype=int)
        if len(classes) == 2:
            return np.where(matrix[:, 1] >= threshold, int(classes[1]), int(classes[0]))
    return np.asarray(model.predict(X))


def cart(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "auto",
    max_depth: int | None = 6,
    min_leaf: int = 1,
    cp: float = 0.0,
    validation: float = 20.0,
    seed: int = 42,
    imputation: str = "drop",
    threshold: float = 0.5,
    class_weight: str | None = None,
    learning_curve: bool = False,
    encodings: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    backend: str = DEFAULT_BACKEND,
) -> AnalysisResult:
    return _run_model(
        "cart",
        f"Decision Tree: {response}",
        df,
        response,
        predictors,
        criterion,
        validation,
        seed,
        {"max_depth": max_depth, "min_leaf": min_leaf, "cp": cp},
        imputation=imputation,
        threshold=threshold,
        class_weight=class_weight,
        learning_curve=learning_curve,
        encodings=encodings,
        backend=backend,
    )


def random_forest(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "auto",
    trees: int = 100,
    max_features: int | float | str | None = "auto",
    mtry: int | None = None,
    min_leaf: int = 1,
    max_depth: int | None = None,
    split_criterion: str | None = None,
    validation: float = 20.0,
    seed: int = 42,
    imputation: str = "drop",
    threshold: float = 0.5,
    class_weight: str | None = None,
    learning_curve: bool = False,
    encodings: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    backend: str = DEFAULT_BACKEND,
) -> AnalysisResult:
    if mtry is not None:
        max_features = mtry
    return _run_model(
        "random_forest",
        f"Random Forest: {response}",
        df,
        response,
        predictors,
        criterion,
        validation,
        seed,
        {"trees": trees, "max_features": max_features, "min_leaf": min_leaf, "max_depth": max_depth, "split_criterion": split_criterion},
        {"Trees": trees},
        imputation=imputation,
        threshold=threshold,
        class_weight=class_weight,
        learning_curve=learning_curve,
        encodings=encodings,
        backend=backend,
    )


def neural_network(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "auto",
    hidden: int = 10,
    decay: float = 0.0001,
    max_iter: int = 500,
    activation: str = "logistic",
    solver: str = "lbfgs",
    validation: float = 20.0,
    seed: int = 42,
    imputation: str = "drop",
    threshold: float = 0.5,
    learning_curve: bool = False,
    encodings: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> AnalysisResult:
    return _run_model(
        "neural",
        f"Neural Network: {response}",
        df,
        response,
        predictors,
        criterion,
        validation,
        seed,
        {"hidden": hidden, "decay": decay, "max_iter": max_iter, "activation": activation, "solver": solver},
        {"Hidden Units": hidden},
        imputation=imputation,
        threshold=threshold,
        learning_curve=learning_curve,
        encodings=encodings,
    )


def xgboost_model(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "auto",
    rounds: int = 100,
    max_depth: int = 3,
    learning_rate: float = 0.1,
    subsample: float = 1.0,
    colsample: float = 1.0,
    min_child_weight: float = 1.0,
    reg_lambda: float = 1.0,
    reg_alpha: float = 0.0,
    validation: float = 20.0,
    seed: int = 42,
    imputation: str = "drop",
    threshold: float = 0.5,
    class_weight: str | None = None,
    learning_curve: bool = False,
    encodings: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    backend: str = DEFAULT_BACKEND,
) -> AnalysisResult:
    return _run_model(
        "xgboost",
        f"Gradient Boosting: {response}",
        df,
        response,
        predictors,
        criterion,
        validation,
        seed,
        {
            "rounds": rounds,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample": colsample,
            "min_child_weight": min_child_weight,
            "reg_lambda": reg_lambda,
            "reg_alpha": reg_alpha,
        },
        {"Boosting Rounds": rounds, "Learning Rate": learning_rate},
        imputation=imputation,
        threshold=threshold,
        class_weight=class_weight,
        learning_curve=learning_curve,
        encodings=encodings,
        backend=backend,
    )


def automl(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "auto",
    validation: float = 20.0,
    folds: int = 5,
    seed: int = 42,
    max_depth: int | None = 6,
    cp: float = 0.0,
    rf_trees: int = 100,
    rf_max_features: int | float | str | None = "auto",
    rf_mtry: int | None = None,
    rf_min_leaf: int = 1,
    rounds: int = 100,
    boost_depth: int = 3,
    learning_rate: float = 0.1,
    hidden: int = 10,
    decay: float = 0.0001,
    max_iter: int = 500,
    subsample: float = 1.0,
    colsample: float = 1.0,
    min_child_weight: float = 1.0,
    reg_lambda: float = 1.0,
    reg_alpha: float = 0.0,
    activation: str = "logistic",
    solver: str = "lbfgs",
    imputation: str = "drop",
    threshold: float = 0.5,
    class_weight: str | None = None,
    learning_curve: bool = False,
    encodings: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    backend: str = DEFAULT_BACKEND,
) -> AnalysisResult:
    threshold = _validate_threshold(threshold)
    imputation = _normalize_imputation(imputation)
    backend = _normalize_backend(backend)
    if class_weight not in (None, "balanced"):
        raise ValueError("Class weights must be None or Balanced.")
    (
        frame,
        X,
        y,
        classification,
        feature_names,
        label_map,
        train_idx,
        test_idx,
        encoders,
        grouping,
        specs,
    ) = _prepare(
        df,
        response,
        predictors,
        criterion,
        imputation,
        validation,
        seed,
        encodings=encodings,
        model_kind="automl",
        backend=backend,
    )
    X_train, X_test, y_train, y_test = _take_rows(X, train_idx), _take_rows(X, test_idx), y[train_idx], y[test_idx]
    balanced = class_weight == "balanced"
    cart_weight = "balanced" if balanced else None
    forest_weight = "balanced" if balanced else None
    xgb_params: dict[str, Any] = {
        "rounds": rounds,
        "max_depth": boost_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample": colsample,
        "min_child_weight": min_child_weight,
        "reg_lambda": reg_lambda,
        "reg_alpha": reg_alpha,
        "seed": seed,
    }
    if balanced:
        if backend == "ydf" and classification and len(np.unique(y_train)) == 2:
            positive = float(np.sum(y_train == 1))
            negative = float(np.sum(y_train == 0))
            if positive > 0:
                xgb_params["scale_pos_weight"] = negative / positive
        else:
            xgb_params["class_weight"] = "balanced"
    if rf_mtry is not None:
        rf_max_features = rf_mtry
    candidates = {
        "Decision Tree": _model_wrapper("cart", classification, {"max_depth": max_depth, "cp": cp, "seed": seed, "class_weight": cart_weight}, backend=backend),
        "Random Forest": _model_wrapper("random_forest", classification, {"trees": rf_trees, "max_features": rf_max_features, "min_leaf": rf_min_leaf, "seed": seed, "class_weight": forest_weight}, backend=backend),
        "Neural Network": _model_wrapper("neural", classification, {"hidden": hidden, "decay": decay, "max_iter": max_iter, "activation": activation, "solver": solver, "seed": seed}, backend=backend),
    }
    try:
        candidates["Gradient Boosting"] = _model_wrapper("xgboost", classification, xgb_params, backend=backend)
    except Exception:
        pass
    if folds < 2:
        raise ValueError("Auto Model requires at least two cross-validation folds.")
    folds = min(folds, len(X_train))
    if folds < 2:
        raise ValueError("Auto Model requires at least two training observations for cross-validation.")
    if classification:
        min_class = int(np.unique(y_train, return_counts=True)[1].min())
        if min_class < 2:
            raise ValueError(
                "Auto Model classification requires at least two training observations per class; "
                "reduce the holdout or provide more data."
            )
        folds = min(folds, min_class)
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        scoring = "accuracy"
    else:
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        scoring = "neg_root_mean_squared_error"
    rows = []
    fold_scores: dict[str, np.ndarray] = {}
    best_name = None
    best_score = -np.inf if classification else np.inf
    metric_label = "Accuracy" if classification else "RMSE"
    for name, model in candidates.items():
        try:
            scores = _cv_scores(model, X_train, y_train, splitter, scoring, classification)
        except Exception:
            continue
        display_scores = np.asarray(scores, dtype=float) if classification else -np.asarray(scores, dtype=float)
        mean = float(np.mean(display_scores))
        fold_scores[name] = display_scores
        rows.append({"Model": name, f"CV {metric_label}": mean, "CV Std": float(np.std(display_scores)), "Folds": folds})
        if (classification and mean > best_score) or (not classification and mean < best_score):
            best_score = mean
            best_name = name
    if not rows:
        raise ValueError(
            "Auto Model could not evaluate any candidate model; reduce the holdout or CV folds, "
            "or provide more training data."
        )
    comparison = pl.DataFrame(rows).sort(f"CV {metric_label}", descending=classification)
    comparison = comparison.with_columns(pl.Series("Rank", np.arange(1, comparison.height + 1)))
    best_model = candidates[best_name]
    best_model.fit(X_train, y_train)
    train_matrix = _probability_matrix(best_model, X_train, classification)
    test_matrix = _probability_matrix(best_model, X_test, classification)
    train_probability = _positive_probability(train_matrix)
    test_probability = _positive_probability(test_matrix)
    train_pred = _predict_with_threshold(best_model, X_train, train_matrix, classification, threshold)
    train_metrics = _metrics(y_train, train_pred, classification, train_probability, train_matrix)
    test_metrics: dict[str, float] = {}
    if len(X_test):
        test_pred = _predict_with_threshold(best_model, X_test, test_matrix, classification, threshold)
        test_metrics = _metrics(y_test, test_pred, classification, test_probability, test_matrix)
    evaluation_X, evaluation_y, evaluation_frame = (X_test, y_test, _take_rows(frame, test_idx)) if len(X_test) else (X_train, y_train, _take_rows(frame, train_idx))
    evaluation_matrix = test_matrix if len(X_test) else train_matrix
    y_pred = _predict_with_threshold(best_model, evaluation_X, evaluation_matrix, classification, threshold)
    probability = test_probability if len(X_test) else train_probability
    result_params = {
        "response": response,
        "predictors": [spec.column for spec in specs],
        "criterion": criterion,
        "validation": validation,
        "folds": folds,
        "seed": seed,
        "max_depth": max_depth,
        "cp": cp,
        "rf_trees": rf_trees,
        "rf_max_features": rf_max_features,
        "rf_min_leaf": rf_min_leaf,
        "rounds": rounds,
        "boost_depth": boost_depth,
        "learning_rate": learning_rate,
        "hidden": hidden,
        "decay": decay,
        "max_iter": max_iter,
        "subsample": subsample,
        "colsample": colsample,
        "min_child_weight": min_child_weight,
        "reg_lambda": reg_lambda,
        "reg_alpha": reg_alpha,
        "activation": activation,
        "solver": solver,
        "imputation": imputation,
        "threshold": threshold,
        "learning_curve": bool(learning_curve),
        "encodings": [spec.to_dict() for spec in specs],
        "backend": backend,
    }
    if class_weight:
        result_params["class_weight"] = class_weight
    result = AnalysisResult(
        title=f"Auto Model: {response}",
        analysis_type="automl",
        params=result_params,
    )
    if classification and abs(threshold - 0.5) > 1e-12:
        result.notes = (
            "Holdout metrics use the selected decision threshold. Model selection, cross-validation, "
            "and learning-curve diagnostics use the default 0.5 threshold."
        )
    if any(spec.encoding == "target" for spec in specs):
        target_note = (
            "Target-encoded features use out-of-fold (leave-one-out) values for training rows and the "
            "full training mapping for holdout rows; model-selection and cross-validation scores can still "
            "be optimistic for target-encoded predictors."
        )
        result.notes = f"{result.notes} {target_note}".strip() if result.notes else target_note
    result.add_table("Model Comparison", comparison)
    best_rows = [
        ("Selected model", best_name),
        ("CV metric", metric_label),
        ("CV score", best_score),
        ("Training N", len(X_train)),
        ("Test N", len(X_test)),
        ("CV folds", folds),
        *train_metrics.items(),
        *{f"Test {key}": value for key, value in test_metrics.items()}.items(),
    ]
    result.add_table(
        "Best Model",
        pl.DataFrame(
            {"Metric": [row[0] for row in best_rows], "Value": [row[1] for row in best_rows]},
            schema_overrides={"Value": pl.Object},
        ),
    )
    if best_name in fold_scores:
        _add_cv_outputs(result, fold_scores[best_name])
    raw_values = _raw_importance(best_model, feature_names, evaluation_X, evaluation_y)
    importance = pl.DataFrame()
    if raw_values is not None:
        grouped, detail = _group_importance(feature_names, raw_values, grouping)
        importance = grouped
        result.add_table("Variable Importance", grouped)
        result.add_plot("importance", {"variable": "Variable", "importance": "Importance"}, title="Variable Importance", data=grouped)
        if len(detail) > len(grouped):
            result.add_table("Variable Importance Detail", detail, include_in_report=False)
    _add_shap(result, best_model, evaluation_X, feature_names, grouping, classification, label_map, evaluation_frame)
    _add_common_outputs(result, evaluation_y, y_pred, classification, probability, label_map, evaluation_matrix)
    if hasattr(best_model, "tree_"):
        _add_tree_plot(result, best_model, feature_names, label_map, classification)
    _add_partial_dependence(
        result,
        best_model,
        frame,
        X,
        feature_names,
        importance,
        list(frame.columns[1:]),
        classification,
        len(label_map or {}),
    )
    if learning_curve:
        _add_learning_curve(result, best_model, X_train, y_train, splitter, scoring, classification)
    result.prediction_session = PredictionSession(
        title=f"Auto Model: {response}",
        response=response,
        frame=frame,
        encoded=X,
        model=best_model,
        feature_names=feature_names,
        classification=classification,
        label_map=label_map,
        threshold=threshold,
        train_idx=np.asarray(train_idx, dtype=int),
        test_idx=np.asarray(test_idx, dtype=int),
        grouping=grouping,
        encoders=encoders,
        specs=specs,
    )
    result.add_plot("model_comparison", {"model": "Model", "score": f"CV {metric_label}"}, title="Model Comparison", data=comparison)
    result.summary = f"Best model: {best_name} with CV {metric_label} = {best_score:.4g} across {folds} folds."
    return result


def svm_model(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "auto",
    c: float = 1.0,
    gamma: float | str = "scale",
    validation: float = 20.0,
    seed: int = 42,
    imputation: str = "drop",
    threshold: float = 0.5,
    class_weight: str | None = None,
    learning_curve: bool = False,
    encodings: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> AnalysisResult:
    return _run_model(
        "svm",
        f"Support Vector Machine: {response}",
        df,
        response,
        predictors,
        criterion,
        validation,
        seed,
        {"c": c, "gamma": gamma},
        {"C": c, "Gamma": gamma},
        imputation=imputation,
        threshold=threshold,
        class_weight=class_weight,
        learning_curve=learning_curve,
        encodings=encodings,
    )


def naive_bayes(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "classification",
    var_smoothing: float = 1e-9,
    validation: float = 20.0,
    seed: int = 42,
    imputation: str = "drop",
    threshold: float = 0.5,
    learning_curve: bool = False,
    encodings: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> AnalysisResult:
    return _run_model(
        "naive_bayes",
        f"Naive Bayes: {response}",
        df,
        response,
        predictors,
        criterion,
        validation,
        seed,
        {"var_smoothing": var_smoothing},
        {},
        imputation=imputation,
        threshold=threshold,
        learning_curve=learning_curve,
        encodings=encodings,
    )
