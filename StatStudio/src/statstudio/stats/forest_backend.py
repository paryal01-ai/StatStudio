"""Yggdrasil Decision Forests (YDF) backend for tree-based predictive models.

Tree models (CART, Random Forest, Gradient Boosting) are trained through
Google's YDF, which consumes mixed-type columns natively.  This lets tree
models sidestep the one-hot / target-encoding pipeline that numeric-only
learners (SVM, neural networks) still require, and it gives missing-value
handling for free.
"""

from __future__ import annotations

import math
import sys
from typing import Any, Mapping, Sequence

import numpy as np

try:  # pragma: no cover - exercised by presence/absence of the optional dep
    import ydf  # type: ignore
except Exception:  # pragma: no cover
    ydf = None  # type: ignore

try:
    import polars as pl
except Exception:  # pragma: no cover
    pl = None  # type: ignore

TREE_KINDS = frozenset({"cart", "random_forest", "xgboost"})

_LEARNERS = {
    "cart": "CartLearner",
    "random_forest": "RandomForestLearner",
    "xgboost": "GradientBoostedTreesLearner",
}

_NUMERIC_DTYPES = None
_INTEGER_DTYPES = None


def available() -> bool:
    return ydf is not None and pl is not None


def supported() -> bool:
    """YDF is supported only on Linux and only when the optional dep is installed."""
    return sys.platform.startswith("linux") and available()


def unavailable_reason() -> str:
    if not sys.platform.startswith("linux"):
        return "YDF is only available on Linux. Using scikit-learn."
    if ydf is None:
        return (
            "The optional 'ydf' package is not installed. Install it with "
            "'pip install statstudio[ydf]' on Linux to enable YDF. Using scikit-learn."
        )
    if pl is None:
        return "polars is required for the YDF backend. Using scikit-learn."
    return ""


def is_tree_kind(kind: str) -> bool:
    return str(kind).lower() in TREE_KINDS


def _dtype_sets():
    global _NUMERIC_DTYPES, _INTEGER_DTYPES
    if _NUMERIC_DTYPES is None:
        numeric = [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32, pl.Float64, pl.Boolean]
        decimal = getattr(pl, "Decimal", None)
        if decimal is not None:
            numeric.append(decimal)
        _NUMERIC_DTYPES = tuple(numeric)
        _INTEGER_DTYPES = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)
    return _NUMERIC_DTYPES, _INTEGER_DTYPES


def _is_numeric_dtype(dtype: Any) -> bool:
    numeric, _ = _dtype_sets()
    if any(dtype == item for item in numeric):
        return True
    return isinstance(dtype, getattr(pl, "Decimal", ()))


def _is_integer_dtype(dtype: Any) -> bool:
    _, integers = _dtype_sets()
    return any(dtype == item for item in integers)


def _to_polars(frame: Any, feature_names: Sequence[str] | None = None) -> "pl.DataFrame":
    """Return *frame* as a polars DataFrame (polars or a numpy matrix)."""
    if pl is None:  # pragma: no cover
        raise RuntimeError("polars is required for the YDF backend.")
    if isinstance(frame, pl.DataFrame):
        return frame
    array = np.asarray(frame)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    names = list(feature_names or [f"x{i}" for i in range(array.shape[1])])
    return pl.DataFrame({name: array[:, index] for index, name in enumerate(names)})


def _max_features_kwargs(params: Mapping[str, Any], n_features: int) -> dict[str, Any]:
    value = params.get("max_features", params.get("mtry", "auto"))
    n_features = max(1, int(n_features))
    if value is None:
        return {}
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"", "auto"}:
            return {}
        if text in {"all", "none"}:
            return {"num_candidate_attributes_ratio": 1.0}
        if text == "sqrt":
            return {"num_candidate_attributes_ratio": min(1.0, 1.0 / math.sqrt(n_features))}
        if text == "log2":
            return {"num_candidate_attributes_ratio": min(1.0, math.log2(max(2, n_features)) / n_features)}
        try:
            value = int(text)
        except (TypeError, ValueError):
            return {}
    try:
        number = int(value)
    except (TypeError, ValueError):
        return {}
    if number <= 0:
        return {}
    return {"num_candidate_attributes": min(number, n_features)}


def _balanced_class_weights(y: np.ndarray, classes: Sequence[int]) -> dict[str, float]:
    weights: dict[str, float] = {}
    total = float(len(y)) or 1.0
    for code in classes:
        count = float(np.sum(y == code))
        weights[str(int(code))] = (total / (len(classes) * count)) if count > 0 else 1.0
    return weights


class YDFEstimator:
    """Small sklearn-like adapter around a YDF tree model.

    Only the handful of attributes used by the predictive pipeline are
    exposed: ``fit``, ``predict``, ``predict_proba``, ``classes_`` and
    ``feature_importances_``.
    """

    is_ydf = True

    def __init__(self, kind: str, classification: bool, params: Mapping[str, Any] | None = None) -> None:
        if not supported():  # pragma: no cover
            reason = unavailable_reason() or "The 'ydf' package is required for tree models."
            raise ValueError(reason)
        self.kind = str(kind).lower()
        self.classification = bool(classification)
        self.params = dict(params or {})
        self.model = None
        self.classes_: np.ndarray | None = None
        self._label_classes: list[str] = []
        self._feature_names: list[str] = []
        self._label = "__target__"
        self._importance: np.ndarray | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X: Any, y: Any) -> "YDFEstimator":
        frame = _to_polars(X)
        if not self._feature_names:
            self._feature_names = [str(c) for c in frame.columns]
        # Coerce integer/bool/float columns to a stable numeric dtype; leave
        # everything else as text so YDF treats it as categorical.
        exprs = []
        for name in self._feature_names:
            dtype = frame.schema.get(name)
            if dtype is None:
                continue
            if _is_integer_dtype(dtype) or isinstance(dtype, getattr(pl, "Decimal", ())):
                exprs.append(pl.col(name).cast(pl.Float64))
            elif dtype == pl.Boolean:
                exprs.append(pl.col(name).cast(pl.Int8).cast(pl.Float64))
            elif not (_is_numeric_dtype(dtype) or dtype == pl.Utf8 or dtype == pl.Categorical or dtype == pl.Enum):
                exprs.append(pl.col(name).cast(pl.Utf8, strict=False))
        if exprs:
            frame = frame.with_columns(exprs)

        target = np.asarray(y)
        label = self._label
        while label in self._feature_names:
            label = f"_{label}"
        self._label = label

        if self.classification:
            codes = np.asarray(target, dtype=int)
            self.classes_ = np.unique(codes)
            self._label_classes = [str(int(v)) for v in self.classes_]
            train = frame.with_columns(pl.Series(label, codes.astype(np.int64)))
        else:
            values = np.asarray(target, dtype=float)
            self.classes_ = None
            train = frame.with_columns(pl.Series(label, values))

        features = self._feature_specs(frame)
        learner_name = _LEARNERS[self.kind]
        learner_cls = getattr(ydf, learner_name)
        task = ydf.Task.CLASSIFICATION if self.classification else ydf.Task.REGRESSION
        kwargs: dict[str, Any] = {
            "label": label,
            "task": task,
            "features": features,
            "min_vocab_frequency": 1,
        }
        kwargs.update(self._learner_params(frame.width))
        if self.params.get("class_weight") == "balanced" and self.classification:
            weights = _balanced_class_weights(np.asarray(target, dtype=int), self.classes_)
            kwargs["class_weights"] = weights
        if not self.classification:
            kwargs.pop("class_weights", None)
        learner = learner_cls(**kwargs)
        try:
            self.model = learner.train(train, verbose=0)
        except TypeError:
            self.model = learner.train(train)
        self._importance = self._compute_importance()
        return self

    def _feature_specs(self, frame: "pl.DataFrame") -> list[Any]:
        specs: list[Any] = []
        for name in self._feature_names:
            dtype = frame.schema.get(name)
            if dtype is not None and _is_numeric_dtype(dtype):
                specs.append(name)
            else:
                specs.append(
                    ydf.Column(
                        name,
                        semantic=ydf.Semantic.CATEGORICAL,
                        min_vocab_frequency=1,
                        max_vocab_count=max(2000, len(frame)),
                    )
                )
        return specs

    def _learner_params(self, n_features: int) -> dict[str, Any]:
        params = self.params
        seed = int(params.get("seed", params.get("random_state", 42)) or 42)
        kwargs: dict[str, Any] = {"random_seed": seed, "allow_na_conditions": True}
        max_depth = params.get("max_depth")
        if self.kind == "cart":
            if max_depth is not None:
                kwargs["max_depth"] = int(max_depth)
            min_leaf = params.get("min_leaf", 1)
            if min_leaf is not None:
                kwargs["min_examples"] = max(1, int(min_leaf))
        elif self.kind == "random_forest":
            kwargs["num_trees"] = int(params.get("trees", 100) or 100)
            if max_depth is not None:
                kwargs["max_depth"] = int(max_depth)
            min_leaf = params.get("min_leaf", 1)
            if min_leaf is not None:
                kwargs["min_examples"] = max(1, int(min_leaf))
            kwargs.update(_max_features_kwargs(params, n_features))
        elif self.kind == "xgboost":
            kwargs["num_trees"] = int(params.get("rounds", 100) or 100)
            kwargs["max_depth"] = int(max_depth if max_depth is not None else params.get("boost_depth", 3) or 3)
            kwargs["shrinkage"] = float(params.get("learning_rate", 0.1))
            kwargs["subsample"] = float(params.get("subsample", 1.0))
            kwargs["l1_regularization"] = float(params.get("reg_alpha", 0.0))
            kwargs["l2_regularization"] = float(params.get("reg_lambda", 1.0))
            kwargs.update(_max_features_kwargs(params, n_features))
        return kwargs

    # ------------------------------------------------------------- predict
    def _predict_frame(self, X: Any) -> "pl.DataFrame":
        frame = _to_polars(X, self._feature_names)
        present = [name for name in self._feature_names if name in frame.columns]
        return frame.select(present)

    def _raw_predict(self, X: Any) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("The model has not been fit yet.")
        return np.asarray(self.model.predict(self._predict_frame(X)))

    def predict_proba(self, X: Any) -> np.ndarray:
        if not self.classification:
            raise AttributeError("predict_proba is only available for classification models.")
        raw = self._raw_predict(X)
        if self.classes_ is None or len(self.classes_) <= 2:
            positive = np.asarray(raw, dtype=float).ravel()
            return np.column_stack([1.0 - positive, positive])
        matrix = np.asarray(raw, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix.reshape(-1, 1)
        return matrix

    def predict(self, X: Any) -> np.ndarray:
        if self.classification:
            matrix = self.predict_proba(X)
            codes = np.argmax(matrix, axis=1)
            if self.classes_ is not None:
                return np.asarray(self.classes_)[codes]
            return codes
        return np.asarray(self._raw_predict(X), dtype=float).ravel()

    # ---------------------------------------------------------- importance
    def _compute_importance(self) -> np.ndarray | None:
        if self.model is None:
            return None
        try:
            raw = self.model.variable_importances()
        except Exception:
            return None
        if not raw:
            return None
        metric = "SUM_SCORE" if "SUM_SCORE" in raw else next(iter(raw))
        values = {str(name): float(score) for score, name in raw[metric]}
        array = np.asarray([values.get(name, 0.0) for name in self._feature_names], dtype=float)
        total = float(np.sum(np.abs(array)))
        if total > 0:
            array = array / total
        return array

    @property
    def feature_importances_(self) -> np.ndarray:
        if self._importance is None:
            self._importance = self._compute_importance()
        if self._importance is None:
            raise AttributeError("feature_importances_ is unavailable for this model.")
        return self._importance

    def feature_names(self) -> list[str]:
        return list(self._feature_names)
