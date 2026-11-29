from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC, SVR
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from statstudio.stats.results import AnalysisResult

DEFAULT_PREDICTORS = "__default__"


def _is_classification(series: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series):
        return True
    if not pd.api.types.is_numeric_dtype(series):
        return True
    return series.nunique(dropna=True) <= 10 and not pd.api.types.is_float_dtype(series)


def _prepare(
    df: pd.DataFrame,
    response: str,
    predictors: Sequence[str] | None,
    criterion: str = "auto",
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, bool, list[str], dict[int, str] | None]:
    if response not in df.columns:
        raise KeyError(response)
    if not predictors:
        numeric = [c for c in df.columns if c != response and pd.api.types.is_numeric_dtype(df[c])]
        predictors = numeric
    predictors = [p for p in predictors if p != response and p in df.columns]
    if not predictors:
        raise ValueError("Choose at least one predictor.")
    frame = df[[response] + predictors].copy()
    for predictor in predictors:
        if not pd.api.types.is_numeric_dtype(frame[predictor]):
            frame[predictor] = frame[predictor].astype(object)
            frame[predictor] = frame[predictor].where(frame[predictor].notna(), "(missing)")
    frame = frame.dropna(subset=[response])
    numeric_predictors = [p for p in predictors if pd.api.types.is_numeric_dtype(frame[p])]
    if numeric_predictors:
        frame = frame.dropna(subset=numeric_predictors)
    if len(frame) < 10:
        raise ValueError("At least ten complete rows are required.")
    if criterion == "classification":
        classification = True
    elif criterion == "regression":
        classification = False
    else:
        classification = _is_classification(frame[response])
    y = frame[response]
    label_map: dict[int, str] | None = None
    if classification:
        classes = sorted(y.astype(str).unique().tolist())
        mapping = {label: index for index, label in enumerate(classes)}
        label_map = {index: label for label, index in mapping.items()}
        y_array = y.astype(str).map(mapping).to_numpy(dtype=int)
    else:
        y_array = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
        mask = ~np.isnan(y_array)
        frame = frame.loc[mask]
        y_array = y_array[mask]
    X = pd.get_dummies(frame[predictors], drop_first=False, dtype=float)
    return frame, X.to_numpy(dtype=float), np.asarray(y_array), classification, list(X.columns), label_map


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
    return train_test_split(np.arange(n), test_size=validation / 100.0, random_state=seed, stratify=stratify)


def _split(X: np.ndarray, y: np.ndarray, validation: float, seed: int, classification: bool):
    train, test = _split_indices(len(X), y, validation, seed, classification)
    return X[train], X[test], y[train], y[test]


def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classification: bool,
    probability: np.ndarray | None = None,
) -> dict[str, float]:
    if classification:
        values = {
            "Accuracy": float(accuracy_score(y_true, y_pred)),
            "Balanced accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "Precision (weighted)": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "Recall (weighted)": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            "F1 (weighted)": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }
        if probability is not None and len(np.unique(y_true)) == 2:
            try:
                values["ROC AUC"] = float(roc_auc_score(y_true, probability))
            except Exception:
                pass
        return values
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R-squared": float(r2_score(y_true, y_pred)),
    }


def _importance(model, feature_names: list[str], X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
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
            return pd.DataFrame()
    values = np.asarray(values).ravel()
    if len(values) != len(feature_names):
        values = values[: len(feature_names)]
    frame = pd.DataFrame({"Variable": feature_names, "Importance": values})
    return frame.sort_values("Importance", ascending=False).reset_index(drop=True)


def _add_common_outputs(
    result: AnalysisResult,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classification: bool,
    probability: np.ndarray | None,
    label_map: dict[int, str] | None,
) -> None:
    if classification:
        labels = sorted(set(np.asarray(y_true).tolist()) | set(np.asarray(y_pred).tolist()))
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        display = label_map or {int(v): str(v) for v in labels}
        confusion = pd.DataFrame(matrix, index=[display.get(int(v), v) for v in labels], columns=[display.get(int(v), v) for v in labels])
        confusion = confusion.reset_index().rename(columns={"index": "Actual"})
        result.add_table("Confusion Matrix", confusion)
        result.add_plot(
            "confusion",
            {"labels": [display.get(int(v), v) for v in labels], "matrix": matrix.tolist()},
            title="Confusion Matrix",
        )
    else:
        plot_frame = pd.DataFrame({"Actual": y_true, "Predicted": y_pred})
        result.add_plot("actual_predicted", {"actual": "Actual", "predicted": "Predicted", "identity": True}, title="Actual vs Predicted", data=plot_frame)
    if classification and probability is not None:
        threshold_rows = []
        for threshold in np.linspace(0.05, 0.95, 19):
            predicted = (np.asarray(probability) >= threshold).astype(int)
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
        result.add_table("Threshold / Cost Table", pd.DataFrame(threshold_rows))
        if len(np.unique(y_true)) == 2:
            fpr, tpr, _ = roc_curve(y_true, probability)
            result.add_plot(
                "roc",
                {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(roc_auc_score(y_true, probability))},
                title="ROC Curve",
            )
        order = np.argsort(-np.asarray(probability, dtype=float))
        actual_sorted = np.asarray(y_true)[order]
        positives = max(1, int(np.sum(actual_sorted == 1)))
        cumulative_gain = np.cumsum(actual_sorted == 1) / positives
        population = np.arange(1, len(actual_sorted) + 1) / len(actual_sorted)
        lift = cumulative_gain / population
        gain_table = pd.DataFrame({"Population Fraction": population, "Cumulative Gain": cumulative_gain, "Lift": lift})
        result.add_table("Lift / Gain", gain_table.iloc[:: max(1, len(gain_table) // 20)].reset_index(drop=True))
        result.add_plot("line", {"x": "Population Fraction", "y": "Cumulative Gain", "y2": "Lift"}, title="Cumulative Gain / Lift", data=gain_table)


def _outcome_table(name: str, train_metrics: dict[str, float], test_metrics: dict[str, float], extra: dict[str, Any] | None = None) -> pd.DataFrame:
    rows = [("Model", name), ("Training N", extra.get("train_n") if extra else None), ("Test N", extra.get("test_n") if extra else None)]
    for key, value in train_metrics.items():
        rows.append((f"Train {key}", value))
    for key, value in test_metrics.items():
        rows.append((f"Test {key}", value))
    if extra:
        for key, value in extra.items():
            if key not in {"train_n", "test_n"}:
                rows.append((key, value))
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def _model_wrapper(kind: str, classification: bool, params: dict[str, Any]):
    if kind == "cart":
        if classification:
            return DecisionTreeClassifier(max_depth=params.get("max_depth"), min_samples_leaf=params.get("min_leaf", 1), ccp_alpha=params.get("cp", 0.0), random_state=params.get("seed", 42))
        return DecisionTreeRegressor(max_depth=params.get("max_depth"), min_samples_leaf=params.get("min_leaf", 1), ccp_alpha=params.get("cp", 0.0), random_state=params.get("seed", 42))
    if kind == "random_forest":
        common = dict(
            n_estimators=params.get("trees", 100),
            max_features=params.get("mtry"),
            max_depth=params.get("max_depth"),
            min_samples_leaf=params.get("min_leaf", 1),
            random_state=params.get("seed", 42),
            n_jobs=-1,
        )
        split_criterion = params.get("split_criterion")
        allowed = (
            {"gini", "entropy", "log_loss"}
            if classification
            else {"squared_error", "friedman_mse", "absolute_error", "poisson"}
        )
        if split_criterion in allowed:
            common["criterion"] = split_criterion
        return RandomForestClassifier(**common) if classification else RandomForestRegressor(**common)
    if kind == "svm":
        gamma = params.get("gamma", "scale")
        if isinstance(gamma, (int, float)) and (not np.isfinite(gamma) or gamma <= 0):
            raise ValueError("SVM gamma must be a positive finite number or Scale/Auto.")
        common = dict(C=params.get("c", 1.0), gamma=gamma, random_state=params.get("seed", 42))
        if classification:
            return SVC(**common, probability=True)
        return SVR(C=common["C"], gamma=common["gamma"])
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
    if kind == "xgboost":
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except Exception as exc:
            raise ValueError("XGBoost is not installed. Install the 'xgboost' package to use this model.") from exc
        common = dict(
            n_estimators=params.get("rounds", 100),
            max_depth=params.get("max_depth", 3),
            learning_rate=params.get("learning_rate", 0.1),
            subsample=params.get("subsample", 1.0),
            colsample_bytree=params.get("colsample", 1.0),
            min_child_weight=params.get("min_child_weight", 1),
            reg_lambda=params.get("reg_lambda", 1.0),
            reg_alpha=params.get("reg_alpha", 0.0),
            random_state=params.get("seed", 42),
        )
        if classification:
            return XGBClassifier(**common, eval_metric="mlogloss")
        return XGBRegressor(**common)
    raise ValueError(f"Unknown model: {kind}")


def _run_model(
    kind: str,
    title: str,
    df: pd.DataFrame,
    response: str,
    predictors: Sequence[str] | None,
    criterion: str,
    validation: float,
    seed: int,
    params: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> AnalysisResult:
    frame, X, y, classification, feature_names, label_map = _prepare(df, response, predictors, criterion)
    train_idx, test_idx = _split_indices(len(X), y, validation, seed, classification)
    X_train, X_test, y_train, y_test = X[train_idx], X[test_idx], y[train_idx], y[test_idx]
    model = _model_wrapper(kind, classification, {**params, "seed": seed})
    model.fit(X_train, y_train)
    train_probability = None
    test_probability = None
    if classification and hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_train)
            if proba.shape[1] == 2:
                train_probability = proba[:, 1]
        except Exception:
            pass
    train_metrics = _metrics(y_train, model.predict(X_train), classification, train_probability)
    test_metrics: dict[str, float] = {}
    if len(X_test):
        if classification and hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X_test)
                if proba.shape[1] == 2:
                    test_probability = proba[:, 1]
            except Exception:
                pass
        test_metrics = _metrics(y_test, model.predict(X_test), classification, test_probability)
    evaluation_X, evaluation_y, evaluation_frame = (X_test, y_test, frame.iloc[test_idx].reset_index(drop=True)) if len(X_test) else (X_train, y_train, frame.iloc[train_idx].reset_index(drop=True))
    y_pred = model.predict(evaluation_X)
    probability = test_probability if len(X_test) else train_probability
    result = AnalysisResult(title=title, analysis_type=kind, params={"response": response, "predictors": list(predictors or []), "criterion": criterion, "validation": validation, "seed": seed, **params})
    result.add_table("Model Summary", _outcome_table(kind.replace("_", " ").title(), train_metrics, test_metrics, {**(extra or {}), "train_n": len(X_train), "test_n": len(X_test), "Evaluation": "Test holdout" if len(X_test) else "Training", "Predictors": len(feature_names)}))
    importance = _importance(model, feature_names, evaluation_X, evaluation_y)
    if not importance.empty:
        result.add_table("Variable Importance", importance)
        result.add_plot("importance", {"variable": "Variable", "importance": "Importance"}, title="Variable Importance", data=importance)
    try:
        folds = max(2, min(5, len(X_train)))
        if classification:
            folds = max(2, min(folds, int(pd.Series(y_train).value_counts().min())))
            splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            scoring = "accuracy"
        else:
            splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
            scoring = "neg_root_mean_squared_error"
        scores = cross_val_score(clone(model), X_train, y_train, cv=splitter, scoring=scoring, n_jobs=-1)
        cv_value = float(np.mean(scores))
        if not classification:
            cv_value = -cv_value
        result.add_table("Cross-Validation", pd.DataFrame([{"Folds": folds, "Metric": scoring, "Score": cv_value, "Std Dev": float(np.std(scores))}]))
    except Exception:
        pass
    _add_common_outputs(result, evaluation_y, y_pred, classification, probability, label_map)
    metric_text = ", ".join(f"{key} = {value:.4g}" for key, value in (test_metrics or train_metrics).items())
    evaluation_label = "held-out test" if len(X_test) else "training"
    result.summary = f"{title} on {len(evaluation_frame)} {evaluation_label} rows ({len(feature_names)} encoded predictors). {metric_text}."
    return result


def cart(
    df: pd.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "auto",
    max_depth: int | None = 6,
    min_leaf: int = 1,
    cp: float = 0.0,
    validation: float = 20.0,
    seed: int = 42,
) -> AnalysisResult:
    return _run_model("cart", f"Partition (CART): {response}", df, response, predictors, criterion, validation, seed, {"max_depth": max_depth, "min_leaf": min_leaf, "cp": cp})


def random_forest(
    df: pd.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "auto",
    trees: int = 100,
    mtry: int | None = None,
    min_leaf: int = 1,
    max_depth: int | None = None,
    split_criterion: str | None = None,
    validation: float = 20.0,
    seed: int = 42,
) -> AnalysisResult:
    return _run_model("random_forest", f"Random Forest: {response}", df, response, predictors, criterion, validation, seed, {"trees": trees, "mtry": mtry, "min_leaf": min_leaf, "max_depth": max_depth, "split_criterion": split_criterion}, {"Trees": trees})


def neural_network(
    df: pd.DataFrame,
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
) -> AnalysisResult:
    return _run_model("neural", f"Neural Network: {response}", df, response, predictors, criterion, validation, seed, {"hidden": hidden, "decay": decay, "max_iter": max_iter, "activation": activation, "solver": solver}, {"Hidden Units": hidden})


def xgboost_model(
    df: pd.DataFrame,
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
) -> AnalysisResult:
    return _run_model(
        "xgboost",
        f"XGBoost: {response}",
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
    )


def automl(
    df: pd.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "auto",
    validation: float = 20.0,
    folds: int = 5,
    seed: int = 42,
    max_depth: int | None = 6,
    cp: float = 0.0,
    rf_trees: int = 100,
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
) -> AnalysisResult:
    frame, X, y, classification, feature_names, label_map = _prepare(df, response, predictors, criterion)
    train_idx, test_idx = _split_indices(len(X), y, validation, seed, classification)
    X_train, X_test, y_train, y_test = X[train_idx], X[test_idx], y[train_idx], y[test_idx]
    candidates = {
        "CART": _model_wrapper("cart", classification, {"max_depth": max_depth, "cp": cp, "seed": seed}),
        "Random Forest": _model_wrapper("random_forest", classification, {"trees": rf_trees, "mtry": rf_mtry, "min_leaf": rf_min_leaf, "seed": seed}),
        "Neural Network": _model_wrapper("neural", classification, {"hidden": hidden, "decay": decay, "max_iter": max_iter, "activation": activation, "solver": solver, "seed": seed}),
    }
    try:
        candidates["XGBoost"] = _model_wrapper(
            "xgboost",
            classification,
            {
                "rounds": rounds,
                "max_depth": boost_depth,
                "learning_rate": learning_rate,
                "subsample": subsample,
                "colsample": colsample,
                "min_child_weight": min_child_weight,
                "reg_lambda": reg_lambda,
                "reg_alpha": reg_alpha,
                "seed": seed,
            },
        )
    except Exception:
        pass
    if folds < 2:
        raise ValueError("Auto Model requires at least two cross-validation folds.")
    folds = min(folds, len(X_train))
    if folds < 2:
        raise ValueError("Auto Model requires at least two training observations for cross-validation.")
    if classification:
        min_class = int(pd.Series(y_train).value_counts().min())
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
    best_name = None
    best_score = -np.inf
    for name, model in candidates.items():
        try:
            scores = cross_val_score(model, X_train, y_train, cv=splitter, scoring=scoring, n_jobs=-1)
        except Exception:
            continue
        mean = float(np.mean(scores))
        rows.append({"Model": name, f"CV {scoring}": mean, "CV Std": float(np.std(scores)), "Folds": folds})
        if mean > best_score:
            best_score = mean
            best_name = name
    if not rows:
        raise ValueError(
            "Auto Model could not evaluate any candidate model; reduce the holdout or CV folds, "
            "or provide more training data."
        )
    comparison = pd.DataFrame(rows).sort_values(f"CV {scoring}", ascending=False).reset_index(drop=True)
    comparison["Rank"] = np.arange(1, len(comparison) + 1)
    best_model = candidates[best_name]
    best_model.fit(X_train, y_train)
    train_probability = None
    test_probability = None
    if classification and hasattr(best_model, "predict_proba"):
        try:
            proba = best_model.predict_proba(X_train)
            if proba.shape[1] == 2:
                train_probability = proba[:, 1]
        except Exception:
            pass
    train_metrics = _metrics(y_train, best_model.predict(X_train), classification, train_probability)
    test_metrics: dict[str, float] = {}
    if len(X_test):
        if classification and hasattr(best_model, "predict_proba"):
            try:
                proba = best_model.predict_proba(X_test)
                if proba.shape[1] == 2:
                    test_probability = proba[:, 1]
            except Exception:
                pass
        test_metrics = _metrics(y_test, best_model.predict(X_test), classification, test_probability)
    evaluation_X, evaluation_y, evaluation_frame = (X_test, y_test, frame.iloc[test_idx].reset_index(drop=True)) if len(X_test) else (X_train, y_train, frame.iloc[train_idx].reset_index(drop=True))
    y_pred = best_model.predict(evaluation_X)
    probability = test_probability if len(X_test) else train_probability
    result = AnalysisResult(
        title=f"Auto Model: {response}",
        analysis_type="automl",
        params={
            "response": response,
            "predictors": list(predictors or []),
            "criterion": criterion,
            "validation": validation,
            "folds": folds,
            "seed": seed,
            "max_depth": max_depth,
            "cp": cp,
            "rf_trees": rf_trees,
            "rf_mtry": rf_mtry,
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
        },
    )
    result.add_table("Model Comparison", comparison)
    result.add_table(
        "Best Model",
        pd.DataFrame(
            [
                ("Selected model", best_name),
                ("CV metric", scoring),
                ("CV score", best_score),
                ("Training N", len(X_train)),
                ("Test N", len(X_test)),
                ("CV folds", folds),
                *train_metrics.items(),
                *{f"Test {key}": value for key, value in test_metrics.items()}.items(),
            ],
            columns=["Metric", "Value"],
        ),
    )
    importance = _importance(best_model, feature_names, evaluation_X, evaluation_y)
    if not importance.empty:
        result.add_table("Variable Importance", importance)
        result.add_plot("importance", {"variable": "Variable", "importance": "Importance"}, title="Variable Importance", data=importance)
    _add_common_outputs(result, evaluation_y, y_pred, classification, probability, label_map)
    result.add_plot("model_comparison", {"model": "Model", "score": f"CV {scoring}"}, title="Model Comparison", data=comparison)
    result.summary = f"Best model: {best_name} with CV {scoring} = {best_score:.4g} across {folds} folds."
    return result


def svm_model(
    df: pd.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "auto",
    c: float = 1.0,
    gamma: float | str = "scale",
    validation: float = 20.0,
    seed: int = 42,
) -> AnalysisResult:
    return _run_model("svm", f"Support Vector Machine: {response}", df, response, predictors, criterion, validation, seed, {"c": c, "gamma": gamma}, {"C": c, "Gamma": gamma})


def naive_bayes(
    df: pd.DataFrame,
    response: str,
    predictors: Sequence[str] | None = None,
    criterion: str = "classification",
    var_smoothing: float = 1e-9,
    validation: float = 20.0,
    seed: int = 42,
) -> AnalysisResult:
    return _run_model("naive_bayes", f"Naive Bayes: {response}", df, response, predictors, criterion, validation, seed, {"var_smoothing": var_smoothing}, {})
