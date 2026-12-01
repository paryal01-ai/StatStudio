from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba

from statstudio.plots.common import color, frame, new_figure, numeric, rotate_labels, style_axes
from statstudio.stats.results import PlotSpec


def importance(spec: PlotSpec):
    data = frame(spec)
    if data.empty:
        return new_figure()
    variable_name = spec.params.get("variable", "Variable")
    importance_name = spec.params.get("importance", "Importance")
    if variable_name not in data.columns or importance_name not in data.columns:
        return new_figure()
    data = data.sort_values(importance_name, ascending=True)
    figure = new_figure(7, max(3.2, 0.36 * len(data) + 1.4))
    ax = figure.add_subplot(111)
    ax.barh(data[variable_name].astype(str), numeric(data, importance_name), color=color(0))
    style_axes(ax, spec.title or "Variable Importance", importance_name, variable_name)
    return figure


def shap_importance(spec: PlotSpec):
    data = frame(spec)
    if data.empty:
        return new_figure()
    feature_name = spec.params.get("feature", "Feature")
    importance_name = spec.params.get("importance", "Mean |SHAP|")
    if feature_name not in data.columns or importance_name not in data.columns:
        return new_figure()
    data = data.sort_values(importance_name, ascending=True)
    figure = new_figure(7, max(3.2, 0.36 * len(data) + 1.4))
    ax = figure.add_subplot(111)
    ax.barh(data[feature_name].astype(str), numeric(data, importance_name), color=color(0))
    style_axes(ax, spec.title or "SHAP Importance", str(importance_name), str(feature_name))
    return figure


def shap_summary(spec: PlotSpec):
    data = frame(spec)
    if data.empty:
        return new_figure()
    feature_name = spec.params.get("feature", "Feature")
    level_name = spec.params.get("level", "Level")
    value_name = spec.params.get("value", "SHAP")
    missing = [name for name in (feature_name, level_name, value_name) if name not in data.columns]
    if missing:
        return new_figure()
    data = data.copy()
    data[value_name] = pd.to_numeric(data[value_name], errors="coerce")
    data = data.dropna(subset=[value_name])
    if data.empty:
        return new_figure()
    magnitude = (
        data.groupby([feature_name, level_name])[value_name]
        .apply(lambda values: float(np.mean(np.abs(values))))
        .reset_index(name="_magnitude")
    )
    feature_order = (
        magnitude.groupby(feature_name)["_magnitude"].sum().sort_values(ascending=True).index.tolist()
    )
    positions: list[tuple[float, object, object]] = []
    labels: list[str] = []
    position = 0.0
    for feature in feature_order:
        subset = magnitude[magnitude[feature_name] == feature].sort_values("_magnitude", ascending=False)
        for _, row in subset.iterrows():
            positions.append((position, row[feature_name], row[level_name]))
            labels.append(str(row[level_name]))
            position += 1.0
        position += 0.6
    figure = new_figure(7, max(3.2, 0.34 * max(1, len(positions)) + 1.6))
    ax = figure.add_subplot(111)
    rng = np.random.default_rng(0)
    color_index = {feature: index for index, feature in enumerate(feature_order)}
    for y, feature, level in positions:
        values = data[(data[feature_name] == feature) & (data[level_name] == level)][value_name].to_numpy(dtype=float)
        if not len(values):
            continue
        jitter = rng.uniform(-0.18, 0.18, size=len(values))
        ax.scatter(
            values,
            y + jitter,
            s=9,
            alpha=0.55,
            color=color(color_index.get(feature, 0)),
            linewidths=0,
        )
    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=1)
    ax.set_yticks([position for position, _, _ in positions], labels, fontsize=8)
    style_axes(ax, spec.title or "SHAP Summary", str(value_name), "")
    return figure


def _shap_value_label(value: float) -> str:
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return str(value)


def shap_waterfall(spec: PlotSpec):
    data = frame(spec)
    if data.empty:
        return new_figure()
    feature_name = spec.params.get("feature", "Feature")
    shap_name = spec.params.get("shap", "SHAP")
    value_name = spec.params.get("value", "Value")
    if any(name not in data.columns for name in (feature_name, shap_name, value_name)):
        return new_figure()
    data = data.copy()
    data[shap_name] = pd.to_numeric(data[shap_name], errors="coerce")
    data[value_name] = pd.to_numeric(data[value_name], errors="coerce")
    data = data.dropna(subset=[shap_name])
    if data.empty:
        return new_figure()
    data["_magnitude"] = data[shap_name].abs()
    data = data.sort_values("_magnitude", ascending=True).reset_index(drop=True)
    base = float(spec.params.get("base_value", 0.0) or 0.0)
    try:
        prediction = float(spec.params.get("prediction"))
    except (TypeError, ValueError):
        prediction = float("nan")
    figure = new_figure(7.5, max(3.2, 0.38 * len(data) + 1.6))
    ax = figure.add_subplot(111)
    cumulative = base
    labels: list[str] = []
    for position, row in data.iterrows():
        contribution = float(row[shap_name])
        ax.barh(
            position,
            contribution,
            left=cumulative,
            height=0.72,
            color="#d95f02" if contribution >= 0 else "#3c78b4",
            edgecolor="white",
            linewidth=0.6,
        )
        labels.append(f"{row[feature_name]} = {_shap_value_label(row[value_name])}")
        cumulative += contribution
    ax.set_yticks(range(len(data)), labels, fontsize=8)
    if np.isfinite(base):
        ax.axvline(base, color="#888888", linestyle="--", linewidth=1)
    if np.isfinite(prediction):
        ax.axvline(prediction, color="#333333", linestyle="--", linewidth=1)
    style_axes(ax, spec.title or "SHAP Waterfall", "Model output", "")
    return figure


def confusion(spec: PlotSpec):
    labels = [str(v) for v in spec.params.get("labels", [])]
    matrix = np.asarray(spec.params.get("matrix", []), dtype=float)
    figure = new_figure(max(4.5, len(labels) * 1.1 + 2), max(4, len(labels) * 1.0 + 1.6))
    ax = figure.add_subplot(111)
    if matrix.size:
        image = ax.imshow(matrix, cmap="Blues")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{int(matrix[i, j])}", ha="center", va="center", fontsize=10, color="white" if matrix[i, j] > matrix.max() / 2 else "#20242a")
        figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(spec.title or "Confusion Matrix", fontsize=11, fontweight="bold")
    return figure


def model_comparison(spec: PlotSpec):
    data = frame(spec)
    model_name = spec.params.get("model", "Model")
    score_name = spec.params.get("score", "Score")
    figure = new_figure()
    ax = figure.add_subplot(111)
    ax.bar(data[model_name].astype(str), numeric(data, score_name), color=[color(i) for i in range(len(data))])
    rotate_labels(ax)
    style_axes(ax, spec.title or "Model Comparison", str(model_name), str(score_name))
    return figure


def interaction_grouped(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params["x"]
    y_name = spec.params["y"]
    group_name = spec.params.get("group")
    figure = new_figure()
    ax = figure.add_subplot(111)
    if group_name and group_name in data.columns:
        for index, (label, chunk) in enumerate(data.groupby(group_name, dropna=False, sort=True)):
            means = numeric(chunk, y_name).groupby(chunk[x_name]).mean()
            ax.plot([str(v) for v in means.index], means.to_numpy(), marker="o", linewidth=2, color=color(index), label="Missing" if pd.isna(label) else str(label))
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    else:
        means = numeric(data, y_name).groupby(data[x_name]).mean()
        ax.plot([str(v) for v in means.index], means.to_numpy(), marker="o", linewidth=2, color=color(0))
    rotate_labels(ax)
    style_axes(ax, spec.title or f"{y_name} by {x_name}", str(x_name), f"Mean {y_name}")
    return figure


def tree_plot(spec: PlotSpec):
    data = frame(spec)
    if data.empty:
        return new_figure()
    records = data.to_dict("records")
    lookup = {record.get("Id"): record for record in records}
    leaves = max(1, sum(1 for record in records if int(record.get("Leaf", 0))))
    depth = max((abs(float(record.get("Y", 0))) for record in records), default=0.0)
    figure = new_figure(max(6.0, leaves * 1.25 + 1.0), max(3.4, depth * 1.25 + 1.6))
    ax = figure.add_subplot(111)
    ax.axis("off")
    for record in records:
        parent = record.get("Parent")
        if parent is None or not (parent == parent):
            continue
        parent_record = lookup.get(parent)
        if parent_record is None:
            continue
        ax.plot(
            [float(parent_record.get("X", 0.0)), float(record.get("X", 0.0))],
            [float(parent_record.get("Y", 0.0)), float(record.get("Y", 0.0))],
            color="#7b8794",
            linewidth=1.0,
            zorder=0,
        )
    for record in records:
        leaf = bool(record.get("Leaf", 0))
        class_index = int(record.get("Class", -1))
        if leaf and class_index >= 0:
            face = to_rgba(color(class_index), 0.30)
        elif leaf:
            face = "#eef2f7"
        else:
            face = "#dce6f1"
        ax.text(
            float(record.get("X", 0.0)),
            float(record.get("Y", 0.0)),
            str(record.get("Label", "")),
            ha="center",
            va="center",
            fontsize=7,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": face, "edgecolor": "#5d6b7a", "linewidth": 0.8},
            zorder=2,
        )
    xs = [float(record.get("X", 0.0)) for record in records]
    ys = [float(record.get("Y", 0.0)) for record in records]
    ax.set_xlim(min(xs) - 1.0, max(xs) + 1.0)
    ax.set_ylim(min(ys) - 0.9, max(ys) + 0.9)
    ax.set_title(spec.title or "CART Tree", fontsize=11, fontweight="bold")
    return figure


def learning_curve(spec: PlotSpec):
    data = frame(spec)
    figure = new_figure()
    ax = figure.add_subplot(111)
    if not data.empty:
        sizes = numeric(data, "Training Size").to_numpy()
        train = numeric(data, "Train").to_numpy()
        validation = numeric(data, "Validation").to_numpy()
        train_std = numeric(data, "Train Std").to_numpy()
        validation_std = numeric(data, "Validation Std").to_numpy()
        ax.fill_between(sizes, train - train_std, train + train_std, color=color(0), alpha=0.15)
        ax.fill_between(sizes, validation - validation_std, validation + validation_std, color=color(1), alpha=0.15)
        ax.plot(sizes, train, marker="o", color=color(0), linewidth=2, label="Training")
        ax.plot(sizes, validation, marker="o", color=color(1), linewidth=2, label="Validation")
        ax.legend(frameon=False)
    label = spec.params.get("score_label", "Score")
    style_axes(ax, spec.title or "Learning Curve", "Training observations", str(label))
    return figure


def partial_dependence(spec: PlotSpec):
    data = frame(spec)
    figure = new_figure()
    ax = figure.add_subplot(111)
    if not data.empty:
        values = numeric(data, "Value").to_numpy()
        averages = numeric(data, "Average").to_numpy()
        ax.plot(values, averages, marker="o", markersize=3, color=color(0), linewidth=1.8)
    feature = spec.params.get("feature", "Predictor")
    style_axes(ax, spec.title or f"Partial Dependence: {feature}", str(feature), "Average prediction")
    return figure
