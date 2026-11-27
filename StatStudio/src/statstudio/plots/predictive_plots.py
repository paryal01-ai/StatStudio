from __future__ import annotations

import numpy as np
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
            ax.plot([str(v) for v in means.index], means.to_numpy(), marker="o", linewidth=2, color=color(index), label=str(label))
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    else:
        means = numeric(data, y_name).groupby(data[x_name]).mean()
        ax.plot([str(v) for v in means.index], means.to_numpy(), marker="o", linewidth=2, color=color(0))
    rotate_labels(ax)
    style_axes(ax, spec.title or f"{y_name} by {x_name}", str(x_name), f"Mean {y_name}")
    return figure
