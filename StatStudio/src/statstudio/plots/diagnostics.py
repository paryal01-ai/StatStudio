from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import dendrogram

from statstudio.plots.common import color, frame, group_frames, new_figure, numeric, style_axes
from statstudio.stats.results import PlotSpec


def actual_predicted(spec: PlotSpec):
    data = frame(spec)
    actual = numeric(data, spec.params["actual"]).to_numpy()
    predicted = numeric(data, spec.params["predicted"]).to_numpy()
    figure = new_figure()
    ax = figure.add_subplot(111)
    ax.scatter(predicted, actual, s=30, alpha=0.8, color=color(0))
    if spec.params.get("identity", True):
        values = np.concatenate([actual, predicted])
        values = values[np.isfinite(values)]
        if values.size:
            low, high = float(values.min()), float(values.max())
            ax.plot([low, high], [low, high], linestyle="--", color="#666666")
    style_axes(ax, spec.title or "Actual vs Predicted", "Predicted", "Actual")
    return figure


def residual_fitted(spec: PlotSpec):
    data = frame(spec)
    fitted = numeric(data, spec.params["fitted"]).to_numpy()
    residual = numeric(data, spec.params["residual"]).to_numpy()
    figure = new_figure()
    ax = figure.add_subplot(111)
    ax.scatter(fitted, residual, s=30, alpha=0.8, color=color(0))
    if spec.params.get("zero", True):
        ax.axhline(0, color="#333333", linestyle="--", linewidth=1)
    style_axes(ax, spec.title or "Residuals vs Fitted", "Fitted", "Residual")
    return figure


def qq(spec: PlotSpec):
    data = frame(spec)
    values = numeric(data, spec.params["column"]).drop_nulls().to_numpy()
    figure = new_figure()
    ax = figure.add_subplot(111)
    if len(values) < 2:
        ax.text(0.5, 0.5, "Not enough data for a Q-Q plot", ha="center", va="center", transform=ax.transAxes, fontsize=10, color="#888888")
        style_axes(ax, spec.title or "Normal Q-Q Plot", "Theoretical Quantiles", "Sample Quantiles")
        return figure
    (osm, osr), (slope, intercept, r) = stats.probplot(values, dist="norm")
    ax.scatter(osm, osr, s=26, alpha=0.8, color=color(0))
    ax.plot(osm, slope * osm + intercept, color=color(1), linewidth=1.6)
    style_axes(ax, spec.title or "Normal Q-Q Plot", "Theoretical Quantiles", "Sample Quantiles")
    return figure


def roc(spec: PlotSpec):
    fpr = spec.params["fpr"]
    tpr = spec.params["tpr"]
    auc = spec.params.get("auc")
    figure = new_figure(5.5, 5)
    ax = figure.add_subplot(111)
    ax.plot(fpr, tpr, color=color(0), linewidth=2, label=f"AUC = {auc:.3f}" if auc is not None else None)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1)
    if auc is not None:
        ax.legend(frameon=False)
    style_axes(ax, spec.title or "ROC Curve", "False Positive Rate", "True Positive Rate")
    return figure


def roc_ovr(spec: PlotSpec):
    curves = spec.params.get("curves") or []
    figure = new_figure(5.8, 5)
    ax = figure.add_subplot(111)
    for index, curve in enumerate(curves):
        auc = curve.get("auc")
        label = curve.get("label", f"Class {index + 1}")
        if auc is not None:
            label = f"{label} (AUC = {float(auc):.3f})"
        ax.plot(curve["fpr"], curve["tpr"], color=color(index), linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1)
    if curves:
        ax.legend(frameon=False, fontsize=8)
    style_axes(ax, spec.title or "Multiclass ROC (One-vs-Rest)", "False Positive Rate", "True Positive Rate")
    return figure


def pr_curve(spec: PlotSpec):
    precision = np.asarray(spec.params.get("precision", []), dtype=float)
    recall = np.asarray(spec.params.get("recall", []), dtype=float)
    average = spec.params.get("ap")
    figure = new_figure(5.5, 5)
    ax = figure.add_subplot(111)
    label = f"Average precision = {float(average):.3f}" if average is not None else None
    ax.plot(recall, precision, color=color(0), linewidth=2, label=label)
    if label:
        ax.legend(frameon=False)
    style_axes(ax, spec.title or "Precision-Recall Curve", "Recall", "Precision")
    return figure


def calibration(spec: PlotSpec):
    predicted = np.asarray(spec.params.get("predicted", []), dtype=float)
    observed = np.asarray(spec.params.get("observed", []), dtype=float)
    brier = spec.params.get("brier")
    figure = new_figure(5.5, 5)
    ax = figure.add_subplot(111)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1)
    label = f"Brier = {float(brier):.3f}" if brier is not None else None
    ax.plot(predicted, observed, marker="o", color=color(0), linewidth=2, label=label)
    if label:
        ax.legend(frameon=False)
    style_axes(ax, spec.title or "Calibration Curve", "Mean Predicted Probability", "Observed Frequency")
    return figure


def scree(spec: PlotSpec):
    eigenvalues = spec.params["eigenvalues"]
    figure = new_figure()
    ax = figure.add_subplot(111)
    x = np.arange(1, len(eigenvalues) + 1)
    ax.plot(x, eigenvalues, marker="o", color=color(0), linewidth=2)
    ax.bar(x, eigenvalues, color=color(0), alpha=0.18)
    style_axes(ax, spec.title or "Scree Plot", "Component", "Eigenvalue")
    return figure


def pca_biplot(spec: PlotSpec):
    data = frame(spec)
    figure = new_figure()
    ax = figure.add_subplot(111)
    if "PC1" in data.columns and "PC2" in data.columns:
        ax.scatter(data["PC1"].to_numpy(), data["PC2"].to_numpy(), s=28, alpha=0.7, color=color(0))
    loadings = spec.params.get("loadings") or []
    if loadings:
        pc1_max = float(data["PC1"].drop_nulls().abs().max()) if "PC1" in data.columns and data["PC1"].drop_nulls().len() else 1.0
        pc2_max = float(data["PC2"].drop_nulls().abs().max()) if "PC2" in data.columns and data["PC2"].drop_nulls().len() else 1.0
        scale = max(pc1_max, pc2_max) * 0.8
        for item in loadings:
            if "PC1" in item and "PC2" in item:
                x, y = item["PC1"], item["PC2"]
                ax.arrow(0, 0, x * scale, y * scale, color=color(1), width=0.002, head_width=0.04, alpha=0.8)
                ax.text(x * scale * 1.08, y * scale * 1.08, str(item.get("Variable", "")), color=color(1), fontsize=8)
    style_axes(ax, spec.title or "PCA Biplot", "PC1", "PC2")
    return figure


def cluster_scatter(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params["x"]
    y_name = spec.params["y"]
    group_name = spec.params.get("group")
    figure = new_figure()
    ax = figure.add_subplot(111)
    if group_name and group_name in data.columns:
        for index, (label, chunk) in enumerate(group_frames(data, group_name)):
            ax.scatter(numeric(chunk, x_name).to_numpy(), numeric(chunk, y_name).to_numpy(), s=30, alpha=0.8, color=color(index), label=f"Cluster {label}")
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.scatter(numeric(data, x_name).to_numpy(), numeric(data, y_name).to_numpy(), s=30, color=color(0))
    style_axes(ax, spec.title or "Cluster Scatter", str(x_name), str(y_name))
    return figure


def dendrogram_plot(spec: PlotSpec):
    linkage_matrix = np.asarray(spec.params["linkage"], dtype=float)
    figure = new_figure(8, 4.5)
    ax = figure.add_subplot(111)
    dendrogram(linkage_matrix, ax=ax, no_labels=True, color_threshold=0)
    style_axes(ax, spec.title or "Dendrogram", "Observations", "Distance")
    return figure


def weibull_plot(spec: PlotSpec):
    import numpy as np

    times = np.asarray(spec.params.get("time", []), dtype=float)
    censored = np.asarray(spec.params.get("censored", []), dtype=bool)
    shape = float(spec.params.get("shape", 1.0))
    scale = float(spec.params.get("scale", 1.0))
    figure = new_figure()
    ax = figure.add_subplot(111)
    if len(times):
        order = np.argsort(times)
        times = times[order]
        if censored.size != times.size:
            raise ValueError("The censoring vector must match the number of survival times.")
        censored = censored[order]
        survival = 1.0
        xs, ys = [], []
        n = len(times)
        for value in np.unique(times):
            at_risk = n - int(np.searchsorted(times, value, side="left"))
            events = int(np.sum((times == value) & ~censored))
            if events and at_risk > 0:
                survival *= 1 - events / at_risk
            if events and 0 < survival < 1 and value > 0:
                xs.append(np.log(value))
                ys.append(np.log(-np.log(survival)))
        ax.scatter(xs, ys, s=22, color=color(0), alpha=0.8, label="Empirical")
        if len(xs) and scale > 0 and shape > 0:
            lo, hi = min(xs), max(xs)
            grid = np.linspace(lo, hi, 100)
            ax.plot(grid, shape * grid - shape * np.log(scale), color=color(1), linewidth=2, label="Weibull fit")
            ax.legend(frameon=False, fontsize=8)
    style_axes(ax, spec.title or "Weibull Probability Plot", "ln(Time)", "ln(-ln S)")
    return figure


def residual_order(spec: PlotSpec):
    data = frame(spec)
    figure = new_figure()
    ax = figure.add_subplot(111)
    ax.plot(numeric(data, "Observation").to_numpy(), numeric(data, "Residual").to_numpy(), marker="o", markersize=3, linewidth=1.0, color=color(0))
    ax.axhline(0, color="#333333", linestyle="--", linewidth=1)
    style_axes(ax, spec.title or "Residuals vs Observation Order", "Observation", "Residual")
    return figure


def scale_location(spec: PlotSpec):
    data = frame(spec)
    figure = new_figure()
    ax = figure.add_subplot(111)
    ax.scatter(numeric(data, "Fitted").to_numpy(), numeric(data, "SqrtAbsStdResidual").to_numpy(), s=28, alpha=0.8, color=color(0))
    style_axes(ax, spec.title or "Scale-Location", "Fitted", "sqrt(|Standardized Residual|)")
    return figure


def leverage(spec: PlotSpec):
    import numpy as np

    data = frame(spec)
    figure = new_figure()
    ax = figure.add_subplot(111)
    leverage_values = numeric(data, "Leverage").to_numpy()
    residual = numeric(data, "StdResidual").to_numpy()
    cooks = numeric(data, "Cooks").to_numpy()
    finite = np.isfinite(leverage_values) & np.isfinite(residual) & np.isfinite(cooks)
    threshold = spec.params.get("cook_threshold", 4 / max(1, int(finite.sum())))
    maximum = float(np.nanmax(cooks[finite])) if finite.any() else 1.0
    sizes = 24 + 240 * np.clip(cooks[finite] / (maximum or 1), 0, 1)
    colors = [color(4) if value > threshold else color(0) for value in cooks[finite]]
    ax.scatter(leverage_values[finite], residual[finite], s=sizes, alpha=0.8, color=colors)
    ax.axhline(0, color="#333333", linestyle="--", linewidth=1)
    if finite.any():
        ax.axvline(2 * float(leverage_values[finite].mean()), color="#888888", linestyle=":", linewidth=1)
    style_axes(ax, spec.title or "Leverage vs Standardized Residuals", "Leverage", "Standardized Residual")
    return figure


def cooks_distance(spec: PlotSpec):
    data = frame(spec)
    figure = new_figure()
    ax = figure.add_subplot(111)
    observations = numeric(data, "Observation").to_numpy()
    cooks = numeric(data, "Cooks").to_numpy()
    finite = np.isfinite(observations) & np.isfinite(cooks)
    threshold = spec.params.get("cook_threshold", 4 / max(1, int(finite.sum())))
    ax.vlines(observations[finite], 0, cooks[finite], color=color(0), linewidth=1.6)
    ax.axhline(threshold, color=color(4), linestyle="--", linewidth=1, label="4/n threshold")
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax, spec.title or "Cook's Distance", "Observation", "Cook's D")
    return figure
