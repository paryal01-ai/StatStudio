from __future__ import annotations

import math

import numpy as np
import pandas as pd

from statstudio.plots.common import color, frame, new_figure, numeric, style_axes
from statstudio.stats.results import PlotSpec


def doe_pareto(spec: PlotSpec):
    data = frame(spec)
    if data.empty or "Abs t" not in data.columns or "Term" not in data.columns:
        return new_figure()
    data = data.sort_values("Abs t", ascending=True)
    figure = new_figure(7, max(3.5, 0.38 * len(data) + 1.4))
    ax = figure.add_subplot(111)
    colors = [color(1) if value >= 2 else color(0) for value in data["Abs t"]]
    ax.barh(data["Term"].astype(str), data["Abs t"], color=colors)
    ax.axvline(2, color="#666666", linestyle="--", linewidth=1, label="|t| = 2")
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax, spec.title or "Pareto of Standardized Effects", "Absolute t value", "Term")
    return figure


def main_effects(spec: PlotSpec):
    data = frame(spec)
    factor_name = spec.params.get("factor", "Factor")
    level_name = spec.params.get("level", "Level")
    response_name = spec.params.get("response", "Predicted")
    if data.empty or factor_name not in data.columns:
        return new_figure()
    factors = list(pd.unique(data[factor_name]))
    columns = min(3, len(factors))
    if not factors or columns == 0:
        return new_figure()
    rows = math.ceil(len(factors) / columns)
    figure = new_figure(max(7, columns * 3.2), max(3, rows * 2.8))
    order = ["Low", "High"]
    for index, factor in enumerate(factors):
        ax = figure.add_subplot(rows, columns, index + 1)
        chunk = data[data[factor_name] == factor]
        levels = list(chunk[level_name])
        values = numeric(chunk, response_name)
        mapping = dict(zip(levels, values))
        xs = [level for level in order if level in mapping] or levels
        ys = [mapping[level] for level in xs]
        ax.plot(range(len(xs)), ys, marker="o", color=color(0), linewidth=2)
        ax.axhline(float(data[response_name].mean()), color="#888888", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(xs)), [str(x) for x in xs])
        style_axes(ax, str(factor), "", str(response_name))
    figure.suptitle(spec.title or "Main Effects", fontsize=12)
    return figure


def interaction(spec: PlotSpec):
    data = frame(spec)
    f1 = spec.params.get("factor1", "Factor 1")
    l1 = spec.params.get("level1", "Level 1")
    f2 = spec.params.get("factor2", "Factor 2")
    l2 = spec.params.get("level2", "Level 2")
    response_name = spec.params.get("response", "Predicted")
    pairs = list(data[[f1, f2]].drop_duplicates().itertuples(index=False, name=None))
    columns = min(2, max(1, len(pairs)))
    rows = math.ceil(len(pairs) / columns)
    figure = new_figure(max(7, columns * 4), max(3, rows * 3.2))
    for index, (first, second) in enumerate(pairs):
        ax = figure.add_subplot(rows, columns, index + 1)
        chunk = data[(data[f1] == first) & (data[f2] == second)]
        for line_index, (level2, line_chunk) in enumerate(chunk.groupby(l2, sort=False)):
            line_chunk = line_chunk.copy()
            line_chunk["__order__"] = line_chunk[l1].map({"Low": 0, "High": 1}).fillna(2)
            line_chunk = line_chunk.sort_values("__order__")
            ax.plot(line_chunk[l1].astype(str), numeric(line_chunk, response_name), marker="o", linewidth=2, color=color(line_index), label=str(level2))
        ax.legend(title=str(second), frameon=False, fontsize=7)
        style_axes(ax, f"{first} x {second}", str(first), str(response_name))
    figure.suptitle(spec.title or "Interaction Plots", fontsize=12)
    return figure


def _grid(data: pd.DataFrame, x_name: str, y_name: str, z_name: str):
    work = pd.DataFrame(
        {
            "x": pd.to_numeric(data[x_name], errors="coerce"),
            "y": pd.to_numeric(data[y_name], errors="coerce"),
            "z": pd.to_numeric(data[z_name], errors="coerce"),
        }
    ).dropna()
    if work.empty or work["x"].nunique() < 2 or work["y"].nunique() < 2:
        raise ValueError("Response contour and surface plots need at least two numeric levels on each axis.")
    pivot = work.pivot_table(index="y", columns="x", values="z", aggfunc="mean")
    return pivot.columns.to_numpy(dtype=float), pivot.index.to_numpy(dtype=float), pivot.to_numpy(dtype=float)


def doe_contour(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params.get("x", "Factor 1")
    y_name = spec.params.get("y", "Factor 2")
    z_name = spec.params.get("z", "Predicted")
    x, y, z = _grid(data, x_name, y_name, z_name)
    figure = new_figure(6.5, 5)
    ax = figure.add_subplot(111)
    filled = ax.contourf(x, y, z, levels=18, cmap="RdYlBu_r")
    lines = ax.contour(x, y, z, levels=10, colors="white", linewidths=0.6)
    ax.clabel(lines, inline=True, fontsize=7, fmt="%.3g")
    figure.colorbar(filled, ax=ax, label=str(z_name))
    style_axes(ax, spec.title or "Response Contour", spec.params.get("x_label", str(x_name)), spec.params.get("y_label", str(y_name)))
    return figure


def doe_surface(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params.get("x", "Factor 1")
    y_name = spec.params.get("y", "Factor 2")
    z_name = spec.params.get("z", "Predicted")
    x, y, z = _grid(data, x_name, y_name, z_name)
    figure = new_figure(7, 5.5)
    ax = figure.add_subplot(111, projection="3d")
    xx, yy = np.meshgrid(x, y)
    ax.plot_surface(xx, yy, z, cmap="RdYlBu_r", alpha=0.9, linewidth=0)
    ax.set_xlabel(spec.params.get("x_label", str(x_name)))
    ax.set_ylabel(spec.params.get("y_label", str(y_name)))
    ax.set_zlabel(str(z_name))
    ax.set_title(spec.title or "Response Surface", fontsize=11, fontweight="bold")
    return figure


def _scatter_xyz(data: pd.DataFrame, x_name: str, y_name: str, z_name: str):
    frame_xyz = pd.DataFrame(
        {
            "x": pd.to_numeric(data[x_name], errors="coerce"),
            "y": pd.to_numeric(data[y_name], errors="coerce"),
            "z": pd.to_numeric(data[z_name], errors="coerce"),
        }
    ).dropna()
    return (
        frame_xyz["x"].to_numpy(dtype=float),
        frame_xyz["y"].to_numpy(dtype=float),
        frame_xyz["z"].to_numpy(dtype=float),
    )


def contour_generic(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params["x"]
    y_name = spec.params["y"]
    z_name = spec.params["z"]
    figure = new_figure()
    ax = figure.add_subplot(111)
    if any(name not in data.columns for name in (x_name, y_name, z_name)):
        style_axes(ax, spec.title or "Contour Plot", str(x_name), str(y_name))
        return figure
    x, y, z = _scatter_xyz(data, x_name, y_name, z_name)
    if len(x) < 3:
        style_axes(ax, spec.title or "Contour Plot", str(x_name), str(y_name))
        return figure
    try:
        filled = ax.tricontourf(x, y, z, levels=16, cmap="RdYlBu_r")
        ax.tricontour(x, y, z, levels=8, colors="white", linewidths=0.6)
    except (ValueError, RuntimeError):
        filled = ax.scatter(x, y, c=z, cmap="RdYlBu_r", s=28, edgecolors="white", linewidths=0.4)
    figure.colorbar(filled, ax=ax, label=str(z_name))
    style_axes(ax, spec.title or "Contour Plot", str(x_name), str(y_name))
    return figure


def surface_generic(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params["x"]
    y_name = spec.params["y"]
    z_name = spec.params["z"]
    figure = new_figure(7, 5.5)
    ax = figure.add_subplot(111, projection="3d")
    if any(name not in data.columns for name in (x_name, y_name, z_name)):
        ax.set_title(spec.title or "Surface Plot", fontsize=11, fontweight="bold")
        return figure
    x, y, z = _scatter_xyz(data, x_name, y_name, z_name)
    if len(x) < 4:
        ax.set_title(spec.title or "Surface Plot", fontsize=11, fontweight="bold")
        return figure
    try:
        from scipy.interpolate import griddata

        grid_x, grid_y = np.meshgrid(
            np.linspace(float(np.min(x)), float(np.max(x)), 40),
            np.linspace(float(np.min(y)), float(np.max(y)), 40),
        )
        grid_z = griddata((x, y), z, (grid_x, grid_y), method="linear")
        nearest = griddata((x, y), z, (grid_x, grid_y), method="nearest")
        grid_z = np.where(np.isnan(grid_z), nearest, grid_z)
        ax.plot_surface(grid_x, grid_y, grid_z, cmap="RdYlBu_r", alpha=0.9, linewidth=0)
    except (ValueError, RuntimeError):
        ax.scatter(x, y, z, c=z, cmap="RdYlBu_r", s=28, alpha=0.9)
    ax.set_xlabel(str(x_name))
    ax.set_ylabel(str(y_name))
    ax.set_zlabel(str(z_name))
    ax.set_title(spec.title or "Surface Plot", fontsize=11, fontweight="bold")
    return figure


def profiler(spec: PlotSpec):
    data = frame(spec)
    factor_name = spec.params.get("factor", "Factor")
    level_name = spec.params.get("level", "Level")
    label_name = spec.params.get("label")
    categorical_name = spec.params.get("categorical")
    response_name = spec.params.get("predicted", "Predicted")
    y_label = spec.params.get("y_label", str(response_name))
    if data.empty or factor_name not in data.columns:
        return new_figure()
    factors = list(pd.unique(data[factor_name]))
    columns = min(3, max(1, len(factors)))
    rows = math.ceil(len(factors) / columns)
    figure = new_figure(max(7, columns * 3.2), max(3, rows * 2.8))
    for index, factor in enumerate(factors):
        ax = figure.add_subplot(rows, columns, index + 1)
        chunk = data[data[factor_name] == factor]
        order = chunk.sort_values(level_name)
        categorical = False
        if categorical_name in order.columns and not order.empty:
            categorical = bool(order[categorical_name].iloc[0])
        predicted = numeric(order, response_name)
        if categorical and label_name in order.columns:
            positions = np.arange(len(order))
            labels = order[label_name].astype(str).tolist()
            ax.plot(positions, predicted, marker="o", color=color(0), linewidth=2)
            ax.set_xticks(positions)
            ax.set_xticklabels(labels, rotation=30 if any(len(label) > 5 for label in labels) else 0)
            ax.tick_params(axis="x", labelsize=8)
        else:
            ax.plot(numeric(order, level_name), predicted, marker="o", color=color(0), linewidth=2)
        style_axes(ax, str(factor), spec.params.get("x_label", str(level_name)), y_label)
    figure.suptitle(spec.title or "Prediction Profiler", fontsize=12)
    return figure
