from __future__ import annotations

import math

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy import stats

from statstudio.plots.common import (
    attach_row_ids,
    color,
    frame,
    new_figure,
    numeric,
    rotate_labels,
    row_ids_for,
    style_axes,
)
from statstudio.stats.results import PlotSpec

_ERROR_ALIASES = {
    "sd": "sd",
    "standard deviation": "sd",
    "std": "sd",
    "se": "se",
    "standard error": "se",
    "sem": "se",
    "ci": "ci",
    "95% ci": "ci",
    "confidence interval": "ci",
    "range": "range",
    "none": "none",
}


def _ordered_levels(values: pd.Series) -> list:
    present = list(pd.unique(values.dropna()))
    try:
        return sorted(present)
    except TypeError:
        return sorted(present, key=lambda item: str(item))


def _level_label(value) -> str:
    return "(missing)" if pd.isna(value) else str(value)


def _nested_levels(data: pd.DataFrame, columns: list[str]) -> list[str]:
    unique = data[columns].drop_duplicates()
    try:
        unique = unique.sort_values(by=columns, kind="stable", na_position="last")
    except TypeError:
        unique = unique.assign(**{column: unique[column].astype(str) for column in columns})
        unique = unique.sort_values(by=columns, kind="stable", na_position="last")
    return [" / ".join(_level_label(value) for value in row) for row in unique.itertuples(index=False, name=None)]


def _group_chunks(data: pd.DataFrame, group_name: str | None) -> list[tuple[str, pd.DataFrame]]:
    if not group_name or group_name not in data.columns:
        return [("All", data)]
    chunks = []
    for label, chunk in data.groupby(group_name, dropna=False, sort=True):
        chunks.append(("Missing" if pd.isna(label) else str(label), chunk))
    return chunks


def _error_bars(values: np.ndarray, kind: str) -> tuple[float, float] | None:
    count = len(values)
    if count == 0 or kind == "none":
        return None
    mean = float(np.mean(values))
    if kind == "range":
        return mean - float(np.min(values)), float(np.max(values)) - mean
    if count < 2:
        return None
    deviation = float(np.std(values, ddof=1))
    if kind == "ci":
        deviation = float(stats.t.ppf(0.975, count - 1) * deviation / math.sqrt(count))
    elif kind == "se":
        deviation = float(deviation / math.sqrt(count))
    if not np.isfinite(deviation):
        return None
    return deviation, deviation


def variability(spec: PlotSpec):
    data = frame(spec)
    x_param = spec.params.get("x") or spec.params.get("column")
    x_names = [str(column) for column in x_param] if isinstance(x_param, (list, tuple)) else ([str(x_param)] if x_param else [])
    y_name = spec.params.get("y") or spec.params.get("column")
    group_name = spec.params.get("group")
    error_kind = _ERROR_ALIASES.get(str(spec.params.get("error", "sd")).strip().lower(), "sd")
    x_display = " / ".join(x_names)
    figure = new_figure(max(7.0, 0.9 * max(1, len(x_names))))
    ax = figure.add_subplot(111)
    if not x_names or not y_name or any(column not in data.columns for column in x_names) or y_name not in data.columns:
        style_axes(ax, spec.title or "Variability Chart", x_display, str(y_name or ""))
        return figure
    values = numeric(data, y_name)
    valid = data[x_names].notna().all(axis=1) & values.notna()
    clean = data.loc[valid].copy()
    clean["__value__"] = values.loc[valid]
    levels = _nested_levels(clean, x_names)
    if not levels:
        style_axes(ax, spec.title or f"Variability of {y_name} by {x_display}", x_display, str(y_name))
        return figure
    clean["__level__"] = clean[x_names].apply(
        lambda row: " / ".join(_level_label(value) for value in row), axis=1
    )
    positions = {level: index for index, level in enumerate(levels)}
    figure.set_size_inches(max(7.0, 0.9 * len(levels)), figure.get_size_inches()[1])
    rng = np.random.default_rng(0)
    overall = float(clean["__value__"].mean())
    ax.axhline(overall, color="#8a93a0", linestyle="--", linewidth=1, label="Overall mean")
    for group_index, (group_label, chunk) in enumerate(_group_chunks(clean, group_name)):
        colour = color(group_index)
        offsets = rng.uniform(-0.14, 0.14, len(chunk))
        xs = chunk["__level__"].map(positions).to_numpy(dtype=float) + offsets
        ax.scatter(xs, chunk["__value__"].to_numpy(dtype=float), s=18, alpha=0.45, color=colour, linewidths=0)
        means = []
        mean_positions = []
        for level in levels:
            subset = chunk.loc[chunk["__level__"] == level, "__value__"].to_numpy(dtype=float)
            if not len(subset):
                continue
            mean = float(np.mean(subset))
            mean_positions.append(positions[level])
            means.append(mean)
            bars = _error_bars(subset, error_kind)
            if bars is not None:
                ax.errorbar(
                    positions[level],
                    mean,
                    yerr=np.array(bars).reshape(2, 1),
                    fmt="none",
                    ecolor=colour,
                    elinewidth=1.2,
                    capsize=4,
                    alpha=0.9,
                )
            ax.plot(positions[level], mean, marker="D", markersize=5, color=colour, markeredgecolor="white")
        if len(mean_positions) > 1:
            ax.plot(mean_positions, means, color=colour, linewidth=1.4, alpha=0.8)
        if group_name:
            ax.plot([], [], color=colour, marker="D", linewidth=1.4, label=group_label)
    ax.set_xticks(range(len(levels)), levels)
    rotate_labels(ax, 90, "center")
    if group_name:
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    style_axes(ax, spec.title or f"Variability of {y_name} by {x_display}", x_display, str(y_name))
    return figure


def scatter3d(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params.get("x")
    y_name = spec.params.get("y")
    z_name = spec.params.get("z")
    group_name = spec.params.get("group")
    size_name = spec.params.get("size")
    figure = new_figure(7.0, 5.5)
    ax = figure.add_subplot(111, projection="3d")
    if not x_name or not y_name or not z_name:
        ax.set_title(spec.title or "3D Scatter Plot", fontsize=11, fontweight="bold")
        return figure
    missing = [name for name in (x_name, y_name, z_name) if name not in data.columns]
    if missing:
        ax.set_title(spec.title or "3D Scatter Plot", fontsize=11, fontweight="bold")
        return figure
    clean = pd.DataFrame(
        {
            "x": numeric(data, x_name),
            "y": numeric(data, y_name),
            "z": numeric(data, z_name),
        }
    )
    if size_name and size_name in data.columns:
        clean["size"] = numeric(data, size_name).abs()
    if group_name and group_name in data.columns:
        clean["group"] = data[group_name].reset_index(drop=True)
    clean = clean.dropna(subset=["x", "y", "z"]).reset_index(drop=True)
    if clean.empty:
        ax.set_title(spec.title or "3D Scatter Plot", fontsize=11, fontweight="bold")
        return figure
    sizes = None
    if "size" in clean.columns:
        finite = clean["size"].dropna()
        if len(finite) and float(finite.max()) > float(finite.min()):
            scaled = (clean["size"] - float(finite.min())) / (float(finite.max()) - float(finite.min()))
            sizes = 20 + 160 * scaled.fillna(0.0).to_numpy(dtype=float)
    if "group" in clean.columns:
        for index, (label, chunk) in enumerate(clean.groupby("group", dropna=False, sort=True)):
            chunk_sizes = None
            if sizes is not None:
                chunk_sizes = sizes[chunk.index.to_numpy()]
            ax.scatter(
                chunk["x"],
                chunk["y"],
                chunk["z"],
                s=chunk_sizes if chunk_sizes is not None else 36,
                alpha=0.78,
                color=color(index),
                label="Missing" if pd.isna(label) else str(label),
                depthshade=True,
            )
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    else:
        ax.scatter(clean["x"], clean["y"], clean["z"], s=sizes if sizes is not None else 36, alpha=0.78, color=color(0), depthshade=True)
    ax.set_xlabel(str(x_name))
    ax.set_ylabel(str(y_name))
    ax.set_zlabel(str(z_name))
    ax.set_title(spec.title or f"{z_name} vs {x_name} and {y_name}", fontsize=11, fontweight="bold")
    ax.view_init(elev=float(spec.params.get("elev", 22)), azim=float(spec.params.get("azim", -60)))
    try:
        ax.mouse_init()
    except Exception:
        pass
    ax.grid(True, color="#e4e8ee", linewidth=0.7, alpha=0.8)
    return figure


def _clean_xyz(data: pd.DataFrame, x_name: str, y_name: str, z_name: str, group_name: str | None = None, size_name: str | None = None) -> pd.DataFrame:
    clean = pd.DataFrame(
        {
            "x": numeric(data, x_name),
            "y": numeric(data, y_name),
            "z": numeric(data, z_name),
        }
    )
    if size_name and size_name in data.columns:
        clean["size"] = numeric(data, size_name).abs()
    if group_name and group_name in data.columns:
        clean["group"] = data[group_name].reset_index(drop=True)
    return clean.dropna(subset=["x", "y", "z"]).reset_index(drop=True)


def _scaled_sizes(values: pd.Series, low: float = 20.0, high: float = 200.0) -> np.ndarray:
    finite = values.dropna()
    if len(finite) == 0 or float(finite.max()) == float(finite.min()):
        return np.full(len(values), (low + high) / 2)
    scaled = (values - float(finite.min())) / (float(finite.max()) - float(finite.min()))
    return low + (high - low) * scaled.fillna(0.0).to_numpy(dtype=float)


def _bubble_scale(params: dict) -> float:
    try:
        scale = float(params.get("bubble_scale", 1.0))
    except (TypeError, ValueError):
        scale = 1.0
    return min(5.0, max(0.05, scale))


def bubble(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params.get("x")
    y_name = spec.params.get("y")
    color_name = spec.params.get("color") or spec.params.get("group")
    size_name = spec.params.get("size")
    shape_name = spec.params.get("shape")
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    figure = new_figure()
    ax = figure.add_subplot(111)
    if not x_name or not y_name:
        style_axes(ax, spec.title or "Bubble Plot", str(x_name or ""), str(y_name or ""))
        return figure
    clean = pd.DataFrame({"x": numeric(data, x_name), "y": numeric(data, y_name)})
    if size_name and size_name in data.columns:
        clean["size"] = numeric(data, size_name).abs()
    if color_name and color_name in data.columns:
        clean["color"] = numeric(data, color_name)
        clean["group"] = data[color_name].to_numpy()
    if shape_name and shape_name in data.columns:
        clean["shape"] = data[shape_name].to_numpy()
    clean["_row_id"] = pd.Series(row_ids_for(spec, data.index), index=data.index)
    clean = clean.dropna(subset=["x", "y"]).reset_index(drop=True)
    if clean.empty:
        style_axes(ax, spec.title or f"{y_name} vs {x_name}", str(x_name), str(y_name))
        return figure

    def ids_for(chunk) -> list:
        return [clean["_row_id"].iloc[int(position)] for position in chunk.index]

    base_sizes = _scaled_sizes(clean["size"]) if "size" in clean.columns else np.full(len(clean), 60.0)
    sizes = base_sizes * _bubble_scale(spec.params)
    continuous_color = (
        "color" in clean.columns
        and pd.api.types.is_numeric_dtype(clean["color"])
        and clean["color"].notna().any()
        and clean["color"].nunique(dropna=True) > 12
    )
    if continuous_color:
        color_values = clean["color"].to_numpy(dtype=float)
        norm = Normalize(vmin=float(np.nanmin(color_values)), vmax=float(np.nanmax(color_values)))
        if "shape" in clean.columns:
            for shape_index, (shape_label, shape_chunk) in enumerate(clean.groupby("shape", dropna=False, sort=True)):
                points = ax.scatter(
                    shape_chunk["x"],
                    shape_chunk["y"],
                    s=sizes[shape_chunk.index.to_numpy()],
                    c=shape_chunk["color"],
                    cmap="viridis",
                    norm=norm,
                    marker=markers[shape_index % len(markers)],
                    alpha=0.7,
                    edgecolors="white",
                    linewidths=0.5,
                    label=str(shape_label),
                    picker=True,
                )
                attach_row_ids(points, ids_for(shape_chunk))
            ax.legend(title=str(shape_name), frameon=False, fontsize=8)
        else:
            points = ax.scatter(
                clean["x"],
                clean["y"],
                s=sizes,
                c=clean["color"],
                cmap="viridis",
                norm=norm,
                alpha=0.7,
                edgecolors="white",
                linewidths=0.5,
                picker=True,
            )
            attach_row_ids(points, ids_for(clean))
        mappable = ScalarMappable(norm=norm, cmap="viridis")
        mappable.set_array(color_values)
        figure.colorbar(mappable, ax=ax, label=str(color_name))
    elif "group" in clean.columns:
        for index, (label, chunk) in enumerate(clean.groupby("group", dropna=False, sort=True)):
            group_label = "Missing" if pd.isna(label) else str(label)
            if "shape" in clean.columns:
                for shape_index, (shape_label, shape_chunk) in enumerate(chunk.groupby("shape", dropna=False, sort=True)):
                    points = ax.scatter(
                        shape_chunk["x"],
                        shape_chunk["y"],
                        s=sizes[shape_chunk.index.to_numpy()],
                        color=color(index),
                        marker=markers[shape_index % len(markers)],
                        alpha=0.7,
                        edgecolors="white",
                        linewidths=0.5,
                        label=group_label if shape_index == 0 else None,
                        picker=True,
                    )
                    attach_row_ids(points, ids_for(shape_chunk))
            else:
                points = ax.scatter(
                    chunk["x"],
                    chunk["y"],
                    s=sizes[chunk.index.to_numpy()],
                    color=color(index),
                    alpha=0.7,
                    edgecolors="white",
                    linewidths=0.5,
                    label=group_label,
                    picker=True,
                )
                attach_row_ids(points, ids_for(chunk))
        ax.legend(title=str(color_name), frameon=False, fontsize=8)
    elif "shape" in clean.columns:
        for shape_index, (shape_label, shape_chunk) in enumerate(clean.groupby("shape", dropna=False, sort=True)):
            points = ax.scatter(
                shape_chunk["x"],
                shape_chunk["y"],
                s=sizes[shape_chunk.index.to_numpy()],
                color=color(shape_index),
                marker=markers[shape_index % len(markers)],
                alpha=0.7,
                edgecolors="white",
                linewidths=0.5,
                label=str(shape_label),
                picker=True,
            )
            attach_row_ids(points, ids_for(shape_chunk))
        ax.legend(title=str(shape_name), frameon=False, fontsize=8)
    else:
        points = ax.scatter(clean["x"], clean["y"], s=sizes, color=color(0), alpha=0.7, edgecolors="white", linewidths=0.5, picker=True)
        attach_row_ids(points, ids_for(clean))
    style_axes(ax, spec.title or f"{y_name} vs {x_name}", str(x_name), str(y_name))
    from statstudio.plots.basic import _apply_options

    _apply_options(ax, spec, clean.rename(columns={"x": x_name, "y": y_name}), x_name, y_name)
    return figure


def line3d(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params.get("x")
    y_name = spec.params.get("y")
    z_name = spec.params.get("z")
    group_name = spec.params.get("group")
    figure = new_figure(7.0, 5.5)
    ax = figure.add_subplot(111, projection="3d")
    if not x_name or not y_name or not z_name or any(name not in data.columns for name in (x_name, y_name, z_name)):
        ax.set_title(spec.title or "3D Line Plot", fontsize=11, fontweight="bold")
        return figure
    clean = _clean_xyz(data, x_name, y_name, z_name, group_name)
    if clean.empty:
        ax.set_title(spec.title or "3D Line Plot", fontsize=11, fontweight="bold")
        return figure
    if "group" in clean.columns:
        for index, (label, chunk) in enumerate(clean.groupby("group", dropna=False, sort=True)):
            ax.plot(
                chunk["x"],
                chunk["y"],
                chunk["z"],
                marker="o",
                markersize=3,
                linewidth=1.6,
                color=color(index),
                alpha=0.85,
                label="Missing" if pd.isna(label) else str(label),
            )
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    else:
        ax.plot(clean["x"], clean["y"], clean["z"], marker="o", markersize=3, linewidth=1.6, color=color(0), alpha=0.85)
    ax.set_xlabel(str(x_name))
    ax.set_ylabel(str(y_name))
    ax.set_zlabel(str(z_name))
    ax.set_title(spec.title or f"3D Line: {z_name} vs {x_name} and {y_name}", fontsize=11, fontweight="bold")
    ax.view_init(elev=float(spec.params.get("elev", 22)), azim=float(spec.params.get("azim", -60)))
    ax.grid(True, color="#e4e8ee", linewidth=0.7, alpha=0.8)
    return figure


def _axis_positions(values: pd.Series) -> tuple[np.ndarray, list[str] | None, bool]:
    if pd.api.types.is_datetime64_any_dtype(values):
        from matplotlib import dates as mdates

        return mdates.date2num(values), None, True
    if pd.api.types.is_numeric_dtype(values):
        return values.to_numpy(dtype=float), None, False
    levels = _ordered_levels(values)
    mapping = {level: index for index, level in enumerate(levels)}
    return values.map(mapping).to_numpy(dtype=float), [str(level) for level in levels], False


def area(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params.get("x")
    y_name = spec.params.get("y")
    group_name = spec.params.get("group")
    figure = new_figure()
    ax = figure.add_subplot(111)
    if not x_name or not y_name or x_name not in data.columns or y_name not in data.columns:
        style_axes(ax, spec.title or "Area Chart", str(x_name or ""), str(y_name or ""))
        return figure
    clean = pd.DataFrame({"x": data[x_name].reset_index(drop=True), "y": numeric(data, y_name)})
    if group_name and group_name in data.columns:
        clean["group"] = data[group_name].reset_index(drop=True)
    clean = clean.dropna(subset=["x", "y"]).reset_index(drop=True)
    if clean.empty:
        style_axes(ax, spec.title or f"{y_name} by {x_name}", str(x_name), str(y_name))
        return figure
    all_positions, labels, datetime_axis = _axis_positions(clean["x"])
    clean["__position__"] = all_positions
    chunks = _group_chunks(clean, group_name)
    for index, (label, chunk) in enumerate(chunks):
        positions = chunk["__position__"].to_numpy(dtype=float)
        order = np.argsort(positions)
        positions = positions[order]
        values = chunk["y"].to_numpy(dtype=float)[order]
        colour = color(index)
        ax.fill_between(positions, 0, values, color=colour, alpha=0.28, linewidth=0)
        ax.plot(positions, values, color=colour, linewidth=1.6, label=label if group_name else None)
    if labels is not None:
        ax.set_xticks(range(len(labels)), labels)
        rotate_labels(ax)
    if datetime_axis:
        from matplotlib import dates as mdates

        ax.xaxis.set_major_formatter(mdates.AutoDateFormatter(ax.xaxis.get_major_locator()))
        figure.autofmt_xdate()
    if group_name:
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    style_axes(ax, spec.title or f"{y_name} by {x_name}", str(x_name), str(y_name))
    from statstudio.plots.basic import _apply_options

    _apply_options(ax, spec, clean.rename(columns={"x": x_name, "y": y_name}), x_name, y_name)
    return figure


def dotplot(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params.get("x")
    y_name = spec.params.get("y")
    group_name = spec.params.get("group")
    figure = new_figure()
    ax = figure.add_subplot(111)
    if not x_name or not y_name or x_name not in data.columns or y_name not in data.columns:
        style_axes(ax, spec.title or "Dot Plot", str(y_name or ""), str(x_name or ""))
        return figure
    clean = pd.DataFrame({"level": data[x_name].reset_index(drop=True), "value": numeric(data, y_name)})
    if group_name and group_name in data.columns:
        clean["group"] = data[group_name].reset_index(drop=True)
    clean = clean.dropna(subset=["level", "value"]).reset_index(drop=True)
    levels = _ordered_levels(clean["level"])
    if not levels:
        style_axes(ax, spec.title or f"{y_name} by {x_name}", str(y_name), str(x_name))
        return figure
    positions = {level: index for index, level in enumerate(levels)}
    rng = np.random.default_rng(0)
    overall = float(clean["value"].mean())
    ax.axvline(overall, color="#8a93a0", linestyle="--", linewidth=1, label="Overall mean")
    for group_index, (group_label, chunk) in enumerate(_group_chunks(clean, group_name)):
        colour = color(group_index)
        offsets = rng.uniform(-0.16, 0.16, len(chunk))
        ys = chunk["level"].map(positions).to_numpy(dtype=float) + offsets
        ax.scatter(chunk["value"], ys, s=20, alpha=0.55, color=colour, linewidths=0)
        means = []
        mean_positions = []
        for level in levels:
            subset = chunk.loc[chunk["level"] == level, "value"]
            if subset.empty:
                continue
            means.append(float(subset.mean()))
            mean_positions.append(positions[level])
            ax.plot(float(subset.mean()), positions[level], marker="D", markersize=5, color=colour, markeredgecolor="white")
        if len(mean_positions) > 1:
            ax.plot(means, mean_positions, color=colour, linewidth=1.4, alpha=0.8)
        if group_name:
            ax.plot([], [], color=colour, marker="D", linewidth=1.4, label=group_label)
    ax.set_yticks(range(len(levels)), [str(level) for level in levels])
    if group_name:
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    style_axes(ax, spec.title or f"{y_name} by {x_name}", str(y_name), str(x_name))
    return figure


def pie(spec: PlotSpec):
    data = frame(spec)
    category = spec.params.get("category") or spec.params.get("x")
    count = spec.params.get("count") or spec.params.get("y")
    figure = new_figure(6, 5)
    ax = figure.add_subplot(111)
    if not category or category not in data.columns:
        ax.set_title(spec.title or "Pie Chart", fontsize=11, fontweight="bold")
        return figure
    labels = data[category].fillna("(missing)").astype(str)
    if count and count in data.columns:
        totals = pd.DataFrame({"label": labels, "value": numeric(data, count)}).dropna()
        totals = totals.groupby("label", sort=False)["value"].sum()
        totals = totals[totals > 0].sort_values(ascending=False)
    else:
        totals = labels.value_counts(dropna=False).sort_values(ascending=False)
    if totals.empty:
        ax.set_title(spec.title or f"Distribution of {category}", fontsize=11, fontweight="bold")
        return figure
    max_slices = int(spec.params.get("max_slices", 10))
    if len(totals) > max_slices:
        head = totals.iloc[: max_slices - 1]
        other = float(totals.iloc[max_slices - 1 :].sum())
        totals = pd.concat([head, pd.Series({"Other": other})])
    ax.pie(
        totals.to_numpy(dtype=float),
        labels=[str(item) for item in totals.index],
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        colors=[color(index) for index in range(len(totals))],
        wedgeprops={"edgecolor": "white", "linewidth": 1},
    )
    ax.axis("equal")
    ax.set_title(spec.title or f"Distribution of {category}", fontsize=11, fontweight="bold")
    return figure


def parallel_coordinates(spec: PlotSpec):
    data = frame(spec)
    columns = list(spec.params.get("columns") or [])
    group_name = spec.params.get("group")
    figure = new_figure(max(7, len(columns) * 1.3), 5)
    ax = figure.add_subplot(111)
    if len(columns) < 2:
        style_axes(ax, spec.title or "Parallel Coordinates", "", "Normalized value")
        return figure
    clean = pd.DataFrame({name: numeric(data, name) for name in columns if name in data.columns})
    clean = clean.dropna()
    if clean.empty:
        style_axes(ax, spec.title or "Parallel Coordinates", "", "Normalized value")
        return figure
    normalized = clean.copy()
    for name in normalized.columns:
        low, high = float(clean[name].min()), float(clean[name].max())
        normalized[name] = 0.0 if high == low else (clean[name] - low) / (high - low)
    normalized = normalized.reset_index(drop=True)
    groups = None
    if group_name and group_name in data.columns:
        groups = data.loc[clean.index, group_name].reset_index(drop=True)
    limit = int(spec.params.get("max_lines", 400))
    positions = np.arange(len(normalized.columns))
    if groups is not None:
        for index, label in enumerate(_ordered_levels(groups.fillna("(missing)").astype(str))):
            mask = groups.fillna("(missing)").astype(str) == label
            subset = normalized.loc[mask]
            if len(subset) > limit:
                step = max(1, len(subset) // limit)
                subset = subset.iloc[::step].iloc[:limit]
            for row in subset.to_numpy(dtype=float):
                ax.plot(positions, row, color=color(index), alpha=0.35, linewidth=0.9)
            ax.plot([], [], color=color(index), linewidth=1.5, label=str(label))
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    else:
        subset = normalized
        if len(subset) > limit:
            step = max(1, len(subset) // limit)
            subset = subset.iloc[::step].iloc[:limit]
        for row in subset.to_numpy(dtype=float):
            ax.plot(positions, row, color=color(0), alpha=0.25, linewidth=0.9)
    ax.set_xticks(positions, [str(name) for name in normalized.columns])
    rotate_labels(ax)
    style_axes(ax, spec.title or "Parallel Coordinates", "", "Normalized value")
    return figure


def heatmap(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params.get("x")
    y_name = spec.params.get("y")
    z_name = spec.params.get("z")
    figure = new_figure(7, 5.5)
    ax = figure.add_subplot(111)
    if not x_name or not y_name or not z_name or any(name not in data.columns for name in (x_name, y_name, z_name)):
        style_axes(ax, spec.title or "Heatmap", str(x_name or ""), str(y_name or ""))
        return figure
    working = data.assign(__z=pd.to_numeric(data[z_name], errors="coerce"))
    pivot = working.pivot_table(index=y_name, columns=x_name, values="__z", aggfunc="mean")
    if pivot.empty:
        style_axes(ax, spec.title or f"{z_name} by {x_name} and {y_name}", str(x_name), str(y_name))
        return figure
    values = pivot.to_numpy(dtype=float)
    image = ax.imshow(values, aspect="auto", origin="lower", cmap="RdYlBu_r")
    ax.set_xticks(range(len(pivot.columns)), [str(item) for item in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [str(item) for item in pivot.index])
    if len(pivot.columns) > 6 or len(pivot.index) > 8:
        rotate_labels(ax)
    if spec.params.get("annotate", values.size <= 144):
        finite = values[np.isfinite(values)]
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                if not np.isfinite(value):
                    continue
                text_color = "white" if (value - float(np.nanmin(finite))) > 0.55 * (float(np.nanmax(finite)) - float(np.nanmin(finite)) + 1e-12) else "#20242a"
                ax.text(column, row, f"{value:.3g}", ha="center", va="center", fontsize=7, color=text_color)
    figure.colorbar(image, ax=ax, label=str(z_name))
    style_axes(ax, spec.title or f"{z_name} by {x_name} and {y_name}", str(x_name), str(y_name))
    return figure
