from __future__ import annotations

import math

import numpy as np
import polars as pl
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy import stats

from statstudio.core import dtypes
from statstudio.plots.common import (
    attach_row_ids,
    color,
    date_numeric,
    frame,
    group_frames,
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


def _ordered_levels(values: pl.Series) -> list:
    present = values.drop_nulls().unique(maintain_order=True).to_list()
    try:
        return sorted(present)
    except TypeError:
        return sorted(present, key=lambda item: str(item))


def _level_label(value) -> str:
    return "(missing)" if dtypes.is_missing(value) else str(value)


def _nested_levels(data: pl.DataFrame, columns: list[str]) -> list[str]:
    unique = data.select(columns).unique(maintain_order=True)
    try:
        unique = unique.sort(columns, nulls_last=True, maintain_order=True)
    except Exception:
        unique = unique.with_columns([pl.col(column).cast(pl.String, strict=False).alias(column) for column in columns])
        unique = unique.sort(columns, nulls_last=True, maintain_order=True)
    return [" / ".join(_level_label(value) for value in row) for row in unique.iter_rows()]


def _group_chunks(data: pl.DataFrame, group_name: str | None) -> list[tuple[str, pl.DataFrame]]:
    return group_frames(data, group_name)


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
    mask = None
    for column in x_names:
        expression = pl.col(column).is_not_null()
        mask = expression if mask is None else mask & expression
    mask = mask & pl.col(y_name).is_not_null()
    clean = data.filter(mask).with_columns(pl.col(y_name).cast(pl.Float64, strict=False).alias("__value__"))
    levels = _nested_levels(clean, x_names)
    if not levels:
        style_axes(ax, spec.title or f"Variability of {y_name} by {x_display}", x_display, str(y_name))
        return figure
    clean = clean.with_columns(
        pl.Series("__level__", [" / ".join(_level_label(value) for value in row) for row in clean.select(x_names).iter_rows()])
    )
    positions = {level: index for index, level in enumerate(levels)}
    figure.set_size_inches(max(7.0, 0.9 * len(levels)), figure.get_size_inches()[1])
    rng = np.random.default_rng(0)
    overall = float(clean["__value__"].mean()) if clean.height else float("nan")
    ax.axhline(overall, color="#8a93a0", linestyle="--", linewidth=1, label="Overall mean")
    for group_index, (group_label, chunk) in enumerate(_group_chunks(clean, group_name)):
        colour = color(group_index)
        offsets = rng.uniform(-0.14, 0.14, len(chunk))
        xs = np.array([positions[level] for level in chunk["__level__"].to_list()], dtype=float) + offsets
        ax.scatter(xs, chunk["__value__"].to_numpy(), s=18, alpha=0.45, color=colour, linewidths=0)
        means = []
        mean_positions = []
        for level in levels:
            subset = chunk.filter(pl.col("__level__") == level)["__value__"].to_numpy()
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
    clean = pl.DataFrame(
        {
            "x": numeric(data, x_name),
            "y": numeric(data, y_name),
            "z": numeric(data, z_name),
        }
    )
    if size_name and size_name in data.columns:
        clean = clean.with_columns(numeric(data, size_name).abs().alias("size"))
    if group_name and group_name in data.columns:
        clean = clean.with_columns(data[group_name].alias("group"))
    clean = clean.filter(pl.col("x").is_not_null() & pl.col("y").is_not_null() & pl.col("z").is_not_null()).with_row_index("__pos__")
    if clean.height == 0:
        ax.set_title(spec.title or "3D Scatter Plot", fontsize=11, fontweight="bold")
        return figure
    sizes = None
    if "size" in clean.columns:
        finite = clean["size"].drop_nulls()
        if len(finite) and float(finite.max()) > float(finite.min()):
            scaled = (clean["size"] - float(finite.min())) / (float(finite.max()) - float(finite.min()))
            sizes = 20 + 160 * scaled.fill_null(0.0).to_numpy()
    if "group" in clean.columns:
        for index, (label, chunk) in enumerate(_group_chunks(clean, "group")):
            chunk_sizes = None
            if sizes is not None:
                chunk_sizes = sizes[chunk["__pos__"].to_numpy()]
            ax.scatter(
                chunk["x"].to_numpy(),
                chunk["y"].to_numpy(),
                chunk["z"].to_numpy(),
                s=chunk_sizes if chunk_sizes is not None else 36,
                alpha=0.78,
                color=color(index),
                label=label,
                depthshade=True,
            )
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    else:
        ax.scatter(clean["x"].to_numpy(), clean["y"].to_numpy(), clean["z"].to_numpy(), s=sizes if sizes is not None else 36, alpha=0.78, color=color(0), depthshade=True)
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


def _clean_xyz(data: pl.DataFrame, x_name: str, y_name: str, z_name: str, group_name: str | None = None, size_name: str | None = None) -> pl.DataFrame:
    clean = pl.DataFrame(
        {
            "x": numeric(data, x_name),
            "y": numeric(data, y_name),
            "z": numeric(data, z_name),
        }
    )
    if size_name and size_name in data.columns:
        clean = clean.with_columns(numeric(data, size_name).abs().alias("size"))
    if group_name and group_name in data.columns:
        clean = clean.with_columns(data[group_name].alias("group"))
    return clean.filter(pl.col("x").is_not_null() & pl.col("y").is_not_null() & pl.col("z").is_not_null())


def _scaled_sizes(values: pl.Series, low: float = 20.0, high: float = 200.0) -> np.ndarray:
    finite = values.drop_nulls()
    if len(finite) == 0 or float(finite.max()) == float(finite.min()):
        return np.full(len(values), (low + high) / 2)
    scaled = (values - float(finite.min())) / (float(finite.max()) - float(finite.min()))
    return low + (high - low) * scaled.fill_null(0.0).to_numpy()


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
    clean = pl.DataFrame({"x": numeric(data, x_name), "y": numeric(data, y_name)})
    if size_name and size_name in data.columns:
        clean = clean.with_columns(numeric(data, size_name).abs().alias("size"))
    if color_name and color_name in data.columns:
        clean = clean.with_columns(numeric(data, color_name).alias("color"))
        clean = clean.with_columns(data[color_name].alias("group"))
    if shape_name and shape_name in data.columns:
        clean = clean.with_columns(data[shape_name].alias("shape"))
    clean = clean.with_columns(pl.Series("_row_id", row_ids_for(spec, range(data.height))))
    clean = clean.filter(pl.col("x").is_not_null() & pl.col("y").is_not_null()).with_row_index("__pos__")
    if clean.height == 0:
        style_axes(ax, spec.title or f"{y_name} vs {x_name}", str(x_name), str(y_name))
        return figure

    def ids_for(chunk) -> list:
        return chunk["_row_id"].to_list()

    base_sizes = _scaled_sizes(clean["size"]) if "size" in clean.columns else np.full(clean.height, 60.0)
    sizes = base_sizes * _bubble_scale(spec.params)
    continuous_color = (
        "color" in clean.columns
        and dtypes.is_numeric(clean["color"].dtype)
        and clean["color"].is_not_null().any()
        and clean["color"].drop_nulls().n_unique() > 12
    )
    if continuous_color:
        color_values = clean["color"].to_numpy()
        norm = Normalize(vmin=float(np.nanmin(color_values)), vmax=float(np.nanmax(color_values)))
        if "shape" in clean.columns:
            for shape_index, (shape_label, shape_chunk) in enumerate(_group_chunks(clean, "shape")):
                points = ax.scatter(
                    shape_chunk["x"].to_numpy(),
                    shape_chunk["y"].to_numpy(),
                    s=sizes[shape_chunk["__pos__"].to_numpy()],
                    c=shape_chunk["color"].to_numpy(),
                    cmap="viridis",
                    norm=norm,
                    marker=markers[shape_index % len(markers)],
                    alpha=0.7,
                    edgecolors="white",
                    linewidths=0.5,
                    label=shape_label,
                    picker=True,
                )
                attach_row_ids(points, ids_for(shape_chunk))
            ax.legend(title=str(shape_name), frameon=False, fontsize=8)
        else:
            points = ax.scatter(
                clean["x"].to_numpy(),
                clean["y"].to_numpy(),
                s=sizes,
                c=clean["color"].to_numpy(),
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
        for index, (group_label, chunk) in enumerate(_group_chunks(clean, "group")):
            if "shape" in clean.columns:
                for shape_index, (_shape_label, shape_chunk) in enumerate(_group_chunks(chunk, "shape")):
                    points = ax.scatter(
                        shape_chunk["x"].to_numpy(),
                        shape_chunk["y"].to_numpy(),
                        s=sizes[shape_chunk["__pos__"].to_numpy()],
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
                    chunk["x"].to_numpy(),
                    chunk["y"].to_numpy(),
                    s=sizes[chunk["__pos__"].to_numpy()],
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
        for shape_index, (shape_label, shape_chunk) in enumerate(_group_chunks(clean, "shape")):
            points = ax.scatter(
                shape_chunk["x"].to_numpy(),
                shape_chunk["y"].to_numpy(),
                s=sizes[shape_chunk["__pos__"].to_numpy()],
                color=color(shape_index),
                marker=markers[shape_index % len(markers)],
                alpha=0.7,
                edgecolors="white",
                linewidths=0.5,
                label=shape_label,
                picker=True,
            )
            attach_row_ids(points, ids_for(shape_chunk))
        ax.legend(title=str(shape_name), frameon=False, fontsize=8)
    else:
        points = ax.scatter(clean["x"].to_numpy(), clean["y"].to_numpy(), s=sizes, color=color(0), alpha=0.7, edgecolors="white", linewidths=0.5, picker=True)
        attach_row_ids(points, ids_for(clean))
    style_axes(ax, spec.title or f"{y_name} vs {x_name}", str(x_name), str(y_name))
    from statstudio.plots.basic import _apply_options

    _apply_options(ax, spec, clean.rename({"x": x_name, "y": y_name}), x_name, y_name)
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
    if clean.height == 0:
        ax.set_title(spec.title or "3D Line Plot", fontsize=11, fontweight="bold")
        return figure
    if "group" in clean.columns:
        for index, (label, chunk) in enumerate(_group_chunks(clean, "group")):
            ax.plot(
                chunk["x"].to_numpy(),
                chunk["y"].to_numpy(),
                chunk["z"].to_numpy(),
                marker="o",
                markersize=3,
                linewidth=1.6,
                color=color(index),
                alpha=0.85,
                label=label,
            )
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    else:
        ax.plot(clean["x"].to_numpy(), clean["y"].to_numpy(), clean["z"].to_numpy(), marker="o", markersize=3, linewidth=1.6, color=color(0), alpha=0.85)
    ax.set_xlabel(str(x_name))
    ax.set_ylabel(str(y_name))
    ax.set_zlabel(str(z_name))
    ax.set_title(spec.title or f"3D Line: {z_name} vs {x_name} and {y_name}", fontsize=11, fontweight="bold")
    ax.view_init(elev=float(spec.params.get("elev", 22)), azim=float(spec.params.get("azim", -60)))
    ax.grid(True, color="#e4e8ee", linewidth=0.7, alpha=0.8)
    return figure


def _axis_positions(values: pl.Series) -> tuple[np.ndarray, list[str] | None, bool]:
    if dtypes.is_temporal(values.dtype):
        return date_numeric(values), None, True
    if dtypes.is_numeric(values.dtype):
        return values.cast(pl.Float64, strict=False).to_numpy(), None, False
    levels = _ordered_levels(values)
    mapping = {level: index for index, level in enumerate(levels)}
    return np.array([mapping.get(value, np.nan) for value in values.to_list()], dtype=float), [str(level) for level in levels], False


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
    clean = pl.DataFrame({"x": data[x_name], "y": numeric(data, y_name)})
    if group_name and group_name in data.columns:
        clean = clean.with_columns(data[group_name].alias(group_name))
    clean = clean.filter(pl.col("x").is_not_null() & pl.col("y").is_not_null())
    if clean.height == 0:
        style_axes(ax, spec.title or f"{y_name} by {x_name}", str(x_name), str(y_name))
        return figure
    all_positions, labels, datetime_axis = _axis_positions(clean["x"])
    clean = clean.with_columns(pl.Series("__position__", all_positions))
    chunks = _group_chunks(clean, group_name)
    for index, (label, chunk) in enumerate(chunks):
        positions = chunk["__position__"].to_numpy()
        order = np.argsort(positions)
        positions = positions[order]
        values = chunk["y"].to_numpy()[order]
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

    _apply_options(ax, spec, clean.rename({"x": x_name, "y": y_name}), x_name, y_name)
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
    clean = pl.DataFrame({"level": data[x_name], "value": numeric(data, y_name)})
    if group_name and group_name in data.columns:
        clean = clean.with_columns(data[group_name].alias(group_name))
    clean = clean.filter(pl.col("level").is_not_null() & pl.col("value").is_not_null())
    levels = _ordered_levels(clean["level"])
    if not levels:
        style_axes(ax, spec.title or f"{y_name} by {x_name}", str(y_name), str(x_name))
        return figure
    positions = {level: index for index, level in enumerate(levels)}
    rng = np.random.default_rng(0)
    overall = float(clean["value"].mean()) if clean.height else float("nan")
    ax.axvline(overall, color="#8a93a0", linestyle="--", linewidth=1, label="Overall mean")
    for group_index, (group_label, chunk) in enumerate(_group_chunks(clean, group_name)):
        colour = color(group_index)
        offsets = rng.uniform(-0.16, 0.16, len(chunk))
        ys = np.array([positions[level] for level in chunk["level"].to_list()], dtype=float) + offsets
        ax.scatter(chunk["value"].to_numpy(), ys, s=20, alpha=0.55, color=colour, linewidths=0)
        means = []
        mean_positions = []
        for level in levels:
            subset = chunk.filter(pl.col("level") == level)["value"]
            if len(subset) == 0:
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
    labels = data[category].cast(pl.String, strict=False).fill_null("(missing)")
    if count and count in data.columns:
        totals = pl.DataFrame({"label": labels, "value": numeric(data, count)}).drop_nulls()
        totals = totals.group_by("label", maintain_order=True).agg(pl.col("value").sum())
        totals = totals.filter(pl.col("value") > 0).sort("value", descending=True, maintain_order=True)
        total_labels = totals["label"].to_list()
        total_values = totals["value"].to_list()
    else:
        totals = labels.value_counts().sort("count", descending=True, maintain_order=True)
        total_labels = totals[labels.name].to_list()
        total_values = totals["count"].to_list()
    if not total_labels:
        ax.set_title(spec.title or f"Distribution of {category}", fontsize=11, fontweight="bold")
        return figure
    max_slices = int(spec.params.get("max_slices", 10))
    if len(total_labels) > max_slices:
        head_labels = total_labels[: max_slices - 1]
        head_values = total_values[: max_slices - 1]
        other = float(sum(total_values[max_slices - 1 :]))
        total_labels = head_labels + ["Other"]
        total_values = head_values + [other]
    ax.pie(
        np.array(total_values, dtype=float),
        labels=[str(item) for item in total_labels],
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        colors=[color(index) for index in range(len(total_labels))],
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
    numeric_columns = [name for name in columns if name in data.columns]
    if not numeric_columns:
        style_axes(ax, spec.title or "Parallel Coordinates", "", "Normalized value")
        return figure
    clean = pl.DataFrame({name: numeric(data, name) for name in numeric_columns}).with_row_index("__pos__")
    mask = None
    for name in numeric_columns:
        expression = pl.col(name).is_not_null()
        mask = expression if mask is None else mask & expression
    clean = clean.filter(mask)
    if clean.height == 0:
        style_axes(ax, spec.title or "Parallel Coordinates", "", "Normalized value")
        return figure
    normalized = clean.select(numeric_columns)
    for name in numeric_columns:
        low, high = float(clean[name].min()), float(clean[name].max())
        if high == low:
            normalized = normalized.with_columns(pl.lit(0.0).alias(name))
        else:
            normalized = normalized.with_columns(((pl.col(name) - low) / (high - low)).alias(name))
    groups = None
    if group_name and group_name in data.columns:
        groups = data[group_name].gather(clean["__pos__"].to_numpy()).cast(pl.String, strict=False).fill_null("(missing)")
    limit = int(spec.params.get("max_lines", 400))
    positions = np.arange(len(numeric_columns))
    if groups is not None:
        for index, label in enumerate(_ordered_levels(groups)):
            mask = (groups == label).to_numpy()
            subset = normalized.filter(pl.Series(mask))
            if subset.height > limit:
                step = max(1, subset.height // limit)
                indices = np.arange(0, subset.height, step)[:limit]
                subset = subset.gather(indices)
            for row in subset.to_numpy().astype(float):
                ax.plot(positions, row, color=color(index), alpha=0.35, linewidth=0.9)
            ax.plot([], [], color=color(index), linewidth=1.5, label=str(label))
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    else:
        subset = normalized
        if subset.height > limit:
            step = max(1, subset.height // limit)
            indices = np.arange(0, subset.height, step)[:limit]
            subset = subset.gather(indices)
        for row in subset.to_numpy().astype(float):
            ax.plot(positions, row, color=color(0), alpha=0.25, linewidth=0.9)
    ax.set_xticks(positions, [str(name) for name in numeric_columns])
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
    working = (
        data.filter(pl.col(x_name).is_not_null() & pl.col(y_name).is_not_null())
        .with_columns(pl.col(z_name).cast(pl.Float64, strict=False).alias("__z"))
    )
    pivot = working.pivot(
        on=x_name,
        index=y_name,
        values="__z",
        aggregate_function="mean",
        maintain_order=True,
        sort_columns=True,
    )
    if pivot.height == 0 or pivot.width < 2:
        style_axes(ax, spec.title or f"{z_name} by {x_name} and {y_name}", str(x_name), str(y_name))
        return figure
    try:
        pivot = pivot.sort(y_name, nulls_last=True)
    except Exception:
        pivot = pivot.sort(pl.col(y_name).cast(pl.String, strict=False), nulls_last=True)
    column_names = [column for column in pivot.columns if column != y_name]
    values = pivot.select(column_names).to_numpy().astype(float)
    image = ax.imshow(values, aspect="auto", origin="lower", cmap="RdYlBu_r")
    ax.set_xticks(range(len(column_names)), [str(item) for item in column_names])
    ax.set_yticks(range(pivot.height), [str(item) for item in pivot[y_name].to_list()])
    if len(column_names) > 6 or pivot.height > 8:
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
