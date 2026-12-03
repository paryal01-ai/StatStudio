from __future__ import annotations

import numpy as np
import polars as pl
from matplotlib import dates as mdates
from scipy import stats

from statstudio.core import dtypes
from statstudio.plots.common import (
    attach_row_ids,
    color,
    date_numeric,
    error_column_name,
    frame,
    group_frames,
    is_date_like as _is_date_like,
    new_figure,
    numeric,
    rotate_labels,
    row_ids_for,
    style_axes,
    to_datetime as _to_datetime,
)
from statstudio.stats.results import PlotSpec


def _attach_bin_ids(patches, edges, values, ids) -> None:
    if not patches or len(edges) < 2:
        return
    indices = np.clip(np.digitize(values, edges) - 1, 0, len(patches) - 1)
    buckets: list[list] = [[] for _ in patches]
    for position, row_id in zip(indices, ids):
        buckets[int(position)].append(row_id)
    for patch, bucket in zip(patches, buckets):
        attach_row_ids(patch, bucket)


def histogram(spec: PlotSpec):
    data = frame(spec)
    name = spec.params.get("column") or spec.params.get("x")
    all_ids = row_ids_for(spec, range(data.height))
    series = numeric(data, name)
    valid_mask = series.is_not_null().to_numpy()
    values = series.drop_nulls().to_numpy()
    ids = [row_id for row_id, keep in zip(all_ids, valid_mask) if keep]
    figure = new_figure()
    ax = figure.add_subplot(111)
    bins = spec.params.get("bins", "auto")
    distribution = spec.params.get("distribution")
    density_mode = bool(distribution)
    group_name = spec.params.get("group")
    if group_name and group_name in data.columns:
        work = data.with_columns(pl.Series("__row_id__", all_ids))
        grouped = group_frames(work, group_name)
        pooled = (
            np.concatenate([numeric(chunk, name).drop_nulls().to_numpy() for _, chunk in grouped])
            if grouped
            else np.array([])
        )
        shared_bins = bins
        if pooled.size > 0 and not isinstance(bins, (list, tuple, np.ndarray)):
            shared_bins = np.histogram_bin_edges(pooled.astype(float), bins=bins)
        for index, (label, chunk) in enumerate(grouped):
            chunk_series = numeric(chunk, name)
            chunk_mask = chunk_series.is_not_null().to_numpy()
            chunk_values = chunk_series.drop_nulls().to_numpy()
            chunk_ids = [row_id for row_id, keep in zip(chunk["__row_id__"].to_list(), chunk_mask) if keep]
            if len(chunk_values):
                _, edges, patches = ax.hist(chunk_values, bins=shared_bins, color=color(index), edgecolor="white", alpha=0.6, density=density_mode, label=label)
                _attach_bin_ids(patches, edges, chunk_values, chunk_ids)
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    else:
        _, edges, patches = ax.hist(values, bins=bins, color=color(0), edgecolor="white", alpha=0.9, density=density_mode)
        _attach_bin_ids(patches, edges, values, ids)
    if distribution:
        scipy_name = spec.params.get("scipy_distribution") or distribution
        scipy_distribution = getattr(stats, scipy_name, None)
        if scipy_distribution is not None:
            if group_name and group_name in data.columns:
                for index, (label, chunk) in enumerate(group_frames(data, group_name)):
                    chunk_values = numeric(chunk, name).drop_nulls().to_numpy()
                    if len(chunk_values) < 3:
                        continue
                    try:
                        fitted = tuple(float(value) for value in scipy_distribution.fit(chunk_values))
                    except Exception:
                        continue
                    xs = np.linspace(float(chunk_values.min()), float(chunk_values.max()), 300)
                    ax.plot(xs, scipy_distribution.pdf(xs, *fitted), color=color(index), linewidth=2, label=f"{label} fit")
                ax.legend(title=str(group_name), frameon=False, fontsize=8)
            elif spec.params.get("fit_args") is not None and len(values) > 2:
                xs = np.linspace(values.min(), values.max(), 300)
                ax.plot(xs, scipy_distribution.pdf(xs, *spec.params["fit_args"]), color=color(1), linewidth=2, label=str(distribution))
                ax.legend(frameon=False)
    for value, label, style in [(spec.params.get("lsl"), "LSL", "--"), (spec.params.get("usl"), "USL", "--"), (spec.params.get("target"), "Target", ":")]:
        if value is not None:
            ax.axvline(value, color="#333333", linestyle=style, linewidth=1.3)
            ax.text(value, ax.get_ylim()[1] * 0.95, label, fontsize=8, ha="center")
    if spec.params.get("normal_overlay"):
        if len(values) > 2 and np.std(values, ddof=1) > 0:
            xs = np.linspace(values.min(), values.max(), 200)
            density = stats.norm.pdf(xs, float(np.mean(values)), float(np.std(values, ddof=1)))
            if density_mode:
                scaled = density
            else:
                counts, edges = np.histogram(values, bins=bins)
                width = float(edges[1] - edges[0]) if len(edges) > 1 else 1.0
                scaled = density * len(values) * width
            ax.plot(xs, scaled, color=color(1), linewidth=2, label="Normal")
            ax.legend(frameon=False)
    style_axes(ax, spec.title or f"Distribution of {name}", str(name), "Density" if density_mode else "Count")
    _apply_options(ax, spec)
    return figure


def box(spec: PlotSpec):
    data = frame(spec)
    value_name = spec.params.get("column") or spec.params.get("y")
    group_name = spec.params.get("group") or spec.params.get("x")
    show_points = bool(spec.params.get("show_points", True))
    figure = new_figure()
    ax = figure.add_subplot(111)
    work = data.select([numeric(data, value_name).alias("__value__")])
    work = work.with_columns(pl.Series("__row_id__", row_ids_for(spec, range(data.height))))
    if group_name and group_name in data.columns:
        work = work.with_columns(data[group_name].alias("__group__"))
        groups = []
        labels = []
        point_groups = []
        for label, chunk in group_frames(work, "__group__"):
            valid = chunk["__value__"].is_not_null()
            values = chunk.filter(valid)["__value__"].to_numpy()
            ids = chunk.filter(valid)["__row_id__"].to_list()
            groups.append(values)
            labels.append(label)
            point_groups.append((values, ids))
        try:
            box_result = ax.boxplot(
                groups,
                tick_labels=labels,
                patch_artist=True,
                boxprops={"facecolor": "#dce8f5"},
                medianprops={"color": color(1)},
                showfliers=not show_points,
            )
        except TypeError:
            box_result = ax.boxplot(
                groups,
                labels=labels,
                patch_artist=True,
                boxprops={"facecolor": "#dce8f5"},
                medianprops={"color": color(1)},
                showfliers=not show_points,
            )
        for box_patch, (_, group_ids) in zip(box_result.get("boxes", []), point_groups):
            attach_row_ids(box_patch, group_ids)
        if show_points:
            rng = np.random.default_rng(0)
            for position, (values, ids) in enumerate(point_groups, start=1):
                _box_points(ax, values, ids, position, rng)
        rotate_labels(ax)
        style_axes(ax, spec.title or f"{value_name} by {group_name}", str(group_name), str(value_name))
    else:
        valid = work["__value__"].is_not_null()
        values = work.filter(valid)["__value__"].to_numpy()
        ids = work.filter(valid)["__row_id__"].to_list()
        try:
            box_result = ax.boxplot(
                [values],
                tick_labels=[str(value_name)],
                patch_artist=True,
                boxprops={"facecolor": "#dce8f5"},
                medianprops={"color": color(1)},
                showfliers=not show_points,
            )
        except TypeError:
            box_result = ax.boxplot(
                [values],
                labels=[str(value_name)],
                patch_artist=True,
                boxprops={"facecolor": "#dce8f5"},
                medianprops={"color": color(1)},
                showfliers=not show_points,
            )
        for box_patch in box_result.get("boxes", []):
            attach_row_ids(box_patch, ids)
        if show_points:
            _box_points(ax, values, ids, 1, np.random.default_rng(0))
        style_axes(ax, spec.title or f"Distribution of {value_name}", "", str(value_name))
    _apply_options(ax, spec)
    return figure


def _box_points(ax, values, ids, position: int, rng) -> None:
    if len(values) == 0:
        return
    jitter = rng.uniform(-0.08, 0.08, size=len(values))
    points = ax.scatter(
        np.full(len(values), float(position)) + jitter,
        values,
        s=14,
        color="#425466",
        alpha=0.55,
        linewidths=0,
        zorder=3,
        picker=True,
    )
    attach_row_ids(points, ids)


def bar(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params["x"]
    y_name = spec.params["y"]
    group_name = spec.params.get("group")
    error_name = error_column_name(spec.params, data)
    figure = new_figure()
    ax = figure.add_subplot(111)
    work = pl.DataFrame(
        {
            "__x": data[x_name].cast(pl.String, strict=False).fill_null("(missing)"),
            "__y": numeric(data, y_name),
        }
    )
    work = work.with_columns(pl.Series("__row_id__", row_ids_for(spec, range(data.height))))
    if group_name and group_name in data.columns:
        work = work.with_columns(
            data[group_name].cast(pl.String, strict=False).fill_null("(missing)").alias("__g")
        )
        if error_name:
            work = work.with_columns(numeric(data, error_name).alias("__e"))
            error_agg = work.group_by(["__x", "__g"], maintain_order=True).agg(pl.col("__e").sum()).pivot(
                on="__g", index="__x", values="__e", aggregate_function="sum", maintain_order=True, sort_columns=True
            )
        else:
            error_agg = None
        aggregated = work.group_by(["__x", "__g"], maintain_order=True).agg(pl.col("__y").sum()).pivot(
            on="__g", index="__x", values="__y", aggregate_function="sum", maintain_order=True, sort_columns=True
        )
        category_values = aggregated["__x"].to_list()
        categories = [str(value) for value in category_values]
        positions = np.arange(len(categories), dtype=float)
        group_columns = [column for column in aggregated.columns if column != "__x"]
        count = max(1, len(group_columns))
        width = 0.8 / count
        for group_index, group_label in enumerate(group_columns):
            offsets = positions + (group_index - (count - 1) / 2.0) * width
            values = aggregated[group_label].cast(pl.Float64, strict=False).to_numpy()
            bars = ax.bar(offsets, values, width=width, color=color(group_index), alpha=0.9, label=str(group_label))
            for bar_patch, category in zip(bars, category_values):
                bar_ids = work.filter(
                    (pl.col("__x") == category) & (pl.col("__g") == group_label)
                )["__row_id__"].to_list()
                attach_row_ids(bar_patch, bar_ids)
            if error_agg is not None and group_label in error_agg.columns:
                error_map = dict(zip(error_agg["__x"].to_list(), error_agg[group_label].to_list()))
                yerr = np.array([error_map.get(value, np.nan) for value in category_values], dtype=float)
                ax.errorbar(offsets, values, yerr=yerr, fmt="none", ecolor="#333333", capsize=3)
        ax.set_xticks(positions, categories)
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    else:
        aggregated = work.group_by("__x", maintain_order=True).agg(pl.col("__y").sum())
        category_values = aggregated["__x"].to_list()
        categories = [str(value) for value in category_values]
        positions = np.arange(len(categories), dtype=float)
        values = aggregated["__y"].to_numpy()
        bars = ax.bar(positions, values, color=color(0), alpha=0.9)
        for bar_patch, category in zip(bars, category_values):
            bar_ids = work.filter(pl.col("__x") == category)["__row_id__"].to_list()
            attach_row_ids(bar_patch, bar_ids)
        ax.set_xticks(positions, categories)
        if error_name:
            error_frame = pl.DataFrame({"__x": work["__x"], "__e": numeric(data, error_name)})
            error_values = error_frame.group_by("__x", maintain_order=True).agg(pl.col("__e").sum())
            error_map = dict(zip(error_values["__x"].to_list(), error_values["__e"].to_list()))
            yerr = np.array([error_map.get(value, np.nan) for value in category_values], dtype=float)
            ax.errorbar(positions, values, yerr=yerr, fmt="none", ecolor="#333333", capsize=3)
    rotate_labels(ax)
    style_axes(ax, spec.title or f"{y_name} by {x_name}", str(x_name), str(y_name))
    _apply_options(ax, spec, data, x_name, y_name)
    _add_secondary(ax, spec, data, x_name, categories)
    return figure


def _float_param(params: dict, key: str, default: float) -> float:
    try:
        return float(params.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _y1_modes(spec: PlotSpec) -> tuple[bool, bool]:
    default_line = spec.kind == "line"
    default_points = spec.kind == "scatter"
    return (
        bool(spec.params.get("y1_show_line", default_line)),
        bool(spec.params.get("y1_show_points", default_points)),
    )


def scatter(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params["x"]
    y_name = spec.params["y"]
    jitter = bool(spec.params.get("jitter"))
    rng = np.random.default_rng(0)
    figure = new_figure()
    ax = figure.add_subplot(111)
    is_date = _is_date_like(data[x_name])
    show_line, show_points = _y1_modes(spec)
    y1_color = spec.params.get("y1_color")
    line_width = _float_param(spec.params, "y1_line_width", 1.8)
    marker_size = _float_param(spec.params, "marker_size", 28)
    work = data.with_columns(pl.Series("__row_id__", row_ids_for(spec, range(data.height))))

    def ids_for(chunk: pl.DataFrame) -> list:
        return chunk["__row_id__"].to_list()

    def x_values(chunk: pl.DataFrame) -> np.ndarray:
        if is_date:
            return date_numeric(chunk[x_name])
        values = numeric(chunk, x_name).to_numpy()
        if not jitter:
            return values
        finite = values[np.isfinite(values)]
        span = float(finite.max() - finite.min()) if finite.size else 0.0
        width = span * 0.02 if span > 0 else 0.02
        return values + rng.uniform(-width, width, len(values))

    def add_points(chunk: pl.DataFrame, point_color: str, marker: str = "o", label: str | None = None) -> None:
        if not show_points:
            return
        points = ax.scatter(
            x_values(chunk),
            numeric(chunk, y_name).to_numpy(),
            s=marker_size,
            alpha=0.8,
            color=point_color,
            marker=marker,
            label=label,
            picker=True,
        )
        attach_row_ids(points, ids_for(chunk))

    def add_line(chunk: pl.DataFrame, line_color: str, label: str | None = None) -> None:
        if not show_line:
            return
        x = x_values(chunk)
        y = numeric(chunk, y_name).to_numpy()
        row_ids = ids_for(chunk)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 2:
            return
        x = x[mask]
        y = y[mask]
        row_ids = [row_id for row_id, keep in zip(row_ids, mask, strict=False) if keep]
        order = np.argsort(x, kind="stable")
        line, = ax.plot(
            x[order],
            y[order],
            color=line_color,
            linewidth=line_width,
            alpha=0.85,
            label=label,
        )
        attach_row_ids(line, [row_ids[index] for index in order])

    group_name = spec.params.get("group")
    shape_name = spec.params.get("shape")
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    if group_name and group_name in data.columns:
        for index, (group_label, chunk) in enumerate(group_frames(work, group_name)):
            group_color = y1_color or color(index)
            if shape_name and shape_name in chunk.columns:
                for shape_index, (_shape_label, shape_chunk) in enumerate(group_frames(chunk, shape_name)):
                    add_points(
                        shape_chunk,
                        group_color,
                        markers[shape_index % len(markers)],
                        group_label if shape_index == 0 else None,
                    )
            else:
                add_points(chunk, group_color, label=group_label)
            add_line(chunk, group_color, None if show_points else group_label)
        if show_points or show_line:
            ax.legend(title=str(group_name), frameon=False, fontsize=8)
    elif shape_name and shape_name in data.columns:
        for shape_index, (shape_label, shape_chunk) in enumerate(group_frames(work, shape_name)):
            shape_color = y1_color or color(shape_index)
            add_points(
                shape_chunk,
                shape_color,
                markers[shape_index % len(markers)],
                shape_label,
            )
            add_line(shape_chunk, shape_color, None if show_points else shape_label)
        if show_points or show_line:
            ax.legend(title=str(shape_name), frameon=False, fontsize=8)
    else:
        base_color = y1_color or color(0)
        add_points(work, base_color)
        add_line(work, base_color)
    if spec.params.get("identity"):
        if is_date:
            x_numeric = date_numeric(data[x_name])
        else:
            x_numeric = numeric(data, x_name).to_numpy()
        combined = np.concatenate([x_numeric, numeric(data, y_name).to_numpy()])
        combined = combined[np.isfinite(combined)]
        if combined.size:
            low, high = float(combined.min()), float(combined.max())
            ax.plot([low, high], [low, high], linestyle="--", color="#666666", linewidth=1)
    style_axes(ax, spec.title or f"{y_name} vs {x_name}", str(x_name), str(y_name))
    if is_date:
        ax.xaxis.set_major_formatter(mdates.AutoDateFormatter(ax.xaxis.get_major_locator()))
        figure.autofmt_xdate()
    _apply_options(ax, spec, data, x_name, y_name)
    _add_secondary(ax, spec, data, x_name)
    return figure


def line(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params["x"]
    y_name = spec.params["y"]
    figure = new_figure()
    ax = figure.add_subplot(111)
    x = data[x_name]
    y = numeric(data, y_name)
    show_line, show_points = _y1_modes(spec)
    marker_size = max(2.0, _float_param(spec.params, "marker_size", 28) ** 0.5)
    line_style = {
        "color": spec.params.get("y1_color") or color(0),
        "linewidth": _float_param(spec.params, "y1_line_width", 1.8),
        "linestyle": "-" if show_line else "None",
        "marker": "o" if show_points else None,
        "markersize": marker_size,
    }
    if show_line or show_points:
        if _is_date_like(x):
            datetime_x = _to_datetime(x).to_numpy()
            y_values = y.to_numpy()
            order = np.argsort(datetime_x)
            ax.plot(datetime_x[order], y_values[order], **line_style)
            ax.xaxis.set_major_formatter(mdates.AutoDateFormatter(ax.xaxis.get_major_locator()))
            figure.autofmt_xdate()
        else:
            numeric_x = numeric(data, x_name)
            if numeric_x.null_count() == 0:
                order = np.argsort(numeric_x.to_numpy(), kind="stable")
                ax.plot(x.gather(order).to_numpy(), y.gather(order).to_numpy(), **line_style)
            else:
                ax.plot(x.to_numpy(), y.to_numpy(), **line_style)
    style_axes(ax, spec.title or f"{y_name}", str(x_name), str(y_name))
    _apply_options(ax, spec, data, x_name, y_name)
    _add_secondary(ax, spec, data, x_name)
    return figure


def _correlation_matrix(data: pl.DataFrame, columns: list[str], method: str) -> np.ndarray:
    values = data.select([pl.col(name).cast(pl.Float64, strict=False) for name in columns]).to_numpy()
    size = len(columns)
    matrix = np.full((size, size), np.nan, dtype=float)
    for i in range(size):
        for j in range(size):
            x = values[:, i]
            y = values[:, j]
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 2:
                continue
            if method == "spearman":
                matrix[i, j] = stats.spearmanr(x[mask], y[mask]).statistic
            elif method == "kendall":
                matrix[i, j] = stats.kendalltau(x[mask], y[mask]).statistic
            else:
                matrix[i, j] = np.corrcoef(x[mask], y[mask])[0, 1]
    return matrix


def correlation_heatmap(spec: PlotSpec):
    data = frame(spec)
    if "matrix" in spec.params:
        raw = spec.params["matrix"]
        corr = raw if isinstance(raw, pl.DataFrame) else pl.DataFrame(raw)
        if "Variable" in corr.columns:
            row_labels = [str(value) for value in corr["Variable"].to_list()]
            corr = corr.drop("Variable")
        else:
            row_labels = [str(value) for value in corr.columns]
        column_labels = [str(value) for value in corr.columns]
        matrix = corr.to_numpy().astype(float)
    else:
        columns = spec.params.get("columns") or [str(column) for column in data.columns]
        columns = [column for column in columns if column in data.columns]
        method = spec.params.get("method", "pearson")
        matrix = _correlation_matrix(data, columns, method)
        row_labels = [str(column) for column in columns]
        column_labels = [str(column) for column in columns]
    figure = new_figure(max(5, len(row_labels) * 0.8), max(4, len(row_labels) * 0.75))
    ax = figure.add_subplot(111)
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(column_labels)), column_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels)), row_labels)
    for i in range(len(row_labels)):
        for j in range(len(column_labels)):
            value = matrix[i, j]
            if not dtypes.is_missing(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(value) > 0.6 else "#20242a")
    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(spec.title or "Correlation Matrix", fontsize=11, fontweight="bold")
    return figure


def pairplot(spec: PlotSpec):
    data = frame(spec)
    columns = spec.params.get("columns") or list(data.columns)
    columns = [column for column in columns if column in data.columns]
    n = len(columns)
    bins = spec.params.get("bins", "auto")
    figure = new_figure(max(6, n * 2.2), max(5, n * 2.0))
    for row_index, y_name in enumerate(columns):
        for col_index, x_name in enumerate(columns):
            ax = figure.add_subplot(n, n, row_index * n + col_index + 1)
            if row_index == col_index:
                values = numeric(data, x_name).drop_nulls().to_numpy()
                ax.hist(values, bins=bins, color=color(0), alpha=0.85)
            else:
                ax.scatter(numeric(data, x_name).to_numpy(), numeric(data, y_name).to_numpy(), s=8, alpha=0.55, color=color(0))
            if row_index == n - 1:
                ax.set_xlabel(str(x_name), fontsize=8)
            if col_index == 0:
                ax.set_ylabel(str(y_name), fontsize=8)
            ax.tick_params(labelsize=7)
    figure.suptitle(spec.title or "Scatterplot Matrix", fontsize=12)
    return figure


def mosaic(spec: PlotSpec):
    data = frame(spec)
    row_name = spec.params["row"]
    col_name = spec.params["column"]
    work = (
        data.select([pl.col(row_name).alias("__row__"), pl.col(col_name).alias("__col__")])
        .drop_nulls()
        .with_columns(pl.lit(1).alias("__count__"))
    )
    table = work.pivot(
        on="__col__",
        index="__row__",
        values="__count__",
        aggregate_function="sum",
        maintain_order=True,
        sort_columns=True,
    )
    if table.height:
        try:
            table = table.sort("__row__", nulls_last=True)
        except Exception:
            table = table.sort(pl.col("__row__").cast(pl.String, strict=False), nulls_last=True)
    row_values = table["__row__"].to_list() if "__row__" in table.columns else []
    column_names = [column for column in table.columns if column != "__row__"]
    matrix = (
        table.select(column_names).fill_null(0).to_numpy().astype(float)
        if column_names
        else np.empty((len(row_values), 0))
    )
    figure = new_figure()
    ax = figure.add_subplot(111)
    total = float(matrix.sum())
    if total <= 0:
        style_axes(ax, spec.title or f"{row_name} by {col_name}", str(row_name), "Proportion")
        return figure
    column_totals = matrix.sum(axis=0)
    widths = column_totals / total
    left = 0.0
    for column_index, column_name in enumerate(column_names):
        width = float(widths[column_index])
        if column_totals[column_index] > 0:
            bottom = 0.0
            for row_index, row_value in enumerate(row_values):
                height = float(matrix[row_index, column_index] / column_totals[column_index])
                ax.bar(left, height, width=width, bottom=bottom, align="edge", color=color(row_index), alpha=0.9, label=str(row_value) if column_index == 0 else None)
                bottom += height
        ax.text(left + width / 2, 1.02, str(column_name), ha="center", va="bottom", fontsize=8)
        left += width
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax.set_xticks([])
    ax.legend(title=str(row_name), frameon=False, fontsize=8)
    style_axes(ax, spec.title or f"{row_name} by {col_name}", str(col_name), "Proportion")
    return figure


def pareto(spec: PlotSpec):
    data = frame(spec)
    category = spec.params["category"]
    count = spec.params["count"]
    figure = new_figure()
    ax = figure.add_subplot(111)
    ordered = data.with_columns(numeric(data, count).alias("__count")).sort("__count", descending=True, nulls_last=True, maintain_order=True)
    x = ordered[category].cast(pl.String, strict=False).to_list()
    values = ordered["__count"].fill_null(0).to_numpy()
    ax.bar(x, values, color=color(0))
    rotate_labels(ax)
    style_axes(ax, spec.title or "Pareto Chart", str(category), "Count")
    total = float(values.sum())
    if total > 0:
        cumulative = np.cumsum(values) / total * 100
        ax2 = ax.twinx()
        ax2.plot(x, cumulative, color=color(1), marker="o", linewidth=1.8)
        ax2.set_ylabel("Cumulative Percent")
        ax2.grid(False)
    return figure


def components_of_variation(spec: PlotSpec):
    data = frame(spec)
    category = spec.params.get("category", "Component")
    value = spec.params.get("value", "Contribution %")
    work = (
        data.select(
            [
                data[category].cast(pl.String, strict=False).fill_null("(missing)").alias("__category"),
                numeric(data, value).fill_null(0.0).alias("__value"),
            ]
        )
        .sort("__value", maintain_order=True)
    )
    figure = new_figure()
    ax = figure.add_subplot(111)
    positions = np.arange(work.height, dtype=float)
    values = work["__value"].to_numpy()
    ax.barh(positions, values, color=color(0), alpha=0.9)
    ax.set_yticks(positions, work["__category"].to_list())
    maximum = float(values.max()) if len(values) else 0.0
    for position, amount in zip(positions, values, strict=False):
        ax.text(amount, position, f" {amount:.1f}%", va="center", ha="left", fontsize=8, color="#263447")
    if maximum > 0:
        ax.set_xlim(0, maximum * 1.18)
    style_axes(
        ax,
        spec.title or "Components of Variation",
        spec.params.get("x_label") or "% of Total Variation",
        spec.params.get("y_label") or str(category),
    )
    return figure


def capability(spec: PlotSpec):
    data = frame(spec)
    name = spec.params["column"]
    values = numeric(data, name).drop_nulls().to_numpy()
    boxcox_lambda = spec.params.get("boxcox_lambda")
    if boxcox_lambda is not None and len(values) and (values > 0).all():
        try:
            values = stats.boxcox(values, float(boxcox_lambda))
        except Exception:
            pass
    lsl = spec.params.get("lsl")
    usl = spec.params.get("usl")
    target = spec.params.get("target")
    figure = new_figure()
    ax = figure.add_subplot(111)
    ax.hist(values, bins=spec.params.get("bins", "auto"), density=True, color=color(0), alpha=0.75, edgecolor="white")
    distribution = str(spec.params.get("distribution") or "normal").lower()
    fit_args = spec.params.get("fit_args")
    scipy_name = spec.params.get("scipy_distribution")
    if fit_args and scipy_name:
        fitted = getattr(stats, str(scipy_name), None)
        if fitted is not None and len(values) > 2:
            xs = np.linspace(values.min(), values.max(), 300)
            ax.plot(xs, fitted.pdf(xs, *fit_args), color=color(1), linewidth=2, label=str(distribution))
    elif distribution in {"normal", "", "boxcox", "box-cox"} and len(values) > 2:
        know_mean = spec.params.get("mean")
        know_std = spec.params.get("std_overall")
        mean = float(know_mean) if know_mean is not None else float(np.mean(values))
        std = float(know_std) if know_std is not None else float(np.std(values, ddof=1))
        if std > 0:
            xs = np.linspace(values.min(), values.max(), 300)
            ax.plot(xs, stats.norm.pdf(xs, mean, std), color=color(1), linewidth=2, label="Normal")
    for value, label, style in [(lsl, "LSL", "--"), (usl, "USL", "--"), (target, "Target", ":")]:
        if value is not None:
            ax.axvline(value, color="#333333", linestyle=style, linewidth=1.4)
            ax.text(value, ax.get_ylim()[1] * 0.95, label, fontsize=8, ha="center")
    style_axes(ax, spec.title or f"Process Capability: {name}", str(name), "Density")
    return figure


def _x_value_label(value) -> str:
    if dtypes.is_missing(value):
        return "(missing)"
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, np.datetime64):
        return str(np.datetime_as_string(value, unit="D"))
    return str(value)


def _nested_x_levels(data: pl.DataFrame, columns: list[str]) -> list[str]:
    unique = data.select(columns).unique(maintain_order=True)
    try:
        unique = unique.sort(columns, nulls_last=True, maintain_order=True)
    except Exception:
        unique = unique.with_columns([pl.col(column).cast(pl.String, strict=False).alias(column) for column in columns])
        unique = unique.sort(columns, nulls_last=True, maintain_order=True)
    return [" / ".join(_x_value_label(value) for value in row) for row in unique.iter_rows()]


def _finite_limit(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def control_chart(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params["x"]
    y_name = spec.params["value"]
    figure = new_figure()
    ax = figure.add_subplot(111)
    x = data[x_name]
    y = numeric(data, y_name)
    center_series = numeric(data, spec.params["center"])
    ucl_series = numeric(data, spec.params["ucl"])
    lcl_series = numeric(data, spec.params["lcl"])

    def first_finite(series: pl.Series) -> float:
        finite = series.drop_nulls().to_numpy()
        return float(finite[0]) if len(finite) else float("nan")

    center = first_finite(center_series)
    ucl = first_finite(ucl_series)
    lcl = first_finite(lcl_series)
    x_columns = [str(column) for column in (spec.params.get("x_columns") or []) if str(column) in data.columns]
    x_display = str(spec.params.get("x_title") or "")
    if len(x_columns) > 1:
        levels = _nested_x_levels(data, x_columns)
        lookup = {level: index for index, level in enumerate(levels)}
        labels = [
            " / ".join(_x_value_label(value) for value in row)
            for row in data.select(x_columns).iter_rows()
        ]
        positions = np.array([lookup[label] for label in labels], dtype=float)
        ax.set_xticks(range(len(levels)), levels)
        x_display = x_display or " / ".join(x_columns)
    elif len(x_columns) == 1:
        x = data[x_columns[0]]
        x_display = x_display or x_columns[0]
        if dtypes.is_numeric(x.dtype) and x.null_count() == 0:
            positions = x.cast(pl.Float64, strict=False).to_numpy()
        else:
            positions = np.arange(data.height, dtype=float)
            ax.set_xticks(positions)
            ax.set_xticklabels([_x_value_label(value) for value in x.to_list()])
    elif dtypes.is_numeric(x.dtype):
        positions = x.cast(pl.Float64, strict=False).to_numpy()
        x_display = x_display or str(x_name)
    else:
        positions = np.arange(data.height, dtype=float)
        ax.set_xticks(positions)
        ax.set_xticklabels([_x_value_label(value) for value in x.to_list()])
        x_display = x_display or str(x_name)
    y_values = y.to_numpy()
    ax.plot(positions, y_values, marker="o", color=color(0), linewidth=1.4, markersize=4)
    variable = center_series.drop_nulls().n_unique() > 1 or ucl_series.drop_nulls().n_unique() > 1
    if variable:
        ax.step(positions, center_series.to_numpy(), where="mid", color="#2e7d32", linewidth=1.3)
        ax.step(positions, ucl_series.to_numpy(), where="mid", color="#dc2626", linestyle="-", linewidth=1.3)
        ax.step(positions, lcl_series.to_numpy(), where="mid", color="#dc2626", linestyle="-", linewidth=1.3)
    else:
        if np.isfinite(center):
            ax.axhline(center, color="#2e7d32", linewidth=1.3)
        if np.isfinite(ucl):
            ax.axhline(ucl, color="#dc2626", linestyle="-", linewidth=1.3)
        if np.isfinite(lcl):
            ax.axhline(lcl, color="#dc2626", linestyle="-", linewidth=1.3)
    legend_needed = False
    for label, value in (
        ("LSL", _finite_limit(spec.params.get("lsl"))),
        ("USL", _finite_limit(spec.params.get("usl"))),
    ):
        if value is None:
            continue
        ax.axhline(value, color="#2563eb", linestyle="-", linewidth=1.4)
        ax.annotate(
            f"{label} {value:g}",
            xy=(1.0, value),
            xycoords=("axes fraction", "data"),
            xytext=(-3, -4 if label == "LSL" else 4),
            textcoords="offset points",
            ha="right",
            va="top" if label == "LSL" else "bottom",
            fontsize=8,
            color="#2563eb",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
    if "Phase" in data.columns:
        phases = data["Phase"].cast(pl.String, strict=False).to_list()
        for index in range(1, len(phases)):
            if phases[index] != phases[index - 1]:
                boundary = (positions[index - 1] + positions[index]) / 2
                ax.axvline(boundary, color="#888888", linestyle=":", linewidth=1)
                ax.text(boundary, ax.get_ylim()[1], phases[index], fontsize=7, va="top", ha="left", color="#666666")
    status_name = spec.params.get("status", "Status")
    status = data[status_name] if status_name in data.columns else None
    if status is not None:
        status_str = status.cast(pl.String, strict=False)
        out_mask = (status_str == "out").fill_null(False).to_numpy()
        rule_mask = status_str.str.starts_with("rule").fill_null(False).to_numpy()
        if out_mask.any():
            ax.scatter(positions[out_mask], y_values[out_mask], color=color(4), s=48, zorder=5, label="Out of control")
            legend_needed = True
        if rule_mask.any():
            ax.scatter(positions[rule_mask], y_values[rule_mask], color=color(6), s=48, zorder=5, label="Rule violation")
            legend_needed = True
    else:
        if np.isfinite(ucl) and np.isfinite(lcl):
            out = (y_values > ucl) | (y_values < lcl)
            if out.any():
                ax.scatter(positions[out], y_values[out], color=color(4), s=45, zorder=5)
    if legend_needed:
        ax.legend(frameon=False, fontsize=8)
    rotate_labels(ax)
    style_axes(ax, spec.title or "Control Chart", x_display, str(y_name))
    return figure


def survival(spec: PlotSpec):
    data = frame(spec)
    time_name = spec.params["time"]
    survival_name = spec.params["survival"]
    group_name = spec.params.get("group")
    figure = new_figure()
    ax = figure.add_subplot(111)
    groups = group_frames(data, group_name) if group_name and group_name in data.columns else [("All", data)]
    for index, (label, chunk) in enumerate(groups):
        time_values = numeric(chunk, time_name).to_numpy()
        order = np.argsort(time_values, kind="stable")
        x = time_values[order]
        y = numeric(chunk, survival_name).to_numpy()[order]
        ax.step(x, y, where="post", color=color(index), linewidth=2, label=str(label) if group_name else "All")
        if "lower" in spec.params and "upper" in spec.params:
            lower = numeric(chunk, spec.params["lower"]).to_numpy()[order]
            upper = numeric(chunk, spec.params["upper"]).to_numpy()[order]
            ax.fill_between(x, lower, upper, step="post", color=color(index), alpha=0.12)
    if group_name:
        ax.legend(title=str(group_name), frameon=False, fontsize=8)
    style_axes(ax, spec.title or "Kaplan-Meier Survival", "Time", spec.params.get("ylabel", "Survival Probability"))
    return figure


def forecast(spec: PlotSpec):
    data = frame(spec)
    x_name = spec.params["x"]
    actual_name = spec.params["actual"]
    forecast_name = spec.params["forecast"]
    figure = new_figure()
    ax = figure.add_subplot(111)
    x = data[x_name].cast(pl.String, strict=False).to_list()
    actual = numeric(data, actual_name).to_numpy()
    predicted = numeric(data, forecast_name).to_numpy()
    ax.plot(x, actual, color=color(0), linewidth=1.8, label="Actual", marker="o", markersize=3)
    ax.plot(x, predicted, color=color(1), linewidth=1.8, label="Forecast", marker="o", markersize=3)
    if "lower" in spec.params and "upper" in spec.params:
        lower = numeric(data, spec.params["lower"]).to_numpy()
        upper = numeric(data, spec.params["upper"]).to_numpy()
        ax.fill_between(range(len(x)), lower, upper, color=color(1), alpha=0.15)
    step = max(1, len(x) // 12)
    ax.set_xticks(range(0, len(x), step), [x[index] for index in range(0, len(x), step)], rotation=45, ha="right")
    ax.legend(frameon=False)
    style_axes(ax, spec.title or "Forecast", str(x_name), "Value")
    return figure


def decomposition(spec: PlotSpec):
    data = frame(spec)
    x = data["Index"].to_numpy() if "Index" in data.columns else np.arange(data.height)
    figure = new_figure(8, 7)
    components = ["Observed", "Trend", "Seasonal", "Residual"]
    for index, component in enumerate(components):
        ax = figure.add_subplot(len(components), 1, index + 1)
        if component in data.columns:
            ax.plot(x, numeric(data, component).to_numpy(), color=color(index), linewidth=1.4)
        ax.set_ylabel(component, fontsize=9)
        ax.tick_params(labelsize=7)
        if index == 0:
            ax.set_title(spec.title or "Seasonal Decomposition", fontsize=11, fontweight="bold")
    return figure


def acf_pacf(spec: PlotSpec):
    lags = spec.params.get("lags") or []
    acf_values = spec.params.get("acf") or []
    pacf_values = spec.params.get("pacf") or []
    figure = new_figure(8, 4)
    ax1 = figure.add_subplot(1, 2, 1)
    if lags and acf_values:
        ax1.vlines(lags[: len(acf_values)], 0, acf_values, color=color(0), linewidth=1.8)
    ax1.axhline(0, color="#333333", linewidth=0.8)
    style_axes(ax1, "Autocorrelation", "Lag", "ACF")
    ax2 = figure.add_subplot(1, 2, 2)
    if lags and pacf_values:
        ax2.vlines(lags[: len(pacf_values)], 0, pacf_values, color=color(1), linewidth=1.8)
    ax2.axhline(0, color="#333333", linewidth=0.8)
    style_axes(ax2, "Partial Autocorrelation", "Lag", "PACF")
    return figure


def density(spec: PlotSpec):
    data = frame(spec)
    name = spec.params.get("column") or spec.params.get("x")
    group_name = spec.params.get("group")
    bins = spec.params.get("bins", "auto")
    figure = new_figure()
    ax = figure.add_subplot(111)
    if group_name and group_name in data.columns:
        plotted = False
        for index, (label, chunk) in enumerate(group_frames(data, group_name)):
            values = numeric(chunk, name).drop_nulls().to_numpy()
            if len(values) > 1 and np.unique(values).size > 1:
                _plot_kde(ax, values, color(index), label)
                plotted = True
        if not plotted:
            all_values = numeric(data, name).drop_nulls().to_numpy()
            if len(all_values):
                ax.hist(all_values, bins=bins, density=True, color=color(0), alpha=0.4)
        else:
            ax.legend(title=str(group_name), frameon=False, fontsize=8)
    else:
        values = numeric(data, name).drop_nulls().to_numpy()
        if len(values) > 1 and np.unique(values).size > 1:
            _plot_kde(ax, values, color(0), None)
        elif len(values):
            ax.hist(values, bins=bins, density=True, color=color(0), alpha=0.4)
    style_axes(ax, spec.title or f"Density of {name}", str(name), "Density")
    return figure


def _plot_kde(ax, values: np.ndarray, line_color: str, label: str | None) -> None:
    grid = np.linspace(float(values.min()), float(values.max()), 200)
    density = stats.gaussian_kde(values)(grid)
    ax.plot(grid, density, color=line_color, label=label)


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    result = np.empty(len(values), dtype=float)
    half = window // 2
    for index in range(len(values)):
        left = index - half
        right = index + half + 1 if window % 2 else index + half
        left = max(0, left)
        right = min(len(values), max(right, left + 1))
        result[index] = float(np.mean(values[left:right]))
    return result


def _apply_options(ax, spec: PlotSpec, data=None, x_name=None, y_name=None):
    params = spec.params
    x_scale = params.get("x_scale") or ("log" if params.get("log_x") else None)
    y_scale = params.get("y_scale") or ("log" if params.get("log_y") else None)
    if x_scale in {"log", "linear"}:
        ax.set_xscale(x_scale)
    if y_scale in {"log", "linear"}:
        ax.set_yscale(y_scale)
    for value in params.get("ref_lines") or []:
        try:
            line = ax.axhline(float(value), color="#666666", linestyle="--", linewidth=1)
            line._statstudio_reference = True
        except (TypeError, ValueError):
            continue
    for value in params.get("ref_lines_x") or []:
        try:
            line = ax.axvline(float(value), color="#666666", linestyle=":", linewidth=1)
            line._statstudio_reference = True
        except (TypeError, ValueError):
            continue
    for annotation in params.get("annotations") or []:
        if not isinstance(annotation, dict):
            continue
        try:
            ax.annotate(str(annotation.get("text", "")), xy=(float(annotation.get("x")), float(annotation.get("y"))), xytext=(5, 5), textcoords="offset points", fontsize=8, color="#333333")
        except (TypeError, ValueError):
            continue
    if params.get("smooth") and data is not None and x_name and y_name and x_name in data.columns and y_name in data.columns:
        if dtypes.is_temporal(data[x_name].dtype):
            x = date_numeric(data[x_name])
        else:
            x = numeric(data, x_name).to_numpy()
        y = numeric(data, y_name).to_numpy()
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() > 1 and np.unique(x[mask]).size > 1:
            method = str(params.get("smooth_method") or "linear").lower()
            x_values = x[mask].astype(float)
            y_values = y[mask].astype(float)
            order = np.argsort(x_values)
            x_values = x_values[order]
            y_values = y_values[order]
            if method in {"lowess", "loess"}:
                try:
                    from statsmodels.nonparametric.smoothers_lowess import lowess as lowess_smooth

                    smoothed = lowess_smooth(y_values, x_values, frac=min(0.8, max(0.2, 20 / len(x_values))), return_sorted=True)
                    ax.plot(smoothed[:, 0], smoothed[:, 1], color=color(1), linewidth=2, label="LOWESS")
                except Exception:
                    method = "linear"
            if method in {"spline", "p-spline", "pspline"}:
                try:
                    from scipy.interpolate import UnivariateSpline

                    spline = UnivariateSpline(x_values, y_values, k=3, s=len(x_values) * float(np.var(y_values)) * 0.1)
                    xs = np.linspace(float(x_values.min()), float(x_values.max()), 200)
                    ax.plot(xs, spline(xs), color=color(1), linewidth=2, label="Spline")
                except Exception:
                    method = "linear"
            if method in {"moving average", "moving-average", "ma"}:
                window = max(3, min(len(x_values) // 8, 25))
                series = _moving_average(y_values, window)
                ax.plot(x_values, series, color=color(1), linewidth=2, label=f"Moving average ({window})")
            if method == "linear":
                coefficients = np.polyfit(x_values, y_values, 1)
                xs = np.linspace(float(x_values.min()), float(x_values.max()), 100)
                ax.plot(xs, np.polyval(coefficients, xs), color=color(1), linewidth=2, label="Linear fit")
            ax.legend(frameon=False, fontsize=8)


def _add_secondary(
    ax,
    spec: PlotSpec,
    data: pl.DataFrame,
    x_name: str,
    categories: list[str] | None = None,
):
    y2_name = spec.params.get("y2")
    if not y2_name or y2_name not in data.columns:
        return None
    show_line = bool(spec.params.get("y2_show_line", True))
    show_points = bool(spec.params.get("y2_show_points", True))
    ax2 = ax.twinx()
    if not show_line and not show_points:
        ax2.set_visible(False)
        return ax2
    style = {
        "color": spec.params.get("y2_color") or color(1),
        "linewidth": _float_param(spec.params, "y2_line_width", 1.8),
        "linestyle": "-" if show_line else "None",
        "marker": "o" if show_points else None,
        "markersize": _float_param(spec.params, "y2_marker_size", 5),
        "label": str(y2_name),
    }
    numeric_y = numeric(data, y2_name)
    if categories is not None:
        keys = data[x_name].cast(pl.String, strict=False).fill_null("(missing)")
        totals = pl.DataFrame({"__key": keys, "__value": numeric_y}).group_by("__key", maintain_order=True).agg(pl.col("__value").sum())
        totals_map = dict(zip(totals["__key"].to_list(), totals["__value"].to_list()))
        secondary = np.array([totals_map.get(category, np.nan) for category in categories], dtype=float)
        ax2.plot(
            np.arange(len(categories), dtype=float),
            secondary,
            **style,
        )
    elif _is_date_like(data[x_name]):
        datetime_x = _to_datetime(data[x_name]).to_numpy()
        order = np.argsort(datetime_x)
        ax2.plot(datetime_x[order], numeric_y.to_numpy()[order], **style)
    else:
        numeric_x = numeric(data, x_name)
        if numeric_x.null_count() == 0:
            order = np.argsort(numeric_x.to_numpy(), kind="stable")
            ax2.plot(numeric_x.gather(order).to_numpy(), numeric_y.gather(order).to_numpy(), **style)
        else:
            ax2.plot(data[x_name].to_numpy(), numeric_y.to_numpy(), **style)
    ax2.set_ylabel(str(y2_name))
    ax2.grid(False)
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    if labels2:
        ax.legend(handles + handles2, labels + labels2, frameon=False, fontsize=8)
    return ax2


def violin(spec: PlotSpec):
    data = frame(spec)
    value_name = spec.params.get("column") or spec.params.get("y")
    group_name = spec.params.get("group") or spec.params.get("x")
    figure = new_figure()
    ax = figure.add_subplot(111)
    if group_name and group_name in data.columns:
        groups, labels = [], []
        for label, chunk in group_frames(data, group_name):
            values = numeric(chunk, value_name).drop_nulls().to_numpy()
            if len(values) > 1:
                groups.append(values)
                labels.append(label)
        if groups:
            parts = ax.violinplot(groups, showmeans=True, showextrema=False)
            for index, body in enumerate(parts["bodies"]):
                body.set_facecolor(color(index))
                body.set_edgecolor("#333333")
                body.set_alpha(0.7)
        ax.set_xticks(range(1, len(labels) + 1), labels)
        rotate_labels(ax)
        style_axes(ax, spec.title or f"{value_name} by {group_name}", str(group_name), str(value_name))
    else:
        values = numeric(data, value_name).drop_nulls().to_numpy()
        if len(values) > 1:
            parts = ax.violinplot([values], showmeans=True, showextrema=False)
            for body in parts["bodies"]:
                body.set_facecolor(color(0))
                body.set_alpha(0.7)
        style_axes(ax, spec.title or f"Distribution of {value_name}", "", str(value_name))
    _apply_options(ax, spec)
    return figure


def strip(spec: PlotSpec):
    data = frame(spec)
    value_name = spec.params.get("column") or spec.params.get("y")
    group_name = spec.params.get("group") or spec.params.get("x")
    rng = np.random.default_rng(0)
    figure = new_figure()
    ax = figure.add_subplot(111)
    if group_name and group_name in data.columns:
        labels = []
        for index, (label, chunk) in enumerate(group_frames(data, group_name)):
            values = numeric(chunk, value_name).drop_nulls().to_numpy()
            jitter = rng.uniform(-0.18, 0.18, len(values))
            ax.scatter(index + 1 + jitter, values, s=26, alpha=0.75, color=color(index))
            labels.append(label)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)
        rotate_labels(ax)
        style_axes(ax, spec.title or f"{value_name} by {group_name}", str(group_name), str(value_name))
    else:
        values = numeric(data, value_name).drop_nulls().to_numpy()
        jitter = rng.uniform(-0.18, 0.18, len(values))
        ax.scatter(jitter, values, s=26, alpha=0.75, color=color(0))
        style_axes(ax, spec.title or f"Strip Plot: {value_name}", "", str(value_name))
    _apply_options(ax, spec)
    return figure


def sixpack(spec: PlotSpec):
    data = frame(spec)
    name = spec.params["column"]
    values = numeric(data, name).drop_nulls().to_numpy()
    boxcox_lambda = spec.params.get("boxcox_lambda")
    if boxcox_lambda is not None and len(values) and (values > 0).all():
        try:
            values = stats.boxcox(values, float(boxcox_lambda))
        except Exception:
            pass
    lsl = spec.params.get("lsl")
    usl = spec.params.get("usl")
    target = spec.params.get("target")
    figure = new_figure(9, 6)
    figure.suptitle(spec.title or f"Six-Pack: {name}", fontsize=12)
    ax = figure.add_subplot(2, 3, 1)
    ax.hist(values, bins=spec.params.get("bins", "auto"), density=True, color=color(0), alpha=0.75, edgecolor="white")
    distribution = str(spec.params.get("distribution") or "normal").lower()
    fit_args = spec.params.get("fit_args")
    scipy_name = spec.params.get("scipy_distribution")
    if fit_args and scipy_name:
        fitted = getattr(stats, str(scipy_name), None)
        if fitted is not None and len(values) > 2:
            xs = np.linspace(values.min(), values.max(), 300)
            ax.plot(xs, fitted.pdf(xs, *fit_args), color=color(1), linewidth=2)
    elif distribution in {"normal", "", "boxcox", "box-cox"} and len(values) > 2:
        know_mean = spec.params.get("mean")
        know_std = spec.params.get("std_overall")
        mean = float(know_mean) if know_mean is not None else float(np.mean(values))
        std = float(know_std) if know_std is not None else float(np.std(values, ddof=1))
        if std > 0:
            xs = np.linspace(values.min(), values.max(), 300)
            ax.plot(xs, stats.norm.pdf(xs, mean, std), color=color(1), linewidth=2)
    for value, label, style in [(lsl, "LSL", "--"), (usl, "USL", "--"), (target, "Target", ":")]:
        if value is not None:
            ax.axvline(value, color="#333333", linestyle=style, linewidth=1.1)
    style_axes(ax, "Histogram", str(name), "Density")

    ax = figure.add_subplot(2, 3, 2)
    ax.plot(np.arange(1, len(values) + 1), values, marker="o", markersize=3, color=color(0), linewidth=1.1)
    ax.axhline(float(np.mean(values)), color="#2e7d32", linewidth=1.2)
    style_axes(ax, "Run Chart", "Observation", str(name))

    ax = figure.add_subplot(2, 3, 3)
    ax.boxplot(values, orientation="vertical", patch_artist=True, boxprops={"facecolor": color(0), "alpha": 0.5})
    style_axes(ax, "Box Plot", "", "")

    ax = figure.add_subplot(2, 3, 4)
    if len(values) > 2:
        stats.probplot(values, dist="norm", plot=ax)
    style_axes(ax, "Normal Probability Plot", "Theoretical Quantiles", "Ordered Values")

    ax = figure.add_subplot(2, 3, 5)
    moving = np.abs(np.diff(values))
    ax.plot(np.arange(1, len(moving) + 1), moving, marker="o", markersize=3, color=color(1), linewidth=1.1)
    if len(moving):
        ax.axhline(float(np.mean(moving)), color="#2e7d32", linewidth=1.2)
    style_axes(ax, "Moving Range", "Observation", "Moving Range")

    ax = figure.add_subplot(2, 3, 6)
    columns = ["Metric", "Value"]
    rows = [
        ("N", len(values)),
        ("Mean", float(np.mean(values)) if len(values) else np.nan),
        ("Std Dev", float(np.std(values, ddof=1)) if len(values) > 1 else np.nan),
        ("Min", float(np.min(values)) if len(values) else np.nan),
        ("Median", float(np.median(values)) if len(values) else np.nan),
        ("Max", float(np.max(values)) if len(values) else np.nan),
    ]
    if lsl is not None and usl is not None and len(values) > 1 and np.std(values, ddof=1) > 0:
        known_cp = spec.params.get("cp")
        known_cpk = spec.params.get("cpk")
        if known_cp is not None:
            cp = float(known_cp)
        else:
            cp = (usl - lsl) / (6 * np.std(values, ddof=1))
        if known_cpk is not None:
            cpk = float(known_cpk)
        else:
            cpk = min((usl - np.mean(values)) / (3 * np.std(values, ddof=1)), (np.mean(values) - lsl) / (3 * np.std(values, ddof=1)))
        rows.extend([("Cp", float(cp)), ("Cpk", float(cpk))])
    ax.axis("off")
    table = ax.table(cellText=[[k, f"{v:.6g}" if isinstance(v, (int, float, np.floating)) else str(v)] for k, v in rows], colLabels=columns, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.3)
    ax.set_title("Summary", fontsize=10)
    return figure
