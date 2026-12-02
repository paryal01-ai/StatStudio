"""Native Plotly traces for the core Graph Builder types.

The Matplotlib builders remain the in-app renderer. These builders power the
interactive HTML export, where the previous Matplotlib-to-Plotly conversion was
lossy (blank heatmaps, failing histograms, unsupported 3-D axes).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import plotly.graph_objects as go
import polars as pl

from statstudio.core import dtypes
from statstudio.plots.common import COLORS, error_column_name
from statstudio.stats.results import PlotSpec

_POSITION_COLUMN = "__plot_position__"


def _numeric(data: pl.DataFrame, name: str) -> np.ndarray:
    if data is None or name not in data.columns:
        return np.full(getattr(data, "height", 0), np.nan)
    return dtypes.numeric_values(data[name])


def _missing_label(value) -> str:
    if value is None or dtypes.is_missing(value):
        return "Missing"
    return str(value)


def _display(value) -> str:
    if value is None or dtypes.is_missing(value):
        return "nan"
    return str(value)


def _group_sort_key(label):
    if label is None or dtypes.is_missing(label):
        return (2, "")
    if isinstance(label, (int, float, np.integer, np.floating)) and not isinstance(label, bool):
        return (0, float(label))
    return (1, str(label))


def _grouped(data: pl.DataFrame, group_name: str | None):
    if not group_name or group_name not in data.columns:
        return [(None, data, np.arange(data.height, dtype=int))]
    indexed = data.with_row_index(_POSITION_COLUMN)
    grouped = indexed.group_by(group_name, maintain_order=True).agg(pl.col(_POSITION_COLUMN))
    items = []
    for row in grouped.iter_rows(named=True):
        label = row[group_name]
        positions = np.asarray(row[_POSITION_COLUMN], dtype=int)
        items.append((label, data[positions], positions))
    items.sort(key=lambda item: _group_sort_key(item[0]))
    return items


def _sort_chunk(data: pl.DataFrame, column: str):
    indexed = data.with_row_index(_POSITION_COLUMN)
    ordered = indexed.sort(column, nulls_last=True)
    positions = ordered[_POSITION_COLUMN].to_numpy().astype(int)
    return ordered.drop(_POSITION_COLUMN), positions


def _positional_ids(spec: PlotSpec, index) -> list:
    if spec.row_ids is not None and len(spec.row_ids) == len(index):
        return list(spec.row_ids)
    return list(index)


def _ids_for(spec: PlotSpec, data, positions) -> list:
    positions = list(positions)
    if spec.row_ids is None:
        return positions
    height = getattr(data, "height", None)
    index = getattr(data, "index", None)
    if height is None:
        height = len(index) if index is not None else None
    if height is None or len(spec.row_ids) != height:
        return positions
    if getattr(data, "height", None) is None and index is not None:
        lookup: dict[object, list[int]] = {}
        for offset, label in enumerate(index):
            key = "__nan__" if dtypes.is_missing(label) else label
            lookup.setdefault(key, []).append(offset)
        result = []
        for label in positions:
            key = "__nan__" if dtypes.is_missing(label) else label
            available = lookup.get(key, [])
            offset = available.pop(0) if available else None
            result.append(spec.row_ids[offset] if offset is not None else label)
        return result
    result = []
    for position in positions:
        try:
            offset = int(position)
        except (TypeError, ValueError):
            result.append(position)
            continue
        result.append(spec.row_ids[offset] if 0 <= offset < height else position)
    return result


def _hover_data(spec: PlotSpec, row_ids: list) -> tuple[list, str]:
    styles = spec.row_styles or {}
    custom = []
    for row_id in row_ids:
        label = (styles.get(row_id) or {}).get("label") or f"Row {row_id}"
        custom.append([str(row_id), label])
    return custom, "%{customdata[1]}<extra></extra>"


def _figure(spec: PlotSpec) -> go.Figure:
    params = spec.params or {}
    title = spec.title or params.get("title") or ""
    figure = go.Figure()
    figure.update_layout(
        template="plotly_white",
        margin=dict(l=60, r=20, t=50 if title else 20, b=60),
        title=title or None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if params.get("legend_position") == "Outside right":
        figure.update_layout(legend=dict(orientation="v", x=1.02, y=1))
    return figure


def _axis_size(value):
    try:
        size = float(value)
    except (TypeError, ValueError):
        return None
    return size if size > 0 else None


def _style_axes(figure: go.Figure, spec: PlotSpec) -> None:
    params = spec.params or {}
    x_label = params.get("x_label") or params.get("x") or params.get("column") or ""
    y_label = params.get("y_label") or params.get("y") or ""
    if x_label:
        figure.update_xaxes(title_text=str(x_label))
    if y_label:
        figure.update_yaxes(title_text=str(y_label))
    try:
        x_size = float(params.get("x_label_size"))
    except (TypeError, ValueError):
        x_size = None
    try:
        y_size = float(params.get("y_label_size"))
    except (TypeError, ValueError):
        y_size = None
    if x_size and x_size > 0:
        figure.update_xaxes(title_font=dict(size=x_size))
    if y_size and y_size > 0:
        figure.update_yaxes(title_font=dict(size=y_size))
    x_tick_size = _axis_size(params.get("x_tick_size"))
    y_tick_size = _axis_size(params.get("y_tick_size"))
    if x_tick_size is not None:
        figure.update_xaxes(tickfont=dict(size=x_tick_size))
    if y_tick_size is not None:
        figure.update_yaxes(tickfont=dict(size=y_tick_size))
    try:
        rotation = float(params.get("x_tick_rotation"))
    except (TypeError, ValueError):
        rotation = None
    if rotation is not None and -90.0 <= rotation <= 90.0:
        figure.update_xaxes(tickangle=rotation)
    x_scale = params.get("x_scale") or ("log" if params.get("log_x") else None)
    y_scale = params.get("y_scale") or ("log" if params.get("log_y") else None)
    if x_scale in {"log", "linear"}:
        figure.update_xaxes(type=x_scale)
    if y_scale in {"log", "linear"}:
        figure.update_yaxes(type=y_scale)
    ref_lines = params.get("ref_lines") or []
    for value in ref_lines:
        try:
            figure.add_hline(y=float(value), line_dash="dash", line_color="#666666")
        except (TypeError, ValueError):
            continue
    ref_lines_x = params.get("ref_lines_x") or []
    for value in ref_lines_x:
        try:
            figure.add_vline(x=float(value), line_dash="dash", line_color="#666666")
        except (TypeError, ValueError):
            continue
    for annotation in params.get("annotations") or []:
        if not isinstance(annotation, dict):
            continue
        try:
            figure.add_annotation(
                x=float(annotation.get("x")),
                y=float(annotation.get("y")),
                text=str(annotation.get("text", "")),
                showarrow=True,
                arrowhead=2,
                font=dict(size=10),
            )
        except (TypeError, ValueError):
            continue
    _apply_ranges(figure, spec)


def _style_scene_axes(figure: go.Figure, spec: PlotSpec) -> None:
    params = spec.params or {}
    x_label = params.get("x_label") or params.get("x") or ""
    y_label = params.get("y_label") or params.get("y") or ""
    z_label = params.get("z_label") or params.get("z") or ""
    scene = {
        "xaxis_title": str(x_label),
        "yaxis_title": str(y_label),
        "zaxis_title": str(z_label),
    }
    for key, axis in (("x_min", "xaxis"), ("x_max", "xaxis"), ("y_min", "yaxis"), ("y_max", "yaxis")):
        value = params.get(key)
        if value is None:
            continue
        try:
            scene.setdefault(axis, {}).setdefault("range", [None, None])
        except Exception:
            continue
        scene[axis]["range"][0 if key.endswith("min") else 1] = float(value)
    for key, axis in (("x_tick_size", "xaxis"), ("y_tick_size", "yaxis")):
        size = _axis_size(params.get(key))
        if size is not None:
            scene.setdefault(axis, {})["tickfont"] = {"size": size}
    figure.update_layout(scene=scene)


def _trace_values(traces, axis: str) -> list:
    values = []
    for trace in traces:
        try:
            raw = getattr(trace, axis, None)
        except Exception:
            raw = None
        if raw is None:
            continue
        try:
            array = np.asarray(raw, dtype=float).ravel()
        except (TypeError, ValueError):
            continue
        array = array[np.isfinite(array)]
        if array.size:
            values.append(array)
    return values


def _range_pair(values) -> list | None:
    if not values:
        return None
    combined = np.concatenate(values)
    if combined.size == 0:
        return None
    low = float(combined.min())
    high = float(combined.max())
    if high <= low:
        pad = abs(low) * 0.05 or 1.0
    else:
        pad = (high - low) * 0.05
    return [low - pad, high + pad]


def _apply_ranges(figure: go.Figure, spec: PlotSpec) -> None:
    params = spec.params or {}
    traces = list(figure.data)
    if not traces:
        return
    if any(getattr(trace, "type", "") == "scatter3d" for trace in traces):
        return
    def optional_float(value):
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    x_min, x_max = params.get("x_min"), params.get("x_max")
    y_min, y_max = params.get("y_min"), params.get("y_max")
    if any(getattr(trace, "type", "") == "histogram" for trace in traces):
        x_values = _trace_values(traces, "x")
        x_range = _range_pair(x_values)
        if x_range is not None:
            parsed = optional_float(x_min)
            if parsed is not None:
                x_range[0] = parsed
            parsed = optional_float(x_max)
            if parsed is not None:
                x_range[1] = parsed
            figure.update_xaxes(range=x_range)
        y_range = _range_pair(_trace_values(traces, "y"))
        if y_range is None and (y_min is not None or y_max is not None):
            y_range = [0.0, 1.0]
        if y_range is not None:
            parsed = optional_float(y_min)
            if parsed is not None:
                y_range[0] = parsed
            parsed = optional_float(y_max)
            if parsed is not None:
                y_range[1] = parsed
            figure.update_yaxes(range=y_range)
        return
    x_range = _range_pair(_trace_values(traces, "x"))
    if x_range is not None:
        parsed = optional_float(x_min)
        if parsed is not None:
            x_range[0] = parsed
        parsed = optional_float(x_max)
        if parsed is not None:
            x_range[1] = parsed
        figure.update_xaxes(range=x_range)
    y_range_data = _range_pair(_trace_values(traces, "y"))
    if y_range_data is not None:
        parsed = optional_float(y_min)
        if parsed is not None:
            y_range_data[0] = parsed
        parsed = optional_float(y_max)
        if parsed is not None:
            y_range_data[1] = parsed
        figure.update_yaxes(range=y_range_data)


def _marker_size(params: dict) -> float:
    try:
        return max(4.0, float(params.get("marker_size", 28)) ** 0.5)
    except Exception:
        return 6.0


def _float_param(params: dict, key: str, default: float) -> float:
    try:
        return float(params.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _series_mode(show_line: bool, show_points: bool) -> str | None:
    if show_line and show_points:
        return "lines+markers"
    if show_line:
        return "lines"
    if show_points:
        return "markers"
    return None


def _y1_mode(params: dict, kind: str) -> str | None:
    default_line = kind == "line"
    default_points = kind == "scatter"
    return _series_mode(
        bool(params.get("y1_show_line", default_line)),
        bool(params.get("y1_show_points", default_points)),
    )


def _scaled_sizes(data: pl.DataFrame, size_name: str | None, base: float, span: float, default: float) -> np.ndarray:
    if size_name and size_name in data.columns:
        sizes = np.abs(_numeric(data, size_name))
        finite = sizes[np.isfinite(sizes)]
        if finite.size and float(finite.max()) != float(finite.min()):
            return base + span * (sizes - float(finite.min())) / (float(finite.max()) - float(finite.min()))
    return np.full(data.height, default, dtype=float)


def scatter(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    x_name, y_name = params.get("x"), params.get("y")
    figure = _figure(spec)
    mode = _y1_mode(params, "scatter")
    group_name = params.get("group")
    grouped = bool(group_name and group_name in data.columns)
    x_values = []
    if x_name in data.columns and y_name in data.columns:
        x_series = data[x_name]
        if params.get("jitter") and dtypes.is_numeric(x_series.dtype):
            values = dtypes.numeric_values(x_series)
            finite = values[np.isfinite(values)]
            span = float(finite.max() - finite.min()) if finite.size else 0.0
            width = span * 0.02 if span > 0 else 0.02
            rng = np.random.default_rng(0)
            x_values = values + rng.uniform(-width, width, values.size)
        else:
            x_values = x_series.to_list()
    if mode and x_name in data.columns and y_name in data.columns:
        for position, (label, chunk, positions) in enumerate(_grouped(data, group_name)):
            if "lines" in mode:
                ordered, local = _sort_chunk(chunk, x_name)
                positions = positions[local]
            else:
                ordered = chunk
            row_ids = _ids_for(spec, data, positions)
            custom, template = _hover_data(spec, row_ids)
            series_color = params.get("y1_color") or COLORS[position % len(COLORS)]
            figure.add_trace(
                go.Scatter(
                    x=[x_values[position] for position in positions],
                    y=_numeric(ordered, y_name),
                    mode=mode,
                    name=_display(label) if grouped else y_name,
                    line=dict(color=series_color, width=_float_param(params, "y1_line_width", 1.8)),
                    marker=dict(size=_marker_size(params), color=series_color, opacity=0.85),
                    customdata=custom,
                    hovertemplate=template,
                )
            )
    _add_secondary(figure, spec)
    _style_axes(figure, spec)
    return figure


def line(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    x_name, y_name = params.get("x"), params.get("y")
    figure = _figure(spec)
    mode = _y1_mode(params, "line")
    if mode and x_name in data.columns and y_name in data.columns:
        ordered, positions = _sort_chunk(data, x_name)
        ids = _ids_for(spec, data, positions)
        custom, template = _hover_data(spec, ids)
        series_color = params.get("y1_color") or COLORS[0]
        figure.add_trace(
            go.Scatter(
                x=ordered[x_name].to_list(),
                y=_numeric(ordered, y_name),
                mode=mode,
                name=y_name,
                line=dict(color=series_color, width=_float_param(params, "y1_line_width", 1.8)),
                marker=dict(size=_marker_size(params), color=series_color),
                customdata=custom,
                hovertemplate=template,
            )
        )
    _add_secondary(figure, spec)
    _style_axes(figure, spec)
    return figure


def _y2_mode(params: dict) -> str | None:
    return _series_mode(
        bool(params.get("y2_show_line", True)),
        bool(params.get("y2_show_points", True)),
    )


def bar(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    x_name, y_name, group_name = params.get("x"), params.get("y"), params.get("group")
    figure = _figure(spec)
    if y_name:
        work = data.select(
            pl.col(x_name).cast(pl.Utf8, strict=False).fill_null("(missing)").alias("__x")
        ).with_columns(pl.Series("__y", _numeric(data, y_name)))
        error_name = error_column_name(params, data)
        if error_name:
            work = work.with_columns(pl.Series("__e", _numeric(data, error_name)))
        if group_name and group_name in data.columns:
            work = work.with_columns(
                pl.Series("__g", data[group_name].cast(pl.Utf8, strict=False).fill_null("(missing)"))
            )
            aggregated = work.group_by(["__x", "__g"], maintain_order=True).agg(
                pl.col("__y").sum().alias("__y"),
                *([pl.col("__e").sum().alias("__e")] if error_name else []),
            )
            categories = work["__x"].unique(maintain_order=True).to_list()
            groups = work["__g"].unique(maintain_order=True).to_list()
            value_map = {(row["__x"], row["__g"]): row["__y"] for row in aggregated.iter_rows(named=True)}
            error_map = (
                {(row["__x"], row["__g"]): row["__e"] for row in aggregated.iter_rows(named=True)}
                if error_name
                else {}
            )
            for position, group_label in enumerate(groups):
                error_y = None
                if error_name:
                    error_y = dict(
                        type="data",
                        array=np.asarray(
                            [error_map.get((category, group_label), np.nan) for category in categories],
                            dtype=float,
                        ),
                    )
                figure.add_trace(
                    go.Bar(
                        x=[str(value) for value in categories],
                        y=np.asarray(
                            [value_map.get((category, group_label), np.nan) for category in categories],
                            dtype=float,
                        ),
                        name=str(group_label),
                        marker_color=COLORS[position % len(COLORS)],
                        error_y=error_y,
                    )
                )
            figure.update_layout(barmode="group")
        else:
            aggregated = work.group_by("__x", maintain_order=True).agg(
                pl.col("__y").sum().alias("__y"),
                *([pl.col("__e").sum().alias("__e")] if error_name else []),
            )
            categories = aggregated["__x"].to_list()
            error_y = None
            if error_name:
                error_y = dict(
                    type="data",
                    array=aggregated["__e"].cast(pl.Float64, strict=False).to_numpy(),
                )
            figure.add_trace(
                go.Bar(
                    x=[str(value) for value in categories],
                    y=aggregated["__y"].cast(pl.Float64, strict=False).to_numpy(),
                    name=y_name,
                    marker_color=COLORS[0],
                    error_y=error_y,
                )
            )
        y2_name = params.get("y2")
        mode = _y2_mode(params)
        if y2_name and y2_name in data.columns and mode:
            secondary_work = data.select(
                pl.col(x_name).cast(pl.Utf8, strict=False).fill_null("(missing)").alias("__x")
            ).with_columns(pl.Series("__y2", _numeric(data, y2_name)).fill_nan(None))
            secondary = secondary_work.group_by("__x", maintain_order=True).agg(
                pl.col("__y2").sum().alias("__y2")
            )
            secondary_map = {
                row["__x"]: row["__y2"] for row in secondary.iter_rows(named=True)
            }
            y2_color = params.get("y2_color") or COLORS[1]
            figure.add_trace(
                go.Scatter(
                    x=[str(value) for value in categories],
                    y=np.asarray(
                        [secondary_map.get(category, np.nan) for category in categories],
                        dtype=float,
                    ),
                    mode=mode,
                    name=y2_name,
                    yaxis="y2",
                    line=dict(color=y2_color, width=_float_param(params, "y2_line_width", 1.8)),
                    marker=dict(size=_float_param(params, "y2_marker_size", 5), color=y2_color),
                )
            )
            figure.update_layout(yaxis2=dict(title=str(y2_name), overlaying="y", side="right"))
    else:
        counts = data[x_name].value_counts(sort=True)
        figure.add_trace(
            go.Bar(
                x=[_display(value) for value in counts[x_name].to_list()],
                y=counts["count"].to_numpy(),
                name="Count",
            )
        )
    _style_axes(figure, spec)
    return figure


def histogram(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    column = params.get("column") or params.get("x")
    bins = params.get("bins")
    nbinsx = int(bins) if isinstance(bins, (int, float)) and int(bins) > 0 else None
    figure = _figure(spec)
    group_name = params.get("group")
    grouped = bool(group_name and group_name in data.columns)
    for position, (label, chunk, _positions) in enumerate(_grouped(data, group_name)):
        figure.add_trace(
            go.Histogram(
                x=_numeric(chunk, column),
                name=_display(label) if grouped else column,
                nbinsx=nbinsx,
                opacity=0.65,
                marker_color=COLORS[position % len(COLORS)],
            )
        )
    if params.get("group"):
        figure.update_layout(barmode="overlay")
    _style_axes(figure, spec)
    return figure


def _distribution_figure(spec: PlotSpec, kind: str) -> go.Figure:
    data = spec.data
    params = spec.params
    column = params.get("column") or params.get("y") or params.get("x")
    group_name = params.get("group") or params.get("x")
    show_points = bool(params.get("show_points", True))
    figure = _figure(spec)
    grouped = bool(group_name and group_name in data.columns)
    for position, (label, chunk, positions) in enumerate(_grouped(data, group_name)):
        raw = _numeric(chunk, column)
        mask = np.isfinite(raw)
        values = raw[mask]
        custom, hover = _hover_data(spec, _ids_for(spec, data, positions[mask]))
        name = _display(label) if grouped else column
        if kind == "box":
            figure.add_trace(
                go.Box(
                    y=values,
                    name=name,
                    marker_color=COLORS[position % len(COLORS)],
                    boxpoints="all" if show_points else "outliers",
                    jitter=0.35,
                    pointpos=0,
                    customdata=custom,
                    hovertemplate=hover,
                )
            )
        else:
            figure.add_trace(go.Violin(y=values, name=name, box_visible=True, meanline_visible=True))
    _style_axes(figure, spec)
    if not params.get("y_label") and not params.get("y") and column:
        figure.update_yaxes(title_text=str(column))
    return figure


def box(spec: PlotSpec) -> go.Figure:
    return _distribution_figure(spec, "box")


def violin(spec: PlotSpec) -> go.Figure:
    return _distribution_figure(spec, "violin")


def strip(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    column = params.get("column") or params.get("y")
    group_name = params.get("group")
    figure = _figure(spec)
    rng = np.random.default_rng(0)
    if group_name and group_name in data.columns:
        groups = _grouped(data, group_name)
        for position, (label, chunk, _positions) in enumerate(groups):
            values = _numeric(chunk, column)
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            jitter = rng.uniform(-0.2, 0.2, len(values))
            figure.add_trace(
                go.Scatter(
                    x=[position + offset for offset in jitter],
                    y=values,
                    mode="markers",
                    name=_missing_label(label),
                    marker=dict(color=COLORS[position % len(COLORS)], size=7),
                )
            )
        labels = [_missing_label(label) for label, _chunk, _positions in groups]
        figure.update_xaxes(tickvals=list(range(len(groups))), ticktext=labels)
    else:
        values = _numeric(data, column)
        values = values[np.isfinite(values)]
        figure.add_trace(go.Scatter(x=rng.uniform(-0.2, 0.2, len(values)), y=values, mode="markers", name=column))
    _style_axes(figure, spec)
    return figure


def bubble(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    x_name, y_name = params.get("x"), params.get("y")
    size_name = params.get("size")
    color_name = params.get("color") or params.get("group")
    try:
        scale = float(params.get("bubble_scale", 1.0))
    except (TypeError, ValueError):
        scale = 1.0
    scale = min(5.0, max(0.05, scale))
    figure = _figure(spec)
    scaled = _scaled_sizes(data, size_name, 8.0, 34.0, 16.0) * scale

    color_values = _numeric(data, color_name) if color_name and color_name in data.columns else None
    continuous = False
    if color_values is not None:
        finite = color_values[np.isfinite(color_values)]
        continuous = bool(finite.size and np.unique(finite).size > 12)
    if continuous:
        row_ids = _ids_for(spec, data, np.arange(data.height, dtype=int))
        custom, template = _hover_data(spec, row_ids)
        figure.add_trace(
            go.Scatter(
                x=data[x_name].to_list(),
                y=_numeric(data, y_name),
                mode="markers",
                name=str(color_name),
                marker=dict(
                    size=scaled,
                    color=color_values,
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title=str(color_name)),
                    opacity=0.75,
                    line=dict(width=0.5, color="white"),
                ),
                customdata=custom,
                hovertemplate=template,
            )
        )
    else:
        grouped = bool(color_name and color_name in data.columns)
        for position, (label, chunk, positions) in enumerate(_grouped(data, color_name)):
            row_ids = _ids_for(spec, data, positions)
            custom, template = _hover_data(spec, row_ids)
            figure.add_trace(
                go.Scatter(
                    x=chunk[x_name].to_list(),
                    y=_numeric(chunk, y_name),
                    mode="markers",
                    name=_display(label) if grouped else y_name,
                    marker=dict(
                        size=scaled[positions],
                        color=COLORS[position % len(COLORS)],
                        opacity=0.75,
                        line=dict(width=0.5, color="white"),
                    ),
                    customdata=custom,
                    hovertemplate=template,
                )
            )
    _style_axes(figure, spec)
    return figure


def area(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    x_name, y_name = params.get("x"), params.get("y")
    group_name = params.get("group")
    figure = _figure(spec)
    if group_name and group_name in data.columns:
        for position, (label, chunk, positions) in enumerate(_grouped(data, group_name)):
            ordered, local = _sort_chunk(chunk, x_name)
            positions = positions[local]
            ids = _ids_for(spec, data, positions)
            custom, template = _hover_data(spec, ids)
            figure.add_trace(
                go.Scatter(
                    x=ordered[x_name].to_list(),
                    y=_numeric(ordered, y_name),
                    mode="lines",
                    fill="tozeroy",
                    name=_missing_label(label),
                    line=dict(color=COLORS[position % len(COLORS)]),
                    customdata=custom,
                    hovertemplate=template,
                )
            )
    else:
        ordered, positions = _sort_chunk(data, x_name)
        ids = _ids_for(spec, data, positions)
        custom, template = _hover_data(spec, ids)
        figure.add_trace(
            go.Scatter(
                x=ordered[x_name].to_list(),
                y=_numeric(ordered, y_name),
                mode="lines",
                fill="tozeroy",
                name=y_name,
                line=dict(color=COLORS[0]),
                customdata=custom,
                hovertemplate=template,
            )
        )
    _style_axes(figure, spec)
    return figure


def _pivot_mean(data: pl.DataFrame, x_name: str, y_name: str, z_name: str):
    if any(name not in data.columns for name in (x_name, y_name, z_name)):
        return [], [], np.empty((0, 0))
    work = data.select(
        pl.col(x_name).alias("__x"),
        pl.col(y_name).alias("__y"),
    ).with_columns(pl.Series("__z", _numeric(data, z_name)).fill_nan(None))
    work = work.drop_nulls(["__x", "__y", "__z"])
    if work.is_empty():
        return [], [], np.empty((0, 0))
    x_levels = work["__x"].unique().sort(nulls_last=True).to_list()
    y_levels = work["__y"].unique().sort(nulls_last=True).to_list()
    x_index = {value: index for index, value in enumerate(x_levels)}
    y_index = {value: index for index, value in enumerate(y_levels)}
    aggregated = work.group_by(["__y", "__x"]).agg(pl.col("__z").mean())
    values = np.full((len(y_levels), len(x_levels)), np.nan)
    for row in aggregated.iter_rows(named=True):
        values[y_index[row["__y"]], x_index[row["__x"]]] = row["__z"]
    return [str(value) for value in x_levels], [str(value) for value in y_levels], values


def heatmap(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    x_name, y_name, z_name = params.get("x"), params.get("y"), params.get("z")
    figure = _figure(spec)
    x_values, y_values, z_values = _pivot_mean(data, x_name, y_name, z_name)
    figure.add_trace(
        go.Heatmap(
            x=x_values,
            y=y_values,
            z=z_values,
            colorscale="Viridis",
        )
    )
    _style_axes(figure, spec)
    return figure


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    if a.size < 2:
        return float("nan")
    a_centered = a - a.mean()
    b_centered = b - b.mean()
    denominator = float(np.sqrt(np.sum(a_centered * a_centered) * np.sum(b_centered * b_centered)))
    if not np.isfinite(denominator) or denominator == 0:
        return float("nan")
    return float(np.sum(a_centered * b_centered) / denominator)


def _correlation_matrix(data: pl.DataFrame, columns: list[str], method: str) -> np.ndarray:
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError(f"Unsupported correlation method: {method}")
    values = [dtypes.numeric_values(data[column]) for column in columns]
    size = len(columns)
    matrix = np.full((size, size), np.nan)
    if method == "kendall":
        from scipy.stats import kendalltau
    elif method == "spearman":
        from scipy.stats import rankdata
    for row in range(size):
        for col in range(row, size):
            first = values[row]
            second = values[col]
            mask = np.isfinite(first) & np.isfinite(second)
            first = first[mask]
            second = second[mask]
            if first.size < 2:
                value = float("nan")
            elif method == "kendall":
                value = float(kendalltau(first, second).statistic)
            elif method == "spearman":
                value = _pearson(rankdata(first), rankdata(second))
            else:
                value = _pearson(first, second)
            matrix[row, col] = value
            matrix[col, row] = value
    return matrix


def _matrix_from_params(matrix: dict):
    keys = list(matrix.keys())
    if "Variable" in keys:
        rows = list(matrix["Variable"])
        columns = [key for key in keys if key != "Variable"]
        values = np.asarray(
            [[matrix[column][index] for column in columns] for index in range(len(rows))],
            dtype=float,
        )
    else:
        columns = keys
        length = len(matrix[columns[0]]) if columns else 0
        rows = list(range(length))
        values = np.asarray(
            [[matrix[column][index] for column in columns] for index in range(length)],
            dtype=float,
        )
    return columns, rows, values


def correlation_heatmap(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    figure = _figure(spec)
    if "matrix" in params:
        columns, rows, correlations = _matrix_from_params(params["matrix"])
    else:
        columns = [
            column
            for column in (params.get("columns") or [str(item) for item in data.columns])
            if column in data.columns
        ]
        method = params.get("method") or "pearson"
        correlations = _correlation_matrix(data, columns, method)
        rows = columns
    figure.add_trace(
        go.Heatmap(
            x=list(columns),
            y=list(rows),
            z=correlations,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=np.round(correlations, 2),
            texttemplate="%{text}",
        )
    )
    _style_axes(figure, spec)
    return figure


def scatter3d(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    x_name, y_name, z_name = params.get("x"), params.get("y"), params.get("z")
    size_name = params.get("size")
    figure = _figure(spec)
    scaled = _scaled_sizes(data, size_name, 4.0, 14.0, 8.0)
    group_name = params.get("group")
    grouped = bool(group_name and group_name in data.columns)
    for position, (label, chunk, positions) in enumerate(_grouped(data, group_name)):
        row_ids = _ids_for(spec, data, positions)
        custom, template = _hover_data(spec, row_ids)
        figure.add_trace(
            go.Scatter3d(
                x=chunk[x_name].to_list(),
                y=_numeric(chunk, y_name),
                z=_numeric(chunk, z_name),
                mode="markers",
                name=_display(label) if grouped else z_name,
                marker=dict(size=scaled[positions], color=COLORS[position % len(COLORS)], opacity=0.8),
                customdata=custom,
                hovertemplate=template,
            )
        )
    _style_scene_axes(figure, spec)
    return figure


def _add_secondary(figure: go.Figure, spec: PlotSpec) -> None:
    params = spec.params or {}
    y2_name = params.get("y2")
    data = spec.data
    mode = _y2_mode(params)
    if not y2_name or data is None or y2_name not in data.columns or not mode:
        return
    x_name = params.get("x")
    if x_name not in data.columns:
        return
    ordered, positions = _sort_chunk(data, x_name)
    ids = _ids_for(spec, data, positions)
    custom, template = _hover_data(spec, ids)
    y2_color = params.get("y2_color") or COLORS[1]
    figure.add_trace(
        go.Scatter(
            x=ordered[x_name].to_list(),
            y=_numeric(ordered, y2_name),
            mode=mode,
            name=y2_name,
            yaxis="y2",
            line=dict(color=y2_color, width=_float_param(params, "y2_line_width", 1.8)),
            marker=dict(size=_float_param(params, "y2_marker_size", 5), color=y2_color),
            customdata=custom,
            hovertemplate=template,
        )
    )
    figure.update_layout(yaxis2=dict(title=str(y2_name), overlaying="y", side="right"))


PLOTLY_BUILDERS: dict[str, Callable[[PlotSpec], go.Figure]] = {
    "scatter": scatter,
    "line": line,
    "bar": bar,
    "histogram": histogram,
    "box": box,
    "violin": violin,
    "strip": strip,
    "bubble": bubble,
    "area": area,
    "heatmap": heatmap,
    "correlation_heatmap": correlation_heatmap,
    "scatter3d": scatter3d,
}


def build_plotly_figure(spec: PlotSpec) -> go.Figure | None:
    builder = PLOTLY_BUILDERS.get(spec.kind)
    if builder is None or spec.data is None:
        return None
    return builder(spec)
