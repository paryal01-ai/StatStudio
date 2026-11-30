"""Native Plotly traces for the core Graph Builder types.

The Matplotlib builders remain the in-app renderer. These builders power the
interactive HTML export, where the previous Matplotlib-to-Plotly conversion was
lossy (blank heatmaps, failing histograms, unsupported 3-D axes).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from statstudio.plots.common import COLORS, error_column_name, numeric
from statstudio.stats.results import PlotSpec


def _positional_ids(spec: PlotSpec, index) -> list:
    if spec.row_ids is not None and len(spec.row_ids) == len(index):
        return list(spec.row_ids)
    return list(index)


def _ids_for(spec: PlotSpec, data: pd.DataFrame, index) -> list:
    if spec.row_ids is None or len(spec.row_ids) != len(data.index):
        return list(index)
    if not data.index.has_duplicates:
        return pd.Series(spec.row_ids, index=data.index).loc[index].tolist()
    positions: dict[object, list[int]] = {}
    for position, label in enumerate(data.index):
        key = "__nan__" if pd.isna(label) else label
        positions.setdefault(key, []).append(position)
    result = []
    for label in index:
        key = "__nan__" if pd.isna(label) else label
        available = positions.get(key, [])
        position = available.pop(0) if available else None
        result.append(spec.row_ids[position] if position is not None else label)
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


def _grouped(data: pd.DataFrame, group_name: str | None):
    if group_name and group_name in data.columns:
        return list(data.groupby(group_name, dropna=False, sort=True))
    return [(None, data)]


def scatter(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    x_name, y_name = params.get("x"), params.get("y")
    figure = _figure(spec)
    mode = _y1_mode(params, "scatter")
    x_values = data[x_name]
    if params.get("jitter") and pd.api.types.is_numeric_dtype(x_values):
        values = pd.to_numeric(x_values, errors="coerce")
        finite = values.dropna()
        span = float(finite.max() - finite.min()) if len(finite) else 0.0
        width = span * 0.02 if span > 0 else 0.02
        rng = np.random.default_rng(0)
        x_values = values + pd.Series(rng.uniform(-width, width, len(values)), index=values.index)
    if mode:
        for position, (label, chunk) in enumerate(_grouped(data, params.get("group"))):
            ordered = chunk.sort_values(x_name) if "lines" in mode else chunk
            row_ids = _ids_for(spec, data, ordered.index)
            custom, template = _hover_data(spec, row_ids)
            series_color = params.get("y1_color") or COLORS[position % len(COLORS)]
            figure.add_trace(
                go.Scatter(
                    x=x_values.loc[ordered.index],
                    y=numeric(ordered, y_name),
                    mode=mode,
                    name=str(label) if label is not None else y_name,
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
    if mode:
        ordered = data.sort_values(x_name)
        ids = _ids_for(spec, data, ordered.index)
        custom, template = _hover_data(spec, ids)
        series_color = params.get("y1_color") or COLORS[0]
        figure.add_trace(
            go.Scatter(
                x=ordered[x_name],
                y=numeric(ordered, y_name),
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
        work = pd.DataFrame(
            {
                "__x": data[x_name].fillna("(missing)").astype(str),
                "__y": numeric(data, y_name),
            }
        )
        error_name = error_column_name(params, data)
        if error_name:
            work["__e"] = numeric(data, error_name)
        if group_name and group_name in data.columns:
            work["__g"] = data[group_name].fillna("(missing)").astype(str)
            aggregated = work.groupby(["__x", "__g"], sort=False, dropna=False)["__y"].sum().unstack("__g")
            error_agg = None
            if error_name:
                error_agg = work.groupby(["__x", "__g"], sort=False, dropna=False)["__e"].sum().unstack("__g")
            categories = [str(value) for value in aggregated.index]
            for position, group_label in enumerate(aggregated.columns):
                error_y = None
                if error_agg is not None and group_label in error_agg.columns:
                    error_y = dict(
                        type="data",
                        array=error_agg[group_label].reindex(aggregated.index).to_numpy(dtype=float),
                    )
                figure.add_trace(
                    go.Bar(
                        x=categories,
                        y=aggregated[group_label].to_numpy(dtype=float),
                        name=str(group_label),
                        marker_color=COLORS[position % len(COLORS)],
                        error_y=error_y,
                    )
                )
            figure.update_layout(barmode="group")
        else:
            aggregated = work.groupby("__x", sort=False, dropna=False)["__y"].sum()
            categories = [str(value) for value in aggregated.index]
            error_y = None
            if error_name:
                error_values = work.groupby("__x", sort=False)["__e"].sum().reindex(aggregated.index)
                error_y = dict(type="data", array=error_values.to_numpy(dtype=float))
            figure.add_trace(
                go.Bar(
                    x=categories,
                    y=aggregated.to_numpy(dtype=float),
                    name=y_name,
                    marker_color=COLORS[0],
                    error_y=error_y,
                )
            )
        y2_name = params.get("y2")
        mode = _y2_mode(params)
        if y2_name and y2_name in data.columns and mode:
            secondary = numeric(data, y2_name).groupby(work["__x"]).sum().reindex(aggregated.index)
            y2_color = params.get("y2_color") or COLORS[1]
            figure.add_trace(
                go.Scatter(
                    x=categories,
                    y=secondary.to_numpy(dtype=float),
                    mode=mode,
                    name=y2_name,
                    yaxis="y2",
                    line=dict(color=y2_color, width=_float_param(params, "y2_line_width", 1.8)),
                    marker=dict(size=_float_param(params, "y2_marker_size", 5), color=y2_color),
                )
            )
            figure.update_layout(yaxis2=dict(title=str(y2_name), overlaying="y", side="right"))
    else:
        counts = data[x_name].value_counts(dropna=False)
        figure.add_trace(go.Bar(x=list(counts.index.astype(str)), y=list(counts.to_numpy()), name="Count"))
    _style_axes(figure, spec)
    return figure


def histogram(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    column = params.get("column") or params.get("x")
    bins = params.get("bins")
    nbinsx = int(bins) if isinstance(bins, (int, float)) and int(bins) > 0 else None
    figure = _figure(spec)
    for position, (label, chunk) in enumerate(_grouped(data, params.get("group"))):
        figure.add_trace(
            go.Histogram(
                x=numeric(chunk, column),
                name=str(label) if label is not None else column,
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
    if group_name and group_name in data.columns:
        for position, (label, chunk) in enumerate(data.groupby(group_name, dropna=False, sort=True)):
            values = numeric(chunk, column).dropna()
            custom, hover = _hover_data(spec, _ids_for(spec, data, values.index))
            if kind == "box":
                figure.add_trace(
                    go.Box(
                        y=values,
                        name=str(label),
                        marker_color=COLORS[position % len(COLORS)],
                        boxpoints="all" if show_points else "outliers",
                        jitter=0.35,
                        pointpos=0,
                        customdata=custom,
                        hovertemplate=hover,
                    )
                )
            else:
                figure.add_trace(go.Violin(y=values, name=str(label), box_visible=True, meanline_visible=True))
    else:
        values = numeric(data, column).dropna()
        custom, hover = _hover_data(spec, _ids_for(spec, data, values.index))
        if kind == "box":
            figure.add_trace(
                go.Box(
                    y=values,
                    name=column,
                    marker_color=COLORS[0],
                    boxpoints="all" if show_points else "outliers",
                    jitter=0.35,
                    pointpos=0,
                    customdata=custom,
                    hovertemplate=hover,
                )
            )
        else:
            figure.add_trace(go.Violin(y=values, name=column, box_visible=True, meanline_visible=True))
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
        for position, (label, chunk) in enumerate(data.groupby(group_name, dropna=False, sort=True)):
            values = numeric(chunk, column).dropna()
            if values.empty:
                continue
            jitter = rng.uniform(-0.2, 0.2, len(values))
            figure.add_trace(
                go.Scatter(
                    x=[position + offset for offset in jitter],
                    y=values,
                    mode="markers",
                    name="Missing" if pd.isna(label) else str(label),
                    marker=dict(color=COLORS[position % len(COLORS)], size=7),
                )
            )
        groups = list(data.groupby(group_name, dropna=False, sort=True))
        labels = ["Missing" if pd.isna(label) else str(label) for label, _ in groups]
        figure.update_xaxes(tickvals=list(range(len(groups))), ticktext=labels)
    else:
        values = numeric(data, column).dropna()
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
    if size_name and size_name in data.columns:
        sizes = numeric(data, size_name).abs()
        finite = sizes.dropna()
        if len(finite) and float(finite.max()) != float(finite.min()):
            scaled = 8 + 34 * (sizes - float(finite.min())) / (float(finite.max()) - float(finite.min()))
        else:
            scaled = pd.Series([16.0] * len(data), index=data.index)
    else:
        scaled = pd.Series([16.0] * len(data), index=data.index)
    scaled = scaled * scale

    color_values = numeric(data, color_name) if color_name and color_name in data.columns else None
    continuous = bool(
        color_values is not None
        and color_values.notna().any()
        and color_values.nunique(dropna=True) > 12
    )
    if continuous:
        row_ids = _ids_for(spec, data, data.index)
        custom, template = _hover_data(spec, row_ids)
        figure.add_trace(
            go.Scatter(
                x=data[x_name],
                y=numeric(data, y_name),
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
        for position, (label, chunk) in enumerate(_grouped(data, color_name)):
            row_ids = _ids_for(spec, data, chunk.index)
            custom, template = _hover_data(spec, row_ids)
            figure.add_trace(
                go.Scatter(
                    x=chunk[x_name],
                    y=numeric(chunk, y_name),
                    mode="markers",
                    name=str(label) if label is not None else y_name,
                    marker=dict(
                        size=scaled.loc[chunk.index],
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
        for position, (label, chunk) in enumerate(_grouped(data, group_name)):
            ordered = chunk.sort_values(x_name)
            ids = _ids_for(spec, data, ordered.index)
            custom, template = _hover_data(spec, ids)
            figure.add_trace(
                go.Scatter(
                    x=ordered[x_name],
                    y=numeric(ordered, y_name),
                    mode="lines",
                    fill="tozeroy",
                    name="Missing" if pd.isna(label) else str(label),
                    line=dict(color=COLORS[position % len(COLORS)]),
                    customdata=custom,
                    hovertemplate=template,
                )
            )
    else:
        ordered = data.sort_values(x_name)
        ids = _ids_for(spec, data, ordered.index)
        custom, template = _hover_data(spec, ids)
        figure.add_trace(
            go.Scatter(
                x=ordered[x_name],
                y=numeric(ordered, y_name),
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


def heatmap(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    x_name, y_name, z_name = params.get("x"), params.get("y"), params.get("z")
    figure = _figure(spec)
    working = data.loc[:, [x_name, y_name]].copy()
    working["__z__"] = pd.to_numeric(data[z_name], errors="coerce")
    pivot = working.pivot_table(index=y_name, columns=x_name, values="__z__", aggfunc="mean")
    figure.add_trace(
        go.Heatmap(
            x=[str(value) for value in pivot.columns],
            y=[str(value) for value in pivot.index],
            z=pivot.to_numpy(),
            colorscale="Viridis",
        )
    )
    _style_axes(figure, spec)
    return figure


def correlation_heatmap(spec: PlotSpec) -> go.Figure:
    data = spec.data
    params = spec.params
    figure = _figure(spec)
    if "matrix" in params:
        correlations = pd.DataFrame(params["matrix"])
        if "Variable" in correlations.columns:
            correlations = correlations.set_index("Variable")
    else:
        columns = [column for column in (params.get("columns") or [str(c) for c in data.columns]) if column in data.columns]
        method = params.get("method") or "pearson"
        correlations = data[columns].apply(pd.to_numeric, errors="coerce").corr(method=method)
    figure.add_trace(
        go.Heatmap(
            x=list(correlations.columns),
            y=list(correlations.index),
            z=correlations.to_numpy(),
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=np.round(correlations.to_numpy(), 2),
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
    if size_name and size_name in data.columns:
        sizes = numeric(data, size_name).abs()
        finite = sizes.dropna()
        if len(finite) and float(finite.max()) != float(finite.min()):
            scaled = 4 + 14 * (sizes - float(finite.min())) / (float(finite.max()) - float(finite.min()))
        else:
            scaled = pd.Series([8.0] * len(data), index=data.index)
    else:
        scaled = pd.Series([8.0] * len(data), index=data.index)
    for position, (label, chunk) in enumerate(_grouped(data, params.get("group"))):
        row_ids = _ids_for(spec, data, chunk.index)
        custom, template = _hover_data(spec, row_ids)
        figure.add_trace(
            go.Scatter3d(
                x=chunk[x_name],
                y=numeric(chunk, y_name),
                z=numeric(chunk, z_name),
                mode="markers",
                name=str(label) if label is not None else z_name,
                marker=dict(size=scaled.loc[chunk.index], color=COLORS[position % len(COLORS)], opacity=0.8),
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
    ordered = data.sort_values(x_name)
    ids = _ids_for(spec, data, ordered.index)
    custom, template = _hover_data(spec, ids)
    y2_color = params.get("y2_color") or COLORS[1]
    figure.add_trace(
        go.Scatter(
            x=ordered[x_name],
            y=numeric(ordered, y2_name),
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
