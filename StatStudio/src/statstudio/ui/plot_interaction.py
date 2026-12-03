from __future__ import annotations

import numpy as np
import polars as pl


def plot_row_ids(plot) -> list | None:
    if plot is None or plot.data is None:
        return None
    if plot.row_ids is not None and len(plot.row_ids) == plot.data.height:
        return list(plot.row_ids)
    return list(range(plot.data.height))


def artist_row_ids(artist) -> list | None:
    ids = getattr(artist, "_statstudio_row_ids", None)
    return ids if ids is not None else None


def _match_offsets(offsets, plot) -> list:
    params = plot.params or {}
    x_name = params.get("x")
    y_name = params.get("y")
    if x_name not in plot.data.columns or y_name not in plot.data.columns:
        return []
    try:
        x_values = plot.data[x_name].cast(pl.Float64, strict=False).to_numpy()
        y_values = plot.data[y_name].cast(pl.Float64, strict=False).to_numpy()
    except Exception:
        return []
    ids = plot_row_ids(plot)
    if ids is None:
        return []
    positions = []
    used: set[int] = set()
    for offset in offsets:
        try:
            px, py = float(offset[0]), float(offset[1])
        except Exception:
            continue
        for position, (vx, vy) in enumerate(zip(x_values, y_values)):
            if position in used or not np.isfinite(vx) or not np.isfinite(vy):
                continue
            if np.isclose(vx, px) and np.isclose(vy, py):
                used.add(position)
                positions.append(ids[position])
                break
    return positions


def ids_for_indices(artist, plot, indices) -> list:
    ids = artist_row_ids(artist)
    if ids is not None:
        rows = []
        for index in indices:
            try:
                rows.append(ids[int(index)])
            except Exception:
                continue
        if rows:
            return rows
    try:
        offsets = [artist.get_offsets()[int(index)] for index in indices]
    except Exception:
        offsets = None
    if offsets:
        rows = _match_offsets(offsets, plot)
        if rows:
            return rows
    fallback = plot_row_ids(plot)
    if fallback is None:
        return []
    rows = []
    for index in indices:
        try:
            rows.append(fallback[int(index)])
        except Exception:
            continue
    return rows


def ids_for_event(event, plot) -> list:
    indices = getattr(event, "ind", None)
    if not indices:
        return []
    return ids_for_indices(getattr(event, "artist", None), plot, indices)


def hit_test(figure, event) -> tuple[object | None, list]:
    """Return the collection and point indices under a mouse event."""
    for ax in figure.axes:
        if getattr(event, "inaxes", None) is not None and event.inaxes is not ax:
            continue
        for collection in ax.collections:
            try:
                contains, props = collection.contains(event)
            except Exception:
                continue
            if not contains:
                continue
            ind = props.get("ind") if isinstance(props, dict) else None
            if ind is None:
                continue
            return collection, [int(value) for value in np.atleast_1d(ind)]
    return None, []


def _patch_bounds(patch) -> tuple[float, float, float, float] | None:
    get_bbox = getattr(patch, "get_bbox", None)
    if callable(get_bbox):
        try:
            bbox = get_bbox()
            x0, x1 = sorted((float(bbox.x0), float(bbox.x1)))
            y0, y1 = sorted((float(bbox.y0), float(bbox.y1)))
            return x0, y0, x1, y1
        except Exception:
            pass
    try:
        bounds = patch.get_path().get_extents()
        x0, x1 = sorted((float(bounds.x0), float(bounds.x1)))
        y0, y1 = sorted((float(bounds.y0), float(bounds.y1)))
        return x0, y0, x1, y1
    except Exception:
        return None


def ids_in_rect(figure, plot, xmin: float, xmax: float, ymin: float, ymax: float, axes=None) -> list:
    low_x, high_x = sorted((float(xmin), float(xmax)))
    low_y, high_y = sorted((float(ymin), float(ymax)))
    rows: list = []
    seen: set = set()
    for ax in ([axes] if axes is not None else figure.axes):
        for collection in ax.collections:
            ids = artist_row_ids(collection)
            if not ids:
                continue
            try:
                offsets = collection.get_offsets()
            except Exception:
                continue
            for position, (x_value, y_value) in enumerate(offsets):
                if position >= len(ids):
                    break
                try:
                    inside = low_x <= float(x_value) <= high_x and low_y <= float(y_value) <= high_y
                except Exception:
                    continue
                if inside:
                    row_id = ids[position]
                    if row_id not in seen:
                        seen.add(row_id)
                        rows.append(row_id)
        for patch in ax.patches:
            ids = artist_row_ids(patch)
            if not ids:
                continue
            bounds = _patch_bounds(patch)
            if bounds is None:
                continue
            px0, py0, px1, py1 = bounds
            if px1 < low_x or px0 > high_x or py1 < low_y or py0 > high_y:
                continue
            for row_id in ids:
                if row_id not in seen:
                    seen.add(row_id)
                    rows.append(row_id)
    return rows


def filtered_plot_data(data, row_ids, expression: str):
    if data is None:
        return data, row_ids
    if not expression:
        ids = list(row_ids) if row_ids is not None else list(range(data.height))
        data._statstudio_row_ids = list(ids)
        return data, ids
    from statstudio.core.formulas import evaluate_formula

    mask = evaluate_formula(data, expression)
    if not isinstance(mask, pl.Series):
        raise ValueError("Filter must produce a boolean column expression.")
    if len(mask) != data.height:
        raise ValueError("Filter returned an unexpected number of rows.")
    flags = mask.fill_null(False).to_list()
    filtered = data.filter(pl.Series(flags))
    if row_ids is not None and len(row_ids) == data.height:
        ids = [row_id for row_id, flag in zip(row_ids, flags) if flag]
    else:
        ids = list(range(filtered.height))
    filtered._statstudio_row_ids = list(ids)
    return filtered, ids


def describe_row(plot, row_id) -> str:
    styles = plot.row_styles or {}
    state = styles.get(row_id) or {}
    label = state.get("label") or f"Row {row_id}"
    params = plot.params or {}
    details: list[str] = []
    if plot.data is not None:
        try:
            ids = plot_row_ids(plot) or []
            position = ids.index(row_id)
            for key in ("x", "y", "column"):
                name = params.get(key)
                if name and name in plot.data.columns:
                    details.append(f"{name}={plot.data[name][position]}")
        except Exception:
            details = []
    if details:
        return f"{label}: " + ", ".join(str(item) for item in details)
    return str(label)
