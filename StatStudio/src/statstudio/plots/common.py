from __future__ import annotations

import numpy as np
import polars as pl
from matplotlib import dates as mdates
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from statstudio.core import dtypes
from statstudio.stats.results import PlotSpec

COLORS = [
    "#3c78b4",
    "#d95f02",
    "#1b9e77",
    "#7570b3",
    "#e7298a",
    "#66a61e",
    "#e6ab02",
    "#a6761d",
    "#1f78b4",
    "#fb9a99",
    "#33a02c",
    "#cab2d6",
    "#ff7f00",
    "#6a3d9a",
    "#b15928",
    "#8dd3c7",
    "#bebada",
    "#80b1d3",
    "#fdb462",
    "#b3de69",
]


def new_figure(width: float = 7.0, height: float = 4.5) -> Figure:
    figure = Figure(figsize=(width, height), constrained_layout=True, dpi=100)
    figure.patch.set_facecolor("white")
    return figure


def frame(spec: PlotSpec) -> pl.DataFrame:
    if spec.data is None:
        raise ValueError("This plot has no data.")
    return spec.data


def column(frame: pl.DataFrame, name: str) -> pl.Series:
    if name not in frame.columns:
        raise KeyError(name)
    return frame[name]


def numeric(frame: pl.DataFrame, name: str) -> pl.Series:
    return frame[name].cast(pl.Float64, strict=False).fill_nan(None)


def error_column_name(params: dict, frame: pl.DataFrame) -> str | None:
    for key in ("error_column", "error"):
        name = params.get(key)
        if isinstance(name, str) and name in frame.columns:
            return name
    return None


def is_date_like(series: pl.Series) -> bool:
    if dtypes.is_temporal(series.dtype):
        return True
    if dtypes.is_string(series.dtype) or dtypes.is_categorical(series.dtype) or series.dtype == pl.Object:
        sample = series.drop_nulls().head(200).cast(pl.String, strict=False)
        if sample.len() == 0:
            return False
        has_sep = bool(sample.str.contains(r"[-/:T]").any())
        has_year = bool(sample.str.contains(r"(?:19|20)\d{2}").all())
        return has_sep and has_year
    return False


def to_datetime(series: pl.Series) -> pl.Series:
    if dtypes.is_temporal(series.dtype):
        try:
            return series.cast(pl.Datetime, strict=False)
        except Exception:
            pass
    return series.cast(pl.String, strict=False).str.to_datetime(strict=False)


def date_numeric(series: pl.Series) -> np.ndarray:
    values = to_datetime(series).to_numpy()
    try:
        return np.asarray(mdates.date2num(values), dtype=float)
    except Exception:
        return np.full(len(series), np.nan, dtype=float)


def group_frames(frame: pl.DataFrame, name: str | None) -> list[tuple[str, pl.DataFrame]]:
    """Split a frame into label/frame chunks ordered like pandas groupby(sort=True)."""
    if not name or name not in frame.columns:
        return [("All", frame)]
    key = "__statstudio_group__"
    work = frame.with_columns(pl.col(name).alias(key))
    try:
        work = work.sort(key, nulls_last=True, maintain_order=True)
    except Exception:
        work = work.with_columns(pl.col(key).cast(pl.String, strict=False).alias(key))
        work = work.sort(key, nulls_last=True, maintain_order=True)
    chunks = work.partition_by(key, maintain_order=True)
    result: list[tuple[str, pl.DataFrame]] = []
    for chunk in chunks:
        value = chunk[key][0]
        label = "Missing" if value is None else str(value)
        result.append((label, chunk.drop(key)))
    return result


def color(index: int) -> str:
    return COLORS[index % len(COLORS)]


def style_axes(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, color="#e4e8ee", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def rotate_labels(ax, rotation: int = 45, horizontalalignment: str | None = None) -> None:
    alignment = horizontalalignment or ("right" if rotation else "center")
    for label in ax.get_xticklabels():
        label.set_rotation(rotation)
        label.set_horizontalalignment(alignment)


def row_ids_for(spec: PlotSpec, index) -> list:
    """Row identifiers aligned with a plot's point order."""
    if spec.row_ids is not None and len(spec.row_ids) == len(index):
        return list(spec.row_ids)
    return list(index)


def attach_row_ids(artist, row_ids) -> None:
    """Record the source row identifiers on a Matplotlib artist."""
    try:
        artist._statstudio_row_ids = list(row_ids)
    except Exception:
        pass


def artist_row_ids(artist) -> list | None:
    ids = getattr(artist, "_statstudio_row_ids", None)
    return ids if ids is not None else None


def apply_row_styles(figure: Figure, spec: PlotSpec) -> None:
    """Apply per-row colors from the data table to collections that carry row IDs."""
    styles = spec.row_styles or {}
    if not styles:
        return
    for ax in figure.axes:
        for collection in ax.collections:
            ids = artist_row_ids(collection)
            if not ids:
                continue
            try:
                base = np.asarray(collection.get_facecolor())
            except Exception:
                continue
            if base.size == 0:
                continue
            colors = np.array([base[i % len(base)] for i in range(len(ids))])
            changed = False
            for position, row_id in enumerate(ids):
                state = styles.get(row_id)
                if not state:
                    continue
                value = state.get("color")
                if not value:
                    continue
                try:
                    colors[position] = to_rgba(value)
                    changed = True
                except Exception:
                    continue
            if changed:
                try:
                    collection.set_facecolor(colors)
                except Exception:
                    pass


def _numeric_array(values):
    try:
        array = np.asarray(values)
    except Exception:
        return None
    if array.dtype.kind == "M":
        try:
            array = mdates.date2num(array.astype("datetime64[ms]").astype(object))
        except Exception:
            return None
    try:
        array = np.asarray(array, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None
    return array


def _is_twin_axis(ax, primary) -> bool:
    if ax is primary:
        return False
    try:
        return ax.get_shared_x_axes().joined(ax, primary)
    except Exception:
        return False


def _collect_extents(ax, drop_zero_base: bool):
    xs: list = []
    ys: list = []
    for line in ax.lines:
        if getattr(line, "_statstudio_reference", False):
            continue
        try:
            x_values, y_values = line.get_data()
        except Exception:
            continue
        xs.append(x_values)
        ys.append(y_values)
    for collection in ax.collections:
        try:
            offsets = collection.get_offsets()
        except Exception:
            offsets = None
        if offsets is None:
            continue
        array = _numeric_array(offsets)
        if array is None:
            continue
        if np.asarray(offsets).ndim == 2 and np.asarray(offsets).shape[1] >= 2:
            matrix = np.asarray(offsets, dtype=float)
            matrix = matrix[np.isfinite(matrix).all(axis=1)]
            if matrix.size:
                xs.append(matrix[:, 0])
                ys.append(matrix[:, 1])
    for patch in ax.patches:
        try:
            y0 = float(patch.get_y())
            height = float(patch.get_height())
            x0 = float(patch.get_x())
            width = float(patch.get_width())
        except Exception:
            continue
        xs.append([x0, x0 + width])
        if drop_zero_base and y0 == 0.0:
            ys.append([height])
        else:
            ys.append([y0, y0 + height])
    for image in getattr(ax, "images", []):
        try:
            extent = image.get_extent()
        except Exception:
            continue
        xs.append([extent[0], extent[1]])
        ys.append([extent[2], extent[3]])
    return xs, ys


def _padded(values, log_scale: bool):
    array = _numeric_array(values)
    if array is None:
        return None
    low = float(array.min())
    high = float(array.max())
    if log_scale:
        positive = array[array > 0]
        if positive.size == 0:
            return None
        low = float(positive.min()) / 1.05
        high = float(positive.max()) * 1.05
        return low, high
    if not (np.isfinite(low) and np.isfinite(high)):
        return None
    if high <= low:
        pad = abs(low) * 0.05 or 1.0
    else:
        pad = (high - low) * 0.05
    return low - pad, high + pad


def apply_axis_scales(figure: Figure, spec: PlotSpec) -> None:
    """Apply axis scale settings (linear/log) from the plot parameters."""
    params = spec.params or {}
    axes = list(figure.axes)
    if not axes:
        return
    x_scale = params.get("x_scale") or ("log" if params.get("log_x") else None)
    y_scale = params.get("y_scale") or ("log" if params.get("log_y") else None)
    for ax in axes[:1]:
        if x_scale in {"log", "linear"}:
            try:
                ax.set_xscale(x_scale)
            except Exception:
                pass
        if y_scale in {"log", "linear"}:
            try:
                ax.set_yscale(y_scale)
            except Exception:
                pass


def apply_data_limits(figure: Figure, spec: PlotSpec | None = None) -> None:
    """Set axis limits from the actual plotted data instead of sticky zero baselines."""
    kind = getattr(spec, "kind", "") if spec is not None else ""
    if kind == "mosaic":
        return
    axes = list(figure.axes)
    if not axes:
        return
    primary = axes[0]
    for ax in axes:
        if getattr(ax, "name", "") == "3d":
            continue
        try:
            if ax.get_label() == "<colorbar>":
                continue
        except Exception:
            pass
        drop_zero_base = kind != "box"
        xs, ys = _collect_extents(ax, drop_zero_base=drop_zero_base)
        if xs:
            x_limits = _padded(np.concatenate([_numeric_array(x) for x in xs if _numeric_array(x) is not None] or [np.array([])]), ax.get_xscale() == "log")
        else:
            x_limits = None
        if ys:
            y_limits = _padded(np.concatenate([_numeric_array(y) for y in ys if _numeric_array(y) is not None] or [np.array([])]), ax.get_yscale() == "log")
        else:
            y_limits = None
        try:
            if x_limits is not None and not _is_twin_axis(ax, primary):
                ax.set_xlim(*x_limits, auto=False)
            if y_limits is not None:
                ax.set_ylim(*y_limits, auto=False)
        except Exception:
            continue


def apply_axis_limits(figure: Figure, spec: PlotSpec) -> None:
    """Apply user-entered axis minimums/maximums; these win over auto limits."""
    params = spec.params or {}
    axes = list(figure.axes)
    if not axes:
        return
    primary = axes[0]
    for key, setter, side in (
        ("x_min", primary.set_xlim, "left"),
        ("x_max", primary.set_xlim, "right"),
        ("y_min", primary.set_ylim, "bottom"),
        ("y_max", primary.set_ylim, "top"),
    ):
        value = params.get(key)
        if value is None or value == "":
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(numeric):
            continue
        if key.startswith("x") and primary.get_xscale() == "log" and numeric <= 0:
            continue
        if key.startswith("y") and primary.get_yscale() == "log" and numeric <= 0:
            continue
        try:
            setter(**{side: numeric})
        except Exception:
            continue
