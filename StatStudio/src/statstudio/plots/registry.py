from __future__ import annotations

from typing import Callable

from matplotlib.figure import Figure

from statstudio.plots import advanced, basic, bayesian_plots, diagnostics, doe_plots, predictive_plots
from statstudio.plots.common import (
    apply_axis_limits,
    apply_axis_scales,
    apply_data_limits,
    apply_row_styles,
)
from statstudio.stats.results import PlotSpec

BUILDERS: dict[str, Callable[[PlotSpec], Figure]] = {
    "histogram": basic.histogram,
    "box": basic.box,
    "violin": basic.violin,
    "strip": basic.strip,
    "variability": advanced.variability,
    "dotplot": advanced.dotplot,
    "bar": basic.bar,
    "scatter": basic.scatter,
    "bubble": advanced.bubble,
    "scatter3d": advanced.scatter3d,
    "line": basic.line,
    "line3d": advanced.line3d,
    "area": advanced.area,
    "density": basic.density,
    "pie": advanced.pie,
    "correlation_heatmap": basic.correlation_heatmap,
    "pairplot": basic.pairplot,
    "parallel_coordinates": advanced.parallel_coordinates,
    "heatmap": advanced.heatmap,
    "mosaic": basic.mosaic,
    "pareto": basic.pareto,
    "components_of_variation": basic.components_of_variation,
    "capability": basic.capability,
    "sixpack": basic.sixpack,
    "control_chart": basic.control_chart,
    "survival": basic.survival,
    "forecast": basic.forecast,
    "decomposition": basic.decomposition,
    "acf_pacf": basic.acf_pacf,
    "actual_predicted": diagnostics.actual_predicted,
    "residual_fitted": diagnostics.residual_fitted,
    "residual_order": diagnostics.residual_order,
    "scale_location": diagnostics.scale_location,
    "leverage": diagnostics.leverage,
    "cooks_distance": diagnostics.cooks_distance,
    "qq": diagnostics.qq,
    "roc": diagnostics.roc,
    "roc_ovr": diagnostics.roc_ovr,
    "pr_curve": diagnostics.pr_curve,
    "calibration": diagnostics.calibration,
    "scree": diagnostics.scree,
    "pca_biplot": diagnostics.pca_biplot,
    "cluster_scatter": diagnostics.cluster_scatter,
    "dendrogram": diagnostics.dendrogram_plot,
    "doe_pareto": doe_plots.doe_pareto,
    "main_effects": doe_plots.main_effects,
    "interaction": doe_plots.interaction,
    "doe_contour": doe_plots.doe_contour,
    "doe_surface": doe_plots.doe_surface,
    "profiler": doe_plots.profiler,
    "contour": doe_plots.contour_generic,
    "surface": doe_plots.surface_generic,
    "importance": predictive_plots.importance,
    "shap_importance": predictive_plots.shap_importance,
    "shap_summary": predictive_plots.shap_summary,
    "shap_waterfall": predictive_plots.shap_waterfall,
    "confusion": predictive_plots.confusion,
    "model_comparison": predictive_plots.model_comparison,
    "tree": predictive_plots.tree_plot,
    "learning_curve": predictive_plots.learning_curve,
    "partial_dependence": predictive_plots.partial_dependence,
    "cv_scores": basic.bar,
    "interaction_grouped": predictive_plots.interaction_grouped,
    "weibull_plot": diagnostics.weibull_plot,
    "bayes_trace": bayesian_plots.bayes_trace,
    "bayes_posterior": bayesian_plots.bayes_posterior,
    "bayes_forest": bayesian_plots.bayes_forest,
    "bayes_caterpillar": bayesian_plots.bayes_caterpillar,
    "bayes_ppc": bayesian_plots.bayes_ppc,
}

PLOT_DEFINITIONS = {
    "histogram": {"label": "Histogram", "roles": ["x", "group"]},
    "density": {"label": "Density", "roles": ["x", "group"]},
    "box": {"label": "Box Plot", "roles": ["x", "y"]},
    "violin": {"label": "Violin Plot", "roles": ["x", "y"]},
    "strip": {"label": "Strip Plot", "roles": ["x", "y"]},
    "variability": {"label": "Variability Chart", "roles": ["x", "y", "group"]},
    "dotplot": {"label": "Dot Plot", "roles": ["x", "y", "group"]},
    "scatter": {"label": "Scatter Plot", "roles": ["x", "y", "y2", "group", "shape", "facet"]},
    "bubble": {"label": "Bubble Plot", "roles": ["x", "y", "size", "group", "shape", "facet"]},
    "scatter3d": {"label": "3D Scatter Plot", "roles": ["x", "y", "z", "group", "size", "facet"]},
    "line": {"label": "Line Chart", "roles": ["x", "y", "y2", "facet"]},
    "line3d": {"label": "3D Line Plot", "roles": ["x", "y", "z", "group", "facet"]},
    "area": {"label": "Area Chart", "roles": ["x", "y", "group", "facet"]},
    "pie": {"label": "Pie Chart", "roles": ["category", "count", "facet"]},
    "bar": {"label": "Bar Chart", "roles": ["x", "y", "y2", "group", "error_column", "facet"]},
    "correlation_heatmap": {"label": "Correlation Heatmap", "roles": ["columns"]},
    "pairplot": {"label": "Scatterplot Matrix", "roles": ["columns"]},
    "parallel_coordinates": {"label": "Parallel Coordinates", "roles": ["columns", "group"]},
    "heatmap": {"label": "Heatmap", "roles": ["x", "y", "z"]},
    "mosaic": {"label": "Mosaic Plot", "roles": ["row", "column"]},
    "pareto": {"label": "Pareto Chart", "roles": ["category", "count"]},
    "contour": {"label": "Contour Plot", "roles": ["x", "y", "z"]},
    "surface": {"label": "Surface Plot", "roles": ["x", "y", "z"]},
}


_OPTION_AWARE = {
    "histogram",
    "box",
    "bar",
    "scatter",
    "line",
    "violin",
    "strip",
    "bubble",
    "area",
}

_LEGEND_LOCATIONS = {
    "Best": "best",
    "Upper right": "upper right",
    "Upper left": "upper left",
    "Lower right": "lower right",
    "Lower left": "lower left",
    "Outside right": "center left",
}


def _label_size(value):
    try:
        size = float(value)
    except (TypeError, ValueError):
        return None
    return size if size > 0 else None


def _tick_rotation(value):
    try:
        rotation = float(value)
    except (TypeError, ValueError):
        return None
    if not (-90.0 <= rotation <= 90.0):
        return None
    return rotation


def _apply_tick_formatting(figure: Figure, spec: PlotSpec) -> None:
    params = spec.params
    x_size = _label_size(params.get("x_tick_size"))
    y_size = _label_size(params.get("y_tick_size"))
    rotation = _tick_rotation(params.get("x_tick_rotation"))
    for axis in figure.axes:
        try:
            if axis.get_label() == "<colorbar>":
                continue
        except Exception:
            pass
        if x_size is not None:
            axis.tick_params(axis="x", labelsize=x_size)
        if y_size is not None:
            axis.tick_params(axis="y", labelsize=y_size)
        if rotation is None or getattr(axis, "name", "") == "3d":
            continue
        for label in axis.get_xticklabels():
            label.set_rotation(rotation)
            if abs(rotation) >= 89.0 or rotation == 0:
                label.set_horizontalalignment("center")
            elif rotation > 0:
                label.set_horizontalalignment("right")
            else:
                label.set_horizontalalignment("left")


def _apply_labels_and_legend(figure: Figure, spec: PlotSpec) -> None:
    params = spec.params
    x_label = params.get("x_label")
    y_label = params.get("y_label")
    legend_position = params.get("legend_position")
    axes = list(figure.axes)
    if not axes:
        return
    primary = axes[0]
    if x_label:
        primary.set_xlabel(str(x_label))
    if y_label:
        primary.set_ylabel(str(y_label))
    x_size = _label_size(params.get("x_label_size"))
    y_size = _label_size(params.get("y_label_size"))
    if x_size is not None:
        primary.xaxis.label.set_fontsize(x_size)
    if y_size is not None:
        for axis in axes:
            axis.yaxis.label.set_fontsize(y_size)
    if legend_position and primary.get_legend() is not None:
        location = _LEGEND_LOCATIONS.get(str(legend_position), "best")
        title = primary.get_legend().get_title().get_text()
        handles: list = []
        labels: list[str] = []
        for axis in axes:
            axis_handles, axis_labels = axis.get_legend_handles_labels()
            handles.extend(axis_handles)
            labels.extend(axis_labels)
        if handles:
            bbox = (1.02, 0.5) if str(legend_position) == "Outside right" else None
            primary.legend(
                handles,
                labels,
                loc=location,
                title=title or None,
                frameon=False,
                fontsize=8,
                bbox_to_anchor=bbox,
            )


def _apply_scale_and_references(figure: Figure, spec: PlotSpec) -> None:
    params = spec.params
    for ax in figure.axes[:1]:
        x_scale = params.get("x_scale") or ("log" if params.get("log_x") else None)
        y_scale = params.get("y_scale") or ("log" if params.get("log_y") else None)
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
                ax.annotate(
                    str(annotation.get("text", "")),
                    xy=(float(annotation.get("x")), float(annotation.get("y"))),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=8,
                    color="#333333",
                )
            except (TypeError, ValueError):
                continue


def build_figure(spec: PlotSpec) -> Figure:
    builder = BUILDERS.get(spec.kind)
    if builder is None:
        from statstudio import plugins

        plugins.registry.discover()
        plugin = plugins.registry.plots.get(spec.kind)
        if plugin is None:
            raise ValueError(f"Unknown plot type: {spec.kind}")
        figure = plugin.build(spec)
    else:
        figure = builder(spec)
    apply_row_styles(figure, spec)
    _apply_scale_and_references(figure, spec)
    _apply_labels_and_legend(figure, spec)
    apply_axis_scales(figure, spec)
    apply_data_limits(figure, spec)
    apply_axis_limits(figure, spec)
    _apply_tick_formatting(figure, spec)
    return figure


def save_figure(spec: PlotSpec, path: str) -> None:
    figure = build_figure(spec)
    try:
        figure.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        try:
            import matplotlib.pyplot as plt

            plt.close(figure)
        except Exception:
            pass
