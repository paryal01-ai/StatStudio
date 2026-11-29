from __future__ import annotations

import numpy as np
from scipy import stats

from statstudio.plots.common import color, frame, new_figure, numeric, style_axes
from statstudio.stats.results import PlotSpec


def _selected_parameters(data, requested) -> list[str]:
    available = list(dict.fromkeys(data["Parameter"].astype(str).tolist()))
    if requested:
        selected = [str(name) for name in requested if str(name) in available]
        if selected:
            return selected
    return available


def bayes_trace(spec: PlotSpec):
    data = frame(spec)
    parameters = _selected_parameters(data, spec.params.get("parameters"))
    if not parameters:
        raise ValueError("No posterior parameters to plot.")
    parameters = parameters[:6]
    figure = new_figure(7.5, max(2.4, 1.8 * len(parameters)))
    for index, parameter in enumerate(parameters, start=1):
        ax = figure.add_subplot(len(parameters), 1, index)
        subset = data[data["Parameter"].astype(str) == parameter]
        for chain_index, (_, chain) in enumerate(subset.groupby("Chain", sort=True)):
            ax.plot(chain["Draw"], numeric(chain, "Value"), color=color(chain_index), linewidth=0.7, alpha=0.85)
        style_axes(ax, parameter, "Draw" if index == len(parameters) else "", "Value")
    return figure


def bayes_posterior(spec: PlotSpec):
    data = frame(spec)
    parameters = _selected_parameters(data, spec.params.get("parameters"))
    if not parameters:
        raise ValueError("No posterior parameters to plot.")
    parameters = parameters[:6]
    figure = new_figure(7.5, max(2.4, 2.0 * ((len(parameters) + 1) // 2)))
    columns = 2 if len(parameters) > 1 else 1
    rows = int(np.ceil(len(parameters) / columns))
    for index, parameter in enumerate(parameters, start=1):
        ax = figure.add_subplot(rows, columns, index)
        values = numeric(data[data["Parameter"].astype(str) == parameter], "Value").dropna().to_numpy(dtype=float)
        if len(values) > 2 and np.unique(values).size > 2:
            grid = np.linspace(float(values.min()), float(values.max()), 300)
            density = stats.gaussian_kde(values)(grid)
            ax.plot(grid, density, color=color(0), linewidth=1.8)
            ax.fill_between(grid, density, color=color(0), alpha=0.18)
        else:
            ax.hist(values, bins=spec.params.get("bins", "auto"), color=color(0), edgecolor="white", alpha=0.85)
        style_axes(ax, parameter, parameter, "Density")
    return figure


def bayes_forest(spec: PlotSpec):
    data = frame(spec)
    required = {"Term", "Mean", "HDI Low", "HDI High"}
    if data.empty or not required.issubset(data.columns):
        return new_figure()
    terms = data["Term"].astype(str).tolist()
    means = numeric(data, "Mean").to_numpy(dtype=float)
    lows = numeric(data, "HDI Low").to_numpy(dtype=float)
    highs = numeric(data, "HDI High").to_numpy(dtype=float)
    figure = new_figure(7.0, max(2.5, 0.55 * len(terms) + 1.5))
    ax = figure.add_subplot(111)
    positions = np.arange(len(terms))
    errors = np.vstack([means - lows, highs - means])
    ax.errorbar(means, positions, xerr=errors, fmt="o", color=color(0), ecolor=color(0), capsize=4, markersize=6)
    ax.axvline(float(spec.params.get("reference", 0.0)), color="#777777", linestyle="--", linewidth=1)
    ax.set_yticks(positions)
    ax.set_yticklabels(terms)
    ax.invert_yaxis()
    style_axes(ax, spec.title or "Posterior Intervals", "Estimate", "")
    return figure


def bayes_caterpillar(spec: PlotSpec):
    data = frame(spec)
    required = {"Group", "Mean", "HDI Low", "HDI High"}
    if data.empty or not required.issubset(data.columns):
        return new_figure()
    ordered = data.assign(_mean=numeric(data, "Mean").to_numpy(dtype=float)).sort_values("_mean")
    groups = ordered["Group"].astype(str).tolist()
    means = numeric(ordered, "Mean").to_numpy(dtype=float)
    lows = numeric(ordered, "HDI Low").to_numpy(dtype=float)
    highs = numeric(ordered, "HDI High").to_numpy(dtype=float)
    reference = spec.params.get("reference")
    if reference is None:
        reference = float(np.nanmean(means)) if len(means) else 0.0
    figure = new_figure(7.0, max(2.5, 0.5 * len(groups) + 1.6))
    ax = figure.add_subplot(111)
    positions = np.arange(len(groups))
    errors = np.vstack([means - lows, highs - means])
    ax.errorbar(means, positions, xerr=errors, fmt="o", color=color(0), ecolor=color(0), capsize=4, markersize=6)
    ax.axvline(float(reference), color="#777777", linestyle="--", linewidth=1)
    ax.set_yticks(positions)
    ax.set_yticklabels(groups)
    style_axes(ax, spec.title or "Group Estimates", "Estimate", "")
    return figure


def bayes_ppc(spec: PlotSpec):
    data = frame(spec)
    index = numeric(data, "Index")
    observed = numeric(data, "Observed")
    predicted = numeric(data, "Predicted")
    lower = numeric(data, "Lower")
    upper = numeric(data, "Upper")
    figure = new_figure()
    ax = figure.add_subplot(111)
    ax.fill_between(index, lower, upper, color=color(0), alpha=0.18, label="Posterior interval")
    ax.plot(index, predicted, color=color(0), linewidth=1.8, label="Predicted")
    ax.scatter(index, observed, color=color(1), s=22, alpha=0.85, label="Observed")
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax, spec.title or "Posterior Predictive Check", "Observation", "Value")
    return figure
