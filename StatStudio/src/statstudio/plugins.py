from __future__ import annotations

import importlib.metadata
import threading
from dataclasses import dataclass
from typing import Any, Callable, Literal

from statstudio.stats.results import AnalysisResult, PlotSpec


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: Literal["column", "columns", "int", "float", "bool", "choice", "text"]
    label: str = ""
    default: Any = None
    choices: tuple[str, ...] = ()
    required: bool = False


@dataclass(frozen=True)
class AnalysisContext:
    table: Any
    frame: Any
    params: dict[str, Any]


@dataclass(frozen=True)
class AnalysisPlugin:
    id: str
    label: str
    run: Callable[[AnalysisContext], AnalysisResult]
    category: str = "Plugins"
    params: tuple[ParamSpec, ...] = ()
    primary_plots: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlotPlugin:
    kind: str
    label: str
    build: Callable[[PlotSpec], Any]
    roles: tuple[str, ...] = ("x", "y", "group", "facet")
    build_plotly: Callable[[PlotSpec], Any] | None = None


class PluginRegistry:
    def __init__(self) -> None:
        self.analyses: dict[str, AnalysisPlugin] = {}
        self.plots: dict[str, PlotPlugin] = {}
        self.errors: list[str] = []
        self.discovered = False
        self._discovering = False
        self._lock = threading.RLock()

    def register_analysis(self, plugin: AnalysisPlugin) -> AnalysisPlugin:
        with self._lock:
            if plugin.id in self.analyses:
                raise ValueError(f"Duplicate analysis plugin: {plugin.id}")
            self.analyses[plugin.id] = plugin
            return plugin

    def register_plot(self, plugin: PlotPlugin) -> PlotPlugin:
        with self._lock:
            if plugin.kind in self.plots:
                raise ValueError(f"Duplicate plot plugin: {plugin.kind}")
            self.plots[plugin.kind] = plugin
            return plugin

    def discover(self) -> None:
        with self._lock:
            if self.discovered or self._discovering:
                return
            self._discovering = True
            self.errors.clear()
            had_error = False
            try:
                for group, register, target, key_name in (
                    ("statstudio.analyses", self.register_analysis, self.analyses, "id"),
                    ("statstudio.plots", self.register_plot, self.plots, "kind"),
                ):
                    try:
                        entry_points = importlib.metadata.entry_points(group=group)
                    except Exception as exc:  # pragma: no cover - metadata backend failures
                        self.errors.append(f"{group}: {exc}")
                        had_error = True
                        continue
                    for entry_point in entry_points:
                        try:
                            plugin = entry_point.load()
                            if getattr(plugin, key_name, None) in target:
                                continue
                            register(plugin)
                        except Exception as exc:
                            self.errors.append(f"{entry_point.name}: {exc}")
                            had_error = True
                self.discovered = not had_error
            finally:
                self._discovering = False

    def plot_definitions(self) -> dict[str, dict[str, Any]]:
        self.discover()
        return {kind: {"label": plugin.label, "roles": list(plugin.roles)} for kind, plugin in self.plots.items()}

    def run_analysis(self, plugin_id: str, table, params: dict[str, Any] | None = None) -> AnalysisResult:
        plugin = self.analyses.get(plugin_id)
        if plugin is None:
            raise KeyError(f"Unknown analysis plugin: {plugin_id}")
        context = AnalysisContext(table=table, frame=table.analysis_df(honor_modeling=True), params=dict(params or {}))
        return plugin.run(context)

    def build_plot(self, spec: PlotSpec):
        plugin = self.plots.get(spec.kind)
        if plugin is None:
            raise KeyError(f"Unknown plot plugin: {spec.kind}")
        return plugin.build(spec)


registry = PluginRegistry()


def run_analysis(plugin_id: str, table, params: dict[str, Any] | None = None) -> AnalysisResult:
    registry.discover()
    return registry.run_analysis(plugin_id, table, params)


def build_plot(spec: PlotSpec):
    registry.discover()
    return registry.build_plot(spec)
