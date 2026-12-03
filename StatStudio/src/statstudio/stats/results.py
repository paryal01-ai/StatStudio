from __future__ import annotations

import base64
import html
import io
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from statstudio.core import dtypes


@dataclass
class ResultTable:
    title: str
    frame: pl.DataFrame
    notes: str = ""
    include_in_report: bool = True
    include_in_view: bool = True


@dataclass
class PlotSpec:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    title: str = ""
    data: pl.DataFrame | None = None
    row_ids: list[Any] | None = None
    include_in_report: bool = True
    collapsed: bool | None = None
    row_styles: dict[Any, dict[str, Any]] | None = None
    png_cache: str | None = field(default=None, repr=False, compare=False)


@dataclass
class ResultPanel:
    """A table shown next to a plot as a single side-by-side section."""

    title: str
    table: ResultTable | None = None
    plot: PlotSpec | None = None


@dataclass
class AnalysisResult:
    title: str
    tables: list[ResultTable] = field(default_factory=list)
    plots: list[PlotSpec] = field(default_factory=list)
    panels: list[ResultPanel] = field(default_factory=list)
    summary: str = ""
    notes: str = ""
    analysis_type: str = ""
    source_table: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    models: dict[str, Any] = field(default_factory=dict)
    deferred_plots: list[PlotSpec] = field(default_factory=list)
    profiler_session: Any = field(default=None, repr=False, compare=False)
    prediction_session: Any = field(default=None, repr=False, compare=False)

    def defer_extra_plots(
        self,
        primary_kinds: list[str] | None = None,
        keep_kinds: list[str] | None = None,
    ) -> None:
        """Keep primary plots and park the rest for on-demand addition."""
        if len(self.plots) <= 1:
            return
        original = list(self.plots)
        preferred = list(primary_kinds or [])
        primary_index = 0
        for kind in preferred:
            for index, plot in enumerate(original):
                if plot.kind == kind:
                    primary_index = index
                    break
            else:
                continue
            break
        keep = set(keep_kinds or [])
        retained = {primary_index} | {index for index, plot in enumerate(original) if plot.kind in keep}
        self.plots = [plot for index, plot in enumerate(original) if index in retained]
        self.deferred_plots.extend(plot for index, plot in enumerate(original) if index not in retained)

    def add_table(
        self,
        title: str,
        frame: pl.DataFrame,
        notes: str = "",
        include_in_report: bool = True,
        include_in_view: bool = True,
    ) -> None:
        self.tables.append(
            ResultTable(
                title=title,
                frame=frame,
                notes=notes,
                include_in_report=include_in_report,
                include_in_view=include_in_view,
            )
        )

    def add_panel(
        self,
        title: str,
        table: ResultTable | None = None,
        plot: PlotSpec | None = None,
    ) -> None:
        self.panels.append(ResultPanel(title=title, table=table, plot=plot))

    def add_plot(
        self,
        kind: str,
        params: dict[str, Any] | None = None,
        title: str = "",
        data: pl.DataFrame | None = None,
        row_ids: list[Any] | None = None,
        collapsed: bool | None = None,
        include_in_report: bool = True,
    ) -> None:
        self.plots.append(
            PlotSpec(
                kind=kind,
                params=params or {},
                title=title,
                data=data,
                row_ids=row_ids,
                include_in_report=include_in_report,
                collapsed=collapsed,
            )
        )

    def add_model(self, name: str, model: Any) -> None:
        self.models[name] = model

    def to_html(self, include_plots: bool = True, plot_urls: list[str] | None = None, interactive: bool = False) -> str:
        body: list[str] = [
            "<html><head><meta charset='utf-8'>",
            "<style>",
            "body{font-family:Arial,Helvetica,sans-serif;font-size:13px;color:#20242a;background:#fff;padding:16px;}",
            "h1{font-size:20px;margin:0 0 6px 0;} h2{font-size:15px;margin:20px 0 8px 0;border-bottom:1px solid #d8dde4;padding-bottom:3px;}",
            ".summary{background:#f4f6f8;border-left:4px solid #3c78b4;padding:8px 12px;margin:10px 0;}",
            "table.data{border-collapse:collapse;margin:8px 0 16px 0;font-size:12px;}",
            "table.data th{background:#e9eef4;text-align:left;padding:4px 8px;border:1px solid #ccd3dc;}",
            "table.data td{padding:3px 8px;border:1px solid #d8dde4;white-space:nowrap;}",
            ".note{color:#5a6270;font-size:12px;margin:4px 0 10px 0;}",
            ".plot{margin:12px 0;}",
            "</style></head><body>",
            f"<h1>{html.escape(self.title)}</h1>",
        ]
        if self.source_table:
            body.append(f"<div class='note'>Data table: {html.escape(self.source_table)}</div>")
        if self.summary:
            body.append(f"<div class='summary'>{html.escape(self.summary)}</div>")
        for table in self.tables:
            if not table.include_in_report:
                continue
            body.append(f"<h2>{html.escape(table.title)}</h2>")
            if table.notes:
                body.append(f"<div class='note'>{html.escape(table.notes)}</div>")
            body.append(_frame_html(table.frame))
        if include_plots and self.plots:
            visible_index = 0
            plotly_js = False
            for plot in self.plots:
                if not plot.include_in_report:
                    continue
                body.append(f"<h2>{html.escape(plot.title or plot.kind.title())}</h2>")
                url = plot_urls[visible_index] if (plot_urls and visible_index < len(plot_urls)) else None
                visible_index += 1
                if interactive:
                    fragment = _plot_interactive_html(plot, include_js=not plotly_js)
                    if fragment:
                        body.append(f"<div class='plot'>{fragment}</div>")
                        plotly_js = True
                        continue
                if url:
                    body.append(f"<div class='plot'><img src='{html.escape(url)}'></div>")
                    continue
                try:
                    image = _plot_png(plot)
                except Exception as exc:
                    body.append(
                        f"<div class='note'>Plot could not be rendered: {html.escape(str(exc))}</div>"
                    )
                else:
                    if image:
                        body.append(f"<div class='plot'><img src='data:image/png;base64,{image}'></div>")
        if self.notes:
            body.append(f"<h2>Notes</h2><p>{html.escape(self.notes)}</p>")
        body.append("</body></html>")
        return "".join(body)


def _cell_html(value: Any) -> str:
    if value is None or dtypes.is_missing(value):
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return html.escape(str(value))


def _frame_html(frame: pl.DataFrame) -> str:
    if frame is None or frame.height == 0:
        return "<div class='note'>No rows.</div>"
    columns = list(frame.columns)
    header = "".join(f"<th>{html.escape(str(column))}</th>" for column in columns)
    body_rows = []
    for row in frame.iter_rows():
        cells = "".join(f"<td>{_cell_html(value)}</td>" for value in row)
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<table class='data'><thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def figure_png_base64(figure, dpi: int = 110) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _plot_png(spec: PlotSpec) -> str | None:
    if spec.png_cache:
        return spec.png_cache
    from statstudio.plots.registry import build_figure

    figure = build_figure(spec)
    try:
        spec.png_cache = figure_png_base64(figure)
        return spec.png_cache
    finally:
        try:
            import matplotlib.pyplot as plt

            plt.close(figure)
        except Exception:
            pass


def _plot_interactive_html(spec: PlotSpec, include_js: bool = True) -> str | None:
    """Render a plot as an interactive Plotly fragment, or None when unavailable."""
    try:
        import plotly  # noqa: F401
    except Exception:
        return None

    plotly_figure = None
    try:
        from statstudio.plots.plotly_builders import build_plotly_figure

        plotly_figure = build_plotly_figure(spec)
    except Exception:
        plotly_figure = None

    if plotly_figure is None:
        try:
            from plotly import tools as plotly_tools

            from statstudio.plots.registry import build_figure

            figure = build_figure(spec)
            try:
                plotly_figure = plotly_tools.mpl_to_plotly(figure)
            finally:
                try:
                    import matplotlib.pyplot as plt

                    plt.close(figure)
                except Exception:
                    pass
        except Exception:
            return None

    try:
        return plotly_figure.to_html(
            full_html=False,
            include_plotlyjs="inline" if include_js else False,
            config={"responsive": True, "displaylogo": False},
        )
    except Exception:
        return None


def format_pvalue(value: float) -> str:
    if value is None or dtypes.is_missing(value):
        return ""
    if value < 0.0001:
        return "<0.0001"
    return f"{value:.4f}"


def format_number(value: float, digits: int = 4) -> str:
    if value is None or dtypes.is_missing(value):
        return ""
    if abs(value) >= 1e6 or (value != 0 and abs(value) < 1e-4):
        return f"{value:.{digits}e}"
    return f"{value:.{digits}g}"
