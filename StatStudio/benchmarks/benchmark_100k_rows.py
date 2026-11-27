from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, TypeVar

import numpy as np
import pandas as pd

try:
    import resource
except ImportError:
    resource = None

from statstudio.io.docx import write_docx
from statstudio.io.export import export_table
from statstudio.io.file_import import read_file
from statstudio.io.table_io import load_table, save_table
from statstudio.stats import descriptive, hypothesis, regression
from statstudio.stats.results import PlotSpec

T = TypeVar("T")
COLUMNS = 12


@dataclass
class Measurement:
    phase: str
    seconds: float
    rss_delta_mb: float
    peak_rss_mb: float


def _configure_environment() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_API", "pyside6")
    os.environ.setdefault("MPLBACKEND", "Agg")


def _current_rss_mb() -> float:
    try:
        with open("/proc/self/statm", encoding="utf-8") as handle:
            pages = int(handle.read().split()[1])
    except (OSError, IndexError, ValueError):
        return 0.0
    return pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)


def _peak_rss_mb() -> float:
    if resource is None:
        return 0.0
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return value / (1024 * 1024)
    return value / 1024


def measure(phase: str, func: Callable[[], T], results: list[Measurement]) -> T:
    gc.collect()
    rss_before = _current_rss_mb()
    start = time.perf_counter()
    value = func()
    seconds = time.perf_counter() - start
    rss_after = _current_rss_mb()
    results.append(
        Measurement(
            phase=phase,
            seconds=seconds,
            rss_delta_mb=rss_after - rss_before,
            peak_rss_mb=_peak_rss_mb(),
        )
    )
    print(f"{phase}: {seconds:.3f}s", flush=True)
    return value


def build_frame(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, rows)
    x2 = rng.normal(5.0, 2.0, rows)
    x3 = rng.normal(-2.0, 1.5, rows)
    response = 5.0 + 0.8 * x1 - 0.4 * x2 + 0.2 * x3 + rng.normal(0.0, 1.2, rows)
    missing_metric = rng.normal(50.0, 10.0, rows)
    missing_metric[rng.choice(rows, size=max(1, rows // 50), replace=False)] = np.nan
    return pd.DataFrame(
        {
            "row_id": np.arange(1, rows + 1),
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "response": response,
            "group": rng.choice(["A", "B", "C", "D"], rows, p=[0.4, 0.3, 0.2, 0.1]),
            "shift": rng.choice(["Day", "Night"], rows),
            "line": rng.choice([f"L{index}" for index in range(1, 6)], rows),
            "event": rng.integers(0, 2, rows),
            "time_to_event": rng.exponential(10.0, rows) + 1.0,
            "date": pd.date_range("2024-01-01", periods=rows, freq="min"),
            "missing_metric": missing_metric,
        }
    )


def _print_results(results: list[Measurement], rows: int) -> None:
    print()
    print(f"Dataset: {rows:,} rows x {COLUMNS} columns")
    print()
    print("| Phase | Seconds | RSS Delta MB | Peak RSS MB |")
    print("| --- | ---: | ---: | ---: |")
    for item in results:
        print(
            f"| {item.phase} | {item.seconds:.3f} | "
            f"{item.rss_delta_mb:.1f} | {item.peak_rss_mb:.1f} |"
        )


def _write_json(path: Path, results: list[Measurement], rows: int, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rows": rows,
        "columns": COLUMNS,
        "seed": seed,
        "results": [asdict(item) for item in results],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    _configure_environment()
    if args.rows < 1:
        raise ValueError("--rows must be positive.")

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if args.keep:
        workdir = Path(args.output_dir)
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir = tempfile.TemporaryDirectory(prefix="statstudio-benchmark-")
        workdir = Path(temp_dir.name)

    results: list[Measurement] = []
    figure = None
    try:
        frame = measure(
            "Generate synthetic frame",
            lambda: build_frame(args.rows, args.seed),
            results,
        )
        csv_path = workdir / "synthetic_100k.csv"
        measure("Write CSV", lambda: frame.to_csv(csv_path, index=False), results)
        table = measure("Import CSV", lambda: read_file(csv_path), results)

        if table.data.shape != (args.rows, COLUMNS):
            raise AssertionError(
                f"Expected {(args.rows, COLUMNS)}, got {table.data.shape}."
            )
        if len(table.analysis_df()) != args.rows:
            raise AssertionError("Analysis frame lost rows before filtering.")

        measure("Display dataframe", lambda: table.display_df(), results)
        measure("Analysis dataframe", lambda: table.analysis_df(), results)

        model = None
        app = None
        if not args.skip_ui:
            from PySide6.QtWidgets import QApplication

            from statstudio.ui.table_model import DataFrameModel

            app = QApplication.instance() or QApplication([])
            app.setApplicationName("StatStudio benchmark")
            model = measure("Build table model", lambda: DataFrameModel(table), results)

        if model is not None:
            def sort_and_refresh() -> None:
                table.sort_by([("response", False)])
                model.refresh()
                if not model._frame["response"].is_monotonic_decreasing:
                    raise AssertionError("Sorted model frame is not descending.")

            measure("Sort + model refresh", sort_and_refresh, results)
            table.sort_by([])
            model.refresh()

            expected_a = int((frame["group"] == "A").sum())

            def filter_and_refresh() -> None:
                table.set_filter('group == "A"')
                model.refresh()
                if len(table.analysis_df()) != expected_a:
                    raise AssertionError("Filtered row count does not match group A.")

            measure("Filter + model refresh", filter_and_refresh, results)
            table.set_filter(None)
            model.refresh()

            excluded = list(table.data.index[:1000])

            def exclude_and_refresh() -> None:
                table.set_excluded(excluded, True)
                model.refresh()
                if len(table.analysis_df()) != args.rows - len(excluded):
                    raise AssertionError("Excluded row count is incorrect.")

            measure("Exclude + model refresh", exclude_and_refresh, results)
            table.clear_exclusions()
            model.refresh()

        def formula_recompute() -> None:
            table.add_column(
                "formula_metric",
                pd.Series(np.zeros(len(table.data)), index=table.data.index),
                formula='col("x1") * 2 + col("x2")',
            )
            table.recompute_formulas()
            if table.formula_errors:
                raise AssertionError(f"Formula errors: {table.formula_errors}")
            expected = table.data["x1"] * 2 + table.data["x2"]
            if not np.allclose(table.data["formula_metric"], expected, equal_nan=True):
                raise AssertionError("Formula results are incorrect.")

        measure("Formula column + recompute", formula_recompute, results)
        table.drop_columns(["formula_metric"])
        if table.data.shape != (args.rows, COLUMNS):
            raise AssertionError("Table shape changed after dropping formula column.")
        if model is not None:
            model.refresh()

        analysis = table.analysis_df()
        desc = measure(
            "Descriptive statistics",
            lambda: descriptive.describe(analysis, ["response", "x1", "x2"], "group"),
            results,
        )
        if not desc.tables:
            raise AssertionError("Descriptive statistics returned no tables.")

        anova = measure(
            "One-way ANOVA",
            lambda: hypothesis.anova_oneway(analysis, "response", "group"),
            results,
        )
        if not anova.tables:
            raise AssertionError("ANOVA returned no tables.")

        regression_result = measure(
            "Linear regression",
            lambda: regression.linear_regression(
                analysis,
                "response",
                ["x1", "x2", "x3", "group"],
            ),
            results,
        )
        metrics = next(
            table.frame for table in regression_result.tables if table.title == "Model Metrics"
        )
        n_value = metrics.loc[metrics["Metric"] == "N", "Value"]
        if n_value.empty or int(n_value.iloc[0]) != args.rows:
            raise AssertionError("Regression did not use all rows.")

        from statstudio.plots.registry import build_figure

        plot_spec = PlotSpec(
            "scatter",
            {"x": "x1", "y": "response", "group": "group"},
            data=table.plot_df(),
        )
        figure = measure("Matplotlib scatter", lambda: build_figure(plot_spec), results)
        if not figure.axes:
            raise AssertionError("Scatter plot has no axes.")

        if not args.skip_exports:
            html_path = workdir / "report.html"

            def render_html() -> int:
                desc.source_table = table.name
                html = desc.to_html(include_plots=True)
                html_path.write_text(html, encoding="utf-8")
                return len(html)

            html_size = measure("Static HTML report", render_html, results)
            if html_size < 1000 or not html_path.exists():
                raise AssertionError("HTML report was not written correctly.")

            docx_path = workdir / "report.docx"

            def render_docx() -> Path:
                blocks = [
                    ("heading", "100k-row benchmark"),
                    ("paragraph", desc.summary),
                    ("table", desc.tables[0].frame.head(500)),
                    ("image", None),
                ]
                return write_docx(
                    docx_path,
                    "100k-row benchmark",
                    blocks,
                    figures=[figure],
                )

            written_docx = measure("DOCX report", render_docx, results)
            if not written_docx.exists() or written_docx.stat().st_size < 1000:
                raise AssertionError("DOCX report was not written correctly.")

            csv_out = workdir / "export.csv"
            measure("CSV export", lambda: export_table(table, csv_out), results)
            if not csv_out.exists() or csv_out.stat().st_size == 0:
                raise AssertionError("CSV export was not written correctly.")

            table_path = workdir / "table.stbl"
            measure("Save .stbl", lambda: save_table(table, table_path), results)
            roundtrip = measure("Load .stbl", lambda: load_table(table_path), results)
            if roundtrip.data.shape != table.data.shape:
                raise AssertionError("Roundtripped table shape differs.")
            if not np.allclose(
                roundtrip.data["response"],
                table.data["response"],
                equal_nan=True,
            ):
                raise AssertionError("Roundtripped response values differ.")

        _print_results(results, args.rows)
        if args.keep:
            print(f"\nArtifacts kept in {workdir}")
        if args.json:
            _write_json(Path(args.json), results, args.rows, args.seed)
            print(f"JSON written to {args.json}")
    finally:
        if figure is not None:
            try:
                import matplotlib.pyplot as plt

                plt.close(figure)
            except Exception:
                pass
        if temp_dir is not None:
            temp_dir.cleanup()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark StatStudio with a deterministic 100,000-row table."
    )
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", type=Path, help="Write timing results as JSON.")
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep generated CSV, reports, and exported table.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark-output",
        help="Directory for artifacts when --keep is used.",
    )
    parser.add_argument("--skip-ui", action="store_true", help="Skip Qt table-model phases.")
    parser.add_argument(
        "--skip-exports",
        action="store_true",
        help="Skip HTML, DOCX, CSV, and .stbl export phases.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        run(parse_args(argv))
    except Exception as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
