from __future__ import annotations

import contextlib
import io
import traceback
from pathlib import Path

import numpy as np
import polars as pl

from statstudio import stats
from statstudio.core import transform
from statstudio.core.joins import append_tables, merge_tables
from statstudio.core.project import JournalEntry, Project, ReportRecord
from statstudio.core.table import DataTable, add_rows, restore_table
from statstudio.core import scripting
from statstudio.io.file_import import CSVOptions, parse_clipboard_frame, read_file
from statstudio.io.sample_data import load_sample
from statstudio.io.odbc import OdbcProfile, import_query
from statstudio.io.table_io import load_table, save_table
from statstudio.stats.results import AnalysisResult, PlotSpec


class HeadlessSDK:
    """Qt-free scripting facade used by the CLI and headless runner."""

    def __init__(self, project: Project, history: list[str] | None = None) -> None:
        self.project = project
        self.history = history if history is not None else []
        self._tables: dict[str, DataTable] | None = None

    def datasets(self) -> list[str]:
        return [table.name for table in self.project.tables]

    def dataset(self, name: str) -> DataTable:
        if self._tables is not None and name in self._tables:
            return self._tables[name]
        return self.project.get_table(name)

    def analyses(self) -> list[str]:
        return [report.title for report in self.project.reports]

    def reports(self) -> list[str]:
        return self.analyses()

    def journal(self) -> list[str]:
        return [entry.title for entry in self.project.journal]

    def show(self, result: AnalysisResult) -> AnalysisResult:
        """Validate an analysis result for API compatibility in headless runs."""
        if not isinstance(result, AnalysisResult):
            raise TypeError("sdk.show expects an AnalysisResult returned by an analysis.")
        return result

    def run(self, code: str) -> str:
        namespace = build_namespace(self.project, history=self.history, sdk=self)
        try:
            output, ok = execute_code(code, namespace, capture_errors=True)
            if ok:
                sync_tables(self.project, namespace)
            return output
        finally:
            self._tables = None

    def new_dataset(self, name: str = "Dataset") -> DataTable:
        table = DataTable(pl.DataFrame({"Column 1": []}), name)
        table = self.project.add_table(table)
        if self._tables is not None:
            self._tables[table.name] = table
        return table


def build_namespace(
    project: Project,
    *,
    table: DataTable | None = None,
    history: list[str] | None = None,
    sdk: HeadlessSDK | None = None,
) -> dict[str, object]:
    sdk = sdk or HeadlessSDK(project, history=history)
    namespace: dict[str, object] = {
        "project": project,
        "tables": lambda: project.tables,
        "stats": stats,
        "plots": __import__("statstudio.plots", fromlist=["build_figure", "save_figure"]),
        "pl": pl,
        "np": np,
        "sdk": sdk,
        "transform": transform,
        "merge_tables": merge_tables,
        "append_tables": append_tables,
        "read_file": read_file,
        "parse_clipboard_frame": parse_clipboard_frame,
        "OdbcProfile": OdbcProfile,
        "import_query": import_query,
        "CSVOptions": CSVOptions,
        "load_sample": load_sample,
        "load_table": load_table,
        "save_table": save_table,
        "DataTable": DataTable,
        "PlotSpec": PlotSpec,
        "add_rows": add_rows,
        "_tables": {item.name: item.copy() for item in project.tables},
        "_initial_tables": {item.name for item in project.tables},
    }
    if isinstance(sdk, HeadlessSDK):
        sdk._tables = namespace["_tables"]
    if table is not None:
        namespace["table"] = table
        namespace["_tables"][table.name] = table
    return namespace


def execute_code(
    code: str,
    namespace: dict[str, object],
    *,
    filename: str = "<script>",
    capture_errors: bool = False,
) -> tuple[str, bool]:
    code = code.strip()
    if not code:
        return "", True
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            try:
                result = eval(compile(code, filename, "eval"), namespace)
            except SyntaxError:
                exec(compile(code, filename, "exec"), namespace)
                result = None
            if result is not None:
                print(repr(result))
    except Exception:
        if not capture_errors:
            raise
        buffer.write(traceback.format_exc())
        return buffer.getvalue().rstrip(), False
    return buffer.getvalue().rstrip(), True


def sync_tables(project: Project, namespace: dict[str, object], original_table: DataTable | None = None) -> None:
    """Reconcile script-mutated tables with the live project."""
    tables = namespace.get("_tables")
    if isinstance(tables, dict):
        desired: set[str] = set()
        for name, candidate in tables.items():
            if not isinstance(candidate, DataTable):
                continue
            desired.add(str(name))
            desired.add(str(candidate.name))
            existing = project.find_table(name)
            if existing is None:
                candidate.name = str(name)
                project.add_table(candidate)
            elif existing is not candidate:
                restore_table(existing, candidate)
        for existing in list(project.tables):
            initial = namespace.get("_initial_tables")
            if isinstance(initial, (set, frozenset)) and existing.name not in initial:
                continue
            if existing.name not in desired:
                project.remove_table(existing)
    if original_table is not None:
        outcome = namespace.get("table")
        if isinstance(outcome, DataTable) and outcome is not original_table:
            restore_table(original_table, outcome)


def run_script_file(
    project: Project,
    path: str | Path,
    *,
    table: DataTable | None = None,
) -> tuple[str, bool]:
    path = Path(path)
    namespace = build_namespace(project, table=table)
    namespace["__file__"] = str(path)
    output, ok = execute_code(path.read_text(encoding="utf-8"), namespace, filename=str(path), capture_errors=True)
    if ok:
        sync_tables(project, namespace, table)
    return output, ok

class TableHandle:
    """Small automation handle for one project table."""

    def __init__(self, session: "AutomationSession", name: str) -> None:
        self.session = session
        self.name = name

    @property
    def table(self) -> DataTable:
        return self.session.project.get_table(self.name)

    @property
    def data(self):
        return self.table.data

    def filter(self, expression: str) -> "TableHandle":
        return self.session.apply("filter", {"expression": expression}, [self.name])

    def clear_filter(self) -> "TableHandle":
        return self.session.apply("clear_filter", {}, [self.name])

    def add_formula(self, name: str, formula: str) -> "TableHandle":
        return self.session.apply("formula", {"name": name, "formula": formula}, [self.name])

    def add_column(self, name: str, data_type: str = "numeric", default=0) -> "TableHandle":
        return self.session.apply("add_column", {"name": name, "data_type": data_type, "default": default}, [self.name])

    def sort(self, spec: list[tuple[str, bool]]) -> "TableHandle":
        return self.session.apply("sort", {"spec": spec}, [self.name])

    def subset_rows(self, rows: list, name: str | None = None) -> "TableHandle":
        target = name or f"{self.name} Subset"
        return self.session.apply("subset_rows", {"rows": list(rows)}, [self.name], target)

    def rename_column(self, old: str, new: str) -> "TableHandle":
        return self.session.apply("rename_column", {"old": old, "new": new}, [self.name])

    def save(self, path) -> Path:
        return self.session.table_io_save(self.name, path)

    def analyze(self, analysis_type: str, params: dict, title: str = "") -> AnalysisResult:
        return self.session.analyze(self.name, analysis_type, params, title)

    def plot(self, kind: str, params: dict, title: str = ""):
        return self.session.plot(self.name, kind, params, title)


class AutomationSession:
    """Qt-free automation and macro-recording surface."""

    def __init__(self, project: Project | None = None) -> None:
        self.project = project or Project()
        self.recording = True
        self._history: list[str] = []

    @classmethod
    def open(cls, path) -> "AutomationSession":
        return cls(Project.load(path))

    def save(self, path=None) -> Path:
        target = path or self.project.path
        if target is None:
            raise ValueError("Provide a path to save this project; it has not been saved before.")
        return self.project.save(target)

    def table(self, name: str) -> TableHandle:
        self.project.get_table(name)
        return TableHandle(self, name)

    def table_io_save(self, name: str, path) -> Path:
        from statstudio.io.table_io import save_table

        return save_table(self.project.get_table(name), path)

    def new_table(self, name: str = "Dataset") -> TableHandle:
        table = self.project.add_table(DataTable(pl.DataFrame(), name))
        return TableHandle(self, table.name)

    def apply(
        self,
        operation: str,
        params: dict,
        sources: list[str] | None = None,
        result_table: str = "",
        title: str = "",
    ) -> TableHandle:
        sources = list(sources or [])
        target_name = result_table or (sources[0] if sources else "")
        if not target_name:
            raise ValueError("An operation target table is required.")
        if operation in scripting.CREATION_OPERATIONS and self.project.find_table(target_name) is not None:
            raise ValueError(f"A table named {target_name!r} already exists.")
        namespace = build_namespace(self.project)
        code = scripting.operation_code(operation, params, sources, target_name)
        output, ok = execute_code(code, namespace, filename=f"<automation:{operation}>", capture_errors=True)
        if not ok:
            raise RuntimeError(output or f"Operation failed: {operation}")
        sync_tables(self.project, namespace)
        if self.recording:
            self.project.add_journal(
                JournalEntry(
                    kind="data_prep",
                    operation=operation,
                    title=title or f"{operation} {target_name}",
                    source_tables=sources,
                    result_table=target_name,
                    params=dict(params or {}),
                    code=code,
                )
            )
        return TableHandle(self, target_name)

    def analyze(self, table_name: str, analysis_type: str, params: dict, title: str = "") -> AnalysisResult:
        result = AnalysisResult(title=title or analysis_type, analysis_type=analysis_type, source_table=table_name, params=dict(params or {}))
        code = scripting.analysis_code(result, f"_tables[{scripting.literal(table_name)}]")
        namespace = build_namespace(self.project)
        output, ok = execute_code(code, namespace, filename=f"<automation:{analysis_type}>", capture_errors=True)
        if not ok or not isinstance(namespace.get("result"), AnalysisResult):
            raise RuntimeError(output or f"Analysis failed: {analysis_type}")
        analysis = namespace["result"]
        if not analysis.source_table:
            analysis.source_table = table_name
        if self.recording:
            self.project.add_report(
                ReportRecord(
                    title=analysis.title,
                    html=analysis.to_html(include_plots=True),
                    kind=analysis.analysis_type,
                    source_table=table_name,
                    params=dict(analysis.params),
                    code=scripting.analysis_code(analysis, "table"),
                )
            )
            self.project.add_journal(
                JournalEntry(
                    kind="analysis",
                    operation=analysis.analysis_type,
                    title=analysis.title,
                    source_tables=[table_name],
                    params=dict(analysis.params),
                    code=code,
                )
            )
        return analysis

    def plot(self, table_name: str, kind: str, params: dict, title: str = ""):
        table = self.project.get_table(table_name)
        frame = table.plot_df()
        spec = PlotSpec(kind, dict(params or {}), title=title, data=frame, row_ids=list(range(frame.height)))
        from statstudio.plots.registry import build_figure

        return build_figure(spec)

    def replay_journal(self, *, trust: bool = False) -> None:
        if not trust:
            raise PermissionError(
                "Journal replay can execute arbitrary Python. Pass trust=True only for projects you trust."
            )
        code = scripting.cumulative_script(self.project, str(self.project.path or ""))
        namespace = build_namespace(self.project)
        output, ok = execute_code(code, namespace, filename="<journal-replay>", capture_errors=True)
        if not ok:
            raise RuntimeError(output or "Journal replay failed.")
        sync_tables(self.project, namespace)

