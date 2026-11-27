from __future__ import annotations

from dataclasses import dataclass

from statstudio.core.project import Project
from statstudio.core.runtime import build_namespace, execute_code, sync_tables
from statstudio.core.table import DataTable


@dataclass
class ScriptOutcome:
    output: str
    ok: bool
    tables: list[DataTable]
    selected: DataTable | None = None


def run_script_isolated(project: Project, code: str, table: DataTable | None = None) -> ScriptOutcome:
    """Execute a script against copied tables so the GUI stays responsive."""
    copied = Project(
        name=project.name,
        path=project.path,
        tables=[item.copy() for item in project.tables],
        reports=list(project.reports),
        scripts=dict(project.scripts),
        journal=list(project.journal),
        connections=list(project.connections),
    )
    selected = copied.find_table(table.name) if table is not None else None
    namespace = build_namespace(copied, table=selected)
    output, ok = execute_code(code, namespace, filename="<script>", capture_errors=True)
    if ok:
        sync_tables(copied, namespace, selected)
    live_selected = selected if selected is not None and any(item is selected for item in copied.tables) else None
    return ScriptOutcome(output=output, ok=ok, tables=list(copied.tables), selected=live_selected)
