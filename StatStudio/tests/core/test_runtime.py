from __future__ import annotations

import pandas as pd

from statstudio.core.project import Project
from statstudio.core.runtime import AutomationSession, build_namespace, execute_code
from statstudio.core.table import DataTable


def _session() -> AutomationSession:
    project = Project(name="Automation")
    project.add_table(DataTable(pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [3.0, 2.0, 1.0]}), "T"))
    return AutomationSession(project)


def test_headless_namespace_and_execution():
    session = _session()
    namespace = build_namespace(session.project)
    output, ok = execute_code("print(len(_tables['T']))", namespace)
    assert ok
    assert output == "3"
    assert namespace["sdk"].datasets() == ["T"]


def test_automation_apply_analyze_plot_and_journal():
    session = _session()
    handle = session.table("T")
    handle.filter('col("x") > 1')
    assert session.project.get_table("T").row_filter == 'col("x") > 1'
    assert session.project.journal[-1].operation == "filter"
    result = handle.analyze("descriptive", {"columns": ["x"], "by": None}, "Summary")
    assert result.analysis_type == "descriptive"
    figure = handle.plot("histogram", {"column": "x"}, "Histogram")
    assert figure.axes
    assert session.project.journal[-1].kind == "analysis"


def test_automation_recording_can_be_disabled():
    session = _session()
    session.recording = False
    session.table("T").add_column("z", "numeric", 0)
    assert session.project.journal == []
