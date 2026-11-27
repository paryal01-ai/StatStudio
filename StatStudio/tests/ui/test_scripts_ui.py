from __future__ import annotations

from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.stats import descriptive
from statstudio.ui.dialogs.script_dialogs import TableScriptsDialog
from statstudio.ui.main_window import MainWindow


def _app():
    return QApplication.instance() or QApplication([])


def test_show_result_records_code_and_table_script(sample_table):
    _app()
    project = Project(tables=[sample_table])
    window = MainWindow(project)
    result = descriptive.describe(sample_table.data, ["x", "y"])
    result.source_table = sample_table.name
    window.show_result(result)
    assert project.reports[-1].code.startswith("result = stats.descriptive")
    assert len(sample_table.scripts) == 1
    assert len(project.journal) == 1
    assert project.journal[0].kind == "analysis"
    window.close()


def test_table_scripts_dialog_constructs(sample_table):
    _app()
    from statstudio.core.table import TableScript

    sample_table.scripts.append(TableScript(name="Summary", code="result = 1"))
    project = Project(tables=[sample_table])
    window = MainWindow(project)
    dialog = TableScriptsDialog(sample_table, project, window.console)
    assert dialog.list.count() == 1
    assert "result = 1" in dialog.preview.toPlainText()
    dialog.deleteLater()
    window.close()


def test_scripts_panel_run_exposes_project_tables(sample_table):
    _app()
    project = Project(tables=[sample_table])
    window = MainWindow(project)
    window.scripts_panel.editor.setPlainText(
        "_tables = globals().get('_tables', {})\n"
        "assert 'Sample' in _tables\n"
        "print('script ran with project table')\n"
    )

    window.scripts_panel._run()
    import time

    for _ in range(500):
        if window.scripts_panel._job is None:
            break
        _app().processEvents()
        time.sleep(0.01)

    output = window.console.output.toPlainText()
    assert "script ran with project table" in output
    assert "Traceback" not in output
    assert "_tables" not in window.console.namespace
    window.close()


def test_data_prep_records_journal(sample_table):
    _app()
    project = Project()
    window = MainWindow(project)
    window._add_table(sample_table, operation="sample", journal_params={"sample": "Sample"})
    assert project.journal
    assert project.journal[0].operation == "sample"
    assert sample_table.scripts
    window.close()
