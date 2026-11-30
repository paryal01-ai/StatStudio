import pandas as pd
from PySide6.QtWidgets import QApplication, QDialog
from PySide6.QtCore import QItemSelectionModel, QPoint, Qt
from PySide6.QtTest import QTest

from statstudio.core.project import Project
from statstudio.core.table import DataTable
from statstudio.ui.dialogs.table_dialogs import NewTableDialog
from statstudio.ui.main_window import MainWindow
from statstudio.ui.table_view import DataTableView


def _app():
    return QApplication.instance() or QApplication([])


def test_new_table_defaults():
    _app()
    dialog = NewTableDialog()
    table = dialog.compute()
    assert table.shape == (0, 1)
    assert table.columns == ["Column 1"]


def test_virtual_grid_grows_on_edit():
    _app()
    table = DataTable(pd.DataFrame({"Column 1": pd.Series(dtype=float)}), "T")
    view = DataTableView(table)
    assert view.data_model.setData(view.data_model.index(0, 0), "42")
    assert table.shape == (1, 1)
    assert table.data.iloc[0, 0] == 42.0


def test_header_double_click_opens_properties_and_adds_virtual_column():
    _app()
    table = DataTable(pd.DataFrame({"x": [1, 2]}), "T")
    view = DataTableView(table)
    requested = []
    view.column_properties_requested.connect(requested.append)
    view._header_double_clicked(0)
    assert requested == ["x"]
    view._header_double_clicked(1)
    assert "Column 2" in table.columns
    assert requested[-1] == "Column 2"


def test_table_window_controls_exist():
    _app()
    window = MainWindow(Project())
    table = DataTable(pd.DataFrame({"x": [1, 2]}), "T")
    window._add_table(table)
    document = window._table_documents[table]
    controls = document.window_controls
    assert controls.minimize_button is not None
    assert controls.maximize_button is not None
    assert controls.delete_button is not None
    window.close()


def test_mdi_table_rename_and_minimize_closes_view():
    _app()
    window = MainWindow(Project())
    window.show()
    table = DataTable(pd.DataFrame({"x": [1, 2]}), "T")
    window._add_table(table)
    _app().processEvents()
    sub = window.mdi.subWindowList()[0]
    document = window._table_documents[table]
    document.begin_rename()
    document.title_edit.setText("Renamed")
    document.commit_rename()
    _app().processEvents()
    assert table.name == "Renamed"
    assert sub.windowTitle() == "Renamed"
    document.window_controls.minimize_button.click()
    _app().processEvents()
    assert any(t is table for t in window.project.tables)
    assert window._table_documents.get(table) is None
    window._mark_project_clean()
    window.close()


def test_delete_button_deletes_table_after_confirmation(monkeypatch):
    _app()
    window = MainWindow(Project())
    first = DataTable(pd.DataFrame({"x": [1, 2]}), "First")
    second = DataTable(pd.DataFrame({"y": [3, 4]}), "Second")
    window._add_table(first)
    window._add_table(second)
    _app().processEvents()
    import statstudio.ui.main_window as main_window

    monkeypatch.setattr(
        main_window.QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: main_window.QMessageBox.StandardButton.Yes),
    )
    document = window._table_documents[second]
    document.window_controls.delete_button.click()
    _app().processEvents()
    assert all(t is not second for t in window.project.tables)
    assert window._table_documents.get(second) is None
    window._mark_project_clean()
    window.close()


def test_delete_last_table_is_blocked(monkeypatch):
    _app()
    window = MainWindow(Project())
    table = DataTable(pd.DataFrame({"x": [1, 2]}), "T")
    window._add_table(table)
    _app().processEvents()
    document = window._table_documents[table]

    import statstudio.ui.main_window as main_window

    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *args, **kwargs: None)
    document.window_controls.delete_button.click()
    _app().processEvents()
    assert any(t is table for t in window.project.tables)
    window.close()


def test_maximize_toggle_updates_controls():
    _app()
    window = MainWindow(Project())
    window.show()
    table = DataTable(pd.DataFrame({"x": [1, 2]}), "T")
    window._add_table(table)
    _app().processEvents()
    sub = window.mdi.subWindowList()[0]
    document = window._table_documents[table]
    document.window_controls.maximize_button.click()
    _app().processEvents()
    assert sub.windowState() & Qt.WindowState.WindowMaximized
    assert document.window_controls._maximized is True
    document.window_controls.maximize_button.click()
    _app().processEvents()
    assert not (sub.windowState() & Qt.WindowState.WindowMaximized)
    window._mark_project_clean()
    window.close()


def test_paste_honors_header_checkbox(monkeypatch):
    _app()
    window = MainWindow(Project())
    table = DataTable(pd.DataFrame({"Column 1": pd.Series(dtype=float)}), "T")
    window._add_table(table)

    class HeaderCheck:
        def isChecked(self):
            return True

    class FakePasteDialog:
        def __init__(self, *args, **kwargs):
            self.result = pd.DataFrame({"A": [1, 3], "B": [2, 4]})
            self.header_check = HeaderCheck()

        def exec(self):
            return QDialog.DialogCode.Accepted

    import statstudio.ui.main_window as main_window

    monkeypatch.setattr(main_window, "PasteDialog", FakePasteDialog)
    QApplication.clipboard().setText("A\tB\n1\t2\n3\t4")
    window._paste_into_table(False)
    assert table.shape == (2, 2)
    assert list(table.columns) == ["A", "B"]
    assert table.data["A"].tolist() == [1, 3]
    window.close()


def test_clicking_column_header_selects_column():
    app = _app()
    table = DataTable(pd.DataFrame({"x": [3, 1, 2], "y": [5, 6, 7]}), "T")
    view = DataTableView(table)
    view.resize(400, 200)
    view.show()
    app.processEvents()
    header = view.horizontalHeader()
    position = QPoint(
        header.sectionViewportPosition(1) + header.sectionSize(1) // 2,
        header.height() // 2,
    )
    QTest.mouseClick(
        header.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        position,
    )
    app.processEvents()
    selected = view.selectionModel().selectedIndexes()
    assert {index.column() for index in selected} == {1}
    assert {index.row() for index in selected} == {0, 1, 2}
    assert view.currentIndex().column() == 1
    assert table.sort_spec == []
    view.close()


def test_paste_with_column_names(monkeypatch):
    _app()
    window = MainWindow(Project())
    table = DataTable(pd.DataFrame({"Column 1": pd.Series(dtype=float)}), "T")
    window._add_table(table)

    class FakePasteDialog:
        def __init__(self, *args, **kwargs):
            self.result = pd.DataFrame({"A": [1, 3], "B": [2, 4]})

        def exec(self):
            return QDialog.DialogCode.Accepted

    import statstudio.ui.main_window as main_window

    monkeypatch.setattr(main_window, "PasteDialog", FakePasteDialog)
    QApplication.clipboard().setText("A\tB\n1\t2\n3\t4")
    window._paste_into_table(True)
    assert table.shape == (2, 2)
    assert list(table.columns) == ["A", "B"]
    assert table.data["A"].tolist() == [1, 3]
    window.close()


def test_document_filter_and_formula_bars_are_wired():
    _app()
    table = DataTable(pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]}), "T")
    view = DataTableView(table)
    from statstudio.ui.table_document import TableDocument

    document = TableDocument(table, view)
    filters: list[str] = []
    formulas: list[tuple[str, str]] = []
    document.filter_requested.connect(filters.append)
    document.formula_requested.connect(lambda column, expression: formulas.append((column, expression)))
    document.filter_edit.setText('col("x") > 1')
    document._apply_filter()
    assert filters == ['col("x") > 1']
    table.specs["x"].formula = 'col("y") * 2'
    view.setCurrentIndex(view.model().index(0, 0))
    document._sync_formula_bar()
    assert document.formula_edit.toPlainText() == 'col("y") * 2'
    document.formula_edit.setPlainText('col("y") + 1')
    document._apply_formula()
    assert formulas == [("x", 'col("y") + 1')]


def test_inline_formula_bar_edits_selected_cell_without_formula():
    _app()
    table = DataTable(pd.DataFrame({"x": [1.0, 2.0]}), "T")
    view = DataTableView(table)
    from statstudio.ui.table_document import TableDocument

    document = TableDocument(table, view)
    view.setCurrentIndex(view.model().index(1, 0))
    row_id = view.model().row_ids([1])[0]
    document._sync_formula_bar()
    document.formula_edit.setPlainText("42")
    document._apply_formula()
    assert table.data.at[row_id, "x"] == 42.0


def test_multi_column_sort_dialog_builds_ordered_spec():
    _app()
    table = DataTable(pd.DataFrame({"x": [1, 2], "y": [3, 4]}), "T")
    from statstudio.ui.dialogs.table_dialogs import SortDialog

    dialog = SortDialog(table)
    dialog.rows.cellWidget(0, 0).setCurrentText("x")
    dialog.rows.cellWidget(1, 0).setCurrentText("y")
    dialog.rows.cellWidget(1, 1).setCurrentText("Descending")
    assert dialog.compute() == [("x", True), ("y", False)]


def test_model_apply_sort_supports_multiple_keys():
    _app()
    table = DataTable(pd.DataFrame({"x": [2, 1, 2], "y": [1, 2, 0]}), "T")
    view = DataTableView(table)
    seen = []
    view.sort_changed.connect(lambda old, new: seen.append((old, new)))
    view.model().apply_sort([("x", True), ("y", False)])
    assert table.sort_spec == [("x", True), ("y", False)]
    assert seen[-1][1] == [("x", True), ("y", False)]


def test_table_cell_selection_selects_one_cell_but_keeps_row_id():
    _app()
    table = DataTable(pd.DataFrame({"x": [1, 2], "y": [3, 4]}, index=[10, 11]), "T")
    view = DataTableView(table)
    position = list(view.data_model.frame().index).index(11)
    view.selectionModel().select(
        view.data_model.index(position, 1),
        QItemSelectionModel.SelectionFlag.ClearAndSelect,
    )
    _app().processEvents()
    assert len(view.selectionModel().selectedIndexes()) == 1
    assert view.selected_rows() == [position]
    assert view.selected_row_ids() == [11]


def test_table_matching_rows_replace_selection_and_emit_ids():
    _app()
    frame = pd.DataFrame({"group": ["A", "B", "A", "C"]}, index=[10, 11, 12, 13])
    table = DataTable(frame, "T")
    view = DataTableView(table)
    view.selectionModel().select(
        view.data_model.index(0, 0),
        QItemSelectionModel.SelectionFlag.ClearAndSelect,
    )
    seen: list[list] = []
    view.selection_changed.connect(seen.append)
    view.select_rows_matching("group", "A")
    _app().processEvents()
    expected = [idx for idx in view.data_model.frame().index if view.data_model.frame().at[idx, "group"] == "A"]
    assert view.selected_row_ids() == expected
    assert seen[-1] == expected
    view.select_all_rows()
    _app().processEvents()
    assert view.selected_row_ids() == list(view.data_model.frame().index)


def test_context_menu_selects_rows_matching_clicked_cell(monkeypatch):
    from PySide6.QtWidgets import QMenu

    import statstudio.ui.table_view as table_view_module

    _app()
    frame = pd.DataFrame({"group": ["A", "B", "A"]}, index=[10, 11, 12])
    table = DataTable(frame, "T")
    view = DataTableView(table)
    view.resize(400, 300)
    view.show()
    _app().processEvents()

    class FakeMenu(QMenu):
        def exec(self, *args, **kwargs):
            action = next(a for a in self.actions() if a.text() == "Select Rows Matching This Value")
            action.trigger()

    monkeypatch.setattr(table_view_module, "QMenu", FakeMenu)
    row_position = list(view.data_model.frame().index).index(11)
    position = view.visualRect(view.data_model.index(row_position, 0)).center()
    view._show_context_menu(position)
    _app().processEvents()
    assert view.selected_row_ids() == [11]
    view.close()


def test_create_subset_from_single_table_cell_selection():
    _app()
    window = MainWindow(Project())
    try:
        table = DataTable(pd.DataFrame({"v": [1, 2, 3]}, index=[10, 11, 12]), "T")
        window._add_table(table)
        _app().processEvents()
        view = window.table_views[table]
        window._activate_document(window._table_documents[table])
        position = list(view.data_model.frame().index).index(11)
        view.selectionModel().select(
            view.data_model.index(position, 0),
            QItemSelectionModel.SelectionFlag.ClearAndSelect,
        )
        _app().processEvents()
        assert window._selection_state == ("T", [11])
        window._create_subset_from_selection()
        subset = window.project.find_table("T Subset")
        assert subset is not None
        assert subset.data["v"].tolist() == [2]
    finally:
        window.close()


def test_create_subset_from_matching_table_rows():
    _app()
    window = MainWindow(Project())
    try:
        frame = pd.DataFrame({"group": ["A", "B", "A"], "v": [1, 2, 3]}, index=[10, 11, 12])
        table = DataTable(frame, "T")
        window._add_table(table)
        _app().processEvents()
        view = window.table_views[table]
        window._activate_document(window._table_documents[table])
        view.select_rows_matching("group", "A")
        _app().processEvents()
        expected = [idx for idx in view.data_model.frame().index if view.data_model.frame().at[idx, "group"] == "A"]
        assert window._selection_state == ("T", expected)
        window._create_subset_from_selection()
        subset = window.project.find_table("T Subset")
        assert subset is not None
        assert sorted(subset.data["v"].tolist()) == [1, 3]
    finally:
        window.close()


def test_script_outcome_deletes_selected_table():
    _app()
    from statstudio.ui.script_jobs import run_script_isolated

    project = Project()
    table = DataTable(pd.DataFrame({"x": [1, 2]}), "T")
    project.add_table(table)
    window = MainWindow(project)
    outcome = run_script_isolated(project, '_tables.pop("T", None)', table)
    assert outcome.ok
    assert outcome.selected is None
    window.apply_script_outcome(outcome, selected_table=table)
    assert project.find_table("T") is None


def test_virtual_cell_materialization_is_undoable():
    _app()
    project = Project()
    table = DataTable(pd.DataFrame({"Column 1": pd.Series(dtype=float)}), "T")
    project.add_table(table)
    window = MainWindow(project)
    window._add_table(table)
    view = window.table_views[table]
    assert view.data_model.setData(view.data_model.index(0, 0), "42")
    assert table.shape == (1, 1)
    window.command_stack.undo()
    window.command_stack.undo()
    assert table.shape == (0, 1)
