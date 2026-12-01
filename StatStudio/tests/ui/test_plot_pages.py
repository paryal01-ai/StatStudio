from __future__ import annotations

from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.stats.results import AnalysisResult, PlotSpec
from statstudio.ui.dialogs.plot_dialog import PlotDialog, PlotEditDialog
from statstudio.ui.main_window import MainWindow


def _app():
    return QApplication.instance() or QApplication([])


def _plot_result(table, kind, params, title):
    result = AnalysisResult(title="Graph", analysis_type="plot", source_table=table.name)
    result.plots.append(PlotSpec(kind, params, title=title, data=table.plot_df()))
    return result


def test_each_plot_gets_its_own_page(sample_table):
    _app()
    window = MainWindow(Project())
    window._add_table(sample_table)
    window._show_plot_result(sample_table, _plot_result(sample_table, "histogram", {"column": "x"}, "Histogram"))
    window._show_plot_result(sample_table, _plot_result(sample_table, "scatter", {"x": "x", "y": "y"}, "Scatter"))
    pages = window._plot_pages_for_table(sample_table)
    assert len(pages) == 2
    assert [len(page.result.plots) for page in pages] == [1, 1]
    assert len(window._plot_records) == 2
    assert pages[0].result.title != pages[1].result.title
    assert [record.kind for record in window.project.reports[-2:]] == ["plot_page", "plot_page"]
    window.close()


def test_plot_page_survives_project_roundtrip(tmp_path, sample_table):
    _app()
    window = MainWindow(Project())
    window._add_table(sample_table)
    window._show_plot_result(sample_table, _plot_result(sample_table, "histogram", {"column": "x"}, "Histogram"))
    path = window.project.save(tmp_path / "plots.sst")
    window.close()

    loaded = Project.load(path)
    reopened = MainWindow(loaded)
    table = reopened.project.find_table(sample_table.name)
    assert table is not None
    pages = reopened._plot_pages_for_table(table)
    assert len(pages) == 1
    assert len(pages[0].result.plots) == 1
    reopened._show_plot_result(table, _plot_result(table, "scatter", {"x": "x", "y": "y"}, "Scatter"))
    pages = reopened._plot_pages_for_table(table)
    assert len(pages) == 2
    assert len(pages[-1].result.plots) == 1
    reopened.close()


def test_collapsed_plot_is_omitted_and_report_updates(sample_table):
    _app()
    window = MainWindow(Project())
    window._add_table(sample_table)
    window._show_plot_result(sample_table, _plot_result(sample_table, "histogram", {"column": "x"}, "Histogram"))
    page = window._plot_pages_for_table(sample_table)[-1]
    record = window._plot_records[page]
    assert record.html == ""
    page._plot_views[0]["toggle"].click()
    assert not page.result.plots[0].include_in_report
    assert "Histogram" not in window._report_html(record)
    page._plot_views[0]["toggle"].click()
    assert page.result.plots[0].include_in_report
    assert "Histogram" in window._report_html(record)
    window.close()


def test_collapsed_plot_survives_project_roundtrip(tmp_path, sample_table):
    _app()
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        window._show_plot_result(
            sample_table, _plot_result(sample_table, "histogram", {"column": "x"}, "Histogram")
        )
        page = window._plot_pages_for_table(sample_table)[-1]
        page._plot_views[0]["toggle"].click()
        assert not page.result.plots[0].include_in_report
        path = window.project.save(tmp_path / "collapsed.sst")
    finally:
        window.close()

    reopened = MainWindow(Project.load(path))
    try:
        table = reopened.project.find_table(sample_table.name)
        page = reopened._plot_pages_for_table(table)[-1]
        assert not page.result.plots[0].include_in_report
        assert page._plot_views[0]["toggle"].text() == "+"
    finally:
        reopened.close()


def test_multi_plot_page_renders_incrementally(sample_table):
    _app()
    result = _plot_result(sample_table, "histogram", {"column": "x"}, "Histogram")
    result.plots.append(PlotSpec("scatter", {"x": "x", "y": "y"}, title="Scatter", data=sample_table.plot_df()))
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        window._show_plot_result(sample_table, result)
        page = window._plot_pages_for_table(sample_table)[-1]
        assert page.defer_plots
        assert all(entry["figure"] is None for entry in page._plot_views)
        for _ in range(20):
            _app().processEvents()
            if not page._render_queue:
                break
        assert not page._render_queue
        assert all(entry["figure"] is not None for entry in page._plot_views)
    finally:
        window.close()


def test_plot_page_html_is_generated_lazily(monkeypatch, sample_table):
    _app()
    calls: list[int] = []
    original = AnalysisResult.to_html

    def spy(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AnalysisResult, "to_html", spy)
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        window._show_plot_result(
            sample_table, _plot_result(sample_table, "histogram", {"column": "x"}, "Histogram")
        )
        assert calls == []
        record = window.project.reports[-1]
        html = window._report_html(record)
        assert calls
        assert "Histogram" in html
    finally:
        window.close()


def test_report_composer_resolves_live_plot_pages(sample_table):
    from statstudio.ui.dialogs.report_composer import ReportComposerDialog

    _app()
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        window._show_plot_result(
            sample_table, _plot_result(sample_table, "histogram", {"column": "x"}, "Histogram")
        )
        dialog = ReportComposerDialog(window.project, html_resolver=window._report_html)
        try:
            assert dialog.title_edit.text() == "StatStudio Report"
            assert "Histogram" in dialog.build_html()
        finally:
            dialog.deleteLater()
    finally:
        window.close()


def test_report_composer_materializes_unopened_plot_pages(tmp_path, sample_table):
    from statstudio.ui.dialogs.report_composer import ReportComposerDialog

    _app()
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        window._show_plot_result(
            sample_table, _plot_result(sample_table, "histogram", {"column": "x"}, "Histogram")
        )
        path = window.project.save(tmp_path / "plots.sst")
    finally:
        window.close()

    reopened = MainWindow(Project.load(path))
    try:
        assert not reopened._plot_pages_for_table(sample_table)
        dialog = ReportComposerDialog(reopened.project, html_resolver=reopened._report_html)
        try:
            assert "Histogram" in dialog.build_html()
        finally:
            dialog.deleteLater()
    finally:
        reopened.close()


def test_copy_plot_sets_clipboard_image(sample_table, monkeypatch):
    _app()
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        window._show_plot_result(sample_table, _plot_result(sample_table, "histogram", {"column": "x"}, "Histogram"))
        page = window._plot_pages_for_table(sample_table)[-1]
        monkeypatch.setattr(
            "statstudio.ui.reports.report_view.QMessageBox.critical",
            staticmethod(lambda *args, **kwargs: None),
        )
        page.copy_plot_figure(page._plot_views[0]["figure"])
        assert not QApplication.clipboard().pixmap().isNull()
    finally:
        window.close()


def test_histogram_bins_and_distribution_fit(sample_table):
    _app()
    dialog = PlotDialog(sample_table, default_kind="histogram")
    dialog.x_zone.set_column("x")
    plot = dialog.compute().plots[0]
    dialog.deleteLater()
    edit = PlotEditDialog(plot)
    edit.bins_spin.setValue(9)
    edit.distribution_combo.setCurrentText("Normal")
    edit.accept()
    _title, params = edit.result
    assert params["bins"] == 9
    assert params["distribution"] == "norm"
    assert len(params["fit_args"]) == 2
    edit.deleteLater()


def test_formula_palette_inserts_template(sample_table):
    _app()
    from statstudio.ui.dialogs.table_dialogs import FormulaDialog

    dialog = FormulaDialog(sample_table)
    dialog.search_edit.setText("zscore")
    item = None
    for index in range(dialog.function_tree.topLevelItemCount()):
        category = dialog.function_tree.topLevelItem(index)
        for child_index in range(category.childCount()):
            child = category.child(child_index)
            if child.text(0) == "zscore" and not child.isHidden():
                item = child
                break
    assert item is not None
    dialog.function_tree.setCurrentItem(item)
    dialog._insert_selected()
    assert "zscore" in dialog.expression_edit.toPlainText()
    dialog.deleteLater()

def test_deferred_same_kind_plots_do_not_compare_dataframes(sample_table):
    _app()
    result = AnalysisResult(title="Graph", analysis_type="plot", source_table=sample_table.name)
    data = sample_table.plot_df()
    result.plots.append(PlotSpec("histogram", {"column": "x"}, title="Same", data=data))
    result.plots.append(PlotSpec("histogram", {"column": "x"}, title="Same", data=data.iloc[:30]))
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        window._show_plot_result(sample_table, result)
        page = window._plot_pages_for_table(sample_table)[-1]
        assert page.defer_plots
        for _ in range(40):
            _app().processEvents()
            if not page._render_queue:
                break
        assert not page._render_queue
        assert all(entry["figure"] is not None for entry in page._plot_views)
    finally:
        window.close()


def test_plot_can_be_resized_with_handle(sample_table):
    _app()
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        result = _plot_result(sample_table, "histogram", {"column": "x"}, "Histogram")
        window._show_plot_result(sample_table, result)
        page = window._plot_pages_for_table(sample_table)[-1]
        for _ in range(30):
            _app().processEvents()
            if not page._render_queue:
                break
        entry = page._plot_views[0]
        handle = entry["resize_handle"]
        canvas = entry["canvas"]
        assert handle is not None
        assert canvas is not None
        handle.apply_height(500)
        assert canvas.minimumHeight() == 500
        assert canvas.maximumHeight() == 500
        page._render_plot_body(entry)
        assert entry["canvas"].maximumHeight() == 500
    finally:
        window.close()
