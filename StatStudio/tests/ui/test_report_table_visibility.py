from __future__ import annotations

import pandas as pd
from PySide6.QtWidgets import QApplication

from statstudio.stats.results import AnalysisResult
from statstudio.ui.reports.report_view import CopyableTableWidget, ReportView


def _app():
    return QApplication.instance() or QApplication([])


def test_report_view_skips_tables_hidden_from_report():
    _app()
    result = AnalysisResult(title="Visibility")
    result.add_table("Shown", pd.DataFrame({"a": [1, 2]}))
    result.add_table("Hidden", pd.DataFrame({"a": range(2000)}), include_in_report=False)
    view = ReportView(result)
    try:
        assert len(view.findChildren(CopyableTableWidget)) == 1
        assert list(view._table_sections) == [0]
        html = result.to_html(include_plots=False)
        assert "Shown" in html
        assert "Hidden" not in html
    finally:
        view.deleteLater()
