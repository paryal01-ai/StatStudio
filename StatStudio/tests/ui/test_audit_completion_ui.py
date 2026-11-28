from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
import pytest
from PySide6.QtWidgets import QApplication

from statstudio.core.table import DataTable
from statstudio.stats import doe
from statstudio.ui.dialogs.extended_dialogs import PostHocDialog, PredictiveDialog
from statstudio.ui.dialogs.stats_dialogs import DOEAnalysisDialog, QualityDialog, RegressionDialog, SurvivalDialog
from statstudio.ui.main_window import MainWindow
from statstudio.core.project import Project
from statstudio.ui.reports.report_view import _html_word_blocks


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture()
def table():
    return DataTable(
        pd.DataFrame(
            {
                "x": [1, 2, 3, 4, 5, 6],
                "y": [2, 3, 4, 5, 6, 7],
                "upper": [3, 4, 5, 6, 7, 8],
                "group": ["a", "a", "b", "b", "c", "c"],
            }
        ),
        "T",
    )


def test_dialog_parameter_restoration(app, table):
    posthoc = PostHocDialog(table)
    posthoc.apply_params({"response": "x", "factor": "group", "method": "dunnett", "control": "b"})
    assert posthoc.control_combo.currentData() == "b"

    regression = RegressionDialog(table)
    regression.apply_kind("polynomial_regression")
    regression.apply_params({"response": "y", "predictor": "x", "degree": 3})
    assert regression.predictors.checked_items() == ["x"]
    assert regression.degree_spin.value() == 3

    survival = SurvivalDialog(table)
    survival.apply_params({"lower": "x", "upper": "upper", "distribution": "weibull"})
    assert survival.time_combo.currentData() == "x"
    assert survival.upper_combo.currentData() == "upper"

    predictive = PredictiveDialog(table)
    predictive.apply_kind("cart")
    predictive.apply_params({"response": "y", "predictors": ["x"], "min_leaf": 4})
    assert predictive.leaf_spin.value() == 4


def test_quality_pareto_offers_categorical_columns_and_doe_diagnostics_compute(app, table):
    quality = QualityDialog(table)
    quality.apply_kind("pareto")
    choices = {quality.column_combo.itemData(index) for index in range(quality.column_combo.count())}
    assert "group" in choices

    design = doe.full_factorial([doe.Factor("A", 0, 1)], randomize=False)
    design.data["y"] = [1.0, 2.0]
    dialog = DOEAnalysisDialog(design)
    dialog.apply_kind("doe_diagnostics")
    assert dialog.compute().analysis_type == "doe_diagnostics"


def test_saved_report_word_blocks_include_tables_and_narrative(app):
    blocks = _html_word_blocks(
        "<p>Summary</p><table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table><p>End</p>"
    )
    assert ("paragraph", "Summary") in blocks
    assert ("paragraph", "End") in blocks
    tables = [payload for kind, payload in blocks if kind == "table"]
    assert tables and tables[0].to_dict(orient="records") == [{"A": "1", "B": "2"}]


def test_table_hash_tracks_missing_value_declarations(app):
    window = MainWindow(Project())
    table = DataTable(pd.DataFrame({"x": ["1", "NA"]}), "Hash")
    first = window._table_hash(table)
    table.set_missing_values("x", ["NA"])
    window._hash_cache.clear()
    second = window._table_hash(table)
    assert first != second
    window.close()
