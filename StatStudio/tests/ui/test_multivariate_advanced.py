from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication

from statstudio.core.project import Project
from statstudio.stats import multivariate
from statstudio.ui.command_catalog import build_catalog
from statstudio.ui.dialogs.stats_dialogs import (
    CanonicalCorrelationDialog,
    DiscriminantAnalysisDialog,
    FactorAnalysisDialog,
    HierarchicalClusteringDialog,
    KMeansDialog,
    MANOVADialog,
    MultivariateDialog,
    PCADialog,
)
from statstudio.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def _visible(dialog: MultivariateDialog, name: str) -> bool:
    return dialog._form.isRowVisible(getattr(dialog, name))


def test_multivariate_dialog_shows_relevant_inputs(app, sample_table):
    dialog = MultivariateDialog(sample_table)
    try:
        for name in ("columns", "components_spin", "standardize_check"):
            assert _visible(dialog, name)
        for name in ("factors_spin", "clusters_spin", "linkage_combo", "class_combo"):
            assert not _visible(dialog, name)

        dialog.type_combo.setCurrentText("K-Means")
        assert _visible(dialog, "clusters_spin")
        assert not _visible(dialog, "components_spin")

        dialog.type_combo.setCurrentText("Hierarchical Clustering")
        assert _visible(dialog, "linkage_combo")
        assert not _visible(dialog, "standardize_check")

        dialog.type_combo.setCurrentText("Discriminant Analysis")
        for name in ("class_combo", "discriminant_method_combo", "cv_check"):
            assert _visible(dialog, name)

        dialog.type_combo.setCurrentText("MANOVA")
        assert _visible(dialog, "class_combo")
        assert not _visible(dialog, "discriminant_method_combo")

        dialog.type_combo.setCurrentText("Canonical Correlation")
        assert _visible(dialog, "second_columns")
        assert not _visible(dialog, "class_combo")
    finally:
        dialog.deleteLater()


def test_multivariate_submenu_dialogs_and_catalog(app):
    window = MainWindow(Project())
    try:
        analyze = next(action for action in window.menuBar().actions() if action.text().replace("&", "") == "Analyze")
        modeling = next(action for action in analyze.menu().actions() if action.text() == "Regression && Multivariate")
        multivariate_menu = next(action for action in modeling.menu().actions() if action.text() == "Multivariate")
        labels = [action.text() for action in multivariate_menu.menu().actions() if not action.isSeparator()]
        assert labels == [
            "PCA...",
            "K-Means Clustering...",
            "Hierarchical Clustering...",
            "Discriminant Analysis...",
            "Factor Analysis...",
            "MANOVA...",
            "Canonical Correlation...",
        ]
        expected = {
            "pca": PCADialog,
            "kmeans": KMeansDialog,
            "hierarchical_clustering": HierarchicalClusteringDialog,
            "discriminant": DiscriminantAnalysisDialog,
            "factor_analysis": FactorAnalysisDialog,
            "manova": MANOVADialog,
            "canonical_correlation": CanonicalCorrelationDialog,
        }
        for kind, dialog_class in expected.items():
            assert window._dialog_for_analysis(kind) is dialog_class
        assert window._dialog_for_analysis("multivariate") is MultivariateDialog
        catalog = build_catalog(window.menuBar())
        for command_id in (
            "analyze.multivariate-pca",
            "analyze.multivariate-kmeans",
            "analyze.multivariate-hierarchical",
            "analyze.multivariate-discriminant",
            "analyze.multivariate-factor",
            "analyze.multivariate-manova",
            "analyze.multivariate-canonical",
        ):
            assert command_id in catalog, command_id
    finally:
        window.close()


def test_fixed_multivariate_dialogs_lock_model(app, sample_table):
    for dialog_class, kind in [
        (PCADialog, "PCA"),
        (KMeansDialog, "K-Means"),
        (HierarchicalClusteringDialog, "Hierarchical Clustering"),
        (DiscriminantAnalysisDialog, "Discriminant Analysis"),
        (FactorAnalysisDialog, "Factor Analysis"),
        (MANOVADialog, "MANOVA"),
        (CanonicalCorrelationDialog, "Canonical Correlation"),
    ]:
        dialog = dialog_class(sample_table)
        try:
            assert dialog.windowTitle()
            assert dialog.type_combo.currentText() == kind
            assert not dialog.type_combo.isEnabled()
            assert not dialog._form.isRowVisible(dialog.type_combo)
            assert dialog._request()["kind"] == kind
        finally:
            dialog.deleteLater()


def test_pca_report_keeps_scree_biplot_and_loadings_heatmap(app, sample_table):
    window = MainWindow(Project())
    try:
        window._add_table(sample_table)
        result = multivariate.pca(sample_table.data, ["x", "y", "z"], 2)
        window.show_result(result)
        assert {"scree", "pca_biplot", "correlation_heatmap"} <= {plot.kind for plot in result.plots}
        assert result.deferred_plots == []
    finally:
        window.close()


def test_pca_with_one_component_omits_empty_biplot(app, sample_table):
    result = multivariate.pca(sample_table.data, ["x", "y", "z"], 1)
    kinds = {plot.kind for plot in result.plots}
    assert "scree" in kinds
    assert "pca_biplot" not in kinds
