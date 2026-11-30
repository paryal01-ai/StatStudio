from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QWidget

from statstudio.core.project import Project
from statstudio.feature_help import (
    DEPENDENCIES,
    DependencyStatus,
    HelpCatalogError,
    load_help_catalog,
    parse_catalog,
    render_topic,
    search_topics,
)
from statstudio.ui.dialogs.help_dialog import FeatureHelpDialog
from statstudio.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_help_catalog_is_valid():
    catalog = load_help_catalog()
    assert catalog.version == 2
    assert len(catalog.categories) >= 11
    assert len(catalog.topics) >= 110
    assert len(catalog.by_id) == len(catalog.topics)
    assert all(topic.steps for topic in catalog.topics)
    assert all(topic.prerequisites for topic in catalog.topics)
    assert all(topic.field_notes for topic in catalog.topics)
    assert all(topic.expected for topic in catalog.topics)
    assert all(topic.troubleshooting for topic in catalog.topics)
    assert all(topic.next_steps for topic in catalog.topics)
    assert all(len(topic.steps) >= 6 for topic in catalog.topics)
    assert all(len(step) >= 15 for topic in catalog.topics for step in topic.steps)
    assert all(len(set(topic.steps)) == len(topic.steps) for topic in catalog.topics)
    assert all(topic.example for topic in catalog.topics)
    assert all(topic.see_also for topic in catalog.topics if topic.id not in {"overview"})


def test_help_topics_have_task_oriented_details():
    catalog = load_help_catalog()
    rendered = render_topic(catalog.topic("t-test"), catalog)
    for heading in (
        "Before you begin",
        "Step-by-step instructions",
        "Settings guide",
        "What you should see",
        "If something goes wrong",
        "Next steps",
    ):
        assert heading in rendered
    assert catalog.topic("quick-start") is not None
    assert catalog.topic("choose-analysis") is not None
    assert "Quick Start" in catalog.category_titles


def test_help_library_lists_render_real_markup():
    catalog = load_help_catalog()
    rendered = render_topic(catalog.topic("quick-start"), catalog)
    assert '<ul class="libs">' in rendered
    assert "<li><b>pandas</b>" in rendered
    assert '<span style="color:#657386;">— sample data</span>' in rendered
    assert "&lt;li&gt;" not in rendered


def test_help_context_mappings_resolve_to_topics():
    from statstudio.ui.dialogs.help_topics import _ANALYSIS_TOPICS, _DIALOG_TOPICS

    catalog = load_help_catalog()
    for topic_id in list(_DIALOG_TOPICS.values()) + list(_ANALYSIS_TOPICS.values()):
        if topic_id:
            assert topic_id in catalog.by_id


def test_doe_help_topic_tracks_selected_design_type(app):
    from statstudio.ui.dialogs.doe_dialogs import DOEDesignDialog

    dialog = DOEDesignDialog(design_type="D-Optimal")
    assert dialog.help_topic() == "factorial-designs"
    dialog.type_combo.setCurrentText("Mixture")
    assert dialog.help_topic() == "response-surface-designs"
    dialog.deleteLater()


def test_lazy_dialog_registry_resolves_every_entry():
    import importlib

    from statstudio.ui.dialogs import lazy

    for name, module_name in lazy._MODULES.items():
        module = importlib.import_module(f"statstudio.ui.dialogs.{module_name}")
        assert getattr(module, name, None) is not None, f"{name} missing from {module_name}"


def test_new_dialog_help_topics_match_their_fields():
    catalog = load_help_catalog()
    expected = {
        "repeated-measures-anova": ["Subject", "Within-subject factors"],
        "zero-failure-reliability": ["Test time per unit", "Units tested", "Weibull shape"],
        "factorial-designs": ["Optimal design runs", "Optimality criterion"],
        "response-surface-designs": ["Factorial levels (Mixture)", "Mixture"],
    }
    for topic_id, terms in expected.items():
        rendered = render_topic(catalog.topic(topic_id), catalog)
        for term in terms:
            assert term in rendered, f"{topic_id} help is missing {term!r}"


def test_all_base_dialogs_have_help_topics():
    import importlib
    import inspect

    from statstudio.ui.dialogs.base import BaseDialog
    from statstudio.ui.dialogs.help_topics import _DIALOG_TOPICS

    module_names = [
        "statstudio.ui.dialogs.advanced_dialogs",
        "statstudio.ui.dialogs.bayesian_dialogs",
        "statstudio.ui.dialogs.bayesian_optimization_dialog",
        "statstudio.ui.dialogs.custom_doe_dialog",
        "statstudio.ui.dialogs.doe_dialogs",
        "statstudio.ui.dialogs.extended_dialogs",
        "statstudio.ui.dialogs.plot_dialog",
        "statstudio.ui.dialogs.stats_dialogs",
        "statstudio.ui.dialogs.table_dialogs",
    ]
    for module_name in module_names:
        module = importlib.import_module(module_name)
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if name.startswith("_") or cls is BaseDialog or not issubclass(cls, BaseDialog):
                continue
            if cls.__module__ != module_name:
                continue
            assert name in _DIALOG_TOPICS, f"{module_name}.{name} has no help topic"


def test_help_catalog_rejects_bad_references():
    payload = {
        "version": 1,
        "categories": ["Test"],
        "topics": [
            {
                "id": "a",
                "title": "A",
                "category": "Test",
                "summary": "A topic",
                "see_also": ["missing"],
            }
        ],
    }
    with pytest.raises(HelpCatalogError):
        parse_catalog(payload)
    payload["topics"][0]["see_also"] = []
    payload["version"] = "not-a-version"
    with pytest.raises(HelpCatalogError):
        parse_catalog(payload)


def test_analyze_regression_menu_structure(app):
    window = MainWindow(Project())
    analyze_action = next(action for action in window.menuBar().actions() if action.text() == "&Analyze")
    compare_action = next(action for action in analyze_action.menu().actions() if action.text() == "Compare Means")
    parametric_action = next(action for action in compare_action.menu().actions() if action.text() == "Parametric")
    assert "Fit Y by X..." not in [action.text() for action in parametric_action.menu().actions()]

    modeling_action = next(
        action for action in analyze_action.menu().actions() if action.text() == "Regression && Multivariate"
    )
    linear_action = next(action for action in modeling_action.menu().actions() if action.text() == "Linear Regression")
    assert [action.text() for action in linear_action.menu().actions()] == [
        "Simple...",
        "Multi Linear...",
        "Prediction Profiler...",
        "Multi-Response Optimization...",
    ]
    multivariate_action = next(
        action for action in modeling_action.menu().actions() if action.text() == "Multivariate"
    )
    assert [action.text() for action in multivariate_action.menu().actions()] == [
        "PCA...",
        "K-Means Clustering...",
        "Hierarchical Clustering...",
        "Discriminant Analysis...",
        "Factor Analysis...",
        "MANOVA...",
        "Canonical Correlation...",
    ]
    window.close()


def test_help_examples_category_and_topics():
    catalog = load_help_catalog()
    assert "Examples" in [category.title for category in catalog.categories]
    assert catalog.topic("examples") is not None
    assert catalog.topic("example-titanic") is not None
    assert catalog.topic("example-custom-doe") is not None
    assert search_topics(catalog, "titanic")[0].id == "example-titanic"
    assert search_topics(catalog, "custom doe example")[0].id == "example-custom-doe"


def test_search_covers_methods_and_libraries():
    catalog = load_help_catalog()
    assert search_topics(catalog, "regression")[0].id == "linear-regression"
    assert search_topics(catalog, "simple regression")[0].id == "fit-y-by-x"
    assert search_topics(catalog, "multi linear")[0].id == "regression"
    assert search_topics(catalog, "make a control chart")[0].id == "quality-spc"
    assert search_topics(catalog, "how do I compare two groups")[0].id == "quick-start-compare-groups"
    assert search_topics(catalog, "run a regression")[0].id == "linear-regression"
    assert search_topics(catalog, "start here")[0].id == "quick-start"
    assert catalog.topic("fit-y-by-x").menu_path.endswith("Linear Regression > Simple")
    assert catalog.topic("regression").menu_path.endswith("Linear Regression > Multi Linear")
    assert search_topics(catalog, "Cpk")[0].id == "quality-spc"
    assert search_topics(catalog, "Box-Cox")[0].id == "boxcox-transform"
    assert search_topics(catalog, "Friedman")[0].id == "nonparametric-tests"
    assert search_topics(catalog, "wayland")[0].id == "wayland-launch"
    assert search_topics(catalog, "expected improvement")[0].id == "bayesian-optimization"
    assert any("bayesian" in topic.id for topic in search_topics(catalog, "pymc"))
    assert not search_topics(catalog, "definitely-not-a-statstudio-feature")


def test_plot_labels_are_documented():
    catalog = load_help_catalog()
    text = " ".join(
        " ".join((topic.title, topic.summary, " ".join(topic.keywords), " ".join(topic.capabilities)))
        for topic in catalog.topics
    ).casefold()
    labels = [
        "histogram",
        "density",
        "box plot",
        "violin plot",
        "strip plot",
        "variability chart",
        "dot plot",
        "bar chart",
        "pie chart",
        "scatter plot",
        "bubble plot",
        "3d scatter",
        "line chart",
        "3d line",
        "area chart",
        "correlation heatmap",
        "heatmap",
        "scatterplot matrix",
        "parallel coordinates",
        "contour",
        "surface",
        "mosaic",
        "pareto",
    ]
    for label in labels:
        assert label in text, label


def test_missing_optional_dependency_is_explained():
    catalog = load_help_catalog()
    statuses = {
        key: DependencyStatus(info, True)
        for key, info in DEPENDENCIES.items()
    }
    statuses["pymc"] = DependencyStatus(DEPENDENCIES["pymc"], False)
    topic = catalog.topic("bayesian-models")
    assert topic is not None
    rendered = render_topic(topic, catalog, statuses=statuses)
    assert "not installed" in rendered
    assert "statstudio[bayesian]" in rendered
    assert "bundled Python interpreter" in rendered


def test_help_dialog_search_and_navigation(app):
    dialog = FeatureHelpDialog(topic_id="regression")
    assert dialog.current_topic is not None
    assert dialog.current_topic.id == "regression"
    assert dialog.results.count() == len(load_help_catalog().topics)

    dialog.search.setText("Cpk")
    assert dialog.results.count() >= 1
    assert dialog.current_topic is not None
    assert dialog.current_topic.id == "quality-spc"

    assert dialog.show_topic("wayland-launch")
    assert dialog.current_topic is not None
    assert dialog.current_topic.id == "wayland-launch"
    assert not dialog.search.text()

    assert dialog.show_topic("examples")
    assert dialog.current_topic is not None
    assert dialog.current_topic.id == "examples"
    dialog.quick_button.click()
    assert dialog.current_topic is not None
    assert dialog.current_topic.id == "quick-start"
    dialog.close()


def test_main_window_help_action_has_f1(app):
    window = MainWindow(Project())
    help_menu = None
    for action in window.menuBar().actions():
        if action.text().replace("&", "") == "Help":
            help_menu = action.menu()
            break
    assert help_menu is not None
    actions = {action.text(): action for action in help_menu.actions()}
    assert "StatStudio Help..." in actions
    assert actions["StatStudio Help..."].shortcut().toString() == "F1"
    assert "Examples..." not in actions
    assert "Quick Start" not in actions
    assert "Formula Help" not in actions
    window.close()


def test_main_help_is_modeless_reusable_and_minimizable(app):
    window = MainWindow(Project())
    try:
        window._statstudio_help("t-test")
        first = window._help_dialog
        assert first is not None
        assert first.current_topic is not None
        assert first.current_topic.id == "t-test"
        assert first.isVisible()
        assert not first.isModal()
        assert first.parentWidget() is None
        assert first.windowFlags() & Qt.WindowType.Window
        assert first.windowFlags() & Qt.WindowType.WindowMinimizeButtonHint
        assert first.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint
        app.processEvents()
        assert first.windowHandle() is not None
        assert first.windowHandle().transientParent() is None
        assert first.minimize_button.text() == "Minimize"

        window._statstudio_help("anova")
        assert window._help_dialog is first
        assert first.current_topic is not None
        assert first.current_topic.id == "anova"

        first.minimize_button.click()
        assert first.isMinimized()
        window._statstudio_help()
        assert not first.isMinimized()

        first.close()
        app.processEvents()
        assert window._help_dialog is None
    finally:
        window.close()


def test_about_includes_author_and_license(app, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    captured: dict[str, str] = {}

    def capture_about(_parent, title, text):
        captured["title"] = title
        captured["text"] = text

    monkeypatch.setattr(QMessageBox, "about", staticmethod(capture_about))
    window = MainWindow(Project())
    window._about()
    assert captured["title"] == "About StatStudio"
    assert "P Aryal" in captured["text"]
    assert "GNU General Public License v3.0 or later" in captured["text"]
    assert "GPL-3.0-or-later" in captured["text"]
    assert "Copyright (C) 2026 P Aryal" in captured["text"]
    window.close()


def test_base_dialog_help_button_and_shortcut(app, monkeypatch):
    from statstudio.ui.dialogs import help_topics
    from statstudio.ui.dialogs.base import BaseDialog

    opened: list[str] = []
    monkeypatch.setattr(help_topics, "open_help", lambda _parent, topic: opened.append(topic))

    class ExampleDialog(BaseDialog):
        def compute(self):
            return None

    owner = QWidget()
    owner.show()
    dialog = ExampleDialog(None, "Example", parent=owner)
    dialog.show()
    app.processEvents()
    assert dialog.parentWidget() is None
    assert dialog.windowFlags() & Qt.WindowType.Window
    assert dialog.windowHandle() is not None
    assert dialog.windowHandle().transientParent() is None
    assert dialog._help_button is not None
    assert dialog._help_shortcut is not None
    dialog._help_button.click()
    assert opened == ["overview"]
    dialog.help_topic = "projects"
    dialog._help_button.click()
    assert opened[-1] == "projects"
    dialog.close()
    owner.close()
    dialog.deleteLater()


def test_context_help_delegates_to_main_window(app):
    from statstudio.ui.dialogs.help_topics import open_help

    class Owner(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.topics: list[str] = []

        def _statstudio_help(self, topic_id: str | None = None) -> None:
            self.topics.append(str(topic_id))

    owner = Owner()
    try:
        open_help(owner, "t-test")
        assert owner.topics == ["t-test"]
    finally:
        owner.close()
        owner.deleteLater()


def test_open_help_without_main_window_is_non_modal(app):
    from statstudio.ui.dialogs import help_topics

    help_topics.open_help(None, "t-test")
    app.processEvents()
    assert help_topics._STANDALONE_HELP
    dialog = help_topics._STANDALONE_HELP[-1]
    try:
        assert dialog.isVisible()
        assert not dialog.isModal()
        assert dialog.parentWidget() is None
        assert dialog.windowHandle() is not None
        assert dialog.windowHandle().transientParent() is None
    finally:
        dialog.close()
        app.processEvents()
