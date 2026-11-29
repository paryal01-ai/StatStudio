from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QWidget


_DIALOG_TOPICS: dict[str, str] = {
    "DistributionIDDialog": "distribution-identification",
    "ToleranceDialog": "tolerance-interval",
    "ToleranceSampleSizeDialog": "tolerance-interval",
    "SimulationDialog": "response-simulation",
    "EquivalentTestDialog": "equivalence",
    "SignTestDialog": "nonparametric-tests",
    "WilcoxonOneDialog": "nonparametric-tests",
    "MoodMedianDialog": "nonparametric-tests",
    "FriedmanDialog": "nonparametric-tests",
    "RunsTestDialog": "nonparametric-tests",
    "ProcessScreeningDialog": "process-screening",
    "ProfilerDialog": "prediction-profiler",
    "MultiResponseDialog": "multi-response-optimization",
    "BayesianLinearRegressionDialog": "bayesian-models",
    "BayesianLogisticRegressionDialog": "bayesian-models",
    "BayesianTwoSampleDialog": "bayesian-models",
    "BayesianANOVADialog": "bayesian-models",
    "BayesianHierarchicalRegressionDialog": "bayesian-hierarchical",
    "BayesianOptimizationDialog": "bayesian-optimization",
    "CustomDesignDialog": "custom-doe",
    "DOEDesignDialog": "factorial-designs",
    "FitYByXDialog": "fit-y-by-x",
    "TwoWayANOVADialog": "two-way-anova",
    "RepeatedMeasuresANOVADialog": "repeated-measures-anova",
    "ContingencyDialog": "contingency",
    "PostHocDialog": "posthoc",
    "DistributionSummaryDialog": "distribution-summary",
    "PredictiveDialog": "predictive-modeling",
    "CARTDialog": "predictive-modeling",
    "RandomForestDialog": "predictive-modeling",
    "NeuralNetworkDialog": "predictive-modeling",
    "SVMDialog": "predictive-modeling",
    "NaiveBayesDialog": "predictive-modeling",
    "XGBoostDialog": "predictive-modeling",
    "AutoModelDialog": "predictive-modeling",
    "GageRRDialog": "measurement-systems",
    "CompetingRiskDialog": "competing-risks",
    "ReliabilityDialog": "reliability",
    "ZeroFailureReliabilityDialog": "zero-failure-reliability",
    "ForecastDialog": "forecast",
    "STLDialog": "stl",
    "DescriptiveDialog": "descriptive-statistics",
    "DistributionDialog": "distribution-fit",
    "FrequencyDialog": "frequency",
    "GroupSummaryDialog": "grouped-summary",
    "TTestDialog": "t-test",
    "ANOVADialog": "anova",
    "MannWhitneyDialog": "nonparametric-tests",
    "WilcoxonDialog": "nonparametric-tests",
    "ChiSquareDialog": "chi-square",
    "ProportionDialog": "proportion",
    "NormalityDialog": "normality",
    "LeveneDialog": "anova",
    "CorrelationDialog": "correlation",
    "CovarianceDialog": "correlation",
    "RegressionDialog": "regression",
    "RegressionProfilerDialog": "prediction-profiler",
    "RegressionMultiResponseDialog": "multi-response-optimization",
    "MultivariateDialog": "multivariate",
    "PCADialog": "multivariate",
    "KMeansDialog": "multivariate",
    "HierarchicalClusteringDialog": "multivariate",
    "DiscriminantAnalysisDialog": "multivariate",
    "FactorAnalysisDialog": "multivariate",
    "MANOVADialog": "multivariate",
    "CanonicalCorrelationDialog": "multivariate",
    "TimeSeriesDialog": "time-series",
    "SurvivalDialog": "survival",
    "SPCDialog": "quality-spc",
    "CapabilityDialog": "quality-spc",
    "ParetoChartDialog": "quality-spc",
    "AttributeAgreementDialog": "measurement-systems",
    "VarianceComponentsDialog": "variance-components",
    "PowerDialog": "power-sample-size",
    "DOEAnalysisDialog": "analyze-design",
    "JoinDialog": "join-tables",
    "AppendDialog": "append-tables",
    "FormulaDialog": "formulas",
    "FilterDialog": "row-states",
    "SplitDialog": "reshape-tables",
    "StackDialog": "reshape-tables",
    "UnstackDialog": "reshape-tables",
    "SubsetColumnsDialog": "reshape-tables",
    "RecodeDialog": "recode-column",
    "MissingDialog": "missing-values",
    "NewTableDialog": "new-table",
    "NewColumnDialog": "table-editing",
    "ColumnPropertiesDialog": "column-properties",
    "ImportPreviewDialog": "import-data",
    "PasteDialog": "paste-data",
    "CSVOptionsDialog": "import-data",
    "RenameTableDialog": "manage-tables",
    "DuplicateTableDialog": "manage-tables",
    "StandardizeDialog": "standardize-columns",
    "FindReplaceDialog": "find-replace",
    "SimpleRecodeDialog": "recode-column",
    "ColumnManagerDialog": "column-manager",
    "SortDialog": "sort-table",
    "PlotDialog": "graph-builder",
    "PlotEditDialog": "graph-builder",
    "ColumnSwitcherDialog": "column-switcher",
    "ReportComposerDialog": "report-composer",
    "ODBCDialog": "odbc-connections",
    "TableScriptsDialog": "linked-scripts",
    "JournalDialog": "journal",
    "FeatureHelpDialog": "",
    "BaseDialog": "overview",
}

_ANALYSIS_TOPICS: dict[str, str] = {
    "analysis": "linear-regression",
    "linear_regression": "regression",
    "polynomial_regression": "regression",
    "logistic_regression": "regression",
    "glm": "regression",
    "mixed_model": "regression",
    "gee": "regression",
    "stepwise_regression": "regression",
    "fit_y_by_x": "fit-y-by-x",
    "regression_prediction_profiler": "prediction-profiler",
    "regression_multi_response_optimization": "multi-response-optimization",
    "multi_response_optimization": "multi-response-optimization",
    "prediction_profiler": "prediction-profiler",
    "descriptive": "descriptive-statistics",
    "frequency": "frequency",
    "grouped_summary": "grouped-summary",
    "distribution_fit": "distribution-fit",
    "distribution_id": "distribution-identification",
    "distribution_summary": "distribution-summary",
    "tolerance_interval": "tolerance-interval",
    "tolerance_sample_size": "tolerance-interval",
    "normality": "normality",
    "correlation": "correlation",
    "covariance": "correlation",
    "t_test_one": "t-test",
    "t_test_two": "t-test",
    "t_test_paired": "t-test",
    "anova": "anova",
    "repeated_measures_anova": "repeated-measures-anova",
    "kruskal": "anova",
    "two_way_anova": "two-way-anova",
    "posthoc": "posthoc",
    "mann_whitney": "nonparametric-tests",
    "wilcoxon": "nonparametric-tests",
    "one_sample_wilcoxon": "nonparametric-tests",
    "sign_test": "nonparametric-tests",
    "mood_median": "nonparametric-tests",
    "friedman": "nonparametric-tests",
    "runs_test": "nonparametric-tests",
    "levene": "anova",
    "equivalence": "equivalence",
    "contingency": "contingency",
    "chi_square": "chi-square",
    "proportion": "proportion",
    "pca": "multivariate",
    "factor_analysis": "multivariate",
    "kmeans": "multivariate",
    "hierarchical_clustering": "multivariate",
    "discriminant": "multivariate",
    "canonical_correlation": "multivariate",
    "manova": "multivariate",
    "bayesian_linear_regression": "bayesian-models",
    "bayesian_hierarchical_regression": "bayesian-hierarchical",
    "bayesian_logistic_regression": "bayesian-models",
    "bayesian_two_sample": "bayesian-models",
    "bayesian_anova": "bayesian-models",
    "bayesian_optimization": "bayesian-optimization",
    "ts_summary": "time-series",
    "stationarity": "time-series",
    "acf_pacf": "time-series",
    "decomposition": "time-series",
    "arima": "forecast",
    "exponential_smoothing": "forecast",
    "forecast": "forecast",
    "stl": "stl",
    "kaplan_meier": "survival",
    "logrank": "survival",
    "cox_regression": "survival",
    "cause_specific_logrank": "competing-risks",
    "cumulative_incidence": "competing-risks",
    "weibull_aft": "reliability",
    "interval_censored_weibull": "reliability",
    "reliability_zero_failures": "zero-failure-reliability",
    "control_chart": "quality-spc",
    "capability": "quality-spc",
    "pareto": "quality-spc",
    "gage_rr": "measurement-systems",
    "variance_components": "variance-components",
    "attribute_agreement": "measurement-systems",
    "process_screening": "process-screening",
    "power_anova": "power-sample-size",
    "power_curve": "power-sample-size",
    "power_equivalence": "power-sample-size",
    "power_paired_t": "power-sample-size",
    "power_proportion": "power-sample-size",
    "power_t": "power-sample-size",
    "power_t_sample_size": "power-sample-size",
    "power_variance": "power-sample-size",
    "doe_analysis": "analyze-design",
    "custom_doe_analysis": "analyze-design",
    "doe_diagnostics": "design-diagnostics",
    "mixture_analysis": "response-surface-designs",
    "response_simulation": "response-simulation",
    "custom_response_simulation": "response-simulation",
    "custom_prediction_profiler": "prediction-profiler",
    "cart": "predictive-modeling",
    "random_forest": "predictive-modeling",
    "neural": "predictive-modeling",
    "neural_network": "predictive-modeling",
    "svm": "predictive-modeling",
    "naive_bayes": "predictive-modeling",
    "xgboost": "predictive-modeling",
    "automl": "predictive-modeling",
    "plot": "graph-builder",
    "plot_page": "graph-builder",
    "profiler": "prediction-profiler",
}


def dialog_help_topic(dialog: Any) -> str:
    override = getattr(dialog, "help_topic", "")
    if callable(override):
        override = override()
    if isinstance(override, str) and override:
        return override
    for cls in type(dialog).__mro__:
        topic = _DIALOG_TOPICS.get(cls.__name__)
        if topic:
            return topic
    return "overview"


def analysis_help_topic(result_or_type: Any) -> str:
    analysis_type = result_or_type if isinstance(result_or_type, str) else getattr(result_or_type, "analysis_type", "")
    return _ANALYSIS_TOPICS.get(str(analysis_type), "reports")


_STANDALONE_HELP: list[QWidget] = []


def _forget_standalone_help(dialog: QWidget) -> None:
    try:
        _STANDALONE_HELP.remove(dialog)
    except ValueError:
        pass


def _main_window_for(widget: QWidget | None) -> QWidget | None:
    candidate = widget
    seen: set[int] = set()
    while candidate is not None and id(candidate) not in seen:
        seen.add(id(candidate))
        if callable(getattr(candidate, "_statstudio_help", None)):
            return candidate
        owner = getattr(candidate, "_owner_widget", None)
        candidate = owner if owner is not None else candidate.parentWidget()
    return None


def open_help(parent: QWidget | None, topic_id: str) -> None:
    from statstudio.ui.dialogs.help_dialog import FeatureHelpDialog

    modal = QApplication.activeModalWidget()
    if modal is not None and parent is not None:
        if parent.window() is modal or modal.isAncestorOf(parent):
            FeatureHelpDialog(parent=parent, topic_id=topic_id).exec()
            return

    main_window = _main_window_for(parent)
    if main_window is not None:
        main_window._statstudio_help(topic_id)
        return

    dialog = FeatureHelpDialog(parent=parent, topic_id=topic_id)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    _STANDALONE_HELP.append(dialog)
    dialog.destroyed.connect(lambda *_, d=dialog: _forget_standalone_help(d))
    dialog.show()


def add_help_button(button_box: QDialogButtonBox, widget: QWidget) -> Any:
    button = button_box.addButton("Help", QDialogButtonBox.ButtonRole.ActionRole)
    button.clicked.connect(lambda: open_help(widget, dialog_help_topic(widget)))
    return button


def install_context_help(widget: QWidget, topic_id: str | None = None) -> QShortcut:
    if topic_id:
        widget.setProperty("help_topic", topic_id)
        setattr(widget, "help_topic", topic_id)
    shortcut = QShortcut(QKeySequence(Qt.Key.Key_F1), widget)
    shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
    shortcut.activated.connect(lambda: open_help(widget, dialog_help_topic(widget)))
    setattr(widget, "_help_shortcut", shortcut)
    return shortcut
