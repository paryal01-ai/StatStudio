from __future__ import annotations

import importlib
from typing import Any

_MODULES: dict[str, str] = {
    "ANOVADialog": "stats_dialogs",
    "AppendDialog": "table_dialogs",
    "AttributeAgreementDialog": "stats_dialogs",
    "AutoModelDialog": "extended_dialogs",
    "BayesianANOVADialog": "bayesian_dialogs",
    "BayesianHierarchicalRegressionDialog": "bayesian_dialogs",
    "BayesianLinearRegressionDialog": "bayesian_dialogs",
    "BayesianLogisticRegressionDialog": "bayesian_dialogs",
    "BayesianOptimizationDialog": "bayesian_optimization_dialog",
    "BayesianTwoSampleDialog": "bayesian_dialogs",
    "CARTDialog": "extended_dialogs",
    "CanonicalCorrelationDialog": "stats_dialogs",
    "CapabilityDialog": "stats_dialogs",
    "ChiSquareDialog": "stats_dialogs",
    "ColumnManagerDialog": "table_dialogs",
    "ColumnPropertiesDialog": "table_dialogs",
    "ColumnSwitcherDialog": "plot_dialog",
    "CompetingRiskDialog": "extended_dialogs",
    "ContingencyDialog": "extended_dialogs",
    "CorrelationDialog": "stats_dialogs",
    "CovarianceDialog": "stats_dialogs",
    "CSVOptionsDialog": "table_dialogs",
    "CustomDesignDialog": "custom_doe_dialog",
    "DescriptiveDialog": "stats_dialogs",
    "DiscriminantAnalysisDialog": "stats_dialogs",
    "DistributionIDDialog": "advanced_dialogs",
    "DistributionSummaryDialog": "extended_dialogs",
    "DistributionDialog": "stats_dialogs",
    "DOEAnalysisDialog": "stats_dialogs",
    "DOEDesignDialog": "doe_dialogs",
    "DuplicateTableDialog": "table_dialogs",
    "EquivalentTestDialog": "advanced_dialogs",
    "FactorAnalysisDialog": "stats_dialogs",
    "FilterDialog": "table_dialogs",
    "FindReplaceDialog": "table_dialogs",
    "FitYByXDialog": "extended_dialogs",
    "ForecastDialog": "extended_dialogs",
    "FormulaDialog": "table_dialogs",
    "FrequencyDialog": "stats_dialogs",
    "FriedmanDialog": "advanced_dialogs",
    "GageRRDialog": "extended_dialogs",
    "GroupSummaryDialog": "stats_dialogs",
    "HierarchicalClusteringDialog": "stats_dialogs",
    "ImportPreviewDialog": "table_dialogs",
    "JoinDialog": "table_dialogs",
    "KMeansDialog": "stats_dialogs",
    "LeveneDialog": "stats_dialogs",
    "MannWhitneyDialog": "stats_dialogs",
    "MANOVADialog": "stats_dialogs",
    "MissingDialog": "table_dialogs",
    "MoodMedianDialog": "advanced_dialogs",
    "MultiResponseDialog": "advanced_dialogs",
    "MultivariateDialog": "stats_dialogs",
    "NaiveBayesDialog": "extended_dialogs",
    "NeuralNetworkDialog": "extended_dialogs",
    "NewColumnDialog": "table_dialogs",
    "NewTableDialog": "table_dialogs",
    "NormalityDialog": "stats_dialogs",
    "ODBCDialog": "odbc_dialog",
    "ParetoChartDialog": "stats_dialogs",
    "PasteDialog": "table_dialogs",
    "PCADialog": "stats_dialogs",
    "PlotDialog": "plot_dialog",
    "PostHocDialog": "extended_dialogs",
    "PowerDialog": "stats_dialogs",
    "PredictiveDialog": "extended_dialogs",
    "ProcessScreeningDialog": "advanced_dialogs",
    "ProfilerDialog": "advanced_dialogs",
    "ProportionDialog": "stats_dialogs",
    "RandomForestDialog": "extended_dialogs",
    "RecodeDialog": "table_dialogs",
    "RegressionDialog": "stats_dialogs",
    "RegressionMultiResponseDialog": "stats_dialogs",
    "RegressionProfilerDialog": "stats_dialogs",
    "ReliabilityDialog": "extended_dialogs",
    "RepeatedMeasuresANOVADialog": "extended_dialogs",
    "RenameTableDialog": "table_dialogs",
    "ReportComposerDialog": "report_composer",
    "RunsTestDialog": "advanced_dialogs",
    "SignTestDialog": "advanced_dialogs",
    "SPCDialog": "stats_dialogs",
    "SimulationDialog": "advanced_dialogs",
    "SortDialog": "table_dialogs",
    "SplitDialog": "table_dialogs",
    "StackDialog": "table_dialogs",
    "StandardizeDialog": "table_dialogs",
    "STLDialog": "extended_dialogs",
    "SVMDialog": "extended_dialogs",
    "SubsetColumnsDialog": "table_dialogs",
    "SurvivalDialog": "stats_dialogs",
    "TTestDialog": "stats_dialogs",
    "TimeSeriesDialog": "stats_dialogs",
    "ToleranceDialog": "advanced_dialogs",
    "ToleranceSampleSizeDialog": "advanced_dialogs",
    "TwoWayANOVADialog": "extended_dialogs",
    "UnstackDialog": "table_dialogs",
    "VarianceComponentsDialog": "stats_dialogs",
    "WilcoxonDialog": "stats_dialogs",
    "WilcoxonOneDialog": "advanced_dialogs",
    "XGBoostDialog": "extended_dialogs",
    "ZeroFailureReliabilityDialog": "extended_dialogs",
}


class LazyDialog:
    """Resolve a dialog class on first use without importing heavy stats modules."""

    def __init__(self, name: str) -> None:
        self.name = name

    def load(self):
        module = importlib.import_module(f"statstudio.ui.dialogs.{_MODULES[self.name]}")
        return getattr(module, self.name)

    def __call__(self, *args: Any, **kwargs: Any):
        return self.load()(*args, **kwargs)

    def __repr__(self) -> str:
        return f"LazyDialog({self.name!r})"


ANOVADialog = LazyDialog("ANOVADialog")
AppendDialog = LazyDialog("AppendDialog")
AttributeAgreementDialog = LazyDialog("AttributeAgreementDialog")
AutoModelDialog = LazyDialog("AutoModelDialog")
BayesianANOVADialog = LazyDialog("BayesianANOVADialog")
BayesianHierarchicalRegressionDialog = LazyDialog("BayesianHierarchicalRegressionDialog")
BayesianLinearRegressionDialog = LazyDialog("BayesianLinearRegressionDialog")
BayesianLogisticRegressionDialog = LazyDialog("BayesianLogisticRegressionDialog")
BayesianOptimizationDialog = LazyDialog("BayesianOptimizationDialog")
BayesianTwoSampleDialog = LazyDialog("BayesianTwoSampleDialog")
CARTDialog = LazyDialog("CARTDialog")
CanonicalCorrelationDialog = LazyDialog("CanonicalCorrelationDialog")
CapabilityDialog = LazyDialog("CapabilityDialog")
ChiSquareDialog = LazyDialog("ChiSquareDialog")
ColumnManagerDialog = LazyDialog("ColumnManagerDialog")
ColumnPropertiesDialog = LazyDialog("ColumnPropertiesDialog")
ColumnSwitcherDialog = LazyDialog("ColumnSwitcherDialog")
CompetingRiskDialog = LazyDialog("CompetingRiskDialog")
ContingencyDialog = LazyDialog("ContingencyDialog")
CorrelationDialog = LazyDialog("CorrelationDialog")
CovarianceDialog = LazyDialog("CovarianceDialog")
CSVOptionsDialog = LazyDialog("CSVOptionsDialog")
CustomDesignDialog = LazyDialog("CustomDesignDialog")
DescriptiveDialog = LazyDialog("DescriptiveDialog")
DiscriminantAnalysisDialog = LazyDialog("DiscriminantAnalysisDialog")
DistributionIDDialog = LazyDialog("DistributionIDDialog")
DistributionSummaryDialog = LazyDialog("DistributionSummaryDialog")
DistributionDialog = LazyDialog("DistributionDialog")
DOEAnalysisDialog = LazyDialog("DOEAnalysisDialog")
DOEDesignDialog = LazyDialog("DOEDesignDialog")
DuplicateTableDialog = LazyDialog("DuplicateTableDialog")
EquivalentTestDialog = LazyDialog("EquivalentTestDialog")
FactorAnalysisDialog = LazyDialog("FactorAnalysisDialog")
FilterDialog = LazyDialog("FilterDialog")
FindReplaceDialog = LazyDialog("FindReplaceDialog")
FitYByXDialog = LazyDialog("FitYByXDialog")
ForecastDialog = LazyDialog("ForecastDialog")
FormulaDialog = LazyDialog("FormulaDialog")
FrequencyDialog = LazyDialog("FrequencyDialog")
FriedmanDialog = LazyDialog("FriedmanDialog")
GageRRDialog = LazyDialog("GageRRDialog")
GroupSummaryDialog = LazyDialog("GroupSummaryDialog")
HierarchicalClusteringDialog = LazyDialog("HierarchicalClusteringDialog")
ImportPreviewDialog = LazyDialog("ImportPreviewDialog")
JoinDialog = LazyDialog("JoinDialog")
KMeansDialog = LazyDialog("KMeansDialog")
LeveneDialog = LazyDialog("LeveneDialog")
MannWhitneyDialog = LazyDialog("MannWhitneyDialog")
MANOVADialog = LazyDialog("MANOVADialog")
MissingDialog = LazyDialog("MissingDialog")
MoodMedianDialog = LazyDialog("MoodMedianDialog")
MultiResponseDialog = LazyDialog("MultiResponseDialog")
MultivariateDialog = LazyDialog("MultivariateDialog")
NaiveBayesDialog = LazyDialog("NaiveBayesDialog")
NeuralNetworkDialog = LazyDialog("NeuralNetworkDialog")
NewColumnDialog = LazyDialog("NewColumnDialog")
NewTableDialog = LazyDialog("NewTableDialog")
NormalityDialog = LazyDialog("NormalityDialog")
ODBCDialog = LazyDialog("ODBCDialog")
ParetoChartDialog = LazyDialog("ParetoChartDialog")
PasteDialog = LazyDialog("PasteDialog")
PCADialog = LazyDialog("PCADialog")
PlotDialog = LazyDialog("PlotDialog")
PostHocDialog = LazyDialog("PostHocDialog")
PowerDialog = LazyDialog("PowerDialog")
PredictiveDialog = LazyDialog("PredictiveDialog")
ProcessScreeningDialog = LazyDialog("ProcessScreeningDialog")
ProfilerDialog = LazyDialog("ProfilerDialog")
ProportionDialog = LazyDialog("ProportionDialog")
RandomForestDialog = LazyDialog("RandomForestDialog")
RecodeDialog = LazyDialog("RecodeDialog")
RegressionDialog = LazyDialog("RegressionDialog")
RegressionMultiResponseDialog = LazyDialog("RegressionMultiResponseDialog")
RegressionProfilerDialog = LazyDialog("RegressionProfilerDialog")
ReliabilityDialog = LazyDialog("ReliabilityDialog")
RepeatedMeasuresANOVADialog = LazyDialog("RepeatedMeasuresANOVADialog")
RenameTableDialog = LazyDialog("RenameTableDialog")
ReportComposerDialog = LazyDialog("ReportComposerDialog")
RunsTestDialog = LazyDialog("RunsTestDialog")
SignTestDialog = LazyDialog("SignTestDialog")
SPCDialog = LazyDialog("SPCDialog")
SimulationDialog = LazyDialog("SimulationDialog")
SortDialog = LazyDialog("SortDialog")
SplitDialog = LazyDialog("SplitDialog")
StackDialog = LazyDialog("StackDialog")
StandardizeDialog = LazyDialog("StandardizeDialog")
STLDialog = LazyDialog("STLDialog")
SVMDialog = LazyDialog("SVMDialog")
SubsetColumnsDialog = LazyDialog("SubsetColumnsDialog")
SurvivalDialog = LazyDialog("SurvivalDialog")
TTestDialog = LazyDialog("TTestDialog")
TimeSeriesDialog = LazyDialog("TimeSeriesDialog")
ToleranceDialog = LazyDialog("ToleranceDialog")
ToleranceSampleSizeDialog = LazyDialog("ToleranceSampleSizeDialog")
TwoWayANOVADialog = LazyDialog("TwoWayANOVADialog")
UnstackDialog = LazyDialog("UnstackDialog")
VarianceComponentsDialog = LazyDialog("VarianceComponentsDialog")
WilcoxonDialog = LazyDialog("WilcoxonDialog")
WilcoxonOneDialog = LazyDialog("WilcoxonOneDialog")
XGBoostDialog = LazyDialog("XGBoostDialog")
ZeroFailureReliabilityDialog = LazyDialog("ZeroFailureReliabilityDialog")

__all__ = sorted(_MODULES)
