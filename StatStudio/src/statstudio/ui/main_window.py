from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from PySide6.QtCore import QEvent, QObject, QSettings, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMdiArea,
    QMdiSubWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QStackedWidget,
    QToolBar,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from statstudio import __author__, __copyright__, __license__, __version__
from statstudio.core.commands import CommandStack
from statstudio.core import dtypes, scripting
from statstudio.core.project import JournalEntry, Project, ReportRecord, PROJECT_SUFFIX
from statstudio.core.table import DataTable, TableScript, add_rows, restore_table
from statstudio.core.transform import (
    add_empty_column,
    add_formula_column,
    bin_column,
    boxcox_column,
    rank_column,
    recode_column,
    text_to_columns,
    delete_rows,
    duplicate_rows,
    find_replace,
    move_column,
    paste_frame,
    standardize_columns,
    transpose_table,
    unhide_all_columns,
)
from statstudio.io.export import export_table
from statstudio.io.file_import import excel_sheet_names, read_clipboard, read_file
from statstudio.io.sample_data import load_sample, sample_names
from statstudio.io.table_io import TABLE_SUFFIX, load_table, save_table
from statstudio import stats as stats_pkg
from statstudio.stats.results import AnalysisResult, PlotSpec
from statstudio.ui import icons, recent, theme
from statstudio.ui.analysis_hub import AnalysisHubDialog
from statstudio.ui.command_catalog import HubCommand, build_catalog
from statstudio.ui.command_palette import CommandPaletteDialog
from statstudio.ui.console import PythonConsole
from statstudio.ui.dialogs.lazy import (
    ANOVADialog,
    AppendDialog,
    AttributeAgreementDialog,
    AutoModelDialog,
    BayesianANOVADialog,
    BayesianHierarchicalRegressionDialog,
    BayesianLinearRegressionDialog,
    BayesianLogisticRegressionDialog,
    BayesianOptimizationDialog,
    BayesianTwoSampleDialog,
    CARTDialog,
    CanonicalCorrelationDialog,
    CapabilityDialog,
    CSVOptionsDialog,
    ChiSquareDialog,
    ColumnManagerDialog,
    ColumnPropertiesDialog,
    ColumnSwitcherDialog,
    CompetingRiskDialog,
    ContingencyDialog,
    CorrelationDialog,
    CovarianceDialog,
    CustomDesignDialog,
    DOEAnalysisDialog,
    DOEDesignDialog,
    DescriptiveDialog,
    DistributionDialog,
    DistributionIDDialog,
    DistributionSummaryDialog,
    DiscriminantAnalysisDialog,
    DuplicateTableDialog,
    EquivalentTestDialog,
    FactorAnalysisDialog,
    FilterDialog,
    FindReplaceDialog,
    FitYByXDialog,
    ForecastDialog,
    FormulaDialog,
    FrequencyDialog,
    FriedmanDialog,
    GageRRDialog,
    GroupSummaryDialog,
    HierarchicalClusteringDialog,
    ImportPreviewDialog,
    JoinDialog,
    KMeansDialog,
    LeveneDialog,
    MannWhitneyDialog,
    MANOVADialog,
    MissingDialog,
    MoodMedianDialog,
    MultiResponseDialog,
    MultivariateDialog,
    NaiveBayesDialog,
    NeuralNetworkDialog,
    NewColumnDialog,
    NewTableDialog,
    NormalityDialog,
    ODBCDialog,
    ParetoChartDialog,
    PasteDialog,
    PCADialog,
    PlotDialog,
    PostHocDialog,
    PowerDialog,
    PredictiveDialog,
    ProcessScreeningDialog,
    ProfilerDialog,
    ProportionDialog,
    RandomForestDialog,
    RecodeDialog,
    RegressionDialog,
    RegressionMultiResponseDialog,
    RegressionProfilerDialog,
    ReliabilityDialog,
    RepeatedMeasuresANOVADialog,
    RenameTableDialog,
    ReportComposerDialog,
    RunsTestDialog,
    SPCDialog,
    STLDialog,
    SVMDialog,
    SignTestDialog,
    SimulationDialog,
    SortDialog,
    SplitDialog,
    StackDialog,
    StandardizeDialog,
    SubsetColumnsDialog,
    SurvivalDialog,
    TTestDialog,
    TimeSeriesDialog,
    ToleranceDialog,
    ToleranceSampleSizeDialog,
    TwoWayANOVADialog,
    UnstackDialog,
    VarianceComponentsDialog,
    WilcoxonDialog,
    WilcoxonOneDialog,
    XGBoostDialog,
    ZeroFailureReliabilityDialog,
)
from statstudio.ui.plot_interaction import filtered_plot_data, plot_row_ids
from statstudio.ui.scripts_panel import ScriptsPanel
from statstudio.ui.table_document import TableDocument
from statstudio.ui.table_view import DataTableView
from statstudio.ui.welcome import WelcomePage


class DocumentSubWindow(QMdiSubWindow):
    state_changed = Signal()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.WindowStateChange:
            self.state_changed.emit()
        super().changeEvent(event)


def _frame_digest(frame: pl.DataFrame) -> bytes:
    try:
        return frame.hash_rows().to_numpy().tobytes()
    except Exception:
        return frame.write_csv().encode("utf-8")


def _path_with_suffix(path: str, suffix: str) -> str:
    target = Path(path)
    return str(target if target.suffix else target.with_suffix(suffix))


def _qt_alive(obj) -> bool:
    if obj is None:
        return False
    try:
        from shiboken6 import isValid

        return bool(isValid(obj))
    except Exception:
        return True


class _DocumentDragFilter(QObject):
    def __init__(self, sub: QMdiSubWindow) -> None:
        super().__init__(sub)
        self.sub = sub
        self._press_global = None
        self._press_pos = None
        self._dragging = False

    def eventFilter(self, obj, event) -> bool:
        if not _qt_alive(self.sub):
            return False
        try:
            if self.sub.windowState() & Qt.WindowState.WindowMaximized:
                return False
            event_type = event.type()
            if event_type == QEvent.Type.MouseButtonPress and isinstance(event, QMouseEvent):
                if event.button() == Qt.MouseButton.LeftButton:
                    self._press_global = event.globalPosition().toPoint()
                    self._press_pos = self.sub.pos()
                    self._dragging = False
                return False
            if event_type == QEvent.Type.MouseMove and isinstance(event, QMouseEvent):
                if self._press_global is None or not (event.buttons() & Qt.MouseButton.LeftButton):
                    return False
                delta = event.globalPosition().toPoint() - self._press_global
                if not self._dragging and delta.manhattanLength() < 4:
                    return False
                self._dragging = True
                new_pos = self._press_pos + delta
                area = self.sub.mdiArea()
                if area is not None:
                    max_x = max(0, area.width() - self.sub.width())
                    max_y = max(0, area.height() - self.sub.height())
                    new_pos.setX(max(0, min(new_pos.x(), max_x)))
                    new_pos.setY(max(0, min(new_pos.y(), max_y)))
                self.sub.move(new_pos)
                return True
            if event_type == QEvent.Type.MouseButtonRelease:
                self._press_global = None
                self._press_pos = None
                self._dragging = False
        except RuntimeError:
            return False
        return False


class _DocumentResizeGrip(QWidget):
    def __init__(self, parent: QWidget, sub: QMdiSubWindow) -> None:
        super().__init__(parent)
        self.sub = sub
        self._start_global = None
        self._start_size = None
        self.setFixedSize(16, 16)
        self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        self.setToolTip("Resize document")
        parent.installEventFilter(self)
        self._reposition()

    def _reposition(self) -> None:
        parent = self.parentWidget()
        if parent is not None and _qt_alive(parent):
            try:
                self.move(parent.width() - self.width(), parent.height() - self.height())
                self.raise_()
            except RuntimeError:
                return

    def eventFilter(self, obj, event) -> bool:
        if obj is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self._reposition()
        return False

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton and _qt_alive(self.sub):
            try:
                self._start_global = event.globalPosition().toPoint()
                self._start_size = self.sub.size()
            except RuntimeError:
                return
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if (
            self._start_global is not None
            and self._start_size is not None
            and _qt_alive(self.sub)
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            try:
                delta = event.globalPosition().toPoint() - self._start_global
                self.sub.resize(
                    max(360, self._start_size.width() + delta.x()),
                    max(240, self._start_size.height() + delta.y()),
                )
            except RuntimeError:
                return
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        self._start_global = None
        self._start_size = None
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(theme.theme_colors().text_subtle))
        pen.setWidth(1)
        painter.setPen(pen)
        for offset in (3, 7, 11):
            painter.drawLine(offset, 15, 15, offset)
        painter.end()


class MainWindow(QMainWindow):
    def __init__(self, project: Project | None = None) -> None:
        super().__init__()
        self.project = project or Project()
        self.command_stack = CommandStack()
        self.table_views: dict[DataTable, DataTableView] = {}
        self.report_views: list[QWidget] = []
        self._plot_records: dict[object, ReportRecord] = {}
        self._pending_report_flushes: list = []
        self._windows: dict[QWidget, QMdiSubWindow] = {}
        self._table_windows: dict[DataTable, QMdiSubWindow] = {}
        self._table_documents: dict[DataTable, TableDocument] = {}
        self._project_dirty: bool = False
        self._hash_cache: dict[int, str] = {}
        self._last_table_view: DataTableView | None = None
        self._selection_state: tuple[str, list] | None = None
        self._help_dialog: QDialog | None = None
        self.commands: dict[str, HubCommand] = {}
        self._light_action: QAction | None = None
        self._dark_action: QAction | None = None
        self._theme_toggle_action: QAction | None = None
        self._theme_button: QToolButton | None = None
        self._job_timer: QTimer | None = None
        self._document_chrome_refs: list[QObject] = []
        self._home_dock_state: dict[QDockWidget, bool] | None = None
        self.setWindowTitle("StatStudio")
        self.resize(1400, 900)
        self.setAcceptDrops(True)
        self._build_ui()
        self._build_menus()
        self._build_commands()
        self._build_toolbars()
        self._build_status_bar()
        self._restore_window_state()
        self._load_project_into_ui(self.project)
        self._update_undo_actions()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        self.mdi = QMdiArea()
        self.mdi.setViewMode(QMdiArea.ViewMode.SubWindowView)
        self.mdi.subWindowActivated.connect(self._on_subwindow_activated)
        self.workspace = QWidget()
        workspace_layout = QVBoxLayout(self.workspace)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(0)
        workspace_layout.addWidget(self.mdi, 1)
        self.mdi.viewport().installEventFilter(self)

        self.home = WelcomePage()
        self.home.open_project_requested.connect(self._open_project)
        self.home.new_project_requested.connect(self._new_project)
        self.home.import_requested.connect(self._import_file)
        self.home.new_table_requested.connect(self._new_data_table)
        self.home.sample_requested.connect(self._load_sample)
        self.home.recent_project_requested.connect(self._open_recent_project)
        self.home.search_requested.connect(self._show_analysis_hub)
        self.home.command_requested.connect(self._run_command)
        self.home.files_dropped.connect(self._import_paths)
        self.central_stack = QStackedWidget()
        self.central_stack.addWidget(self.home)
        self.central_stack.addWidget(self.workspace)
        self.setCentralWidget(self.central_stack)

        self.project_tree = QTreeWidget()
        self.project_tree.setHeaderLabels(["Project"])
        self.project_tree.setMinimumWidth(250)
        self.project_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.project_tree.customContextMenuRequested.connect(self._project_tree_context_menu)
        self.project_tree.itemDoubleClicked.connect(self._tree_double_clicked)
        self.project_dock = QDockWidget("Project", self)
        self.project_dock.setObjectName("project_dock")
        self.project_dock.setWidget(self.project_tree)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.project_dock)

        self.console = PythonConsole(self.project, self)
        self.console_dock = QDockWidget("Python Console", self)
        self.console_dock.setObjectName("console_dock")
        self.console_dock.setWidget(self.console)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.console_dock)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("monospace", 9))
        self.log_view.setMaximumBlockCount(2000)
        self.log_dock = QDockWidget("Log", self)
        self.log_dock.setObjectName("log_dock")
        self.log_dock.setWidget(self.log_view)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)
        self.tabifyDockWidget(self.console_dock, self.log_dock)
        self.console_dock.raise_()

        self.scripts_panel = ScriptsPanel(self.project, self.console)
        self.scripts_panel.project_changed.connect(self._mark_project_dirty)
        self.scripts_dock = QDockWidget("Scripts", self)
        self.scripts_dock.setObjectName("scripts_dock")
        self.scripts_dock.setWidget(self.scripts_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.scripts_dock)
        self.resizeDocks([self.project_dock], [270], Qt.Orientation.Horizontal)
        self.resizeDocks([self.console_dock], [170], Qt.Orientation.Vertical)

        self.statusBar().showMessage("Ready")

    def _build_menus(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("&File")
        self.undo_action = QAction("Undo", self)
        self.undo_action.setShortcut("Ctrl+Z")
        self.undo_action.triggered.connect(self._undo)
        self.redo_action = QAction("Redo", self)
        self.redo_action.setShortcut("Ctrl+Y")
        self.redo_action.triggered.connect(self._redo)

        self._add_action(file_menu, "New Project", self._new_project, "Ctrl+N")
        self._add_action(file_menu, "New Data Table...", self._new_data_table, "Ctrl+T")
        self._add_action(file_menu, "Open Project...", self._open_project, "Ctrl+O")
        self.recent_projects_menu = file_menu.addMenu("Recent Projects")
        self._add_action(file_menu, "Save Project", self._save_project, "Ctrl+S")
        self._add_action(file_menu, "Save Project As...", self._save_project_as)
        file_menu.addSeparator()
        self._add_action(file_menu, "Open Table...", self._open_table_file)
        self._add_action(file_menu, "Import File...", self._import_file, "Ctrl+I")
        self._add_action(file_menu, "Import from ODBC...", self._import_odbc)
        self._add_action(file_menu, "Import Clipboard", self._import_clipboard)
        sample_menu = file_menu.addMenu("Open Sample Data")
        for name in sample_names():
            sample_menu.addAction(name, lambda n=name: self._load_sample(n))
        file_menu.addSeparator()
        self._add_action(file_menu, "Save Table As...", self._save_table_as)
        self._add_action(file_menu, "Export Current Table...", self._export_table, "Ctrl+E")
        self._add_action(file_menu, "Close Window", self._close_current_tab, "Ctrl+W")
        file_menu.addSeparator()
        self._add_action(file_menu, "Exit", self.close, "Ctrl+Q")

        edit_menu = menu_bar.addMenu("&Edit")
        edit_menu.addAction(self.undo_action)
        edit_menu.addAction(self.redo_action)
        edit_menu.addSeparator()
        self._add_action(edit_menu, "Paste...", lambda: self._paste_into_table(False), "Ctrl+V")
        self._add_action(edit_menu, "Paste with Column Names...", lambda: self._paste_into_table(True), "Ctrl+Shift+V")
        self._add_action(edit_menu, "Find and Replace...", self._find_replace, "Ctrl+H")
        edit_menu.addSeparator()
        edit_columns_menu = edit_menu.addMenu("Columns")
        self._add_action(edit_columns_menu, "Rename Column...", self._rename_column)
        self._add_action(edit_columns_menu, "Column Properties...", self._column_properties_current)
        self._add_action(edit_columns_menu, "Column Manager...", self._column_manager)
        self._add_action(edit_columns_menu, "Hide Column...", self._hide_column)
        self._add_action(edit_columns_menu, "Delete Column...", self._delete_column)
        self._add_action(edit_columns_menu, "Unhide All Columns", self._unhide_columns)
        edit_rows_menu = edit_menu.addMenu("Rows")
        self._add_action(edit_rows_menu, "Duplicate Selected Rows", lambda: self._duplicate_selected_rows())
        self._add_action(edit_rows_menu, "Delete Selected Rows", lambda: self._delete_selected_rows())
        edit_rows_menu.addSeparator()
        self._add_action(edit_rows_menu, "Hide Selected Rows", self._hide_selected)
        self._add_action(edit_rows_menu, "Exclude Selected Rows", self._exclude_selected)
        self._add_action(edit_rows_menu, "Clear Exclusions", self._clear_exclusions)
        edit_menu.addSeparator()
        self._add_action(edit_menu, "Filter Rows...", self._filter_rows, "Ctrl+L")
        self._add_action(edit_menu, "Clear Filter", self._clear_filter)
        self._add_action(edit_menu, "Multi-Column Sort...", self._sort_columns)

        tables_menu = menu_bar.addMenu("&Tables")
        self._add_action(tables_menu, "Rename Table...", self._rename_table)
        self._add_action(tables_menu, "Duplicate Table...", self._duplicate_table)
        self._add_action(tables_menu, "Delete Table", self._delete_table)
        tables_menu.addSeparator()
        table_rows_menu = tables_menu.addMenu("Rows")
        self._add_action(table_rows_menu, "Add Rows...", self._add_rows)
        self._add_action(table_rows_menu, "Create Subset from Selected Rows", self._create_subset_from_selection)
        table_columns_menu = tables_menu.addMenu("Columns")
        self._add_action(table_columns_menu, "Add Column...", self._new_column)
        self._add_action(table_columns_menu, "New Formula Column...", self._formula_column)
        self._add_action(table_columns_menu, "Recode Column...", self._recode_column)
        self._add_action(table_columns_menu, "Replace Missing Values...", self._replace_missing)
        self._add_action(table_columns_menu, "Standardize Columns...", self._standardize_columns)
        self._add_action(table_columns_menu, "Box-Cox Transform...", self._boxcox_column)
        self._add_action(table_columns_menu, "Rank Column...", self._rank_column)
        self._add_action(table_columns_menu, "Bin Column...", self._bin_column)
        self._add_action(table_columns_menu, "Text to Columns...", self._text_to_columns)
        self._add_action(table_columns_menu, "Subset Columns...", self._subset_columns)
        table_combine_menu = tables_menu.addMenu("Combine / Reshape")
        self._add_action(table_combine_menu, "Merge / Join...", self._join_tables)
        self._add_action(table_combine_menu, "Append Tables...", self._append_tables)
        table_combine_menu.addSeparator()
        self._add_action(table_combine_menu, "Split Table...", self._split_table)
        self._add_action(table_combine_menu, "Stack Columns...", self._stack_table)
        self._add_action(table_combine_menu, "Unstack Column...", self._unstack_table)
        self._add_action(table_combine_menu, "Transpose Table", self._transpose_table)
        tables_menu.addSeparator()
        self._add_action(tables_menu, "Linked Scripts...", self._show_table_scripts)

        analyze_menu = menu_bar.addMenu("&Analyze")
        self.analysis_hub_action = self._add_action(
            analyze_menu,
            "Analysis Hub...",
            self._show_analysis_hub,
            "Ctrl+Shift+A",
        )
        analyze_menu.addSeparator()

        summary_menu = analyze_menu.addMenu("Summary && Distributions")
        basic_summary = summary_menu.addMenu("Summary")
        self._add_action(basic_summary, "Descriptive Statistics...", lambda: self._open_stats(DescriptiveDialog))
        self._add_action(basic_summary, "Grouped Summary...", lambda: self._open_stats(GroupSummaryDialog))
        self._add_action(basic_summary, "Frequency Distribution...", lambda: self._open_stats(FrequencyDialog))
        distribution_menu = summary_menu.addMenu("Distribution")
        self._add_action(distribution_menu, "Distribution Fit...", lambda: self._open_stats(DistributionDialog))
        self._add_action(distribution_menu, "Distribution Identification...", lambda: self._open_stats(DistributionIDDialog))
        self._add_action(distribution_menu, "Distribution Summary...", lambda: self._open_stats(DistributionSummaryDialog))
        self._add_action(distribution_menu, "Tolerance Interval...", lambda: self._open_stats(ToleranceDialog))
        self._add_action(distribution_menu, "Tolerance Interval Sample Size...", lambda: self._open_stats(ToleranceSampleSizeDialog))
        self._add_action(distribution_menu, "Normality Test...", lambda: self._open_stats(NormalityDialog))
        summary_menu.addSeparator()
        self._add_action(summary_menu, "Correlation...", lambda: self._open_stats(CorrelationDialog))

        compare_menu = analyze_menu.addMenu("Compare Means")
        parametric_menu = compare_menu.addMenu("Parametric")
        self._add_action(parametric_menu, "t Test...", lambda: self._open_stats(TTestDialog))
        self._add_action(parametric_menu, "ANOVA / Kruskal-Wallis...", lambda: self._open_stats(ANOVADialog))
        self._add_action(parametric_menu, "Homogeneity of Variance (Levene)...", lambda: self._open_stats(LeveneDialog))
        self._add_action(parametric_menu, "Two-Way ANOVA...", lambda: self._open_stats(TwoWayANOVADialog))
        self._add_action(parametric_menu, "Repeated-Measures ANOVA...", lambda: self._open_stats(RepeatedMeasuresANOVADialog))
        self._add_action(parametric_menu, "Post-Hoc Comparisons...", lambda: self._open_stats(PostHocDialog))
        nonparametric_menu = compare_menu.addMenu("Nonparametric")
        self._add_action(nonparametric_menu, "Mann-Whitney Test...", lambda: self._open_stats(MannWhitneyDialog))
        self._add_action(nonparametric_menu, "Wilcoxon Signed-Rank...", lambda: self._open_stats(WilcoxonDialog))
        self._add_action(nonparametric_menu, "Sign Test...", lambda: self._open_stats(SignTestDialog))
        self._add_action(nonparametric_menu, "One-Sample Wilcoxon...", lambda: self._open_stats(WilcoxonOneDialog))
        self._add_action(nonparametric_menu, "Mood's Median Test...", lambda: self._open_stats(MoodMedianDialog))
        self._add_action(nonparametric_menu, "Friedman Test...", lambda: self._open_stats(FriedmanDialog))
        self._add_action(nonparametric_menu, "Runs Test...", lambda: self._open_stats(RunsTestDialog))
        compare_menu.addSeparator()
        self._add_action(compare_menu, "Equivalence Test...", lambda: self._open_stats(EquivalentTestDialog))

        contingency_menu = analyze_menu.addMenu("Contingency")
        self._add_action(contingency_menu, "Contingency Analysis...", lambda: self._open_stats(ContingencyDialog))
        self._add_action(contingency_menu, "Chi-Square Test...", lambda: self._open_stats(ChiSquareDialog))
        self._add_action(contingency_menu, "Proportion Test...", lambda: self._open_stats(ProportionDialog))

        modeling_menu = analyze_menu.addMenu("Regression && Multivariate")
        linear_regression_menu = modeling_menu.addMenu("Linear Regression")
        self._add_action(linear_regression_menu, "Simple...", lambda: self._open_stats(FitYByXDialog))
        self._add_action(linear_regression_menu, "Multi Linear...", lambda: self._open_stats(RegressionDialog))
        self._add_action(linear_regression_menu, "Prediction Profiler...", lambda: self._open_stats(RegressionProfilerDialog))
        self._add_action(
            linear_regression_menu,
            "Multi-Response Optimization...",
            lambda: self._open_stats(RegressionMultiResponseDialog),
        )
        predictive_menu = modeling_menu.addMenu("Predictive Modeling")
        self._add_action(predictive_menu, "Decision Tree...", lambda: self._open_stats(CARTDialog))
        self._add_action(predictive_menu, "Random Forest...", lambda: self._open_stats(RandomForestDialog))
        self._add_action(predictive_menu, "Neural Network...", lambda: self._open_stats(NeuralNetworkDialog))
        self._add_action(predictive_menu, "Support Vector Machine...", lambda: self._open_stats(SVMDialog))
        self._add_action(predictive_menu, "Naive Bayes...", lambda: self._open_stats(NaiveBayesDialog))
        self._add_action(predictive_menu, "Gradient Boosting...", lambda: self._open_stats(XGBoostDialog))
        self._add_action(predictive_menu, "Auto Model (Compare)...", lambda: self._open_stats(AutoModelDialog))
        multivariate_menu = modeling_menu.addMenu("Multivariate")
        self._add_action(multivariate_menu, "PCA...", lambda: self._open_stats(PCADialog))
        self._add_action(multivariate_menu, "K-Means Clustering...", lambda: self._open_stats(KMeansDialog))
        self._add_action(multivariate_menu, "Hierarchical Clustering...", lambda: self._open_stats(HierarchicalClusteringDialog))
        self._add_action(multivariate_menu, "Discriminant Analysis...", lambda: self._open_stats(DiscriminantAnalysisDialog))
        self._add_action(multivariate_menu, "Factor Analysis...", lambda: self._open_stats(FactorAnalysisDialog))
        self._add_action(multivariate_menu, "MANOVA...", lambda: self._open_stats(MANOVADialog))
        self._add_action(multivariate_menu, "Canonical Correlation...", lambda: self._open_stats(CanonicalCorrelationDialog))
        bayesian_menu = modeling_menu.addMenu("Bayesian")
        self._add_action(bayesian_menu, "Linear Regression...", lambda: self._open_stats(BayesianLinearRegressionDialog))
        self._add_action(bayesian_menu, "Logistic Regression...", lambda: self._open_stats(BayesianLogisticRegressionDialog))
        self._add_action(bayesian_menu, "Two-Sample Comparison...", lambda: self._open_stats(BayesianTwoSampleDialog))
        self._add_action(bayesian_menu, "One-Way ANOVA...", lambda: self._open_stats(BayesianANOVADialog))
        self._add_action(bayesian_menu, "Hierarchical Regression...", lambda: self._open_stats(BayesianHierarchicalRegressionDialog))

        ts_menu = analyze_menu.addMenu("Time Series")
        self._add_action(ts_menu, "Time Series...", lambda: self._open_stats(TimeSeriesDialog))
        self._add_action(ts_menu, "Forecast...", lambda: self._open_stats(ForecastDialog))
        self._add_action(ts_menu, "STL Decomposition...", lambda: self._open_stats(STLDialog))

        reliability_menu = analyze_menu.addMenu("Survival && Reliability")
        self._add_action(reliability_menu, "Survival...", lambda: self._open_stats(SurvivalDialog))
        self._add_action(reliability_menu, "Competing Risks...", lambda: self._open_stats(CompetingRiskDialog))
        self._add_action(reliability_menu, "Reliability / Weibull...", lambda: self._open_stats(ReliabilityDialog))
        self._add_action(reliability_menu, "Zero-Failure Reliability...", lambda: self._open_stats(ZeroFailureReliabilityDialog))

        quality_menu = analyze_menu.addMenu("Quality")
        spc_menu = quality_menu.addMenu("SPC")
        self._add_action(spc_menu, "Control Charts...", lambda: self._open_stats(SPCDialog))
        capability_menu = quality_menu.addMenu("Capability")
        self._add_action(capability_menu, "Process Capability...", lambda: self._open_stats(CapabilityDialog))
        self._add_action(capability_menu, "Process Screening...", lambda: self._open_stats(ProcessScreeningDialog))
        gage_menu = quality_menu.addMenu("Gage R&&R")
        self._add_action(gage_menu, "Gage R&&R...", lambda: self._open_stats(GageRRDialog))
        self._add_action(gage_menu, "Attribute Agreement...", lambda: self._open_stats(AttributeAgreementDialog))
        quality_menu.addSeparator()
        self._add_action(quality_menu, "Pareto Chart...", lambda: self._open_stats(ParetoChartDialog))
        self._add_action(quality_menu, "Variance Components...", lambda: self._open_stats(VarianceComponentsDialog))
        self._add_action(quality_menu, "Power and Sample Size...", lambda: self._open_stats(PowerDialog))

        doe_menu = menu_bar.addMenu("&DOE")
        self._add_action(doe_menu, "Custom Design...", self._create_custom_doe)
        self._add_action(doe_menu, "Full Factorial Design...", lambda: self._create_doe("Full Factorial"))
        self._add_action(doe_menu, "3-Level Factorial Design...", lambda: self._create_doe("3-Level Factorial"))
        self._add_action(doe_menu, "Fractional Factorial Design...", lambda: self._create_doe("Fractional Factorial"))
        self._add_action(doe_menu, "Plackett-Burman Screening...", lambda: self._create_doe("Plackett-Burman Screening"))
        self._add_action(doe_menu, "Central Composite Design...", lambda: self._create_doe("Central Composite"))
        self._add_action(doe_menu, "Box-Behnken Design...", lambda: self._create_doe("Box-Behnken"))
        self._add_action(doe_menu, "D-Optimal Design...", lambda: self._create_doe("D-Optimal"))
        self._add_action(doe_menu, "Mixture Design...", lambda: self._create_doe("Mixture"))
        doe_menu.addSeparator()
        self._add_action(doe_menu, "Analyze Design...", lambda: self._open_stats(DOEAnalysisDialog))
        self._add_action(doe_menu, "Design Diagnostics...", self._design_diagnostics)
        self._add_action(doe_menu, "Prediction Profiler...", self._open_prediction_profiler)
        self._add_action(doe_menu, "Response Simulation...", lambda: self._open_stats(SimulationDialog))
        self._add_action(doe_menu, "Multi-Response Optimization...", self._open_multi_response_optimization)
        self._add_action(doe_menu, "Bayesian Optimization...", lambda: self._open_stats(BayesianOptimizationDialog))
        self._add_action(doe_menu, "Assign Blocks...", self._assign_blocks)
        self._add_action(doe_menu, "Fold Over Design", self._fold_over_design)
        self._add_action(doe_menu, "Fold One Factor...", self._fold_one_factor)
        self._add_action(doe_menu, "Replicate Design...", self._replicate_design)
        self._add_action(doe_menu, "Add Axial Points...", self._add_axial_points)

        graph_menu = menu_bar.addMenu("&Graph")
        self._add_action(graph_menu, "Graph Builder...", self._open_plot)
        self._add_action(graph_menu, "Column Switcher...", self._column_switcher)
        graph_menu.addSeparator()
        basic_menu = graph_menu.addMenu("Basic")
        self._add_action(basic_menu, "Histogram...", lambda: self._open_plot_kind("histogram"))
        self._add_action(basic_menu, "Density...", lambda: self._open_plot_kind("density"))
        self._add_action(basic_menu, "Box Plot...", lambda: self._open_plot_kind("box"))
        self._add_action(basic_menu, "Violin Plot...", lambda: self._open_plot_kind("violin"))
        self._add_action(basic_menu, "Strip Plot...", lambda: self._open_plot_kind("strip"))
        self._add_action(basic_menu, "Variability Chart...", lambda: self._open_plot_kind("variability"))
        self._add_action(basic_menu, "Dot Plot...", lambda: self._open_plot_kind("dotplot"))
        self._add_action(basic_menu, "Bar Chart...", lambda: self._open_plot_kind("bar"))
        self._add_action(basic_menu, "Pie Chart...", lambda: self._open_plot_kind("pie"))

        xy_menu = graph_menu.addMenu("XY && Time")
        self._add_action(xy_menu, "Scatter Plot...", lambda: self._open_plot_kind("scatter"))
        self._add_action(xy_menu, "Bubble Plot...", lambda: self._open_plot_kind("bubble"))
        self._add_action(xy_menu, "3D Scatter Plot...", lambda: self._open_plot_kind("scatter3d"))
        self._add_action(xy_menu, "Line Chart...", lambda: self._open_plot_kind("line"))
        self._add_action(xy_menu, "3D Line Plot...", lambda: self._open_plot_kind("line3d"))
        self._add_action(xy_menu, "Area Chart...", lambda: self._open_plot_kind("area"))

        matrix_menu = graph_menu.addMenu("Multivariate")
        self._add_action(matrix_menu, "Correlation Heatmap...", lambda: self._open_plot_kind("correlation_heatmap"))
        self._add_action(matrix_menu, "Heatmap...", lambda: self._open_plot_kind("heatmap"))
        self._add_action(matrix_menu, "Scatterplot Matrix...", lambda: self._open_plot_kind("pairplot"))
        self._add_action(matrix_menu, "Parallel Coordinates...", lambda: self._open_plot_kind("parallel_coordinates"))
        self._add_action(matrix_menu, "Contour Plot...", lambda: self._open_plot_kind("contour"))
        self._add_action(matrix_menu, "Surface Plot...", lambda: self._open_plot_kind("surface"))
        self._add_action(matrix_menu, "Mosaic Plot...", lambda: self._open_plot_kind("mosaic"))
        self._add_action(matrix_menu, "Pareto Chart...", lambda: self._open_plot_kind("pareto"))

        self.view_menu = menu_bar.addMenu("&View")
        self.home_action = self._add_action(self.view_menu, "Home", self._show_home, "Ctrl+Shift+H")
        self._add_action(self.view_menu, "Refresh", self._refresh_all, "F5")
        self._add_action(self.view_menu, "Command Palette...", self._show_command_palette, "Ctrl+/")
        self.view_menu.addSeparator()
        self.appearance_menu = self.view_menu.addMenu("Appearance")
        self.theme_group = QActionGroup(self)
        self.theme_group.setExclusive(True)
        self._light_action = QAction("Light", self)
        self._light_action.setCheckable(True)
        self._light_action.triggered.connect(lambda: self._set_theme("light"))
        self.theme_group.addAction(self._light_action)
        self.appearance_menu.addAction(self._light_action)
        self._dark_action = QAction("Dark", self)
        self._dark_action.setCheckable(True)
        self._dark_action.triggered.connect(lambda: self._set_theme("dark"))
        self.theme_group.addAction(self._dark_action)
        self.appearance_menu.addAction(self._dark_action)
        self.appearance_menu.addSeparator()
        self._theme_toggle_action = QAction("Switch to Dark Theme", self)
        self._theme_toggle_action.triggered.connect(self._toggle_theme)
        self.appearance_menu.addAction(self._theme_toggle_action)
        if theme.current_theme() == "dark":
            self._dark_action.setChecked(True)
        else:
            self._light_action.setChecked(True)
        self.toolbars_menu = self.view_menu.addMenu("Toolbars")
        self.view_menu.addSeparator()
        self.view_menu.addAction(self.project_dock.toggleViewAction())
        self.view_menu.addAction(self.console_dock.toggleViewAction())
        self.view_menu.addAction(self.log_dock.toggleViewAction())
        self.view_menu.addAction(self.scripts_dock.toggleViewAction())

        window_menu = menu_bar.addMenu("&Window")
        self._add_action(window_menu, "Close All Views", self._close_all_views)
        self._add_action(window_menu, "Cascade", self.mdi.cascadeSubWindows)
        self._add_action(window_menu, "Tile", self.mdi.tileSubWindows)

        tools_menu = menu_bar.addMenu("&Tools")
        self._add_action(tools_menu, "Python Console", lambda: (self.console_dock.show(), self.console_dock.raise_()))
        self._add_action(tools_menu, "Scripts", lambda: (self.scripts_dock.show(), self.scripts_dock.raise_()))
        self._add_action(tools_menu, "Report Composer...", self._report_composer)
        self._add_action(tools_menu, "Re-run Stale Reports...", self._rerun_all_stale)
        self._add_action(tools_menu, "Analysis Journal...", self._show_journal)
        self._add_action(tools_menu, "ODBC Drivers / DSNs", self._show_odbc_info)
        self._add_action(tools_menu, "Performance...", self._show_performance)

        help_menu = menu_bar.addMenu("&Help")
        self._add_action(help_menu, "StatStudio Help...", lambda: self._statstudio_help(), "F1")
        self._add_action(help_menu, "About StatStudio", self._about)

        self._refresh_recent_projects_menu()

    def _show_performance(self) -> None:
        from statstudio.ui.dialogs.performance_dialog import PerformanceDialog

        PerformanceDialog(self).exec()

    def _make_action(self, text: str, slot, shortcut: str | None = None) -> QAction:
        action = QAction(text, self)
        action.triggered.connect(slot)
        if shortcut:
            action.setShortcut(shortcut)
        return action

    def _add_action(self, menu, text: str, slot, shortcut: str | None = None) -> QAction:
        action = self._make_action(text, slot, shortcut)
        menu.addAction(action)
        return action

    # ---------------------------------------------------------- commands/UI
    def _retain_menu_wrappers(self) -> None:
        self._menu_action_refs: list[QAction] = []
        self._menu_refs: list[QMenu] = []

        def retain(menu: QMenu) -> None:
            self._menu_refs.append(menu)
            for action in menu.actions():
                self._menu_action_refs.append(action)
                submenu = action.menu()
                if submenu is not None:
                    retain(submenu)

        for action in self.menuBar().actions():
            self._menu_action_refs.append(action)
            menu = action.menu()
            if menu is not None:
                retain(menu)

    def _build_commands(self) -> None:
        self._retain_menu_wrappers()
        self.commands = build_catalog(self.menuBar())
        self.commands = {
            command_id: command
            for command_id, command in self.commands.items()
            if command.action is not self.analysis_hub_action
        }
        category_icons = {
            "Data": "table",
            "Compare": "analyze",
            "Model": "graph",
            "Quality": "quality",
            "DOE": "doe",
            "Graphs": "graph",
            "Reports": "report",
            "Scripting": "script",
            "Workspace": "home",
        }
        for command in self.commands.values():
            command.action.setIcon(
                icons.action_icon(category_icons.get(command.category, "command"))
            )
            command.action.setStatusTip(command.description)
            command.action.setToolTip(f"{command.title}\n{command.description}")
        self.home_action.setIcon(icons.action_icon("home"))
        self.home_action.setStatusTip("Show the Home dashboard.")
        self.analysis_hub_action.setIcon(icons.action_icon("analyze"))
        self.analysis_hub_action.setStatusTip("Find and open an analysis, graph, report, or command.")
        self.analysis_hub_action.setToolTip("Analysis Hub (Ctrl+Shift+A)")

    def _command_action(self, command_id: str) -> QAction | None:
        command = self.commands.get(command_id)
        return command.action if command is not None else None

    def _build_toolbars(self) -> None:
        self.quick_toolbar = QToolBar("Quick Access", self)
        self.quick_toolbar.setObjectName("quick_access_toolbar")
        self.quick_toolbar.setMovable(False)
        self.quick_toolbar.setFloatable(False)
        self.quick_toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.quick_toolbar.setIconSize(QSize(18, 18))
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.quick_toolbar)

        self.quick_toolbar.addAction(self.home_action)
        for command_id in ("file.open-project", "file.new-table", "file.import"):
            action = self._command_action(command_id)
            if action is not None:
                self.quick_toolbar.addAction(action)
        self.quick_toolbar.addSeparator()
        for command_id in ("graph.builder", "tools.report-composer", "view.command-palette"):
            action = self._command_action(command_id)
            if action is not None:
                self.quick_toolbar.addAction(action)
        self.quick_toolbar.addAction(self.analysis_hub_action)

        self.analysis_toolbar = QToolBar("Quick Analyses", self)
        self.analysis_toolbar.setObjectName("quick_analysis_toolbar")
        self.analysis_toolbar.setMovable(False)
        self.analysis_toolbar.setFloatable(False)
        self.analysis_toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.analysis_toolbar.setIconSize(QSize(18, 18))
        self.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.analysis_toolbar)
        for command_id in (
            "analyze.descriptive",
            "analyze.ttest",
            "analyze.anova",
            "analyze.regression",
            "analyze.quality",
            "doe.custom",
        ):
            action = self._command_action(command_id)
            if action is not None:
                self.analysis_toolbar.addAction(action)

        for toolbar in (self.quick_toolbar, self.analysis_toolbar):
            toggle = toolbar.toggleViewAction()
            toggle.setText(toolbar.windowTitle())
            self.toolbars_menu.addAction(toggle)

    def _build_status_bar(self) -> None:
        self.document_status = QLabel("Home")
        self.document_status.setObjectName("documentStatus")
        self.document_status.setMinimumWidth(220)
        self.selection_status = QLabel("")
        self.selection_status.setObjectName("selectionStatus")
        self.jobs_status = QLabel("")
        self.jobs_status.setObjectName("jobsStatus")
        self.statusBar().addPermanentWidget(self.document_status)
        self.statusBar().addPermanentWidget(self.selection_status)
        self.statusBar().addPermanentWidget(self.jobs_status)
        self._theme_button = QToolButton()
        self._theme_button.setToolTip("Toggle light and dark theme")
        self._theme_button.setProperty("windowControl", "true")
        self._theme_button.clicked.connect(self._toggle_theme)
        self.statusBar().addPermanentWidget(self._theme_button)
        console_button = QToolButton()
        icons.set_button_icon(console_button, "console")
        console_button.setToolTip("Show Python Console")
        console_button.setProperty("windowControl", "true")
        console_button.clicked.connect(lambda: (self.console_dock.show(), self.console_dock.raise_()))
        self.statusBar().addPermanentWidget(console_button)
        log_button = QToolButton()
        icons.set_button_icon(log_button, "log")
        log_button.setToolTip("Show Log")
        log_button.setProperty("windowControl", "true")
        log_button.clicked.connect(lambda: (self.log_dock.show(), self.log_dock.raise_()))
        self.statusBar().addPermanentWidget(log_button)
        self._job_timer = QTimer(self)
        self._job_timer.setInterval(1000)
        self._job_timer.timeout.connect(self._update_job_status)
        self._job_timer.start()
        self._update_job_status()
        self._sync_theme_controls()

    def _toggle_theme(self) -> None:
        self._set_theme("light" if theme.current_theme() == "dark" else "dark")

    def _sync_theme_controls(self) -> None:
        dark = theme.current_theme() == "dark"
        icon_name = "sun" if dark else "moon"
        label = "Switch to Light Theme" if dark else "Switch to Dark Theme"
        if self._theme_toggle_action is not None:
            self._theme_toggle_action.setText(label)
            self._theme_toggle_action.setIcon(icons.action_icon(icon_name))
        if self._theme_button is not None:
            self._theme_button.setIcon(icons.action_icon(icon_name))
            self._theme_button.setToolTip(label)

    def _refresh_chrome_icons(self) -> None:
        self._document_chrome_refs = [
            ref for ref in self._document_chrome_refs if _qt_alive(ref)
        ]
        for ref in self._document_chrome_refs:
            if isinstance(ref, _DocumentResizeGrip):
                ref.update()

    def _set_theme(self, name: str) -> None:
        app = QApplication.instance()
        if app is not None:
            theme.apply_theme(app, name)
        theme.save_theme(name)
        if self._light_action is not None:
            self._light_action.setChecked(name == "light")
        if self._dark_action is not None:
            self._dark_action.setChecked(name == "dark")
        self._refresh_command_icons()
        self._sync_theme_controls()
        icons.refresh_button_icons(self)
        self.home.refresh_icons()
        self._refresh_chrome_icons()
        self._refresh_project_tree()
        self._refresh_home()

    def _refresh_command_icons(self) -> None:
        category_icons = {
            "Data": "table",
            "Compare": "analyze",
            "Model": "graph",
            "Quality": "quality",
            "DOE": "doe",
            "Graphs": "graph",
            "Reports": "report",
            "Scripting": "script",
            "Workspace": "home",
        }
        for command in self.commands.values():
            command.action.setIcon(
                icons.action_icon(category_icons.get(command.category, "command"))
            )
        self.home_action.setIcon(icons.action_icon("home"))
        self.analysis_hub_action.setIcon(icons.action_icon("analyze"))

    def _show_home(self) -> None:
        if self._home_dock_state is None:
            docks = (self.project_dock, self.console_dock, self.log_dock, self.scripts_dock)
            if self.isVisible():
                self._home_dock_state = {dock: not dock.isHidden() for dock in docks}
            else:
                self._home_dock_state = {dock: True for dock in docks}
        for dock in (self.project_dock, self.console_dock, self.log_dock, self.scripts_dock):
            dock.hide()
        self.central_stack.setCurrentWidget(self.home)
        self.home.refresh()
        self._refresh_home()
        self._update_status_context()

    def _show_workspace(self) -> None:
        if self._home_dock_state is not None:
            for dock, visible in self._home_dock_state.items():
                dock.setVisible(visible)
            self._home_dock_state = None
        self.central_stack.setCurrentWidget(self.workspace)

    def _refresh_home(self) -> None:
        self.home.refresh()
        titles = []
        for command_id in recent.recent_commands():
            command = self.commands.get(command_id)
            if command is not None:
                titles.append((command_id, command.title))
        self.home.set_recent_commands(titles)
        self._refresh_recent_projects_menu()

    def _refresh_recent_projects_menu(self) -> None:
        menu = getattr(self, "recent_projects_menu", None)
        if menu is None:
            return
        menu.clear()
        self._recent_project_actions: list[QAction] = []
        paths = recent.recent_projects()
        if not paths:
            empty = menu.addAction("No Recent Projects")
            empty.setEnabled(False)
            return
        for path in paths:
            project_path = Path(path)
            label = project_path.name or path
            action = QAction(label, self)
            action.setToolTip(path)
            action.setStatusTip(path)
            if not project_path.exists():
                action.setText(f"{label} (missing)")
            action.triggered.connect(lambda _checked=False, value=path: self._open_recent_project(value))
            menu.addAction(action)
            self._recent_project_actions.append(action)

    def _show_analysis_hub(self, initial_query: str | bool = "") -> None:
        query = initial_query if isinstance(initial_query, str) else ""
        dialog = AnalysisHubDialog(self.commands, self, initial_query=query)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.chosen_id:
            self._run_command(dialog.chosen_id)

    def _run_command(self, command_id: str) -> None:
        command = self.commands.get(command_id)
        if command is None:
            return
        recent.remember_command(command_id)
        self._refresh_home()
        command.action.trigger()

    def _update_status_context(self) -> None:
        if not hasattr(self, "document_status"):
            return
        try:
            from shiboken6 import isValid

            if not isValid(self.central_stack):
                return
        except Exception:
            return
        if self.central_stack.currentWidget() is self.home:
            self.document_status.setText("Home")
            self.selection_status.setText("")
            return
        widget = self._active_document()
        if widget is None:
            self.document_status.setText("No open documents")
            self.selection_status.setText("")
            return
        if isinstance(widget, TableDocument):
            table = widget.table
            self.document_status.setText(f"Table  {table.name}")
            self.selection_status.setText(f"{len(table)} rows x {len(table.columns)} columns")
        else:
            title = getattr(widget, "windowTitle", lambda: "")() or "Report"
            self.document_status.setText(title)
            self.selection_status.setText("")

    def _update_selection_status(self, table: DataTable, rows) -> None:
        if not hasattr(self, "selection_status"):
            return
        view = self._active_table_view()
        if view is None or view.table is not table:
            return
        count = len(rows or [])
        if count:
            self.selection_status.setText(
                f"{count} selected  |  {len(table)} rows x {len(table.columns)} columns"
            )
        else:
            self.selection_status.setText(f"{len(table)} rows x {len(table.columns)} columns")

    def _update_job_status(self) -> None:
        if not hasattr(self, "jobs_status"):
            return
        from statstudio.ui.jobs import active_job_count

        count = active_job_count()
        self.jobs_status.setText(f"{count} running" if count else "")
        self.jobs_status.setVisible(bool(count))

    # ------------------------------------------------------------- project
    def _load_project_into_ui(self, project: Project, *, live_reports: bool = True) -> None:
        self._close_all_tabs()
        self.project = project
        self._project_dirty = False
        self._hash_cache.clear()
        for table in project.tables:
            table.modified = False
        self.console.set_project(project)
        self.scripts_panel.set_project(project)
        for table in project.tables:
            self.open_table_view(table, refresh_tree=False)
        for report in project.reports:
            self._open_saved_report(report, live=live_reports)
        self._refresh_project_tree()
        self._update_title()
        if project.path is not None:
            recent.remember_project(project.path)
        self._log(f"Project loaded: {project.name}")
        self._update_undo_actions()
        self._refresh_home()
        if not self.mdi.subWindowList():
            self._show_home()

    def _table_hash(self, table: DataTable) -> str:
        import hashlib
        import json

        cache_key = id(table)
        cache = getattr(self, "_hash_cache", None)
        if cache is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                return cached
        payload = {
            "data": hashlib.sha1(_frame_digest(table.data)).hexdigest(),
            "filter": table.row_filter or "",
            "sort": [list(spec) for spec in table.sort_spec],
            "excluded": sorted(str(row) for row in table.excluded_rows),
            "hidden": sorted(str(row) for row in table.hidden_rows),
            "modeling": {name: spec.modeling_type for name, spec in table.specs.items()},
            "types": {name: spec.data_type for name, spec in table.specs.items()},
            "missing": {
                name: [repr(value) for value in spec.missing_values]
                for name, spec in table.specs.items()
            },
        }
        digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        if cache is not None:
            cache[cache_key] = digest
        return digest

    def _report_is_stale(self, record: ReportRecord) -> bool:
        table = self.project.find_table(record.source_table) if record.source_table else None
        return bool(record.data_hash and table is not None and self._table_hash(table) != record.data_hash)

    def _restore_window_state(self) -> None:
        settings = QSettings("StatStudio", "StatStudio")
        geometry = settings.value("geometry_v2")
        state = settings.value("windowState_v2")
        if geometry is not None:
            self.restoreGeometry(geometry)
        if state is not None:
            self.restoreState(state)

    def _show_command_palette(self) -> None:
        actions: list[QAction] = []

        def collect(menu, path: tuple[str, ...]) -> None:
            for action in menu.actions():
                if action.isSeparator() or not action.text():
                    continue
                self._palette_action_refs.append(action)
                label = action.text().replace("&&", "\0").replace("&", "").replace("\0", "&")
                submenu = action.menu()
                if submenu is not None:
                    self._palette_menu_refs.append(submenu)
                    collect(submenu, path + (label,))
                else:
                    action.setProperty("menu_path", " > ".join(path + (label,)))
                    actions.append(action)

        self._palette_action_refs: list[QAction] = []
        self._palette_menu_refs: list[QMenu] = []
        for menu_action in self.menuBar().actions():
            self._palette_action_refs.append(menu_action)
            menu = menu_action.menu()
            if menu is not None:
                label = menu_action.text().replace("&&", "\0").replace("&", "").replace("\0", "&")
                collect(menu, (label,))
        CommandPaletteDialog(actions, self).exec()

    def _has_unsaved_changes(self) -> bool:
        return self._project_dirty or any(table.modified for table in self.project.tables)

    def _update_title(self) -> None:
        suffix = f" - {self.project.path}" if self.project.path else ""
        dirty = " *" if self._has_unsaved_changes() else ""
        self.setWindowTitle(f"StatStudio - {self.project.name}{suffix}{dirty}")

    def _refresh_project_tree(self) -> None:
        self.project_tree.clear()
        root = QTreeWidgetItem([self.project.name])
        root.setIcon(0, icons.action_icon("home"))
        root.setExpanded(True)
        self.project_tree.addTopLevelItem(root)
        tables_item = QTreeWidgetItem(["Data Tables"])
        tables_item.setIcon(0, icons.action_icon("table"))
        tables_item.setExpanded(True)
        root.addChild(tables_item)
        for table in self.project.tables:
            item = QTreeWidgetItem([f"{table.name}  ({len(table)} x {len(table.columns)})"])
            item.setIcon(0, icons.action_icon("table"))
            item.setData(0, Qt.ItemDataRole.UserRole, ("table", table))
            item.setToolTip(0, f"{table.name}: {len(table)} rows x {len(table.columns)} columns")
            tables_item.addChild(item)
        reports_item = QTreeWidgetItem(["Reports"])
        reports_item.setIcon(0, icons.action_icon("report"))
        reports_item.setExpanded(True)
        root.addChild(reports_item)
        for index, report in enumerate(self.project.reports):
            suffix = "  [stale]" if self._report_is_stale(report) else ""
            item = QTreeWidgetItem([f"{report.title}{suffix}"])
            item.setIcon(0, icons.action_icon("report"))
            item.setData(0, Qt.ItemDataRole.UserRole, ("report", index))
            item.setToolTip(0, report.title)
            reports_item.addChild(item)
        self.project_tree.expandAll()

    def _tree_double_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return
        kind, payload = data
        if kind == "table":
            self.open_table_view(payload)
        elif kind == "report":
            try:
                record = self.project.reports[int(payload)]
            except Exception:
                return
            self._open_saved_report(record, live=False)

    def _project_tree_context_menu(self, position) -> None:
        item = self.project_tree.itemAt(position)
        if item is None:
            return
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return
        kind, payload = data
        menu = QMenu(self)
        if kind == "table":
            table = payload
            open_action = menu.addAction(icons.action_icon("table"), "Open Table")
            open_action.triggered.connect(lambda: self.open_table_view(table))
            analyze_action = menu.addAction(icons.action_icon("analyze"), "Analyze...")
            analyze_action.triggered.connect(lambda: (self.open_table_view(table), self._show_analysis_hub()))
            rename_action = menu.addAction("Rename Table...")
            rename_action.triggered.connect(lambda: self._rename_table_from_tree(table))
            duplicate_action = menu.addAction("Duplicate Table...")
            duplicate_action.triggered.connect(lambda: (self.open_table_view(table), self._duplicate_table()))
            export_action = menu.addAction(icons.action_icon("export"), "Export Table...")
            export_action.triggered.connect(lambda: (self.open_table_view(table), self._export_table()))
            menu.addSeparator()
            delete_action = menu.addAction(icons.action_icon("trash"), "Delete Table")
            delete_action.triggered.connect(lambda: self._delete_table_now(table))
        elif kind == "report":
            try:
                record = self.project.reports[int(payload)]
            except Exception:
                return
            open_action = menu.addAction(icons.action_icon("report"), "Open Report")
            open_action.triggered.connect(lambda: self._open_saved_report(record, live=False))
            delete_action = menu.addAction(icons.action_icon("trash"), "Delete Report")
            delete_action.triggered.connect(lambda: self._delete_report(record))
        else:
            return
        menu.exec(self.project_tree.viewport().mapToGlobal(position))

    def _rename_table_from_tree(self, table: DataTable) -> None:
        dialog = RenameTableDialog(table.name, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._rename_table_to(table, dialog.result)

    def _open_saved_report(self, record: ReportRecord, *, live: bool = True) -> None:
        from statstudio.ui.reports.report_view import SavedReportView

        for view in list(self.report_views):
            if getattr(view, "report_record", None) is record:
                self._activate_document(view)
                return
        if record.kind == "plot_page":
            if self._restore_plot_page(record):
                return
        elif live and self._restore_analysis_report(record):
            return
        rerun = None
        if record.params and record.kind:
            def rerun() -> None:
                self._rerun_saved_report(record)
        title = f"{record.title} [stale]" if self._report_is_stale(record) else record.title
        view = SavedReportView(
            title,
            self._report_html(record),
            rerun=rerun,
            code=record.code,
            table_name=record.source_table,
            interactive_html=lambda r=record: self._report_html(r, interactive=True),
        )
        view.report_record = record
        self._add_document(view, title)
        self.report_views.append(view)

    def _restore_analysis_report(self, record: ReportRecord) -> bool:
        from statstudio.ui.reports.report_view import ReportView

        table = self.project.find_table(record.source_table) if record.source_table else None
        if table is None:
            return False
        try:
            result = self._recompute_record(record)
        except Exception as exc:
            self._log(f"Could not reopen report {record.title}: {exc}")
            return False
        if result is None:
            return False
        self._apply_recomputed_record(record, result)

        def linked(rows, t=table):
            self._linked_selection(t.name, rows)

        report_timer = QTimer(self)
        report_timer.setSingleShot(True)
        report_timer.setInterval(200)
        view_holder: dict = {"view": None}

        def flush_report_change() -> None:
            if all(record is not item for item in self.project.reports):
                return
            record.html = result.to_html(include_plots=True)
            self._persist_report_state(record, result)
            record.code = scripting.analysis_code(result, "table") if table is not None else ""
            view = view_holder.get("view")
            if view is not None:
                try:
                    view.code = record.code
                except RuntimeError:
                    view_holder["view"] = None

        def flush_and_clear() -> None:
            report_timer.stop()
            flush_report_change()
            self._discard_report_flush(flush_and_clear)

        def report_changed() -> None:
            self._persist_report_state(record, result)
            report_timer.start()

        report_timer.timeout.connect(flush_and_clear)
        self._register_report_flush(flush_and_clear)

        def rerun() -> None:
            self._rerun_saved_report(record)

        title = f"{record.title} [stale]" if self._report_is_stale(record) else record.title
        view = ReportView(
            result,
            rerun=rerun,
            linked_selection=linked,
            code=record.code,
            table=table,
            report_changed=report_changed,
            create_subset=self._create_subset_from_selection,
            save_predictions=lambda: self._save_predictions(result),
        )
        view_holder["view"] = view
        view.title_label.setText(title)
        view.report_record = record
        self._add_document(view, title)
        self.report_views.append(view)
        return True

    def _register_report_flush(self, callback) -> None:
        self._pending_report_flushes.append(callback)

    def _discard_report_flush(self, callback) -> None:
        try:
            self._pending_report_flushes.remove(callback)
        except ValueError:
            pass

    def _flush_pending_report_changes(self) -> None:
        callbacks = list(self._pending_report_flushes)
        self._pending_report_flushes.clear()
        for callback in callbacks:
            try:
                callback()
            except Exception as exc:
                self._log(f"Failed to refresh a report: {exc}")

    def _persist_report_state(self, record: ReportRecord, result: AnalysisResult) -> None:
        record.params["plot_params"] = self._plot_params_for(result)
        self._store_report_ui(result, record.params)
        self._mark_project_dirty()

    @staticmethod
    def _plot_params_for(result: AnalysisResult) -> list[dict]:
        return [
            {
                "kind": plot.kind,
                "title": plot.title,
                "params": dict(plot.params),
                "include_in_report": plot.include_in_report,
                "collapsed": plot.collapsed,
            }
            for plot in result.plots
        ]

    @staticmethod
    def _store_report_ui(result: AnalysisResult, params: dict) -> None:
        report_ui = result.params.get("report_ui") if isinstance(result.params, dict) else None
        if isinstance(report_ui, dict):
            params["report_ui"] = dict(report_ui)
        else:
            params.pop("report_ui", None)

    def _remember_table_selection(self, table: DataTable, rows) -> None:
        self._selection_state = (table.name, list(rows or []))

    def _linked_selection(self, table_name: str, rows) -> None:
        self._selection_state = (table_name, list(rows or []))
        if not rows:
            return
        table = self.project.find_table(table_name) if table_name else None
        if table is not None:
            view = self.table_views.get(table)
            if view is not None:
                view.select_rows_by_id(rows)
        for report in list(self.report_views):
            apply_selection = getattr(report, "apply_selection", None)
            if apply_selection is not None:
                try:
                    apply_selection(table_name, rows)
                except Exception:
                    pass

    def _page_table(self, page) -> DataTable | None:
        table = getattr(page, "table", None)
        if table is not None:
            return table
        source = getattr(getattr(page, "result", None), "source_table", "") or ""
        return self.project.find_table(source) if source else None

    def _plot_pages_for_table(self, table: DataTable | None):
        if table is None:
            return []
        return [page for page in self._plot_records if self._page_table(page) is table]

    def _plot_page_for_table(self, table: DataTable | None):
        pages = self._plot_pages_for_table(table)
        return pages[-1] if pages else None

    def _next_plot_page_title(self, table: DataTable) -> str:
        base = f"Graph \u2014 {table.name}"
        used = {
            record.title
            for record in self.project.reports
            if record.kind == "plot_page" and record.source_table == table.name
        }
        if base not in used:
            return base
        index = 2
        while f"{base} ({index})" in used:
            index += 1
        return f"{base} ({index})"

    def _plot_page_result(self, record: ReportRecord) -> tuple[AnalysisResult | None, DataTable | None]:
        table = self.project.find_table(record.source_table) if record.source_table else None
        specs = (record.params or {}).get("specs")
        if table is None or not specs:
            return None, None
        page_result = AnalysisResult(
            title=record.title,
            analysis_type="plot_page",
            source_table=table.name,
            summary=f"Graphs of {table.name}.",
            params=dict(record.params or {}),
        )
        data = table.plot_df()
        base_ids = table.plot_row_ids()
        for spec in specs:
            if not isinstance(spec, dict):
                continue
            row_ids = spec.get("row_ids")
            chunk = data
            chunk_ids = base_ids
            if row_ids:
                wanted = set(row_ids)
                positions = [position for position, row_id in enumerate(base_ids) if row_id in wanted]
                if positions:
                    chunk = data[positions]
                    chunk_ids = [base_ids[position] for position in positions]
            page_result.plots.append(
                PlotSpec(
                    kind=spec.get("kind", "histogram"),
                    params=dict(spec.get("params") or {}),
                    title=spec.get("title", ""),
                    data=chunk,
                    row_ids=list(chunk_ids),
                    include_in_report=bool(spec.get("include_in_report", True)),
                    row_styles={row_id: table.row_state(row_id) for row_id in chunk_ids},
                )
            )
        return page_result, table

    def _restore_plot_page(self, record: ReportRecord) -> bool:
        from statstudio.ui.reports.report_view import ReportView

        page_result, table = self._plot_page_result(record)
        if page_result is None or table is None:
            return False
        def linked(rows, t=table):
            self._linked_selection(t.name, rows)

        holder: dict = {}

        def report_changed():
            page = holder.get("page")
            if page is not None:
                self._update_plot_report(page)

        def switch_columns():
            page = holder.get("page")
            if page is not None:
                self._open_column_switcher(page)

        local_filter = (record.params or {}).get("local_filter", "") or ""
        page = ReportView(
            page_result,
            linked_selection=linked,
            table=table,
            report_changed=report_changed,
            column_switcher=switch_columns,
            local_filter=local_filter,
            create_subset=self._create_subset_from_selection,
            defer_plots=len(page_result.plots) > 1,
        )
        holder["page"] = page
        page.report_record = record
        self._add_document(page, page_result.title)
        self.report_views.append(page)
        self._plot_records[page] = record
        return True

    def _dialog_for_analysis(self, kind: str):
        from statstudio.ui.dialogs.lazy import LazyDialog

        # Keys such as "cox", "survival", "time_series", "multivariate", and
        # "predictive" are legacy aliases kept so older saved reports can still
        # be re-run even though the stats layer now emits the more specific
        # analysis_type values.
        dialog = {
            "descriptive": DescriptiveDialog,
            "plot": PlotDialog,
            "frequency": FrequencyDialog,
            "grouped_summary": GroupSummaryDialog,
            "distribution_fit": DistributionDialog,
            "distribution_summary": DistributionSummaryDialog,
            "t_test_one": TTestDialog,
            "t_test_two": TTestDialog,
            "t_test_paired": TTestDialog,
            "anova": ANOVADialog,
            "kruskal": ANOVADialog,
            "levene": LeveneDialog,
            "two_way_anova": TwoWayANOVADialog,
            "repeated_measures_anova": RepeatedMeasuresANOVADialog,
            "posthoc": PostHocDialog,
            "fit_y_by_x": FitYByXDialog,
            "contingency": ContingencyDialog,
            "chi_square": ChiSquareDialog,
            "proportion": ProportionDialog,
            "normality": NormalityDialog,
            "mann_whitney": MannWhitneyDialog,
            "wilcoxon": WilcoxonDialog,
            "sign_test": SignTestDialog,
            "one_sample_wilcoxon": WilcoxonOneDialog,
            "mood_median": MoodMedianDialog,
            "friedman": FriedmanDialog,
            "runs_test": RunsTestDialog,
            "equivalence": EquivalentTestDialog,
            "distribution_id": DistributionIDDialog,
            "tolerance_interval": ToleranceDialog,
            "tolerance_sample_size": ToleranceSampleSizeDialog,
            "process_screening": ProcessScreeningDialog,
            "prediction_profiler": ProfilerDialog,
            "custom_prediction_profiler": ProfilerDialog,
            "regression_prediction_profiler": RegressionProfilerDialog,
            "response_simulation": SimulationDialog,
            "custom_response_simulation": SimulationDialog,
            "multi_response_optimization": MultiResponseDialog,
            "regression_multi_response_optimization": RegressionMultiResponseDialog,
            "correlation": CorrelationDialog,
            "covariance": CovarianceDialog,
            "linear_regression": RegressionDialog,
            "polynomial_regression": RegressionDialog,
            "glm": RegressionDialog,
            "mixed_model": RegressionDialog,
            "gee": RegressionDialog,
            "stepwise_regression": RegressionDialog,
            "multivariate": MultivariateDialog,
            "pca": PCADialog,
            "kmeans": KMeansDialog,
            "hierarchical_clustering": HierarchicalClusteringDialog,
            "factor_analysis": FactorAnalysisDialog,
            "manova": MANOVADialog,
            "discriminant": DiscriminantAnalysisDialog,
            "canonical_correlation": CanonicalCorrelationDialog,
            "predictive": PredictiveDialog,
            "cart": CARTDialog,
            "random_forest": RandomForestDialog,
            "neural": NeuralNetworkDialog,
            "xgboost": XGBoostDialog,
            "svm": SVMDialog,
            "naive_bayes": NaiveBayesDialog,
            "automl": AutoModelDialog,
            "time_series": TimeSeriesDialog,
            "ts_summary": TimeSeriesDialog,
            "acf_pacf": TimeSeriesDialog,
            "stationarity": TimeSeriesDialog,
            "decomposition": TimeSeriesDialog,
            "stl": TimeSeriesDialog,
            "arima": TimeSeriesDialog,
            "exponential_smoothing": TimeSeriesDialog,
            "survival": SurvivalDialog,
            "competing_risk": CompetingRiskDialog,
            "cumulative_incidence": CompetingRiskDialog,
            "cause_specific_logrank": CompetingRiskDialog,
            "reliability": ReliabilityDialog,
            "forecast": ForecastDialog,
            "control_chart": SPCDialog,
            "capability": CapabilityDialog,
            "gage_rr": GageRRDialog,
            "variance_components": VarianceComponentsDialog,
            "attribute_agreement": AttributeAgreementDialog,
            "pareto": ParetoChartDialog,
            "power_t": PowerDialog,
            "power_t_sample_size": PowerDialog,
            "power_proportion": PowerDialog,
            "power_anova": PowerDialog,
            "power_paired_t": PowerDialog,
            "power_equivalence": PowerDialog,
            "power_variance": PowerDialog,
            "power_curve": PowerDialog,
            "doe_analysis": DOEAnalysisDialog,
            "doe_diagnostics": DOEAnalysisDialog,
            "custom_doe_analysis": DOEAnalysisDialog,
            "mixture_analysis": DOEAnalysisDialog,
            "regression": RegressionDialog,
            "logistic_regression": RegressionDialog,
            "poisson_regression": RegressionDialog,
            "negative_binomial_regression": RegressionDialog,
            "kaplan_meier": SurvivalDialog,
            "logrank": SurvivalDialog,
            "cox": SurvivalDialog,
            "cox_regression": SurvivalDialog,
            "weibull_aft": SurvivalDialog,
            "interval_censored_weibull": SurvivalDialog,
            "reliability_zero_failures": ZeroFailureReliabilityDialog,
            "bayesian_linear_regression": BayesianLinearRegressionDialog,
            "bayesian_hierarchical_regression": BayesianHierarchicalRegressionDialog,
            "bayesian_logistic_regression": BayesianLogisticRegressionDialog,
            "bayesian_two_sample": BayesianTwoSampleDialog,
            "bayesian_anova": BayesianANOVADialog,
            "bayesian_optimization": BayesianOptimizationDialog,
        }.get(kind)
        return dialog.load() if isinstance(dialog, LazyDialog) else dialog

    def _rerun_saved_report(self, record: ReportRecord) -> None:
        table = self.project.find_table(record.source_table) if record.source_table else None
        dialog_class = self._dialog_for_analysis(record.kind)
        if table is None or dialog_class is None:
            QMessageBox.information(self, "Re-run Report", "This saved report cannot be re-run because its source table or analysis type is unavailable.")
            return
        self._open_stats_for(table, dialog_class, record.params, record.kind)

    def _rerun_all_stale(self) -> None:
        stale = [record for record in self.project.reports if self._report_is_stale(record)]
        if not stale:
            QMessageBox.information(self, "Re-run Stale Reports", "No stale reports were found.")
            return

        def recompute_all(is_cancelled):
            outcomes = []
            for record in stale:
                if is_cancelled():
                    break
                try:
                    outcomes.append((record, self._recompute_record(record), ""))
                except Exception as exc:
                    outcomes.append((record, None, str(exc)))
            return outcomes

        from statstudio.ui.jobs import start_job

        def completed(outcomes) -> None:
            updated = 0
            failures: list[tuple[str, str]] = []
            for record, result, failure in outcomes:
                if failure:
                    failures.append((record.title, failure))
                    continue
                if result is None:
                    failures.append((record.title, "No headless replay is available for this analysis."))
                    continue
                self._apply_recomputed_record(record, result)
                updated += 1
            self._mark_project_dirty()
            self._refresh_project_tree()
            message = f"Recomputed {updated} of {len(stale)} stale report(s) without opening dialogs."
            if failures:
                message += "\n\nCould not recompute:\n" + "\n".join(f"• {title}: {reason}" for title, reason in failures[:12])
            QMessageBox.information(self, "Re-run Stale Reports", message)
            self._log(message.splitlines()[0])

        start_job(
            self,
            "Re-running Stale Reports",
            lambda token, progress: recompute_all(token.is_cancelled),
            on_result=completed,
            on_error=lambda message, details: QMessageBox.critical(self, "Re-run Stale Reports", f"{message}\n\n{details}".strip()),
        )

    def _recompute_record(self, record: ReportRecord) -> AnalysisResult | None:
        table = self.project.find_table(record.source_table) if record.source_table else None
        if table is None:
            return None
        if record.kind == "plot_page":
            return self._rebuild_plot_page(table, record)
        import statstudio.stats as stats_package

        class _Shim:
            def __init__(self, analysis_type: str, params: dict) -> None:
                self.analysis_type = analysis_type
                self.params = params

        code = scripting.analysis_code(_Shim(record.kind, dict(record.params)), "table")
        if not code.startswith("result ="):
            return None
        namespace: dict = {
            "table": table,
            "stats": stats_package,
            "plots": __import__("statstudio.plots", fromlist=["build_figure", "save_figure"]),
            "pl": pl,
            "np": np,
        }
        exec(code, namespace)
        result = namespace.get("result")
        return result if isinstance(result, AnalysisResult) else None

    def _rebuild_plot_page(self, table: DataTable, record: ReportRecord) -> AnalysisResult | None:
        specs = (record.params or {}).get("specs") or []
        if not specs:
            return None
        result = AnalysisResult(
            title=record.title or f"Graph — {table.name}",
            analysis_type="plot_page",
            source_table=table.name,
            summary=f"Graphs of {table.name}.",
            params=dict(record.params or {}),
        )
        plot_df = table.plot_df()
        base_ids = table.plot_row_ids()
        for item in specs:
            try:
                data = plot_df
                chunk_ids = base_ids
                row_ids = item.get("row_ids")
                if row_ids:
                    wanted = set(row_ids)
                    positions = [position for position, row_id in enumerate(base_ids) if row_id in wanted]
                    data = plot_df[positions]
                    chunk_ids = [base_ids[position] for position in positions]
                result.plots.append(
                    PlotSpec(
                        kind=item.get("kind", "histogram"),
                        params=dict(item.get("params") or {}),
                        title=item.get("title", ""),
                        data=data,
                        row_ids=list(chunk_ids),
                        include_in_report=bool(item.get("include_in_report", True)),
                        row_styles={row_id: table.row_state(row_id) for row_id in chunk_ids},
                    )
                )
            except Exception:
                continue
        local_filter = (record.params or {}).get("local_filter", "") or ""
        if local_filter:
            for plot in result.plots:
                try:
                    data, ids = filtered_plot_data(plot.data, plot.row_ids, local_filter)
                    plot.data = data
                    plot.row_ids = ids
                except Exception:
                    continue
        return result

    def _apply_recomputed_record(self, record: ReportRecord, result: AnalysisResult) -> None:
        table = self.project.find_table(record.source_table) if record.source_table else None
        record.title = result.title or record.title
        report_ui = (record.params or {}).get("report_ui")
        if isinstance(report_ui, dict):
            result.params["report_ui"] = dict(report_ui)
        stored_plot_params = (record.params or {}).get("plot_params") or []
        if result.analysis_type != "plot_page" and stored_plot_params:
            remaining = list(result.plots)
            ordered = []
            for item in stored_plot_params:
                if not isinstance(item, dict):
                    continue
                key = (item.get("kind"), item.get("title"))
                match = next((plot for plot in remaining if (plot.kind, plot.title) == key), None)
                if match is None:
                    match = next((plot for plot in remaining if plot.kind == item.get("kind")), None)
                if match is None:
                    continue
                match.params = dict(item.get("params") or {})
                if item.get("title"):
                    match.title = str(item["title"])
                match.include_in_report = bool(item.get("include_in_report", True))
                match.collapsed = item.get("collapsed")
                ordered.append(match)
                remaining.remove(match)
            keep_kinds = set(self._profiler_keep_kinds(result.analysis_type))
            if keep_kinds:
                for plot in list(remaining):
                    if plot.kind in keep_kinds:
                        ordered.append(plot)
                        remaining.remove(plot)
            if ordered:
                result.plots = ordered
                result.deferred_plots = remaining
            else:
                result.defer_extra_plots(
                    self._primary_plot_kinds(result.analysis_type),
                    self._profiler_keep_kinds(result.analysis_type),
                )
        elif result.analysis_type != "plot_page":
            result.defer_extra_plots(
                self._primary_plot_kinds(result.analysis_type),
                self._profiler_keep_kinds(result.analysis_type),
            )
        if result.analysis_type != "plot_page":
            record.html = result.to_html(include_plots=True)
            record.params = dict(result.params)
            if stored_plot_params:
                record.params["plot_params"] = stored_plot_params
            record.code = scripting.analysis_code(result, "table") if table is not None else ""
        else:
            record.html = ""
            local_filter = (record.params or {}).get("local_filter", "") or ""
            record.params = {
                "plots": len(result.plots),
                "local_filter": local_filter,
                "specs": [
                    {
                        "kind": plot.kind,
                        "params": dict(plot.params),
                        "title": plot.title,
                        "row_ids": list(plot.row_ids) if plot.row_ids is not None else None,
                        "include_in_report": plot.include_in_report,
                    }
                    for plot in result.plots
                ],
            }
            self._store_report_ui(result, record.params)
        record.data_hash = self._table_hash(table) if table is not None else record.data_hash

    def _add_document(self, widget: QWidget, title: str, table: DataTable | None = None) -> QMdiSubWindow:
        sub = DocumentSubWindow()
        sub.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        sub.setWindowFlags(
            sub.windowFlags()
            & ~Qt.WindowType.WindowMinMaxButtonsHint
            & ~Qt.WindowType.WindowCloseButtonHint
            | Qt.WindowType.FramelessWindowHint
        )
        sub.setWidget(widget)
        sub.setWindowTitle(title)
        viewport = self.mdi.viewport().size()
        width = min(940, max(480, viewport.width() - 36))
        height = min(620, max(360, viewport.height() - 36))
        sub.resize(width, height)
        self._connect_window_controls(widget)
        drag_filter = _DocumentDragFilter(sub)
        for target in (
            getattr(widget, "header", None),
            getattr(widget, "title_label", None),
            getattr(widget, "meta_label", None),
        ):
            if target is not None:
                target.installEventFilter(drag_filter)
        grip = _DocumentResizeGrip(widget, sub)
        self._document_chrome_refs.extend([drag_filter, grip])
        self._windows[widget] = sub
        if table is not None:
            self._table_windows[table] = sub
        self.mdi.addSubWindow(sub)
        sub.state_changed.connect(lambda s=sub: self._sync_window_controls(s))
        sub.show()
        self._show_workspace()
        self.mdi.setActiveSubWindow(sub)
        self._sync_window_controls(sub)
        sub.destroyed.connect(lambda *_, w=widget, t=table: self._cleanup_document(w, t))
        QTimer.singleShot(0, lambda s=sub: self._fit_subwindow(s))
        self._update_status_context()
        return sub

    def _fit_subwindow(self, sub: QMdiSubWindow) -> None:
        try:
            from shiboken6 import isValid

            if not isValid(sub) or sub.windowState() & Qt.WindowState.WindowMaximized:
                return
        except Exception:
            return
        viewport = self.mdi.viewport().size()
        width = min(940, max(480, viewport.width() - 36))
        height = min(620, max(360, viewport.height() - 36))
        sub.resize(width, height)
        area = self.mdi.viewport().rect()
        sub.move(
            max(0, (area.width() - width) // 2),
            max(0, (area.height() - height) // 2),
        )

    def _connect_window_controls(self, widget: QWidget) -> None:
        minimize = getattr(widget, "minimize_requested", None)
        maximize = getattr(widget, "maximize_requested", None)
        delete = getattr(widget, "delete_requested", None)
        if minimize is not None:
            minimize.connect(lambda w=widget: self._close_document(w))
        if maximize is not None:
            maximize.connect(lambda w=widget: self._toggle_maximize_document(w))
        if delete is not None:
            delete.connect(lambda w=widget: self._delete_document(w))

    def _toggle_maximize_document(self, widget: QWidget) -> None:
        sub = self._windows.get(widget)
        if sub is None or not _qt_alive(sub):
            return
        try:
            if sub.windowState() & Qt.WindowState.WindowMaximized:
                sub.showNormal()
            else:
                sub.showMaximized()
        except RuntimeError:
            return
        self._sync_window_controls(sub)

    def _sync_window_controls(self, sub: QMdiSubWindow) -> None:
        if not _qt_alive(sub):
            return
        try:
            widget = sub.widget()
            controls = getattr(widget, "window_controls", None)
            if controls is not None:
                controls.set_maximized(bool(sub.windowState() & Qt.WindowState.WindowMaximized))
        except RuntimeError:
            return

    def _cleanup_document(self, widget: QWidget | None, table: DataTable | None = None) -> None:
        if widget is None:
            return
        self._windows.pop(widget, None)
        if table is not None:
            self.table_views.pop(table, None)
            self._table_windows.pop(table, None)
            document = self._table_documents.pop(table, None)
            try:
                if document is not None and _qt_alive(document) and self._last_table_view is document.view:
                    self._last_table_view = None
            except RuntimeError:
                self._last_table_view = None
        else:
            try:
                if isinstance(widget, TableDocument) and self._last_table_view is widget.view:
                    self._last_table_view = None
            except (RuntimeError, SystemError):
                pass
        self._plot_records.pop(widget, None)
        try:
            if widget in self.report_views:
                self.report_views.remove(widget)
        except RuntimeError:
            pass
        self._document_chrome_refs = [
            ref for ref in self._document_chrome_refs if _qt_alive(ref)
        ]
        try:
            from shiboken6 import isValid

            if (
                hasattr(self, "central_stack")
                and isValid(self.central_stack)
                and self.central_stack.currentWidget() is self.workspace
                and not self.mdi.subWindowList()
            ):
                self._show_home()
        except Exception:
            pass

    def _activate_document(self, widget: QWidget) -> None:
        sub = self._windows.get(widget)
        if sub is None or not _qt_alive(sub):
            return
        self.mdi.setActiveSubWindow(sub)
        sub.raise_()

    def _close_document(self, widget: QWidget | None = None) -> None:
        widget = widget or self._active_document()
        if widget is None:
            return
        table = None
        try:
            if isinstance(widget, TableDocument):
                for candidate, document in list(self._table_documents.items()):
                    if document is widget:
                        table = candidate
                        break
        except (RuntimeError, SystemError):
            return
        sub = self._windows.get(widget)
        if sub is not None and _qt_alive(sub):
            sub.close()
        self._cleanup_document(widget, table)

    def _close_current_document(self) -> None:
        self._close_document(self._active_document())

    def _close_all_views(self) -> None:
        for widget in list(self._windows):
            self._close_document(widget)

    def _close_all_tabs(self) -> None:
        for sub in list(self.mdi.subWindowList()):
            sub.close()
        self.table_views.clear()
        self.report_views.clear()
        self._windows.clear()
        self._table_windows.clear()
        self._table_documents.clear()
        self._plot_records.clear()
        self._last_table_view = None

    def _on_subwindow_activated(self, sub: QMdiSubWindow | None) -> None:
        if sub is not None:
            widget = sub.widget()
            if isinstance(widget, TableDocument):
                self._last_table_view = widget.view
            elif isinstance(widget, DataTableView):
                self._last_table_view = widget
            self._show_workspace()
        self._update_undo_actions()
        self._update_status_context()

    def _active_document(self) -> QWidget | None:
        sub = self.mdi.activeSubWindow()
        return sub.widget() if sub is not None else None

    def _active_table_view(self) -> DataTableView | None:
        widget = self._active_document()
        if isinstance(widget, TableDocument):
            self._last_table_view = widget.view
            return widget.view
        if isinstance(widget, DataTableView):
            self._last_table_view = widget
            return widget
        table = getattr(widget, "table", None)
        if isinstance(table, DataTable):
            view = self.table_views.get(table)
            if view is not None:
                self._last_table_view = view
                return view
        return self._last_table_view

    def open_table_view(self, table: DataTable, *, refresh_tree: bool = True) -> DataTableView:
        if table in self.table_views:
            view = self.table_views[table]
            self._activate_document(self._table_documents[table])
            return view
        view = DataTableView(table)
        view.column_properties_requested.connect(lambda column, t=table: self._column_properties(t, column))
        view.rename_column_requested.connect(lambda column, t=table: self._rename_column_for(t, column))
        view.delete_column_requested.connect(lambda column, t=table: self._delete_column_for(t, column))
        view.hide_column_requested.connect(lambda column, t=table: self._hide_column_for(t, column))
        view.exclude_rows_requested.connect(lambda rows, t=table: self._set_excluded(t, rows, True))
        view.include_rows_requested.connect(lambda rows, t=table: self._set_excluded(t, rows, False))
        view.clear_exclusions_requested.connect(lambda t=table: self._clear_exclusions_for(t))
        view.hide_rows_requested.connect(
            lambda rows, t=table: self._mutate_table(
                t,
                "Hide rows",
                lambda: t.set_hidden(rows, True),
                operation="hide_rows",
                journal_params={"rows": list(rows)},
            )
        )
        view.unhide_rows_requested.connect(
            lambda rows, t=table: self._mutate_table(
                t,
                "Unhide rows",
                lambda: t.set_hidden(rows, False),
                operation="unhide_rows",
                journal_params={"rows": list(rows)},
            )
        )
        view.label_rows_requested.connect(lambda rows, t=table: self._label_rows(t, rows))
        view.color_rows_requested.connect(lambda rows, value, t=table: self._mutate_table(t, "Color rows", lambda: t.set_colors(rows, value)))
        view.marker_rows_requested.connect(lambda rows, value, t=table: self._mutate_table(t, "Marker rows", lambda: t.set_markers(rows, value)))
        view.clear_row_states_requested.connect(lambda t=table: self._mutate_table(t, "Clear row states", t.clear_row_states))
        view.duplicate_rows_requested.connect(lambda rows, t=table: self._duplicate_rows(t, rows))
        view.delete_rows_requested.connect(lambda rows, t=table: self._delete_rows_for(t, rows))
        view.create_subset_requested.connect(self._create_subset_from_selection)
        view.selection_changed.connect(lambda rows, t=table: self._remember_table_selection(t, rows))
        view.selection_changed.connect(lambda rows, t=table: self._update_selection_status(t, rows))
        view.move_column_requested.connect(lambda column, offset, t=table: self._move_column(t, column, offset))
        view.unhide_columns_requested.connect(lambda t=table: self._mutate_table(t, "Unhide columns", lambda: unhide_all_columns(t)))
        view.find_replace_requested.connect(lambda t=table: self._find_replace_for(t))
        view.sort_changed.connect(lambda old, new, t=table: self._record_sort(t, old, new))
        view.cell_edited.connect(lambda row_id, column, old, new, t=table: self._record_cell_edit(t, row_id, column, old, new))
        view.data_model.structure_changed.connect(lambda before, t=table: self._record_structure_edit(t, before))
        document = TableDocument(table, view)
        document.rename_requested.connect(lambda name, t=table: self._rename_table_to(t, name))
        document.filter_requested.connect(lambda expression, t=table: self._apply_filter_for(t, expression))
        document.filter_cleared.connect(lambda t=table: self._clear_filter_for(t))
        document.formula_requested.connect(lambda column, expression, t=table: self._apply_formula_for(t, column, expression))
        self.table_views[table] = view
        self._table_documents[table] = document
        self._last_table_view = view
        self._add_document(document, table.name, table=table)
        if refresh_tree:
            self._refresh_project_tree()
        return view

    def _close_tab(self, index: int) -> None:
        self._close_current_document()

    def _close_current_tab(self) -> None:
        self._close_current_document()

    def _on_tab_changed(self, index: int) -> None:
        self._update_undo_actions()

    def _current_table(self) -> DataTable | None:
        view = self._active_table_view()
        return view.table if view is not None else None

    def _require_table(self) -> DataTable | None:
        table = self._current_table()
        if table is None:
            QMessageBox.information(self, "StatStudio", "Select or open a data table first.")
        return table


    # ---------------------------------------------------------------- files
    def _import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Data",
            "",
            "Data files (*.csv *.tsv *.txt *.xlsx *.xlsm *.xls *.parquet *.pq *.json *.jsonl *.dta *.sav *.sas7bdat *.xpt);;All files (*)",
        )
        if not path:
            return
        try:
            sheet: str | int = 0
            options = None
            if path.lower().endswith((".csv", ".tsv", ".txt")):
                options_dialog = CSVOptionsDialog(path, self)
                if options_dialog.exec() != QDialog.DialogCode.Accepted:
                    return
                options = options_dialog.result
            if path.lower().endswith((".xlsx", ".xlsm", ".xls")):
                sheets = excel_sheet_names(path)
                if len(sheets) > 1:
                    choice, ok = QInputDialog.getItem(self, "Select sheet", "Sheet", sheets, 0, False)
                    if not ok:
                        return
                    sheet = choice
            table = read_file(path, options=options, sheet_name=sheet)
        except Exception as exc:
            QMessageBox.critical(self, "Import failed", str(exc))
            return
        preview = ImportPreviewDialog(table, path, self)
        if preview.exec() != QDialog.DialogCode.Accepted or preview.result is None:
            return
        table = preview.result
        option_params = dict(options.__dict__) if options is not None else None
        self._add_table(
            table,
            operation="import_file",
            journal_params={"path": path, "sheet_name": sheet, "options": option_params},
            journal_title=f"Import {Path(path).name}",
        )
        self._log(f"Imported {len(table)} rows from {Path(path).name}")

    def _import_clipboard(self) -> None:
        text = QApplication.clipboard().text()
        try:
            table = read_clipboard()
        except Exception as exc:
            QMessageBox.critical(self, "Clipboard import failed", str(exc))
            return
        self._add_table(table, operation="clipboard", journal_params={"text": text}, journal_title="Import clipboard")
        self._log("Imported clipboard data")

    def _import_odbc(self) -> None:
        dialog = ODBCDialog(self.project, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result is not None:
            self._add_table(
                dialog.result,
                operation="odbc",
                journal_params={"profile": dialog.import_profile or {}, "query": dialog.import_query, "name": dialog.result.name},
                journal_title="Import ODBC",
            )
            self._log(f"Imported {len(dialog.result)} rows from ODBC")

    def _open_table_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Table",
            "",
            f"StatStudio table (*{TABLE_SUFFIX} *.stattable)",
        )
        if not path:
            return
        try:
            table = load_table(path)
        except Exception as exc:
            QMessageBox.critical(self, "Open table failed", str(exc))
            return
        table.name = self.project.unique_name(table.name)
        self._add_table(table, operation="load_table", journal_params={"path": path}, journal_title=f"Open table {Path(path).name}")
        self._log(f"Opened table {table.name} from {path}")

    def _save_table_as(self) -> None:
        table = self._require_table()
        if table is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Table As",
            f"{table.name}{TABLE_SUFFIX}",
            f"StatStudio table (*{TABLE_SUFFIX})",
        )
        if not path:
            return
        path = _path_with_suffix(path, TABLE_SUFFIX)
        try:
            saved = save_table(table, path)
        except Exception as exc:
            QMessageBox.critical(self, "Save table failed", str(exc))
            return
        self._log(f"Saved table {table.name} to {saved}")

    def _show_journal(self) -> None:
        from statstudio.ui.dialogs.script_dialogs import JournalDialog

        JournalDialog(self.project, self).exec()

    def _show_table_scripts(self) -> None:
        table = self._require_table()
        if table is None:
            return
        from statstudio.ui.dialogs.script_dialogs import TableScriptsDialog

        TableScriptsDialog(table, self.project, self.console, self).exec()
        self._mark_project_dirty()

    def _export_table(self) -> None:
        table = self._require_table()
        if table is None:
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Table",
            f"{table.name}.csv",
            "CSV (*.csv);;Tab-delimited (*.tsv *.txt);;Excel (*.xlsx);;Parquet (*.parquet);;JSON (*.json)",
        )
        if not path:
            return
        if not Path(path).suffix:
            suffix = ".xlsx" if "Excel" in selected_filter else ".parquet" if "Parquet" in selected_filter else ".json" if "JSON" in selected_filter else ".tsv" if "Tab-delimited" in selected_filter else ".csv"
            path = f"{path}{suffix}"
        try:
            export_table(table, path)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        self._log(f"Exported {table.name} to {path}")

    def _new_data_table(self) -> None:
        dialog = NewTableDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result is None:
            return
        self._add_table(dialog.result, operation="new_table", journal_title=f"Create table {dialog.result.name}")
        self._log(f"Created table {dialog.result.name}")

    def _add_rows(self) -> None:
        table = self._require_table()
        if table is None:
            return
        count, ok = QInputDialog.getInt(self, "Add Rows", "Number of blank rows", 10, 1, 100000)
        if not ok:
            return
        self._mutate_table(table, f"Add {count} rows", lambda: add_rows(table, count), operation="add_rows", journal_params={"count": count})

    def _confirm_discard_changes(self, action: str) -> bool:
        if not self._has_unsaved_changes():
            return True
        choice = QMessageBox.question(
            self,
            "Unsaved Changes",
            f"Save changes to {self.project.name!r} before {action}?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if choice == QMessageBox.StandardButton.Save:
            return self._save_project()
        return choice == QMessageBox.StandardButton.Discard

    def _mark_project_clean(self) -> None:
        self._project_dirty = False
        for table in self.project.tables:
            table.modified = False
        self._update_title()

    def _new_project(self) -> None:
        if not self._confirm_discard_changes("creating a new project"):
            return
        self._load_project_into_ui(Project())
        self.command_stack.clear()
        self._update_undo_actions()

    def _open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Project",
            "",
            f"StatStudio project (*{PROJECT_SUFFIX})",
        )
        if path:
            self._open_project_path(path)

    def _open_recent_project(self, path: str) -> None:
        if not Path(path).exists():
            choice = QMessageBox.question(
                self,
                "Recent Project",
                f"{path}\n\nThis project file is missing. Remove it from the recent list?",
            )
            if choice == QMessageBox.StandardButton.Yes:
                recent.forget_project(path)
                self._refresh_home()
            return
        self._open_project_path(path)

    def _open_project_path(self, path: str) -> None:
        if not self._confirm_discard_changes("opening another project"):
            return
        from statstudio.ui.jobs import start_job

        def opened(project: Project) -> None:
            self._load_project_into_ui(project, live_reports=False)
            self.command_stack.clear()
            self._update_undo_actions()
            recent.remember_project(path)
            self._refresh_home()
            self._show_workspace()

        def failed(message: str, details: str) -> None:
            QMessageBox.critical(self, "Open failed", f"{message}\n\n{details}".strip())

        start_job(
            self,
            "Opening Project",
            lambda token, progress: Project.load(path),
            on_result=opened,
            on_error=failed,
        )

    def _save_project(self) -> bool:
        if self.project.path is None:
            return self._save_project_as()
        self._flush_pending_report_changes()
        self.scripts_panel.commit_current()
        try:
            self.project.save(self.project.path)
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return False
        self._mark_project_clean()
        recent.remember_project(self.project.path)
        self._refresh_home()
        self._log(f"Saved project to {self.project.path}")
        return True

    def _save_project_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Project As",
            f"{self.project.name}{PROJECT_SUFFIX}",
            f"StatStudio project (*{PROJECT_SUFFIX})",
        )
        if not path:
            return False
        self._flush_pending_report_changes()
        self.scripts_panel.commit_current()
        try:
            self.project.save(path)
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return False
        self._mark_project_clean()
        recent.remember_project(path)
        self._refresh_home()
        self._log(f"Saved project to {path}")
        return True

    # --------------------------------------------------------------- tables
    def _table_script_name(self, table: DataTable, title: str) -> str:
        existing = {script.name for script in table.scripts}
        name = title.strip() or "Recorded script"
        if name not in existing:
            return name
        index = 2
        while f"{name} ({index})" in existing:
            index += 1
        return f"{name} ({index})"

    def _record_entry(
        self,
        *,
        kind: str,
        operation: str,
        title: str,
        source_tables,
        result_table: str,
        params: dict | None,
        code: str,
        table_code: str | None = None,
        link_table: DataTable | None = None,
        analysis_type: str = "",
        role: str = "source",
    ) -> JournalEntry:
        table = link_table
        data_hash = self._table_hash(table) if table is not None else ""
        entry = JournalEntry(
            kind=kind,
            operation=operation,
            title=title,
            source_tables=[name for name in source_tables if name],
            result_table=result_table,
            params=dict(params or {}),
            code=code,
            data_hashes={name: self._table_hash(t) for name, t in ((item.name, item) for item in self.project.tables) if name in set(source_tables)},
        )
        self.project.add_journal(entry)
        self._mark_project_dirty()
        if table is not None and code.strip() and not code.lstrip().startswith("# No replay"):
            table.scripts.append(
                TableScript(
                    name=self._table_script_name(table, title),
                    code=table_code if table_code is not None else code,
                    analysis_type=analysis_type,
                    params=dict(params or {}),
                    journal_id=entry.id,
                    data_hash=data_hash,
                    role=role,
                )
            )
        self._refresh_project_tree()
        return entry

    def _record_table_operation(
        self,
        *,
        operation: str,
        title: str,
        source_tables,
        result_table: str,
        params: dict,
        link_table: DataTable | None,
        role: str = "result",
    ) -> JournalEntry:
        code = scripting.operation_code(operation, params, source_tables, result_table)
        table_code = None
        if (
            link_table is not None
            and operation in scripting.INPLACE_OPERATIONS
            and result_table == link_table.name
        ):
            table_code = scripting.operation_code(
                operation,
                params,
                source_tables,
                result_table,
                source_expression="table",
                target_expression="table",
            )
        return self._record_entry(
            kind="data_prep",
            operation=operation,
            title=title,
            source_tables=source_tables,
            result_table=result_table,
            params=params,
            code=code,
            table_code=table_code,
            link_table=link_table,
            role=role,
        )

    def _add_table(
        self,
        table: DataTable,
        *,
        operation: str | None = None,
        journal_params: dict | None = None,
        source_tables=None,
        journal_title: str | None = None,
    ) -> DataTable:
        self.project.add_table(table)
        self._mark_project_dirty()
        self.open_table_view(table)
        if operation:
            self._record_table_operation(
                operation=operation,
                title=journal_title or f"Create {table.name}",
                source_tables=list(source_tables or []),
                result_table=table.name,
                params=dict(journal_params or {}),
                link_table=table,
            )
        self._refresh_project_tree()
        return table

    def apply_script_outcome(self, outcome, selected_table: DataTable | None = None) -> None:
        snapshots = {table.name: table for table in outcome.tables}
        selected_snapshot = getattr(outcome, "selected", None)
        if selected_table is not None and selected_snapshot is not None:
            restore_table(selected_table, selected_snapshot)
        for live in list(self.project.tables):
            if selected_table is not None and selected_snapshot is not None and live is selected_table:
                continue
            snapshot = snapshots.get(live.name)
            if snapshot is None:
                document = self._table_documents.pop(live, None)
                if document is not None:
                    self._close_document(document)
                self.project.remove_table(live)
            else:
                restore_table(live, snapshot)
        for name, snapshot in snapshots.items():
            if self.project.find_table(name) is None:
                self.project.add_table(snapshot)
                self.open_table_view(snapshot)
        for table in list(self.project.tables):
            if table in self._table_documents:
                self._refresh_table(table)
        self.command_stack.clear()
        self._update_undo_actions()
        self._hash_cache.clear()
        self._mark_project_dirty()
        self._refresh_project_tree()

    def _refresh_table(self, table: DataTable) -> None:
        view = self.table_views.get(table)
        if view is not None:
            view.refresh()
        document = self._table_documents.get(table)
        if document is not None:
            document.set_title(table.name)
            document.refresh_bars()
        sub = self._table_windows.get(table)
        if sub is not None:
            sub.setWindowTitle(table.name)
        self._refresh_project_tree()
        self._refresh_plot_page(table)
        self._update_status_context()

    def _refresh_plot_page(self, table: DataTable) -> None:
        for page in self._plot_pages_for_table(table):
            for plot in page.result.plots:
                if plot.data is not None:
                    plot.row_styles = {row_id: table.row_state(row_id) for row_id in plot_row_ids(plot) or []}
            page.refresh()
            self._update_plot_report(page)

    def _refresh_all(self) -> None:
        for table, view in list(self.table_views.items()):
            view.refresh()
        self._refresh_project_tree()

    def _restore_table(self, table: DataTable, snapshot: DataTable) -> None:
        restore_table(table, snapshot)
        self._hash_cache.clear()
        self._refresh_table(table)

    def _mutate_table(
        self,
        table: DataTable,
        label: str,
        func,
        *,
        operation: str | None = None,
        journal_params: dict | None = None,
    ) -> bool:
        before = table.copy()
        try:
            outcome = func()
        except Exception as exc:
            restore_table(table, before)
            self._refresh_table(table)
            QMessageBox.critical(self, "Operation failed", str(exc))
            return False
        if outcome is False:
            self._refresh_table(table)
            return False
        entry: JournalEntry | None = None
        if operation:
            entry = self._record_table_operation(
                operation=operation,
                title=label,
                source_tables=[table.name],
                result_table=table.name,
                params=dict(journal_params or {}),
                link_table=table,
                role="result",
            )
        after = table.copy()

        def undo() -> None:
            if entry is not None:
                entry.undone = True
            self._restore_table(table, before)

        def redo() -> None:
            if entry is not None:
                entry.undone = False
            self._restore_table(table, after)

        self.command_stack.record(label, undo, redo)
        self._hash_cache.clear()
        self._mark_project_dirty()
        self._refresh_table(table)
        self._update_undo_actions()
        self._log(label)
        return True

    def _undo(self) -> None:
        label = self.command_stack.undo()
        if label:
            self._log(f"Undo: {label}")
        self._update_undo_actions()
        self._update_title()

    def _redo(self) -> None:
        label = self.command_stack.redo()
        if label:
            self._log(f"Redo: {label}")
        self._update_undo_actions()
        self._update_title()

    def _update_undo_actions(self) -> None:
        self.undo_action.setEnabled(self.command_stack.can_undo())
        self.redo_action.setEnabled(self.command_stack.can_redo())
        self.undo_action.setText(f"Undo {self.command_stack.undo_label()}" if self.command_stack.can_undo() else "Undo")
        self.redo_action.setText(f"Redo {self.command_stack.redo_label()}" if self.command_stack.can_redo() else "Redo")

    def _rename_column(self) -> None:
        table = self._require_table()
        if table:
            column = self._ask_column(table, "Rename Column")
            if column:
                self._rename_column_for(table, column)

    def _rename_column_for(self, table: DataTable, column: str) -> None:
        new_name, ok = QInputDialog.getText(self, "Rename Column", "New name", text=column)
        if not ok or not new_name.strip() or new_name.strip() == column:
            return
        self._mutate_table(
            table,
            f"Rename {column}",
            lambda: table.rename_column(column, new_name.strip()),
            operation="rename_column",
            journal_params={"old": column, "new": new_name.strip()},
        )

    def _column_properties_current(self) -> None:
        table = self._require_table()
        if table:
            column = self._ask_column(table, "Column Properties")
            if column:
                self._column_properties(table, column)

    def _column_manager(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = ColumnManagerDialog(table, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.result:
            return
        changes = dialog.result
        specs = changes.get("specs") or {}
        type_changes = {
            column: values.get("data_type", table.specs[column].data_type)
            for column, values in specs.items()
            if column in table.specs and values.get("data_type") != table.specs[column].data_type
        }
        if type_changes:
            proceed = QMessageBox.question(
                self,
                "Convert Columns",
                f"Convert {len(type_changes)} column(s) to a new data type?\nValues that cannot be parsed become missing.",
            )
            if proceed != QMessageBox.StandardButton.Yes:
                return
        lost = {"count": 0}

        def apply() -> None:
            for column, mapping in (changes.get("recodes") or {}).items():
                if not mapping or column not in table.data.columns:
                    continue
                recoded = recode_column(table, column, mapping, keep_unmapped=True)
                table.replace_column(column, recoded.data[column])
            for column, values in specs.items():
                if column not in table.specs:
                    continue
                spec = table.specs[column]
                if column in type_changes:
                    lost["count"] += table.convert_column(column, type_changes[column], values.get("modeling_type"))
                else:
                    spec.data_type = values.get("data_type", spec.data_type)
                    spec.modeling_type = dtypes.normalize_modeling_type(
                        spec.data_type, values.get("modeling_type", spec.modeling_type)
                    )
                spec.units = values.get("units", spec.units)
                spec.notes = values.get("notes", spec.notes)
                spec.format = values.get("format", spec.format)
                spec.missing_values = list(values.get("missing_values", spec.missing_values))
            table.recompute_formulas()
            table.modified = True

        if self._mutate_table(table, "Column Manager", apply, operation="column_manager", journal_params={"changes": changes}):
            if lost["count"]:
                self._log(f"Updated column definitions for {table.name}; {lost['count']} value(s) became missing")
            else:
                self._log(f"Updated column definitions for {table.name}")

    def _column_properties(self, table: DataTable, column: str) -> None:
        dialog = ColumnPropertiesDialog(table, column, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.result or {}
        current = table.specs[column]
        new_name = str(values.get("name", column)).strip()
        if not new_name:
            QMessageBox.critical(self, "Column properties", "Column name cannot be empty.")
            return
        if new_name != column and new_name in table.columns:
            QMessageBox.critical(self, "Column properties", f"Column {new_name!r} already exists.")
            return
        new_type = values.get("data_type", current.data_type)
        convert = new_type != current.data_type
        if convert:
            proceed = QMessageBox.question(
                self,
                "Convert Column",
                f"Convert {column!r} from {current.data_type} to {new_type}?\nValues that cannot be parsed become missing.",
            )
            if proceed != QMessageBox.StandardButton.Yes:
                return
        lost = {"count": 0}

        def apply() -> None:
            target = column
            if new_name != column:
                table.rename_column(column, new_name)
                target = new_name
            spec = table.specs[target]
            spec.units = values.get("units", spec.units)
            spec.notes = values.get("notes", spec.notes)
            spec.formula = values.get("formula") or None
            spec.format = values.get("format")
            spec.missing_values = list(values.get("missing_values") or [])
            if not spec.formula:
                table.formula_errors.pop(target, None)
            if convert:
                lost["count"] = table.convert_column(target, new_type, values.get("modeling_type"))
            else:
                spec.data_type = new_type
                spec.modeling_type = dtypes.normalize_modeling_type(
                    new_type, values.get("modeling_type", spec.modeling_type)
                )
            table.recompute_formulas()
            table.modified = True

        if self._mutate_table(table, f"Properties for {column}", apply) and convert and lost["count"]:
            self._log(f"Converted {column} to {new_type}; {lost['count']} value(s) became missing")

    def _hide_column(self) -> None:
        table = self._require_table()
        if table:
            column = self._ask_column(table, "Hide Column")
            if column:
                self._hide_column_for(table, column)

    def _hide_column_for(self, table: DataTable, column: str) -> None:
        self._mutate_table(table, f"Hide {column}", lambda: table.hidden_columns.add(column), operation="hide_column", journal_params={"column": column})

    def _delete_column(self) -> None:
        table = self._require_table()
        if table:
            column = self._ask_column(table, "Delete Column")
            if column:
                self._delete_column_for(table, column)

    def _delete_column_for(self, table: DataTable, column: str) -> None:
        if QMessageBox.question(self, "Delete Column", f"Delete column {column!r}?") != QMessageBox.StandardButton.Yes:
            return
        self._mutate_table(table, f"Delete {column}", lambda: table.drop_columns([column]), operation="delete_column", journal_params={"columns": [column]})

    def _ask_column(self, table: DataTable, title: str) -> str | None:
        column, ok = QInputDialog.getItem(self, title, "Column", table.columns, 0, False)
        return column if ok else None

    def _filter_rows(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = FilterDialog(table, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        expression = dialog.result
        self._mutate_table(table, "Filter rows", lambda: table.set_filter(expression), operation="filter", journal_params={"expression": expression})

    def _clear_filter(self) -> None:
        table = self._require_table()
        if table:
            self._clear_filter_for(table)

    def _clear_filter_for(self, table: DataTable) -> None:
        self._mutate_table(table, "Clear filter", lambda: table.set_filter(None), operation="clear_filter")

    def _apply_filter_for(self, table: DataTable, expression: str) -> None:
        expression = expression.strip()
        if not expression:
            self._clear_filter_for(table)
            return
        self._mutate_table(table, "Filter rows", lambda: table.set_filter(expression), operation="filter", journal_params={"expression": expression})

    def _apply_formula_for(self, table: DataTable, column: str, expression: str) -> None:
        if column not in table.specs:
            return
        expression = expression.strip()
        self._mutate_table(
            table,
            f"Formula for {column}",
            lambda: (table.set_formula(column, expression or None) or True),
            operation="set_formula",
            journal_params={"column": column, "formula": expression or None},
        )

    def _hide_selected(self) -> None:
        widget = self._active_table_view()
        if widget is None:
            self._require_table()
            return
        rows = widget.selected_row_ids()
        if rows:
            self._mutate_table(
                widget.table,
                "Hide rows",
                lambda: widget.table.set_hidden(rows, True),
                operation="hide_rows",
                journal_params={"rows": rows},
            )

    def _exclude_selected(self) -> None:
        widget = self._active_table_view()
        if widget is None:
            self._require_table()
            return
        rows = widget.selected_row_ids()
        if rows:
            self._set_excluded(widget.table, rows, True)

    def _set_excluded(self, table: DataTable, rows: list, excluded: bool) -> None:
        self._mutate_table(
            table,
            "Exclude rows" if excluded else "Include rows",
            lambda: table.set_excluded(rows, excluded),
            operation="exclude_rows" if excluded else "include_rows",
            journal_params={"rows": rows},
        )

    def _clear_exclusions(self) -> None:
        table = self._require_table()
        if table:
            self._clear_exclusions_for(table)

    def _clear_exclusions_for(self, table: DataTable) -> None:
        self._mutate_table(table, "Clear exclusions", table.clear_exclusions, operation="clear_exclusions")

    # ---------------------------------------------------------- table ops
    def _join_tables(self) -> None:
        table = self._require_table()
        if table is None or len(self.project.tables) < 2:
            if table is not None:
                QMessageBox.information(self, "Merge", "Open at least two data tables to merge.")
            return
        dialog = JoinDialog(self.project, table, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result is not None:
            self._add_table(
                dialog.result,
                operation="join",
                journal_params={
                    "how": dialog.how_combo.currentData(),
                    "left_on": dialog.left_keys.checked_items(),
                    "right_on": dialog.right_keys.checked_items(),
                },
                source_tables=[table.name, dialog.right_combo.currentData()],
            )

    def _append_tables(self) -> None:
        table = self._require_table()
        if table is None or len(self.project.tables) < 2:
            if table is not None:
                QMessageBox.information(self, "Append", "Open at least two data tables to append.")
            return
        dialog = AppendDialog(self.project, table, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result is not None:
            source_names = dialog.tables.checked_items()
            self._add_table(dialog.result, operation="append", source_tables=source_names)

    def _split_table(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = SplitDialog(table, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            for index, result in enumerate(dialog.result or []):
                self._add_table(result, operation="split", journal_params={"column": dialog.column_combo.currentData(), "index": index}, source_tables=[table.name])

    def _stack_table(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = StackDialog(table, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result is not None:
            self._add_table(dialog.result, operation="stack", journal_params={"id_columns": dialog.id_columns.checked_items(), "value_columns": dialog.value_columns.checked_items(), "variable_name": dialog.var_edit.text(), "value_name": dialog.value_edit.text()}, source_tables=[table.name])

    def _unstack_table(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = UnstackDialog(table, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result is not None:
            self._add_table(dialog.result, operation="unstack", journal_params={"index_columns": dialog.index_columns.checked_items(), "column_column": dialog.column_combo.currentData(), "value_column": dialog.value_combo.currentData(), "aggregate": dialog.aggregate_combo.currentText()}, source_tables=[table.name])

    def _transpose_table(self) -> None:
        table = self._require_table()
        if table is None:
            return
        try:
            result = transpose_table(table, f"{table.name} Transposed")
        except Exception as exc:
            QMessageBox.critical(self, "Transpose failed", str(exc))
            return
        self._add_table(result, operation="transpose", source_tables=[table.name])

    def _subset_columns(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = SubsetColumnsDialog(table, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result is not None:
            self._add_table(dialog.result, operation="subset", journal_params={"columns": dialog.columns.checked_items()}, source_tables=[table.name])

    def _current_selection(self) -> tuple[str, list] | None:
        widget = self._active_document()
        view = None
        if isinstance(widget, TableDocument):
            view = widget.view
        elif isinstance(widget, DataTableView):
            view = widget
        if view is not None:
            return view.table.name, view.selected_row_ids()
        return self._selection_state

    def _create_subset_from_selection(self) -> None:
        selection = self._current_selection()
        if not selection or not selection[1]:
            QMessageBox.information(
                self,
                "Create Subset",
                "Select rows in a plot (Brush Selection) or in a data table first.",
            )
            return
        table_name, row_ids = selection
        table = self.project.find_table(table_name) if table_name else None
        if table is None:
            table = self._require_table()
        if table is None:
            return
        valid = [row_id for row_id in row_ids if row_id in table.row_ids()]
        if not valid:
            QMessageBox.information(self, "Create Subset", "The selected rows are no longer available.")
            return
        try:
            subset = table.subset(rows=valid)
        except Exception as exc:
            QMessageBox.critical(self, "Create Subset", str(exc))
            return
        self._add_table(
            subset,
            operation="subset_rows",
            journal_params={"rows": valid},
            source_tables=[table.name],
            journal_title=f"Subset of {table.name}",
        )
        self._log(f"Created {subset.name} with {len(valid)} selected rows")

    def _save_predictions(self, result) -> None:
        session = getattr(result, "prediction_session", None)
        if session is None:
            QMessageBox.information(self, "Save Predictions", "Predictions are not available for this report.")
            return
        try:
            frame = session.to_frame()
        except Exception as exc:
            QMessageBox.critical(self, "Save Predictions", str(exc))
            return
        if frame is None or frame.height == 0:
            QMessageBox.information(self, "Save Predictions", "There are no rows to save.")
            return
        table = DataTable(frame, name=f"{result.title} Predictions")
        self._add_table(table, journal_title=f"Save predictions: {result.title}")
        self._log(f"Saved predictions for {result.title} as {table.name}")

    def _new_column(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = NewColumnDialog(table, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        name, data_type, default = dialog.result
        self._mutate_table(
            table,
            f"Add column {name}",
            lambda: add_empty_column(table, name, data_type, default),
            operation="add_column",
            journal_params={"name": name, "data_type": data_type, "default": default},
        )

    def _formula_column(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = FormulaDialog(table, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        name, formula = dialog.result
        self._mutate_table(
            table,
            f"Formula column {name}",
            lambda: add_formula_column(table, name, formula),
            operation="formula",
            journal_params={"name": name, "formula": formula},
        )

    def _recode_column(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = RecodeDialog(table, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result is not None:
            result = dialog.result
            result.name = f"{table.name} Recoded"
            self._add_table(
                result,
                operation="recode",
                journal_params={"column": dialog.column_combo.currentData(), "mapping": dialog._mapping(), "default": dialog._parse_value(dialog.default_edit.text()) if dialog.default_edit.text() else None, "new_name": dialog.new_name_edit.text() or None, "keep_unmapped": not bool(dialog.default_edit.text())},
                source_tables=[table.name],
            )

    def _boxcox_column(self) -> None:
        table = self._require_table()
        if table is None:
            return
        columns = [column for column in table.columns if dtypes.is_numeric(table.data[column].dtype)]
        if not columns:
            QMessageBox.information(self, "Box-Cox Transform", "No numeric columns are available.")
            return
        column, ok = QInputDialog.getItem(self, "Box-Cox Transform", "Column", columns, 0, False)
        if not ok:
            return
        try:
            minimum = float(table._source_frame()[column].cast(pl.Float64, strict=False).min())
            shift = abs(minimum) + 1.0 if minimum <= 0 else 0.0
            result, lam = boxcox_column(table, column, shift=shift)
        except Exception as exc:
            QMessageBox.critical(self, "Box-Cox Transform", str(exc))
            return
        self._add_table(
            result,
            operation="boxcox",
            journal_params={"column": column, "shift": shift},
            source_tables=[table.name],
        )
        self._log(f"Box-Cox transform for {column}: lambda = {lam:.6g}")

    def _rank_column(self) -> None:
        table = self._require_table()
        if table is None:
            return
        columns = [column for column in table.columns if dtypes.is_numeric(table.data[column].dtype)]
        if not columns:
            return
        column, ok = QInputDialog.getItem(self, "Rank Column", "Column", columns, 0, False)
        if ok:
            self._add_table(rank_column(table, column), operation="rank", journal_params={"column": column, "method": "average"}, source_tables=[table.name])

    def _bin_column(self) -> None:
        table = self._require_table()
        if table is None:
            return
        columns = [column for column in table.columns if dtypes.is_numeric(table.data[column].dtype)]
        if not columns:
            return
        column, ok = QInputDialog.getItem(self, "Bin Column", "Column", columns, 0, False)
        if not ok:
            return
        bins, ok = QInputDialog.getInt(self, "Bin Column", "Number of bins", 5, 2, 100)
        if ok:
            self._add_table(bin_column(table, column, bins), operation="bin", journal_params={"column": column, "bins": bins}, source_tables=[table.name])

    def _text_to_columns(self) -> None:
        table = self._require_table()
        if table is None:
            return
        column, ok = QInputDialog.getItem(self, "Text to Columns", "Column", table.columns, 0, False)
        if not ok:
            return
        separator, ok = QInputDialog.getText(self, "Text to Columns", "Separator", text=",")
        if ok:
            self._add_table(text_to_columns(table, column, separator or ","), operation="text_to_columns", journal_params={"column": column, "separator": separator or ","}, source_tables=[table.name])

    def _replace_missing(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = MissingDialog(table, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result is not None:
            result = dialog.result
            result.name = f"{table.name} Missing Replaced"
            value_text = dialog.value_edit.text()
            try:
                value = float(value_text)
                if value.is_integer():
                    value = int(value)
            except ValueError:
                value = value_text
            self._add_table(
                result,
                operation="replace_missing",
                journal_params={"column": dialog.column_combo.currentData(), "value": value, "new_name": dialog.new_name_edit.text() or None},
                source_tables=[table.name],
            )

    # --------------------------------------------------------------- stats
    def _open_stats(self, dialog_class) -> None:
        table = self._require_table()
        if table is None:
            return
        self._open_stats_for(table, dialog_class)

    def _open_prediction_profiler(self) -> None:
        table = self._require_table()
        if table is None:
            return
        info = stats_pkg.doe.design_info(table) or {}
        dialog_class = ProfilerDialog if info else RegressionProfilerDialog
        self._open_stats_for(table, dialog_class)

    def _open_multi_response_optimization(self) -> None:
        table = self._require_table()
        if table is None:
            return
        info = stats_pkg.doe.design_info(table) or {}
        dialog_class = MultiResponseDialog if info else RegressionMultiResponseDialog
        self._open_stats_for(table, dialog_class)

    def _open_stats_for(self, table: DataTable, dialog_class, params: dict | None = None, kind: str | None = None) -> None:
        dialog = dialog_class(table, self)
        if kind:
            try:
                dialog.apply_kind(kind)
            except Exception as exc:
                self._log(f"Could not restore analysis type: {exc}")
        if params:
            try:
                dialog.apply_params(params)
            except Exception as exc:
                self._log(f"Could not restore analysis parameters: {exc}")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        result = dialog.result
        if result is None:
            return
        self.show_result(
            result,
            lambda: self._open_stats_for(table, dialog_class, dict(result.params), result.analysis_type),
        )

    def _primary_plot_kinds(self, analysis_type: str) -> list[str]:
        return {
            "fit_y_by_x": ["scatter", "box"],
            "linear_regression": ["actual_predicted", "scatter"],
            "polynomial_regression": ["actual_predicted", "scatter"],
            "stepwise_regression": ["actual_predicted", "scatter"],
            "distribution_summary": ["histogram", "density", "box"],
            "distribution_fit": ["histogram", "density", "box"],
            "distribution_id": ["histogram", "density"],
            "predictive": ["importance", "actual_predicted"],
            "cart": ["actual_predicted", "confusion", "importance"],
            "random_forest": ["actual_predicted", "confusion", "importance"],
            "neural": ["actual_predicted", "confusion", "importance"],
            "svm": ["actual_predicted", "confusion", "importance"],
            "xgboost": ["actual_predicted", "confusion", "importance"],
            "naive_bayes": ["confusion"],
            "automl": ["model_comparison", "actual_predicted", "confusion", "importance"],
            "pca": ["pca_biplot", "scree"],
            "kmeans": ["cluster_scatter"],
            "hierarchical_clustering": ["dendrogram"],
            "bayesian_linear_regression": ["bayes_forest"],
            "bayesian_hierarchical_regression": ["bayes_caterpillar"],
            "bayesian_logistic_regression": ["bayes_forest"],
            "bayesian_two_sample": ["bayes_forest"],
            "bayesian_anova": ["bayes_forest"],
            "bayesian_optimization": ["actual_predicted"],
        }.get(analysis_type, [])

    def _profiler_keep_kinds(self, analysis_type: str) -> list[str]:
        if analysis_type == "control_chart":
            return ["control_chart"]
        if analysis_type in {
            "linear_regression",
            "logistic_regression",
            "glm",
            "polynomial_regression",
            "mixed_model",
            "gee",
            "stepwise_regression",
        }:
            return ["profiler"]
        if analysis_type in {
            "bayesian_linear_regression",
            "bayesian_hierarchical_regression",
            "bayesian_logistic_regression",
            "bayesian_two_sample",
            "bayesian_anova",
        }:
            return ["bayes_trace", "bayes_forest", "bayes_posterior", "bayes_ppc"]
        if analysis_type == "bayesian_optimization":
            return ["contour", "bar"]
        if analysis_type == "pca":
            return ["scree", "correlation_heatmap"]
        if analysis_type in {
            "predictive",
            "cart",
            "random_forest",
            "neural",
            "naive_bayes",
            "svm",
            "xgboost",
            "automl",
        }:
            return [
                "confusion",
                "roc",
                "roc_ovr",
                "pr_curve",
                "calibration",
                "importance",
                "shap_importance",
                "shap_summary",
                "shap_waterfall",
                "line",
                "actual_predicted",
                "model_comparison",
                "residual_fitted",
                "residual_order",
                "qq",
                "cv_scores",
                "tree",
                "learning_curve",
                "partial_dependence",
            ]
        return []

    def show_result(self, result, rerun=None):
        from statstudio.ui.reports.report_view import ReportView

        table = self.project.find_table(getattr(result, "source_table", "") or "")
        linked = None
        if table is not None:
            def linked(rows, t=table):
                self._linked_selection(t.name, rows)

        try:
            analysis_type = getattr(result, "analysis_type", "")
            result.defer_extra_plots(
                self._primary_plot_kinds(analysis_type),
                self._profiler_keep_kinds(analysis_type),
            )
        except Exception as exc:
            self._log(f"Could not defer extra plots: {exc}")

        record_holder: dict = {"record": None}

        report_timer = QTimer(self)
        report_timer.setSingleShot(True)
        report_timer.setInterval(200)
        view_holder: dict = {"view": None}

        def replay_code() -> str:
            return scripting.analysis_code(result, "table") if table is not None else ""

        def flush_report_change() -> None:
            record = record_holder.get("record")
            if record is None or all(record is not item for item in self.project.reports):
                return
            record.html = result.to_html(include_plots=True)
            record.code = replay_code()
            view = view_holder.get("view")
            if view is not None:
                try:
                    view.code = record.code
                except RuntimeError:
                    view_holder["view"] = None
            self._persist_report_state(record, result)

        def flush_and_clear() -> None:
            report_timer.stop()
            flush_report_change()
            self._discard_report_flush(flush_and_clear)

        def report_changed() -> None:
            record = record_holder.get("record")
            if record is not None:
                self._persist_report_state(record, result)
            report_timer.start()

        report_timer.timeout.connect(flush_and_clear)
        self._register_report_flush(flush_and_clear)

        code = (
            scripting.analysis_code(result, "table")
            if table is not None
            else "# No source table is available for this replay."
        )
        view = ReportView(
            result,
            rerun=rerun,
            linked_selection=linked,
            code=code,
            table=table,
            report_changed=report_changed,
            create_subset=self._create_subset_from_selection,
            save_predictions=lambda: self._save_predictions(result),
        )
        view_holder["view"] = view
        self._add_document(view, result.title)
        self.report_views.append(view)
        try:
            record = ReportRecord(
                title=result.title,
                html=result.to_html(include_plots=True),
                kind=result.analysis_type,
                source_table=result.source_table,
                params=dict(result.params),
                data_hash=self._table_hash(table) if table is not None else "",
                code=code,
            )
            record_holder["record"] = record
            view.report_record = record
            self.project.add_report(record)
            if table is not None:
                cumulative = scripting.analysis_code(
                    result,
                    f"_tables[{scripting.literal(table.name)}]",
                )
                self._record_entry(
                    kind="analysis",
                    operation=result.analysis_type,
                    title=result.title,
                    source_tables=[table.name],
                    result_table="",
                    params=dict(result.params),
                    code=cumulative,
                    table_code=code,
                    link_table=table,
                    analysis_type=result.analysis_type,
                    role="analysis",
                )
        except Exception as exc:
            self._log(f"Could not store report: {exc}")
        self._mark_project_dirty()
        self._refresh_project_tree()
        self._log(f"Analysis complete: {result.title}")
        return view

    # ----------------------------------------------------------------- DOE
    def _create_doe(self, design_type: str) -> None:
        dialog = DOEDesignDialog(self, design_type)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result is None:
            return
        self._add_table(
            dialog.result,
            operation="doe_design",
            journal_params={"spec": dialog.design_spec()},
            journal_title=f"Create {design_type} design {dialog.result.name}",
        )
        self._log(f"Created {design_type} design with {len(dialog.result)} runs")

    def _create_custom_doe(self) -> None:
        dialog = CustomDesignDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result is None:
            return
        table = dialog.result
        spec = dict((table.metadata.get("design") or {}).get("spec") or {})
        self._add_table(
            table,
            operation="custom_design",
            journal_params={"spec": spec},
            journal_title=f"Create custom design {table.name}",
        )
        self._log(f"Created custom design with {len(table)} runs")

    # --------------------------------------------------------------- graphs
    def _open_plot(self) -> None:
        table = self._require_table()
        if table is None:
            return
        self._open_plot_for(table)

    def _open_plot_kind(self, kind: str) -> None:
        table = self._require_table()
        if table is None:
            return
        self._open_plot_for(table, kind)

    def _open_plot_for(self, table: DataTable, default_kind: str | None = None) -> None:
        dialog = PlotDialog(table, self, default_kind)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result is None:
            return
        self._show_plot_result(table, dialog.result)

    def _column_switcher(self) -> None:
        page = self._active_document()
        if page not in self._plot_records:
            page = self._plot_page_for_table(self._current_table())
        if page is None:
            QMessageBox.information(self, "Column Switcher", "Create a graph for this table first.")
            return
        self._open_column_switcher(page)

    def _open_column_switcher(self, page) -> None:
        if page is None or not page.result.plots:
            QMessageBox.information(self, "Column Switcher", "Create a graph for this table first.")
            return
        table = self._page_table(page)
        if table is None:
            QMessageBox.information(self, "Column Switcher", "The data table for this graph is no longer available.")
            return
        dialog = ColumnSwitcherDialog(table, page.result.plots, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.result:
            return
        for spec, params in zip(page.result.plots, dialog.result):
            spec.params = params
        page.refresh()
        self._update_plot_report(page)
        self._refresh_project_tree()
        self._log(f"Switched graph columns for {table.name}")

    def _show_plot_result(self, table: DataTable, result: AnalysisResult) -> None:
        from statstudio.ui.reports.report_view import ReportView

        title = self._next_plot_page_title(table)
        page_result = AnalysisResult(
            title=title,
            analysis_type="plot_page",
            source_table=table.name,
            summary=f"Graphs of {table.name}.",
        )
        page_result.plots.extend(result.plots)

        def linked(rows, t=table):
            self._linked_selection(t.name, rows)

        holder: dict = {}

        def report_changed(*_args):
            page = holder.get("page")
            if page is not None:
                self._update_plot_report(page)

        def switch_columns(*_args):
            page = holder.get("page")
            if page is not None:
                self._open_column_switcher(page)

        page = ReportView(
            page_result,
            linked_selection=linked,
            table=table,
            report_changed=report_changed,
            column_switcher=switch_columns,
            create_subset=self._create_subset_from_selection,
            defer_plots=len(page_result.plots) > 1,
        )
        holder["page"] = page
        self._add_document(page, page_result.title)
        self.report_views.append(page)
        record = ReportRecord(
            title=page_result.title,
            html="",
            kind="plot_page",
            source_table=table.name,
            params={"plots": len(page_result.plots)},
            data_hash=self._table_hash(table),
        )
        self.project.add_report(record)
        self._plot_records[page] = record
        page.report_record = record
        self._record_plot_code(table, result)
        self._update_plot_report(page)
        self._refresh_project_tree()
        self._log(f"Added graph to {table.name} plot page")

    def _record_plot_code(self, table: DataTable, result: AnalysisResult) -> None:
        code = scripting.analysis_code(result, "table")
        cumulative = scripting.analysis_code(result, f"_tables[{scripting.literal(table.name)}]")
        self._record_entry(
            kind="analysis",
            operation="plot",
            title=result.title or "Graph",
            source_tables=[table.name],
            result_table="",
            params=dict(result.params),
            code=cumulative,
            table_code=code,
            link_table=table,
            analysis_type="plot",
            role="analysis",
        )
        self._log(f"Recorded graph script for {table.name}")

    def _report_html(self, record: ReportRecord, interactive: bool = False) -> str:
        if record.kind == "plot_page":
            for page, plot_record in self._plot_records.items():
                if plot_record is record:
                    return page.result.to_html(include_plots=True, interactive=interactive)
            page_result, _table = self._plot_page_result(record)
            if page_result is not None:
                local_filter = (record.params or {}).get("local_filter", "") or ""
                if local_filter:
                    for plot in page_result.plots:
                        try:
                            data, ids = filtered_plot_data(plot.data, plot.row_ids, local_filter)
                            plot.data = data
                            plot.row_ids = ids
                        except Exception:
                            continue
                return page_result.to_html(include_plots=True, interactive=interactive)
        if interactive:
            try:
                result = self._recompute_record(record)
            except Exception:
                result = None
            if result is not None:
                self._apply_recomputed_record(record, result)
                return result.to_html(include_plots=True, interactive=True)
        return record.html

    def _update_plot_report(self, page) -> None:
        record = self._plot_records.get(page)
        if record is None:
            return
        record.html = ""
        self._mark_project_dirty()
        record.params = {
            "plots": len(page.result.plots),
            "local_filter": getattr(page, "local_filter", "") or "",
            "specs": [
                {
                    "kind": plot.kind,
                    "params": dict(plot.params),
                    "title": plot.title,
                    "row_ids": page.base_row_ids(plot)
                    if page.base_row_ids(plot) is not None
                    else (list(plot.row_ids) if plot.row_ids is not None else None),
                    "include_in_report": plot.include_in_report,
                }
                for plot in page.result.plots
            ],
        }
        self._store_report_ui(page.result, record.params)

    # ------------------------------------------------------- table editing
    def _unhide_columns(self) -> None:
        table = self._require_table()
        if table is None:
            return
        self._mutate_table(table, "Unhide columns", lambda: unhide_all_columns(table))

    def _paste_into_table(self, with_names: bool) -> None:
        view = self._active_table_view()
        if view is None:
            self._require_table()
            return
        table = view.table
        if table.row_filter or table.sort_spec or table.hidden_columns:
            QMessageBox.information(
                self,
                "Paste Data",
                "Clear row filters, sorting, and hidden columns before pasting into the grid.",
            )
            return
        text = QApplication.clipboard().text()
        if not text.strip():
            QMessageBox.information(self, "Paste Data", "The clipboard is empty.")
            return
        dialog = PasteDialog(text, self, default_header=with_names)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result is None:
            return
        frame = dialog.result
        if frame.height == 0 and frame.width == 0:
            return
        header_check = getattr(dialog, "header_check", None)
        use_names = header_check.isChecked() if header_check is not None else with_names
        index = view.currentIndex()
        start_row = index.row() if index.isValid() else 0
        start_col = index.column() if index.isValid() else 0

        def apply() -> None:
            paste_frame(table, frame, start_row, start_col, use_names)

        if self._mutate_table(
            table,
            "Paste data",
            apply,
            operation="paste",
            journal_params={
                "records": frame.to_dicts(),
                "columns": [str(column) for column in frame.columns],
                "start_row": start_row,
                "start_col": start_col,
                "use_names": use_names,
            },
        ):
            self._log(f"Pasted {len(frame)} row(s) into {table.name}")

    def _find_replace(self) -> None:
        table = self._require_table()
        if table is not None:
            self._find_replace_for(table)

    def _find_replace_for(self, table: DataTable) -> None:
        dialog = FindReplaceDialog(table, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.result:
            return
        columns, find, replace, regex, match_case, whole_cell = dialog.result
        self._mutate_table(
            table,
            "Find and replace",
            lambda: self._report_replacements(find_replace(table, columns, find, replace, regex=regex, match_case=match_case, whole_cell=whole_cell)),
            operation="find_replace",
            journal_params={"columns": columns, "find": find, "replace": replace, "regex": regex, "match_case": match_case, "whole_cell": whole_cell},
        )

    def _report_replacements(self, count: int) -> None:
        self._log(f"Replaced {count} cell(s)")

    def _duplicate_selected_rows(self) -> None:
        widget = self._active_table_view()
        if widget is not None:
            self._duplicate_rows(widget.table, widget.selected_row_ids())
        else:
            self._require_table()

    def _duplicate_rows(self, table: DataTable, rows: list) -> None:
        if not rows:
            QMessageBox.information(self, "Duplicate Rows", "Select one or more rows first.")
            return
        self._mutate_table(table, "Duplicate rows", lambda: duplicate_rows(table, rows), operation="duplicate_rows", journal_params={"rows": rows})

    def _delete_selected_rows(self) -> None:
        widget = self._active_table_view()
        if widget is not None:
            self._delete_rows_for(widget.table, widget.selected_row_ids())
        else:
            self._require_table()

    def _delete_rows_for(self, table: DataTable, rows: list) -> None:
        if not rows:
            QMessageBox.information(self, "Delete Rows", "Select one or more rows first.")
            return
        if QMessageBox.question(self, "Delete Rows", f"Delete {len(rows)} row(s)?") != QMessageBox.StandardButton.Yes:
            return
        self._mutate_table(table, "Delete rows", lambda: delete_rows(table, rows), operation="delete_rows", journal_params={"rows": rows})

    def _move_column(self, table: DataTable, column: str, offset: int) -> None:
        self._mutate_table(table, "Move column", lambda: move_column(table, column, offset), operation="move_column", journal_params={"column": column, "offset": offset})

    def _sort_columns(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = SortDialog(table, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result is None:
            return
        view = self.table_views.get(table)
        if view is not None:
            view.model().apply_sort(dialog.result)

    def _record_sort(self, table: DataTable, old: list, new: list) -> None:
        scripts_before = list(table.scripts)
        entry = self._record_table_operation(
            operation="sort",
            title=f"Sort {table.name}",
            source_tables=[table.name],
            result_table=table.name,
            params={"spec": [[column, bool(ascending)] for column, ascending in new]},
            link_table=table,
        )
        scripts_after = list(table.scripts)

        def apply(spec: list) -> None:
            table.sort_by(spec)
            table.modified = True
            self._refresh_table(table)
            self._update_title()

        def undo() -> None:
            entry.undone = True
            table.scripts[:] = scripts_before
            apply(old)

        def redo() -> None:
            entry.undone = False
            table.scripts[:] = scripts_after
            apply(new)

        self.command_stack.record("Sort", undo, redo)
        self._mark_project_dirty()
        self._update_undo_actions()

    # ------------------------------------------------------- extra actions
    def _load_sample(self, name: str) -> None:
        try:
            table = load_sample(name)
        except Exception as exc:
            QMessageBox.critical(self, "Sample data", str(exc))
            return
        self._add_table(table, operation="sample", journal_params={"sample": name}, journal_title=f"Load sample {name}")
        self._log(f"Loaded sample data: {name}")

    def _rename_table(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = RenameTableDialog(table.name, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._rename_table_to(table, dialog.result)

    def _rename_table_to(self, table: DataTable, name: str) -> None:
        old_name = table.name
        try:
            self.project.rename_table(table, name)
        except Exception as exc:
            QMessageBox.critical(self, "Rename failed", str(exc))
            return
        rename_entry = self._record_table_operation(
            operation="rename_table",
            title=f"Rename table {old_name}",
            source_tables=[old_name],
            result_table=table.name,
            params={"old": old_name},
            link_table=table,
        )
        old_ref = f"_tables[{scripting.literal(old_name)}]"
        new_ref = f"_tables[{scripting.literal(table.name)}]"
        for script in table.scripts:
            script.code = (script.code or "").replace(old_ref, new_ref)
        for code in list(self.project.scripts):
            self.project.scripts[code] = self.project.scripts[code].replace(old_ref, new_ref)
        for entry in self.project.journal:
            if entry is rename_entry:
                continue
            entry.code = (entry.code or "").replace(old_ref, new_ref)
        for record in self.project.reports:
            if record.source_table == old_name:
                record.source_table = table.name
            record.code = (record.code or "").replace(old_ref, new_ref)
        for page in self._plot_pages_for_table(table):
            title = self._next_plot_page_title(table)
            page.result.title = title
            page.result.source_table = table.name
            page.title_label.setText(title)
            record = self._plot_records.get(page)
            if record is not None:
                record.title = title
                record.source_table = table.name
        self._refresh_table(table)
        self._update_title()

    def _duplicate_table(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = DuplicateTableDialog(f"{table.name} Copy", self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            clone = self.project.duplicate_table(table, dialog.result)
        except Exception as exc:
            QMessageBox.critical(self, "Duplicate failed", str(exc))
            return
        self.open_table_view(clone)
        self._record_table_operation(
            operation="duplicate_table",
            title=f"Duplicate table {table.name}",
            source_tables=[table.name],
            result_table=clone.name,
            params={},
            link_table=clone,
        )
        self._refresh_project_tree()

    def _delete_table(self) -> None:
        table = self._require_table()
        if table is None:
            return
        self._delete_table_checked(table, confirm=True)

    def _delete_table_now(self, table: DataTable) -> None:
        self._delete_table_checked(table, confirm=True)

    def _delete_table_checked(self, table: DataTable, confirm: bool) -> None:
        if len(self.project.tables) <= 1:
            QMessageBox.information(self, "Delete Table", "At least one table must remain.")
            return
        if confirm:
            if QMessageBox.question(self, "Delete Table", f"Delete table {table.name!r}?") != QMessageBox.StandardButton.Yes:
                return
        document = self._table_documents.pop(table, None)
        self.table_views.pop(table, None)
        self._table_windows.pop(table, None)
        for page in self._plot_pages_for_table(table):
            self._plot_records.pop(page, None)
            self._close_document(page)
        if document is not None:
            if self._last_table_view is document.view:
                self._last_table_view = None
            self._close_document(document)
        name = table.name
        self.project.reports = [
            record
            for record in self.project.reports
            if not (record.kind == "plot_page" and record.source_table == name)
        ]
        self.project.remove_table(table)
        self.command_stack.clear()
        self._update_undo_actions()
        self._record_entry(
            kind="data_prep",
            operation="delete_table",
            title=f"Delete table {name}",
            source_tables=[name],
            result_table="",
            params={"name": name},
            code=scripting.operation_code("delete_table", {"name": name}, [name], name),
            link_table=None,
        )
        self._mark_project_dirty()
        self._refresh_project_tree()
        self._log(f"Deleted table {name}")

    def _delete_document(self, widget: QWidget | None = None) -> None:
        widget = widget or self._active_document()
        if widget is None:
            return
        record = getattr(widget, "report_record", None)
        if record is not None:
            self._delete_report(record)
            return
        if isinstance(widget, TableDocument):
            self._delete_table_now(widget.table)
            return
        if isinstance(widget, DataTableView):
            self._delete_table_now(widget.table)
            return
        self._close_document(widget)

    def _delete_report(self, record: ReportRecord) -> None:
        if all(item is not record for item in self.project.reports):
            return
        if QMessageBox.question(self, "Delete Report", f"Delete report {record.title!r}?") != QMessageBox.StandardButton.Yes:
            return
        for widget in list(self._windows):
            if getattr(widget, "report_record", None) is record:
                self._close_document(widget)
        for page, rec in list(self._plot_records.items()):
            if rec is record:
                self._plot_records.pop(page, None)
                self._close_document(page)
        self.project.remove_report(record)
        self._mark_project_dirty()
        self._refresh_project_tree()
        self._log(f"Deleted report {record.title!r}")

    def _mark_project_dirty(self) -> None:
        self._project_dirty = True
        self._hash_cache.clear()
        self._update_title()

    def _standardize_columns(self) -> None:
        table = self._require_table()
        if table is None:
            return
        dialog = StandardizeDialog(table, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.result:
            return
        columns, suffix = dialog.result
        self._mutate_table(table, "Standardize columns", lambda: standardize_columns(table, columns, suffix), operation="standardize", journal_params={"columns": columns, "suffix": suffix})

    def _label_rows(self, table: DataTable, rows: list) -> None:
        label, ok = QInputDialog.getText(self, "Label Rows", "Label")
        if not ok:
            return
        self._mutate_table(table, "Label rows", lambda: table.set_labels(rows, label))

    def _record_structure_edit(self, table: DataTable, before: DataTable) -> None:
        after = table.copy()

        def undo() -> None:
            restore_table(table, before)
            self._refresh_table(table)
            self._update_title()

        def redo() -> None:
            restore_table(table, after)
            self._refresh_table(table)
            self._update_title()

        self.command_stack.record("Resize table", undo, redo)
        self._hash_cache.clear()
        self._mark_project_dirty()
        self._update_undo_actions()

    def _record_cell_edit(self, table: DataTable, row_id, column: str, old, new) -> None:
        scripts_before = list(table.scripts)
        entry = self._record_table_operation(
            operation="cell_edit",
            title=f"Edit {column}",
            source_tables=[table.name],
            result_table=table.name,
            params={"row": row_id, "column": column, "value": new},
            link_table=table,
        )
        scripts_after = list(table.scripts)

        def apply(value) -> None:
            if row_id in table.row_ids() and column in table.columns:
                table.set_cells([(row_id, column, value)], parse=False)
                self._refresh_table(table)
                self._update_title()

        def undo() -> None:
            entry.undone = True
            table.scripts[:] = scripts_before
            apply(old)

        def redo() -> None:
            entry.undone = False
            table.scripts[:] = scripts_after
            apply(new)

        self.command_stack.record(f"Edit {column}", undo, redo)
        self._hash_cache.clear()
        self._mark_project_dirty()
        self._refresh_plot_page(table)
        self._update_undo_actions()

    def _design_diagnostics(self) -> None:
        table = self._require_table()
        if table is None:
            return
        try:
            result = stats_pkg.doe.design_diagnostics(table)
        except Exception as exc:
            QMessageBox.information(self, "Design Diagnostics", str(exc))
            return
        self.show_result(result)

    def _assign_blocks(self) -> None:
        table = self._require_table()
        if table is None:
            return
        count, ok = QInputDialog.getInt(self, "Assign Blocks", "Number of blocks", 2, 1, 100)
        if not ok:
            return
        try:
            blocked = stats_pkg.doe.assign_blocks(table, count)
        except Exception as exc:
            QMessageBox.critical(self, "Assign Blocks", str(exc))
            return
        self._add_table(
            blocked,
            operation="assign_blocks",
            journal_params={"count": count},
            source_tables=[table.name],
            journal_title=f"Assign {count} blocks to {table.name}",
        )

    def _fold_over_design(self) -> None:
        table = self._require_table()
        if table is None:
            return
        try:
            folded = stats_pkg.doe.fold_over(table)
        except Exception as exc:
            QMessageBox.critical(self, "Fold Over", str(exc))
            return
        self._add_table(folded)

    def _fold_one_factor(self) -> None:
        table = self._require_table()
        if table is None:
            return
        factors = stats_pkg.doe.design_factors(table)
        if not factors:
            QMessageBox.information(self, "Fold One Factor", "This table has no DOE design metadata.")
            return
        name, ok = QInputDialog.getItem(self, "Fold One Factor", "Factor", [factor.name for factor in factors], 0, False)
        if not ok:
            return
        try:
            folded = stats_pkg.doe.fold_factor(table, name)
        except Exception as exc:
            QMessageBox.critical(self, "Fold One Factor", str(exc))
            return
        self._add_table(folded)

    def _replicate_design(self) -> None:
        table = self._require_table()
        if table is None:
            return
        count, ok = QInputDialog.getInt(self, "Replicate Design", "Replicates", 2, 1, 100)
        if not ok:
            return
        try:
            replicated = stats_pkg.doe.replicate_design(table, count)
        except Exception as exc:
            QMessageBox.critical(self, "Replicate Design", str(exc))
            return
        self._add_table(replicated)

    def _add_axial_points(self) -> None:
        table = self._require_table()
        if table is None:
            return
        alpha, ok = QInputDialog.getDouble(self, "Add Axial Points", "Axial distance (coded)", 2.0, 0.1, 100.0, 3)
        if not ok:
            return
        try:
            augmented = stats_pkg.doe.add_axial_points(table, alpha)
        except Exception as exc:
            QMessageBox.critical(self, "Add Axial Points", str(exc))
            return
        self._add_table(augmented)

    def _report_composer(self) -> None:
        dialog = ReportComposerDialog(
            self.project,
            self,
            html_resolver=self._report_html,
            interactive_resolver=lambda record: self._report_html(record, interactive=True),
        )
        dialog.exec()

    # ---------------------------------------------------------------- tools
    def _show_odbc_info(self) -> None:
        from statstudio.io import odbc

        drivers = odbc.available_drivers()
        dsns = odbc.available_dsns()
        text = "Drivers:\n" + ("\n".join(f"  {d}" for d in drivers) or "  (none)")
        text += "\n\nDSNs:\n" + ("\n".join(f"  {name}: {driver}" for name, driver in dsns.items()) or "  (none)")
        QMessageBox.information(self, "ODBC Drivers and DSNs", text)

    def _statstudio_help(self, topic_id: str | None = None) -> None:
        from shiboken6 import isValid

        from statstudio.ui.dialogs.help_dialog import FeatureHelpDialog

        dialog = self._help_dialog
        if dialog is None or not isValid(dialog):
            try:
                dialog = FeatureHelpDialog(parent=self, topic_id=topic_id)
            except Exception as exc:
                QMessageBox.critical(self, "Help unavailable", str(exc))
                return
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            dialog.destroyed.connect(self._help_dialog_destroyed)
            self._help_dialog = dialog
        elif topic_id:
            dialog.show_topic(topic_id)
        if dialog.isMinimized():
            dialog.showNormal()
        elif not dialog.isVisible():
            dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _help_dialog_destroyed(self, *_args) -> None:
        self._help_dialog = None

    def _about(self) -> None:
        QMessageBox.about(
            self,
            "About StatStudio",
            f"<h3>StatStudio {__version__}</h3>"
            "<p>A desktop environment for statistical analysis, visualization, and design of experiments.</p>"
            f"<p><b>Author:</b> {__author__}</p>"
            f"<p><b>License:</b> GNU General Public License v3.0 or later ({__license__})</p>"
            f"<p>{__copyright__}</p>"
            "<p><b>Capabilities:</b> data import, editing, and formula columns; descriptive and "
            "inferential statistics; regression, multivariate, time-series, survival, and "
            "reliability analysis; quality, SPC, and measurement systems; design of experiments "
            "and optimization; Bayesian modeling; predictive machine learning; interactive "
            "graphs; reports and export; Python scripting and automation.</p>"
            "<p><b>Built with:</b> Python 3.11+, PySide6, polars, NumPy, SciPy, statsmodels, "
            "scikit-learn, Matplotlib, Plotly, pyreadstat, pyarrow, openpyxl, pyodbc, "
            "and keyring. Optional: PyMC/ArviZ, YDF (Linux), and xlrd.</p>"
            "<p>Press F1 for searchable feature help. See the README for optional dependencies "
            "and current limitations.</p>",
        )

    def _log(self, message: str) -> None:
        self.log_view.appendPlainText(message)
        self.statusBar().showMessage(message, 5000)

    def eventFilter(self, obj, event) -> bool:
        if obj is self.mdi.viewport():
            if event.type() == QEvent.Type.DragEnter:
                self.dragEnterEvent(event)
                return event.isAccepted()
            if event.type() == QEvent.Type.Drop:
                self.dropEvent(event)
                return True
        return super().eventFilter(obj, event)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def _import_paths(self, paths: list[str]) -> None:
        errors = []
        for path in paths:
            try:
                table = read_file(path)
                self._add_table(
                    table,
                    operation="import_file",
                    journal_params={"path": path, "sheet_name": 0, "options": None},
                    journal_title=f"Import {Path(path).name}",
                )
                self._log(f"Imported {path}")
            except Exception as exc:
                errors.append(f"{path}: {exc}")
        if errors:
            QMessageBox.critical(self, "Import failed", "\n".join(errors))

    def dropEvent(self, event) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        self._import_paths(paths)
        event.acceptProposedAction()

    def closeEvent(self, event) -> None:
        if self.isVisible() and not self._confirm_discard_changes("closing StatStudio"):
            event.ignore()
            return
        from statstudio.ui.jobs import cancel_active_jobs

        running = cancel_active_jobs()
        if running:
            QMessageBox.information(
                self,
                "Background work in progress",
                "StatStudio is still finishing a background calculation. Close again when it completes.",
            )
            event.ignore()
            return
        help_dialog = self._help_dialog
        if help_dialog is not None and _qt_alive(help_dialog):
            help_dialog.close()
        settings = QSettings("StatStudio", "StatStudio")
        settings.setValue("geometry_v2", self.saveGeometry())
        settings.setValue("windowState_v2", self.saveState())
        event.accept()
