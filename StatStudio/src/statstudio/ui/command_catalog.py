from __future__ import annotations

import re
from dataclasses import dataclass

from PySide6.QtGui import QAction


@dataclass(frozen=True)
class HubCommandSpec:
    id: str
    path: tuple[str, ...]
    category: str
    description: str
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class HubCommand:
    id: str
    title: str
    category: str
    description: str
    path: tuple[str, ...]
    action: QAction
    keywords: tuple[str, ...] = ()

    @property
    def menu_path(self) -> str:
        return " > ".join(self.path)


def normalize_label(text: str) -> str:
    return text.replace("&&", "\0").replace("&", "").replace("\0", "&")


def find_action(menu_bar, path: tuple[str, ...]) -> QAction | None:
    actions = list(menu_bar.actions())
    found: QAction | None = None
    for part in path:
        found = next(
            (action for action in actions if normalize_label(action.text()) == part),
            None,
        )
        if found is None:
            return None
        if part != path[-1]:
            menu = found.menu()
            if menu is None:
                return None
            actions = list(menu.actions())
    return found


def _slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return value or "command"


SPECS: tuple[HubCommandSpec, ...] = (
    HubCommandSpec(
        "file.new-table",
        ("File", "New Data Table..."),
        "Data",
        "Create an empty table with columns you define.",
        ("new", "table", "data", "create"),
    ),
    HubCommandSpec(
        "file.import",
        ("File", "Import File..."),
        "Data",
        "Import CSV, Excel, Parquet, JSON, SAS, SPSS, or text data.",
        ("import", "csv", "excel", "parquet", "json"),
    ),
    HubCommandSpec(
        "file.open-project",
        ("File", "Open Project..."),
        "Workspace",
        "Open a saved StatStudio project.",
        ("open", "project", "workspace"),
    ),
    HubCommandSpec(
        "file.new-project",
        ("File", "New Project"),
        "Workspace",
        "Start a new analysis workspace.",
        ("new", "project", "workspace"),
    ),
    HubCommandSpec(
        "analyze.descriptive",
        ("Analyze", "Summary & Distributions", "Summary", "Descriptive Statistics..."),
        "Data",
        "Summarize numeric columns with counts, means, spread, and confidence intervals.",
        ("summary", "mean", "median", "standard deviation"),
    ),
    HubCommandSpec(
        "analyze.grouped-summary",
        ("Analyze", "Summary & Distributions", "Summary", "Grouped Summary..."),
        "Data",
        "Summarize a response by one or more grouping columns.",
        ("summary", "groups", "by", "aggregate"),
    ),
    HubCommandSpec(
        "analyze.frequency",
        ("Analyze", "Summary & Distributions", "Summary", "Frequency Distribution..."),
        "Data",
        "Count category levels and inspect frequency distributions.",
        ("frequency", "count", "categories"),
    ),
    HubCommandSpec(
        "analyze.distribution",
        ("Analyze", "Summary & Distributions", "Distribution", "Distribution Fit..."),
        "Data",
        "Fit and compare probability distributions.",
        ("distribution", "fit", "normal", "weibull"),
    ),
    HubCommandSpec(
        "analyze.distribution-summary",
        ("Analyze", "Summary & Distributions", "Distribution", "Distribution Summary..."),
        "Data",
        "Review distribution quantiles, moments, and diagnostics.",
        ("distribution", "summary", "quantiles"),
    ),
    HubCommandSpec(
        "analyze.normality",
        ("Analyze", "Summary & Distributions", "Distribution", "Normality Test..."),
        "Data",
        "Test whether a column is consistent with a normal distribution.",
        ("normality", "normal", "shapiro", "anderson"),
    ),
    HubCommandSpec(
        "analyze.correlation",
        ("Analyze", "Summary & Distributions", "Correlation..."),
        "Data",
        "Measure linear association between numeric columns.",
        ("correlation", "pearson", "spearman"),
    ),
    HubCommandSpec(
        "analyze.ttest",
        ("Analyze", "Compare Means", "Parametric", "t Test..."),
        "Compare",
        "Compare one or two means, or analyze paired observations.",
        ("t test", "compare", "means", "groups", "paired"),
    ),
    HubCommandSpec(
        "analyze.anova",
        ("Analyze", "Compare Means", "Parametric", "ANOVA / Kruskal-Wallis..."),
        "Compare",
        "Compare several group means with ANOVA or Kruskal-Wallis.",
        ("anova", "kruskal", "compare", "groups", "tukey"),
    ),
    HubCommandSpec(
        "analyze.two-way-anova",
        ("Analyze", "Compare Means", "Parametric", "Two-Way ANOVA..."),
        "Compare",
        "Analyze two factors and their interaction.",
        ("two way", "anova", "interaction", "factors"),
    ),
    HubCommandSpec(
        "analyze.posthoc",
        ("Analyze", "Compare Means", "Parametric", "Post-Hoc Comparisons..."),
        "Compare",
        "Run pairwise comparisons after a significant omnibus test.",
        ("post hoc", "tukey", "dunnett", "pairwise"),
    ),
    HubCommandSpec(
        "analyze.mann-whitney",
        ("Analyze", "Compare Means", "Nonparametric", "Mann-Whitney Test..."),
        "Compare",
        "Compare two independent groups without a normality assumption.",
        ("mann whitney", "nonparametric", "ranks"),
    ),
    HubCommandSpec(
        "analyze.wilcoxon",
        ("Analyze", "Compare Means", "Nonparametric", "Wilcoxon Signed-Rank..."),
        "Compare",
        "Compare paired observations with a signed-rank test.",
        ("wilcoxon", "paired", "nonparametric"),
    ),
    HubCommandSpec(
        "analyze.contingency",
        ("Analyze", "Contingency", "Contingency Analysis..."),
        "Compare",
        "Analyze relationships between categorical variables.",
        ("contingency", "categorical", "chi square", "table"),
    ),
    HubCommandSpec(
        "analyze.chi-square",
        ("Analyze", "Contingency", "Chi-Square Test..."),
        "Compare",
        "Test independence in a contingency table.",
        ("chi square", "independence", "categorical"),
    ),
    HubCommandSpec(
        "analyze.simple-regression",
        ("Analyze", "Regression & Multivariate", "Linear Regression", "Simple..."),
        "Model",
        "Fit a simple linear regression with one predictor.",
        ("regression", "simple", "fit", "line"),
    ),
    HubCommandSpec(
        "analyze.regression",
        ("Analyze", "Regression & Multivariate", "Linear Regression", "Multi Linear..."),
        "Model",
        "Fit a multiple linear regression model.",
        ("regression", "multiple", "linear", "model"),
    ),
    HubCommandSpec(
        "analyze.regression-profiler",
        ("Analyze", "Regression & Multivariate", "Linear Regression", "Prediction Profiler..."),
        "Model",
        "Explore predicted responses across model factors.",
        ("profiler", "prediction", "regression"),
    ),
    HubCommandSpec(
        "analyze.predictive-cart",
        ("Analyze", "Regression & Multivariate", "Predictive Modeling", "Decision Tree..."),
        "Model",
        "Fit a decision tree with complexity pruning and optional unlimited depth.",
        ("predictive", "machine learning", "cart", "decision tree", "cp"),
    ),
    HubCommandSpec(
        "analyze.predictive-forest",
        ("Analyze", "Regression & Multivariate", "Predictive Modeling", "Random Forest..."),
        "Model",
        "Fit a random forest with tree, max-features, depth, and split-criterion tuning.",
        ("predictive", "machine learning", "random forest", "max features", "bagging"),
    ),
    HubCommandSpec(
        "analyze.predictive-neural",
        ("Analyze", "Regression & Multivariate", "Predictive Modeling", "Neural Network..."),
        "Model",
        "Fit a neural network with hidden units, decay, iterations, activation, and solver controls.",
        ("predictive", "machine learning", "neural network", "mlp", "activation"),
    ),
    HubCommandSpec(
        "analyze.predictive-svm",
        ("Analyze", "Regression & Multivariate", "Predictive Modeling", "Support Vector Machine..."),
        "Model",
        "Fit a support vector machine with cost, gamma, and kernel scaling controls.",
        ("predictive", "machine learning", "svm", "support vector", "gamma"),
    ),
    HubCommandSpec(
        "analyze.predictive-naive-bayes",
        ("Analyze", "Regression & Multivariate", "Predictive Modeling", "Naive Bayes..."),
        "Model",
        "Fit a Gaussian Naive Bayes classifier with variance smoothing.",
        ("predictive", "machine learning", "naive bayes", "classification"),
    ),
    HubCommandSpec(
        "analyze.predictive-xgboost",
        ("Analyze", "Regression & Multivariate", "Predictive Modeling", "Gradient Boosting..."),
        "Model",
        "Fit gradient-boosted trees with sampling and regularization controls.",
        ("predictive", "machine learning", "xgboost", "boosting", "regularization"),
    ),
    HubCommandSpec(
        "analyze.predictive-auto",
        ("Analyze", "Regression & Multivariate", "Predictive Modeling", "Auto Model (Compare)..."),
        "Model",
        "Compare decision tree, forest, neural, and gradient-boosting candidates by cross-validation.",
        ("predictive", "machine learning", "automl", "model comparison", "cross-validation"),
    ),
    HubCommandSpec(
        "analyze.multivariate-pca",
        ("Analyze", "Regression & Multivariate", "Multivariate", "PCA..."),
        "Model",
        "Reduce dimensions with principal component analysis and biplots.",
        ("multivariate", "pca", "principal components", "dimension reduction"),
    ),
    HubCommandSpec(
        "analyze.multivariate-kmeans",
        ("Analyze", "Regression & Multivariate", "Multivariate", "K-Means Clustering..."),
        "Model",
        "Partition observations into k-means clusters.",
        ("multivariate", "kmeans", "cluster", "segmentation"),
    ),
    HubCommandSpec(
        "analyze.multivariate-hierarchical",
        ("Analyze", "Regression & Multivariate", "Multivariate", "Hierarchical Clustering..."),
        "Model",
        "Build a hierarchical clustering dendrogram.",
        ("multivariate", "cluster", "hierarchical", "dendrogram", "linkage"),
    ),
    HubCommandSpec(
        "analyze.multivariate-discriminant",
        ("Analyze", "Regression & Multivariate", "Multivariate", "Discriminant Analysis..."),
        "Model",
        "Classify observations with linear or quadratic discriminant analysis.",
        ("multivariate", "discriminant", "lda", "qda", "classification"),
    ),
    HubCommandSpec(
        "analyze.multivariate-factor",
        ("Analyze", "Regression & Multivariate", "Multivariate", "Factor Analysis..."),
        "Model",
        "Extract latent factors from correlated numeric variables.",
        ("multivariate", "factor analysis", "latent", "loadings"),
    ),
    HubCommandSpec(
        "analyze.multivariate-manova",
        ("Analyze", "Regression & Multivariate", "Multivariate", "MANOVA..."),
        "Model",
        "Test multivariate mean differences across factor groups.",
        ("multivariate", "manova", "variance", "groups"),
    ),
    HubCommandSpec(
        "analyze.multivariate-canonical",
        ("Analyze", "Regression & Multivariate", "Multivariate", "Canonical Correlation..."),
        "Model",
        "Relate two sets of numeric variables with canonical correlation.",
        ("multivariate", "canonical correlation", "cca", "weights"),
    ),
    HubCommandSpec(
        "analyze.bayesian-linear",
        ("Analyze", "Regression & Multivariate", "Bayesian", "Linear Regression..."),
        "Model",
        "Fit a Bayesian linear regression with weakly informative priors.",
        ("bayesian", "regression", "linear", "mcmc", "posterior", "pymc"),
    ),
    HubCommandSpec(
        "analyze.bayesian-logistic",
        ("Analyze", "Regression & Multivariate", "Bayesian", "Logistic Regression..."),
        "Model",
        "Fit a Bayesian logistic regression with posterior odds ratios.",
        ("bayesian", "logistic", "regression", "binary", "mcmc", "pymc"),
    ),
    HubCommandSpec(
        "analyze.bayesian-two-sample",
        ("Analyze", "Regression & Multivariate", "Bayesian", "Two-Sample Comparison..."),
        "Model",
        "Compare two groups with a Bayesian posterior difference.",
        ("bayesian", "two sample", "compare", "groups", "mcmc"),
    ),
    HubCommandSpec(
        "analyze.bayesian-anova",
        ("Analyze", "Regression & Multivariate", "Bayesian", "One-Way ANOVA..."),
        "Model",
        "Compare several group means with a Bayesian one-way ANOVA.",
        ("bayesian", "anova", "groups", "variance", "mcmc"),
    ),
    HubCommandSpec(
        "analyze.bayesian-hierarchical",
        ("Analyze", "Regression & Multivariate", "Bayesian", "Hierarchical Regression..."),
        "Model",
        "Fit a Bayesian multilevel regression with partially pooled group effects.",
        ("bayesian", "hierarchical", "multilevel", "mixed effects", "random intercept", "random slope"),
    ),
    HubCommandSpec(
        "analyze.time-series",
        ("Analyze", "Time Series", "Time Series..."),
        "Model",
        "Explore, decompose, and model time-series data.",
        ("time series", "forecast", "arima", "trend"),
    ),
    HubCommandSpec(
        "analyze.survival",
        ("Analyze", "Survival & Reliability", "Survival..."),
        "Model",
        "Analyze time-to-event data with survival methods.",
        ("survival", "kaplan meier", "logrank", "cox"),
    ),
    HubCommandSpec(
        "analyze.reliability",
        ("Analyze", "Survival & Reliability", "Reliability / Weibull..."),
        "Model",
        "Fit reliability distributions and estimate life characteristics.",
        ("reliability", "weibull", "failure"),
    ),
    HubCommandSpec(
        "analyze.quality",
        ("Analyze", "Quality", "SPC", "Control Charts..."),
        "Quality",
        "Create individuals, subgrouped, attribute, CUSUM, EWMA, and Laney control charts.",
        ("quality", "spc", "control chart", "xbar", "cusum", "ewma", "laney"),
    ),
    HubCommandSpec(
        "analyze.capability",
        ("Analyze", "Quality", "Capability", "Process Capability..."),
        "Quality",
        "Calculate capability indices and inspect a process-capability report.",
        ("capability", "process capability", "cp", "cpk", "pp", "ppk", "sigma level"),
    ),
    HubCommandSpec(
        "analyze.process-screening",
        ("Analyze", "Quality", "Capability", "Process Screening..."),
        "Quality",
        "Screen many process columns for stability and capability.",
        ("process screening", "stability", "capability", "spc"),
    ),
    HubCommandSpec(
        "analyze.gage-rr",
        ("Analyze", "Quality", "Gage R&R", "Gage R&R..."),
        "Quality",
        "Run crossed, nested, or expanded Gage R&R measurement-system studies.",
        ("gage r&r", "gage rr", "gauge r&r", "measurement system", "repeatability", "reproducibility", "ndc"),
    ),
    HubCommandSpec(
        "analyze.attribute-agreement",
        ("Analyze", "Quality", "Gage R&R", "Attribute Agreement..."),
        "Quality",
        "Evaluate attribute agreement and appraiser consistency.",
        ("attribute agreement", "agreement", "kappa", "appraiser", "rating"),
    ),
    HubCommandSpec(
        "analyze.pareto",
        ("Analyze", "Quality", "Pareto Chart..."),
        "Quality",
        "Rank categories with a Pareto table and chart.",
        ("pareto", "pareto chart", "categories", "ranking"),
    ),
    HubCommandSpec(
        "analyze.variance-components",
        ("Analyze", "Quality", "Variance Components..."),
        "Quality",
        "Estimate variance components for crossed or nested random factors.",
        ("variance components", "vca", "components of variation", "variance decomposition", "random effects", "nested anova", "crossed", "ems"),
    ),
    HubCommandSpec(
        "analyze.power",
        ("Analyze", "Quality", "Power and Sample Size..."),
        "Quality",
        "Plan studies with power, sample size, and effect-size calculations.",
        ("power", "sample size", "effect size"),
    ),
    HubCommandSpec(
        "doe.custom",
        ("DOE", "Custom Design..."),
        "DOE",
        "Build a custom experimental design for your factors and constraints.",
        ("doe", "design", "experiment", "custom"),
    ),
    HubCommandSpec(
        "doe.full-factorial",
        ("DOE", "Full Factorial Design..."),
        "DOE",
        "Create a full factorial experiment.",
        ("doe", "factorial", "experiment"),
    ),
    HubCommandSpec(
        "doe.analyze",
        ("DOE", "Analyze Design..."),
        "DOE",
        "Analyze a designed experiment and inspect effects.",
        ("doe", "analyze", "effects", "model"),
    ),
    HubCommandSpec(
        "doe.bayesian-optimization",
        ("DOE", "Bayesian Optimization..."),
        "DOE",
        "Optimize a response with Bayesian adaptive experimentation.",
        ("bayesian", "optimization", "response"),
    ),
    HubCommandSpec(
        "graph.builder",
        ("Graph", "Graph Builder..."),
        "Graphs",
        "Create an interactive graph by assigning columns to roles.",
        ("graph", "chart", "plot", "builder"),
    ),
    HubCommandSpec(
        "graph.histogram",
        ("Graph", "Basic", "Histogram..."),
        "Graphs",
        "Show the distribution of a numeric column.",
        ("histogram", "distribution", "plot"),
    ),
    HubCommandSpec(
        "graph.box",
        ("Graph", "Basic", "Box Plot..."),
        "Graphs",
        "Compare distributions with box plots.",
        ("box plot", "distribution", "groups"),
    ),
    HubCommandSpec(
        "graph.scatter",
        ("Graph", "XY & Time", "Scatter Plot..."),
        "Graphs",
        "Plot the relationship between two numeric columns.",
        ("scatter", "xy", "relationship"),
    ),
    HubCommandSpec(
        "graph.heatmap",
        ("Graph", "Multivariate", "Correlation Heatmap..."),
        "Graphs",
        "Visualize a correlation matrix as a heatmap.",
        ("heatmap", "correlation", "matrix"),
    ),
    HubCommandSpec(
        "tools.report-composer",
        ("Tools", "Report Composer..."),
        "Reports",
        "Assemble saved reports into a shareable document.",
        ("report", "compose", "export", "document"),
    ),
    HubCommandSpec(
        "tools.python-console",
        ("Tools", "Python Console"),
        "Scripting",
        "Open the embedded Python console.",
        ("python", "console", "script", "api"),
    ),
    HubCommandSpec(
        "tools.scripts",
        ("Tools", "Scripts"),
        "Scripting",
        "Open the project script editor.",
        ("script", "python", "automation"),
    ),
    HubCommandSpec(
        "view.command-palette",
        ("View", "Command Palette..."),
        "Workspace",
        "Search every command by name and shortcut.",
        ("command", "palette", "search", "shortcut"),
    ),
)

_SPEC_BY_PATH = {spec.path: spec for spec in SPECS}


def _traverse(menu, path: tuple[str, ...], output: list[tuple[tuple[str, ...], QAction]]) -> None:
    for action in menu.actions():
        if action.isSeparator() or not action.text():
            continue
        label = normalize_label(action.text())
        child = path + (label,)
        submenu = action.menu()
        if submenu is not None:
            _traverse(submenu, child, output)
        else:
            output.append((child, action))


def _category_for(path: tuple[str, ...]) -> str:
    top = path[0]
    if top == "Graph":
        return "Graphs"
    if top == "DOE":
        return "DOE"
    if top == "Tools":
        if any(part in {"Python Console", "Scripts", "Analysis Journal..."} for part in path):
            return "Scripting"
        return "Reports"
    if top == "Analyze":
        section = path[1] if len(path) > 1 else ""
        if section in {"Summary & Distributions"}:
            return "Data"
        if section in {"Compare Means", "Contingency"}:
            return "Compare"
        if section in {"Quality"}:
            return "Quality"
        return "Model"
    if top in {"File", "Tables"}:
        return "Data"
    return "Workspace"


def build_catalog(menu_bar) -> dict[str, HubCommand]:
    commands: dict[str, HubCommand] = {}
    path_to_spec = dict(_SPEC_BY_PATH)

    leaves: list[tuple[tuple[str, ...], QAction]] = []
    for top_action in menu_bar.actions():
        menu = top_action.menu()
        if menu is None:
            continue
        top = normalize_label(top_action.text())
        if top in {"Analyze", "Graph", "DOE", "Tools"}:
            _traverse(menu, (top,), leaves)

    for path, action in leaves:
        if action.isSeparator():
            continue
        spec = path_to_spec.get(path)
        if spec is None:
            title = normalize_label(action.text()).removesuffix("...").strip()
            command_id = f"cmd.{_slug(' '.join(path))}"
            commands[command_id] = HubCommand(
                id=command_id,
                title=title,
                category=_category_for(path),
                description=" > ".join(path[1:]),
                path=path,
                action=action,
                keywords=tuple(part.lower() for part in path),
            )
        else:
            title = normalize_label(action.text()).removesuffix("...").strip()
            commands[spec.id] = HubCommand(
                id=spec.id,
                title=title,
                category=spec.category,
                description=spec.description,
                path=path,
                action=action,
                keywords=spec.keywords,
            )

    for spec in SPECS:
        if spec.id in commands:
            continue
        action = find_action(menu_bar, spec.path)
        if action is None:
            continue
        commands[spec.id] = HubCommand(
            id=spec.id,
            title=normalize_label(action.text()).removesuffix("...").strip(),
            category=spec.category,
            description=spec.description,
            path=spec.path,
            action=action,
            keywords=spec.keywords,
        )
    return commands
