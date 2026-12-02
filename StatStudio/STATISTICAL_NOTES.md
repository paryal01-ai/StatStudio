# Statistical implementation notes

These notes flag methods that are useful in StatStudio but are not full
reference implementations. Results should be validated against the source
software before regulated or publication-critical use.

- **GEE QIC** (`stats/regression.py`): reported from statsmodels' fitted GEE
  result when available. When statsmodels does not expose QIC, the result is
  `NaN` rather than an independent reimplementation.

- **Fleiss kappa** (`stats/quality.py`): the attribute-agreement platform
  reports an approximate Fleiss kappa computed from observed and expected
  agreement. Pairwise appraiser kappas and raw agreement are also shown.

- **Forecast intervals** (`stats/timeseries.py`): ARIMA/SARIMAX intervals come
  from statsmodels. ETS and STL intervals use a normal residual-SD
  approximation. Naive, drift, and seasonal-naive intervals widen with the
  forecast horizon using the standard random-walk formulas; the mean method
  uses a constant t-based interval. These are residual-based approximations, not
  full model-based (state-space) prediction intervals.

- **Fractional-factorial generators** (`stats/doe.py`): a small catalog of
  common minimum-run designs is built in (2^3-1 III, 2^4-1 IV, 2^5-2 III,
  2^6-2 IV, 2^7-3 IV, 2^8-2 V); otherwise generators are selected
  algorithmically and the realized resolution is validated from the defining
  relation. This is not an exhaustive or minimum-aberration catalog. Supply
  explicit generators when a specific catalog design is required.

- **Optimal DOE** (`stats/optimal_doe.py`): D/A/I-optimal designs enumerate the
  candidate set exactly when the number of candidate combinations is small
  (<= 200,000); otherwise a seeded coordinate-exchange heuristic is used, which
  is not guaranteed to find a global optimum.

- **Hand-rolled survival/log-rank routines** (`stats/survival.py`): Kaplan-Meier,
  log-rank, Aalen-Johansen CIF, and Weibull/AFT fits are NumPy/SciPy
  implementations validated against closed-form and standard reference cases.
  Rows with a missing event status are excluded rather than treated as censored;
  numeric event values also match equivalent text values. Compare against a
  validated third-party implementation such as `lifelines` when one is available.

- **Zero-failure reliability** (`stats/survival.py`): the reliability lower bound
  uses the one-sided confidence tail and a Weibull shape assumption. Failure Rate
  Upper Bound is the instantaneous Weibull hazard at the test time from the lower
  scale bound; Mean Failure Rate Upper Bound is the reciprocal of the MTBF lower
  bound. The two rates coincide only when the shape is 1.

- **Nonparametric tolerance intervals** (`stats/tolerance.py`): confidence is
  evaluated exactly with the Beta distribution for the selected order
  statistics. When the requested confidence is unattainable for the sample size,
  StatStudio reports the widest available interval and its achieved confidence
  instead of silently returning an under-covering interval.

- **Contingency tests** (`stats/hypothesis.py`): the reported Pearson chi-square
  is uncorrected. For 2x2 tables, Yates-corrected Pearson and Fisher exact
  results are shown separately. Cramér's V uses the uncorrected Pearson
  statistic.

- **Box-Cox capability** (`stats/quality.py`): specification limits at zero are
  mapped to the Box-Cox boundary (`-1/lambda` when lambda is positive, otherwise
  `-inf`) rather than being left on the original scale. Within-subgroup sigma is
  estimated on the transformed scale; a historical sigma cannot be supplied for a
  Box-Cox capability analysis because it cannot be transformed from the raw scale.

- **SPC subgroup sizes** (`stats/quality.py`): X-bar/R, X-bar/S, and capability
  subgroup methods use per-subgroup constants when subgroup sizes differ. Sizes
  outside 2-25 are rejected explicitly.

- **Reference alignment conventions**:
  - Skewness and kurtosis use population moments (divisor `n`, sample SD
    standardization).
  - OLS AIC and BIC count the residual variance as an estimated parameter;
    AICc is reported alongside AIC/BIC.
  - Capability `Sigma Level` is the Z Bench,
    `Phi^-1(1 - total PPM/1e6)`. `Cpm` uses within-subgroup sigma; some
    implementations report Cpm on overall sigma.
  - DOE D-efficiency uses the 0-100 scale:
    `100 * |X'X|^(1/p) / n`.
  - Classical decomposition uses a centered moving average and phase means,
    matching R's `decompose` edge handling.
  - Nested and expanded Gage R&R use balanced nested part coding and pooled
    crossed-factorial mean squares.
  - General variance-components analysis (`stats/variance_components.py`) uses
    ANOVA expected mean squares for balanced crossed or nested random designs
    with one to three factors. Negative estimates are zero-truncated in the
    reported variance but retained as raw estimates. Approximate Satterthwaite
    confidence intervals are shown only when effective degrees of freedom are at
    least 2; unbalanced designs are rejected in favor of a mixed model.
  - Neural networks standardize predictors and the regression target; the
    hidden-layer activation (logistic, tanh, ReLU, or identity) and solver
    (LBFGS, Adam, or SGD) are configurable, defaulting to logistic/LBFGS.
  - Random forests can bound tree depth (unlimited by default) and choose a
    split criterion (Gini/entropy for classification, squared/absolute error
    for regression); the predictors evaluated per split follow scikit-learn's
    `max_features`: Auto uses the estimator default (sqrt for classification,
    all for regression), with sqrt, log2, all, or a fixed count also available.
  - Naive Bayes adds a variance-smoothing term to feature variances
    (default 1e-9) for numerical stability.
  - Auto Model's XGBoost candidate tunes row/column subsampling, minimum child
    weight, and L1/L2 regularization alongside rounds, depth, and learning rate.
  - Predictive classification reports per-class precision/recall/F1/support,
    binary ROC/PR/calibration curves, one-vs-rest ROC and macro AUC for
    multiclass responses, log loss, and the Brier score. Binary predictions use
    a configurable decision threshold (default 0.5); multiclass threshold and
    lift/gain tables are not produced.
  - Balanced class weights are available for decision trees, random forest, and SVM;
    binary XGBoost uses `scale_pos_weight`. Neural networks and Naive Bayes do
    not expose class-weight control.
  - Predictors are encoded automatically and can be overridden per column in a
    review dialog: continuous columns pass through (the SVM and neural-network
    pipelines scale features internally, and SVR also scales the target), binary
    columns use 0/1 coding, ordered columns use
    ordinal codes, nominal columns with at most 10 levels use drop-first
    one-hot, and nominal columns with more levels use frequency encoding.
    Available encodings also include all-levels one-hot, ordinal, binary,
    frequency, and smoothed target encoding; ordinal level order can be edited
    in the review dialog. Encoders are fit on the training rows only; target
    encoding uses leave-one-out (out-of-fold) encoding for training rows and the
    full training mapping for holdout rows to avoid leakage. Cross-validation,
    learning-curve, and Auto Model scores can still be optimistic for
    target-encoded predictors because encoders are fit before the CV split.
    Unseen levels map to zero counts, the training prior for target encoding,
    and zero indicator columns.
  - Missing predictors can be dropped (default), mean + mode imputed, or
    median + mode imputed. The fill statistics are computed from the training
    rows; numeric predictors use the mean or median, and categorical predictors
    use the training mode. Drop rows removes any row with a missing numeric or
    categorical predictor. Legacy `mean`, `median`, `mode`, and `hybrid`
    settings map to the combined modes.
  - Feature importance is summed back to the original variable so one-hot and
    other multi-column encodings report a single net importance; an optional
    detail table lists the encoded columns. When the `shap` package is
    installed, SHAP importance, summary, and single-prediction waterfall plots
    are added for supported regression and binary classification models. SHAP
    plots open minimized and are rendered only when expanded.
  - Decision trees are drawn to a maximum display depth of four levels with a
    truncation note. Learning curves are opt-in, and partial dependence is
    computed for the top two numeric predictors for regression or binary
    classification.
  - Saved prediction tables contain all prepared rows, a `Train`/`Test`
    marker, predictions, probabilities (classification), and residuals
    (regression); they are project tables and are not inserted into reports.
  - Mixed models use effect coding for nominal fixed effects and a CG REML
    optimizer; coefficients and variance components are reported directly.
  - Bayesian one-way ANOVA uses an explicit half-normal between-group SD with
    centered group effects; ICC = between-SD^2 / (between-SD^2 + sigma^2).
  - Bayesian hierarchical regression uses non-centered random intercepts with
    optional random slopes and standardized predictors; group effects are
    partially pooled, and ICC = between-SD^2 / (between-SD^2 + sigma^2).
  - Bayesian optimization uses a Gaussian-process surrogate with an ARD Matern
    kernel and EI/PI/UCB acquisition. Recommendations are bounded by the stated
    factor ranges and levels and are not guaranteed global optima.

- **Optional dependencies**: Bayesian analyses require PyMC and ArviZ (the
  `bayesian` extra) and raise an install hint when they are absent. XGBoost
  models require the `xgboost` package (the `ml` extra). These paths are not
  part of the default install or CI and are not exercised by the reference
  validation suite.

A numerical validation suite against reference datasets lives in
`tests/stats/test_reference_validation.py` and `tests/stats/test_correctness.py`
(AFT, fractional and optimal designs, mixed models, forecast intervals, and SPC
constants).


### GUI execution

Long-running analyses are submitted to a background worker with a progress window.
The Qt event loop remains responsive; cancellation is cooperative because some
third-party estimators, including PyMC sampling, cannot be interrupted safely in
the middle of a call. Console/script runs use copied tables and reconcile them
back into the project after completion.
