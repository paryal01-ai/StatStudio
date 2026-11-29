# StatStudio Wiring + Bayesian Hierarchical Roadmap

Baseline: `v0.1.3`. Priority: fix cross-program wiring drift first, then add
Bayesian hierarchical (multilevel) regression on top of a guarded registry.

Scope decision: add a dedicated dialog under
**Analyze > Regression & Multivariate > Bayesian**, not a mode inside the
frequentist Regression dialog.

## Phase A — Wiring guardrails

- [x] Add `tests/test_wiring_consistency.py`
  - Parse `analysis_type` literals from `src/statstudio/stats/*.py` plus the
    dynamic predictive kinds (`cart`, `random_forest`, `neural`, `svm`,
    `naive_bayes`, `xgboost`).
  - Assert every produced kind has a `_dialog_for_analysis` entry and an
    `_ANALYSIS_TOPICS` entry.
  - Assert every produced kind has an `ANALYSIS_SPECS` entry, except the
    documented `multi_response_optimization` special case in
    `core/scripting.py`.
  - Assert every `_DIALOG_TOPICS` / `_ANALYSIS_TOPICS` id exists in
    `resources/help_topics.json`.
  - Assert every plot kind emitted via `add_plot(...)` has a builder in
    `plots/registry.py`.
- [x] Fix drift
  - Document legacy `_dialog_for_analysis` aliases that are kept only for
    replaying older saved reports.
  - Keep the `multi_response_optimization` special case but make it explicit in
    the consistency test allowlist.
  - Normalize `source_table` for automation: `runtime.analyze` should backfill
    the result's `source_table` from the requested table.
- [x] Curate Bayesian command catalog entries
  - Add stable `HubCommandSpec` ids/keywords for the existing Bayesian
    analyses instead of relying on auto-discovered `cmd.*` ids.

Acceptance: consistency test green; `pytest -q` and `ruff check src tests` green.

## Phase B — Bayesian hierarchical regression core

- [x] `stats/bayesian.py`: add
  `bayesian_hierarchical_regression(df, response, predictors, group, *, random_slope=False, prior_scale=2.5, group_prior_scale=1.0, sigma_prior=1.0, hdi_prob=0.95, draws=500, tune=500, chains=2, target_accept=0.9, seed=42)`
  - Validate at least 8 rows, 2 groups, 2 observations per group, numeric
    predictors, and `group != response`.
  - Model: `alpha + beta·X + u_group (+ slope·X_group)` with a non-centered
    parameterization.
  - Tables: fixed coefficients (HDI, R-hat, ESS), group effects with shrinkage,
    variance components (group SD, sigma, ICC), pairwise group differences.
  - Plots: `bayes_forest`, `bayes_caterpillar`, `bayes_trace`,
    `bayes_posterior`, `bayes_ppc`.
  - `analysis_type="bayesian_hierarchical_regression"`.
- [x] `plots/bayesian_plots.py` + `plots/registry.py`: add `bayes_caterpillar`.
- [x] `tests/stats/test_bayesian_hierarchical.py`: synthetic grouped data,
  fixed/random intercept recovery, random slope, error paths, and a comparison
  against direct PyMC.

Acceptance: hierarchical stats tests green; plots render.

## Phase C — Feature wiring

- [x] `ui/dialogs/bayesian_dialogs.py`: `BayesianHierarchicalRegressionDialog`
  (response, predictors, group, random-slope toggle, priors, sampling page).
- [x] `ui/dialogs/lazy.py`: register the dialog module and export.
- [x] `ui/main_window.py`: import, menu action, `_dialog_for_analysis`,
  `_primary_plot_kinds`, `_profiler_keep_kinds`.
- [x] `core/scripting.py`: `ANALYSIS_SPECS["bayesian_hierarchical_regression"]`.
- [x] `ui/command_catalog.py`: curated `analyze.bayesian-hierarchical` spec.
- [x] `ui/dialogs/help_topics.py`: `_DIALOG_TOPICS` and `_ANALYSIS_TOPICS`.
- [x] `resources/help_topics.json`: `bayesian-hierarchical` topic meeting the
  strict catalog schema, linked from `bayesian-models`.
- [x] Extend `tests/ui/test_bayesian_ui.py` and
  `tests/plots/test_bayesian_plots.py`.

Acceptance: consistency test covers the new kind; UI/replay/scripting/help tests
green.

## Phase D — Docs and validation

- [x] `README.md` feature bullet; `ROADMAP.md` tick; `STATISTICAL_NOTES.md`
  entry (partial pooling, non-centered parameterization).
- [x] Final `python -m pytest -q` and `python -m ruff check src tests`.

## Execution order

1. A (guardrails).
2. B (core model + plots + stats tests).
3. C (UI/scripting/catalog/help wiring + tests).
4. D (docs + full verification).
