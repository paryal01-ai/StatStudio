# StatStudio Improvement Roadmap

Baseline: `v0.1.0`, expert audit compared against established statistical packages.
Priority order: **P0** (trust/correctness) → **P5** (polish).

## Current assessment (10 = feature parity)

Rerated after P0–P5 completion, the independent numerical reference-validation
pass (120/120 checks against Cohen tables, NIST K-factors, Fleiss kappa,
`lifelines`), and the database/connectivity review.

| Dimension | Score | Notes |
|---|---|---|
| Statistical breadth | 8 | ~21 stats modules, 94 replayable analysis specs; strong DOE, SPC/MSA, survival, time series, mixed models; optional Bayesian (PyMC/ArviZ) and XGBoost. |
| Statistical rigor | 8 | scipy/statsmodels/sklearn/pymc wrappers; 120/120 independent reference checks; Bayesian paths verified against PyMC/ArviZ; documented approximations remain (GEE QIC, residual forecast intervals, Fleiss kappa); optimal DOE exact only for small candidate sets. |
| Interactive visualization | 7 | Brushing, hover, linked selection, per-report filter, native Plotly export, per-plot controls, multi-Y plotting, box-point overlays; still short of advanced Graph Builder drag-drop/animation polish. |
| Data management | 8.5 | Row states/metadata/formulas, active formats/missing codes, multi-sort, inline formula/filter bars, formula DAG and error badges. |
| Scripting/automation | 7.5 | Standalone generated scripts, headless CLI, automation session, journal replay, macro recording. |
| Data connectivity | 7 | CSV/TSV, Excel, Parquet, JSON, clipboard, and generic ODBC (DSN or driver string) with SQL preview/import; no bundled drivers or native connectors. |
| Reliability/engineering | 8.5 | Atomic project/table/export writes, validated formats/migrations, archive and replay guards, classified exception paths, CI + lockfile, plugin API, full suite green (595 passing tests). |
| UX polish | 7 | Dialog-driven MDI with inline formula/filter bars, multi-sort, resizable plot controls. |
| Packaging/distribution | 7 | CI workflow and PyInstaller spec present; frozen build not yet verified end-to-end; no signed installer. |

Verdict: a genuinely capable free/open-source workbench that now covers most of
the everyday statistical surface (descriptive, inference, DOE, SPC/MSA, survival,
time series, visualization, scripting) with independently verified numerics. It
is not a drop-in replacement: it still lacks advanced Graph Builder UX, bundled
database drivers, some specialized platforms (SEM, nonlinear, mixture/response
surface breadth), and a shipped, signed installer.

## P1 — Interactive visualization (COMPLETED)

Staged implementation of linked, interactive report pages.

- [x] Row identity and style plumbing
  - `PlotSpec.row_styles`; per-point row IDs attached to scatter collections.
  - Shared resolver `ui/plot_interaction.py` (pick, hover, brush).
  - Marker naming preserved; bubble identity survives `dropna`.
  - Row styles applied at `build_figure`; plot pages refresh on row-state edits.
- [x] Hover and brushing in `ReportView`
  - Hover tooltips with row label and coordinates.
  - Rectangle brush with a per-plot "Brush" toggle.
- [x] Cross-plot linked selection
  - Single `MainWindow._linked_selection` dispatcher replaces three duplicated closures.
  - Brush/pick highlights matching points in every open report for the table.
- [x] Per-report client-side local filter
  - Boolean expression filter applied to `PlotSpec.data` without statistical recompute.
  - Persisted in `ReportRecord.params["local_filter"]`; base row IDs preserved for clearing.
- [x] Live Graph Builder preview
  - "Preview" tab in `PlotDialog` with debounced recompute, error surface, and figure cleanup.
- [x] Native Plotly export
  - `plots/plotly_builders.py` for 12 core kinds (scatter, line, bar, histogram, box, violin,
    strip, bubble, area, heatmap, correlation heatmap, 3D scatter).
  - Row IDs/labels carried into `customdata`/`hovertemplate`.
  - `mpl_to_plotly` retained only as a fallback; `plotly>=6.0` declared.
- [x] Report-plot controls and Graph Builder continuity
  - Per-plot `QSplitter`, live histogram bins, Edit dialog for scales/ranges/labels,
    Reset View, Copy Plot, Create Subset, and on-demand deferred plots.
  - Brush selection uses pixel spans and survives plot rebuilds; Brush is offered only
    when selectable row-ID artists exist.
  - Graph Builder role cells start empty; replay restores saved columns.
  - Multi-Y selection generates one plot per Y column (capped at 12), with facet
    cross-products and replay metadata.
  - Box plots show all jittered row points by default in Matplotlib and Plotly;
    points carry row IDs for hover/brush/subset.

Tests: `tests/plots/test_interaction_identity.py`, `tests/ui/test_plot_interaction.py`,
`tests/ui/test_plot_filter.py`, `tests/ui/test_plot_preview.py`,
`tests/ui/test_plot_controls.py`, `tests/plots/test_plot_scales_and_ranges.py`,
`tests/plots/test_plotly_builders.py`.

## P0 — Correctness and trust

- [x] Fix `stats/survival.py:403`: `_cause_specific_logrank` hardcodes `frame["time"]`.
  - Now uses the requested time column; regression test uses renamed time/event columns.
- [x] Atomic project/table saves (`core/project.py`, `io/table_io.py`): temp file + `os.replace`.
  - Verified by replace-failure tests that preserve the previous file and clean temp files.
- [x] Validate project `format`/`version` on load; add migration path.
  - Project and table files reject unknown formats, invalid versions, and future versions.
  - Version-1 projects migrate by filling missing `reports`/`scripts`/`journal`/`connections`.
- [x] Declare or document optional format dependencies (`pyreadstat`, `xlrd`).
  - Added `spss` and `excel` extras and documented them in `README.md`.
- [x] Triage broad `except Exception` paths (data integrity first).
  - Project/table load/save paths raise explicit file errors; remaining broad
    catches are classified as UI, optional-dependency, analysis-fallback, or
    export best-effort in `ENGINEERING_NOTES.md`.
- [x] Close replay gaps: ODBC/clipboard imports, non-custom DOE, undone journal scripts.
  - [x] Non-custom DOE designs are journaled and replay through `doe_design`.
  - [x] Undone journal entries are emitted as comments rather than replayed.
  - [x] ODBC/clipboard replay is source-based (`OdbcProfile`/`import_query` and
    `parse_clipboard_frame`) rather than an `sdk` snapshot.
- [x] Document hand-rolled approximations (GEE QIC, Fleiss kappa, forecast intervals, DOE generators).
  - See `STATISTICAL_NOTES.md`.

## P2 — Scripting and automation

- [x] Add a headless/batch CLI (`statstudio run script.py --headless`).
  - `statstudio.cli` supports `run` and `replay`, project/table loading,
    `--save-project`, non-zero exit codes, and Qt-free execution.
- [x] Decouple generated scripts from the in-app `sdk` prelude.
  - Canonical import prelude; project-backed journal scripts use `Project.load`
    and seeded tables instead of `sdk.dataset`. Report/linked exports include
    imports and fall back to `sdk` only when no table is supplied.
- [x] Add an automation object model and macro record/replay.
  - `AutomationSession`/`TableHandle` support table operations, analyses, plots,
    recording, saving, and journal replay. `JournalEntry` remains the macro format.

## P3 — Data-management polish

- [x] Inline formula bar above the grid.
  - Shows the selected cell value or column formula, supports completion, and
    routes cell edits/column formula edits through the existing undo/journal paths.
- [x] Activate `ColumnSpec.format` and `missing_values` in the UI.
  - Added format/missing fields to Column Properties and Column Manager; display
    formatting and all filtered/analysis/plot views honor missing-value tokens.
- [x] Multi-column sort and a dashboard-style data filter bar.
  - Added `SortDialog` with ordered keys/directions, model `apply_sort`, and a
    persistent filter bar in `TableDocument`.
- [x] Formula dependency DAG with cycle detection and clear error badges.
  - Topological evaluation order, SCC cycle detection, explicit `formula_errors`,
    cell/header badges, and stale-error cleanup.

## P4 — Statistical depth

- [x] Fractional-factorial catalog and verified generator search.
  - Added a common minimum-run catalog, automatic generator search, realized
    resolution validation, unambiguous generator names, and orthogonality tests.
- [x] Global DOE optimality beyond coordinate-exchange heuristics.
  - Added D/A/I criteria, duplicate/rank checks, and exact enumeration for small
    candidate sets; coordinate exchange remains the fallback for larger problems.
- [x] Richer mixed-model and reliability methods; proper forecast intervals.
  - Fixed the AFT reference intercept, added distribution validation, mixed-model
    ICC/marginal/conditional R2/BLUPs, and horizon-dependent forecast intervals.
- [x] Numerical validation suite against reference datasets.
  - Added closed-form/simulated reference tests for AFT, fractional designs,
    optimal designs, mixed models, and forecast intervals.

## P5 — Distribution and extensibility

- [x] CI pipeline, dependency lockfile, PyInstaller spec.
  - Added `.github/workflows/statstudio-ci.yml`, `requirements-lock.txt`, and
    `packaging/statstudio.spec`.
- [x] Plugin API for analyses and plots.
  - Added `plugins.py` with entry-point discovery, duplicate protection,
    analysis execution, and plugin plot dispatch through `build_figure`.
- [x] Remove dead code and unused optional extras.
  - Removed unused `survival`/`console` extras and deprecated `xlsxwriter`/`pytest-qt`
    pins; removed several unused private helpers.

## Help and onboarding (2026-11)

- [x] Context-sensitive Help button and `F1` in analysis, data, graph, DOE, report, console, script, and table windows.
- [x] Task-first Quick Start walkthroughs for common workflows.
- [x] Every catalog topic includes prerequisites, detailed steps, field guidance, expected results, troubleshooting, and next steps.
- [x] Natural-language search aliases and clearer empty-state guidance.

## GUI shell (2026-11)

- [x] Home dashboard with project/import entry points, quick workflows, samples, recent projects, and recent commands.
- [x] Searchable Analysis Hub with categories, favorites, recents, and exact menu-path details.
- [x] Command catalog shared by the hub, Home quick actions, toolbars, and menus.
- [x] Persisted light/dark themes with a quick toggle and theme-aware generated icons.
- [x] Quick Access and Quick Analyses toolbars, window status bar, and dock visibility controls.
- [x] Frameless document chrome with custom drag, resize, minimize, maximize/restore, and confirmed delete.

Tests: `tests/ui/test_gui_shell.py`.

## Post-audit hardening (2026-11)

- [x] Reliable dirty-state tracking, save resets, New/Open/close prompts, and confirmed document deletion.
- [x] Formula columns are read-only in the grid and survive cell edits, pastes, find/replace, and undo.
- [x] Cell edits refresh linked plots; grid refresh preserves virtual capacity.
- [x] Atomic CSV/Excel/Parquet/JSON/DOCX exports.
- [x] Correct nonparametric tolerance confidence, axial centers, missing survival status, grouped missing values, Pearson/Yates labeling, stepwise sample consistency, Box-Cox zero limits, custom-DOE simulation constraints, and unequal SPC subgroup limits.
- [x] Background stale-report recomputation with progress and cancellation.
- [x] Cached table hashes and debounced report HTML regeneration.
- [x] CLI replay trust gate, read-only ODBC query validation, connection-value escaping, credential scrubbing, archive size limits, and Python 3.11 floor.
- [x] CI wheel-install/frozen-app smoke checks.

## Success metrics

- [x] Zero hardcoded user column names in analysis code paths (internal helper frames may use local names).
- [x] Atomic saves verified by interruption tests.
- [x] Cross-plot brushing and hover covered by automated UI tests.
- [x] Native Plotly export produces non-empty traces for every Graph Builder kind it claims.
- [x] Batch replay of an analysis journal from the CLI.
