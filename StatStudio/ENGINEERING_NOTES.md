# Engineering notes

## Broad exception audit (P0)

Data-integrity paths now fail explicitly:

- Project and table save/load raise `ProjectFileError` / `TableFileError` for
  malformed archives, invalid JSON, unknown formats, invalid versions, and
  future versions.
- Project and table saves write to temporary files in the destination directory
  and atomically replace the previous file.
- Journal replay records the failure and CLI runs return a non-zero exit code.
- Project/table archives enforce member-count and uncompressed-size limits.
- CLI journal replay requires `--trust`; journal replay can execute arbitrary
  Python embedded in a project.
- ODBC preview/import accepts only single read-only SELECT/WITH/EXPLAIN queries,
  quotes imported table identifiers, escapes connection values, and strips
  credential-like options from persisted profiles.
- CSV/Excel/Parquet/JSON/DOCX exports write through sibling temporary files and
  atomically replace the destination.

Remaining `except Exception` uses fall into deliberate categories:

- **UI recovery:** dialogs show an error and leave the current document intact.
- **Optional dependencies:** ODBC/keyring/PyMC/XGBoost/lifelines-adjacent paths
  degrade to a documented fallback when the optional package is unavailable.
- **Analysis fallbacks:** for example, ETS/ARIMA forecast selection falls back to
  a naive forecast and records the failure in the result; mixed-model extras are
  omitted if statsmodels cannot compute them.
- **Export best-effort:** DOCX image embedding and clipboard/excel discovery use
  display-only fallbacks.

These are not silently applied to table data. New data-integrity code should
catch the narrow exception type and raise a user-facing error instead.


## GUI shell

`ui/theme.py` owns the color tokens, palette, font, and application stylesheet;
`ui/icons.py` draws the generated icon set from the active theme. Use
`icons.set_button_icon` for buttons so `icons.refresh_button_icons` can recolour
them when the theme changes, and call `refresh_icons` on custom home widgets.

`ui/command_catalog.py` maps menu actions to stable command IDs used by the
Analysis Hub, Home quick actions, and toolbars. `ui/recent.py` stores recent
projects, recent commands, and favorites in `QSettings`. The Home dashboard and
Analysis Hub live in `ui/welcome.py` and `ui/analysis_hub.py`.

Custom document chrome is implemented by `_DocumentDragFilter` and
`_DocumentResizeGrip` in `ui/main_window.py`. Always guard Qt objects captured by
timers or destroyed-signal callbacks with `_qt_alive`; deleted C++ objects raise
`RuntimeError` when queried.

Application dialogs inherit from `dialogs.window.IndependentDialog`. It keeps the
owner widget only for placement, not as a Qt parent, so XWayland does not treat
dialogs as transient children that move with the main window. The Help window is
a normal top-level window; `MainWindow` reuses one instance and `open_help`
delegates to it so minimize and F1 restore work consistently.


## Built-in help

The searchable feature help is data-driven. Topics live in
`src/statstudio/resources/help_topics.json`; the loader, validation, search,
and renderer are in `src/statstudio/feature_help.py`; the UI is
`src/statstudio/ui/dialogs/help_dialog.py`. The resource is already covered by
`[tool.setuptools.package-data]` and the PyInstaller resource copy.

Topics use schema version 2. Each topic records search aliases, prerequisites,
detailed steps, settings guidance, expected results, troubleshooting, next
steps, an example, automation code, and related topics. The renderer adds the
corresponding sections in that order.

When adding or renaming a user-facing command, add or update its topic, map the
dialog or result type in `src/statstudio/ui/dialogs/help_topics.py`, and check
its `see_also` references. Use `install_context_help` and `add_help_button` for
windows that are not built on `BaseDialog`. Tests in `tests/ui/test_help.py`
validate the catalog, search, required instruction fields, dialog mappings,
plot coverage, optional-dependency messaging, navigation, and the `F1` menu
shortcut.
