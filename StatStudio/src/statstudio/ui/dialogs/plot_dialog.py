from __future__ import annotations

import polars as pl
from scipy import stats as scipy_stats
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from statstudio.core import dtypes
from statstudio.core.table import DataTable
from statstudio import plugins
from statstudio.plots.registry import PLOT_DEFINITIONS, build_figure
from statstudio.stats.results import AnalysisResult, PlotSpec
from statstudio.ui.dialogs.base import (
    BaseDialog,
    ColumnDragList,
    ColumnDropCombo,
    ColumnDropZone,
)
from statstudio.ui.dialogs.graph_builder import GraphBuilderCanvas
from statstudio.ui.dialogs.window import IndependentDialog


def _float_or_none(value: str) -> float | None:
    value = (value or "").strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _float_list(text: str) -> list[float]:
    values = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(float(part))
        except ValueError:
            continue
    return values


class _ColorButton(QPushButton):
    def __init__(self, color_value: str | None = None, parent=None) -> None:
        super().__init__(parent)
        self._color = str(color_value) if color_value else ""
        self.clicked.connect(self._choose)
        self._refresh()

    def color(self) -> str:
        return self._color

    def set_color(self, value: str | None) -> None:
        self._color = str(value) if value else ""
        self._refresh()

    def _choose(self) -> None:
        initial = QColor(self._color) if self._color else QColor("#3c78b4")
        selected = QColorDialog.getColor(initial, self, "Select color")
        if selected.isValid():
            self.set_color(selected.name())

    def _refresh(self) -> None:
        self.setText(self._color.upper() if self._color else "Default")
        if self._color:
            self.setStyleSheet(f"QPushButton {{ border-left: 14px solid {self._color}; }}")
        else:
            self.setStyleSheet("")


class PlotDialog(BaseDialog):
    """Drag-and-drop graph dialog: one plot type with X/Y/Color/Size roles."""

    def help_topic(self) -> str:
        kind = str(self.kind_combo.currentData() or "Auto")
        if kind in {
            "histogram", "density", "box", "violin", "strip", "variability", "dotplot", "bar", "pie"
        }:
            return "basic-plots"
        if kind in {"scatter", "bubble", "scatter3d", "line", "line3d", "area"}:
            return "xy-plots"
        if kind in {
            "correlation_heatmap", "heatmap", "pairplot", "parallel_coordinates",
            "contour", "surface", "mosaic", "pareto"
        }:
            return "multivariate-plots"
        return "graph-builder"

    def __init__(self, table: DataTable, parent=None, default_kind: str | None = None) -> None:
        super().__init__(table, "Graph Builder", parent)
        self._tabs.clear()
        self.definitions = {**PLOT_DEFINITIONS, **plugins.registry.plot_definitions()}
        self.kind_by_label = {definition["label"]: kind for kind, definition in self.definitions.items()}
        self._syncing = False
        self._preview_figure = None
        self._preview_canvas = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self._update_preview)
        self._build_main_page()
        self._role_widgets = {
            "x": self.canvas.x_zone,
            "y": self.canvas.y_zone,
            "y2": self.canvas.y2_zone,
            "size": self.canvas.size_zone,
            "group": self.canvas.group_zone,
            "shape": self.canvas.shape_zone,
            "z": self.z_zone,
            "facet": self.facet_zone,
            "row": self.row_zone,
            "column": self.column_zone,
            "category": self.category_zone,
            "count": self.count_zone,
            "error_column": self.error_zone,
            "columns": self.columns_zone,
        }
        self._canvas_roles = {"x", "y", "y2", "group", "size", "shape"}
        self.kind_combo.currentIndexChanged.connect(self._kind_changed)
        for zone in self._role_widgets.values():
            zone.columns_changed.connect(self._roles_edited)
        self._set_editor_kind(default_kind or "Auto")
        self._update_roles()
        self._connect_preview_signals()
        self.finished.connect(lambda _result: self._clear_preview())
        self._update_preview()
        self.resize(1280, 820)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_main_page(self) -> None:
        page = QWidget()
        row = QHBoxLayout(page)

        left = QVBoxLayout()
        left.setSpacing(4)
        columns_label = QLabel("Columns")
        columns_label.setStyleSheet("font-weight:600;")
        left.addWidget(columns_label)
        self.column_palette = ColumnDragList(self.table.columns)
        self.column_palette.setFixedWidth(190)
        left.addWidget(self.column_palette, 1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(210)
        row.addWidget(left_widget, 0)

        center = QVBoxLayout()
        form = QFormLayout()
        self.kind_combo = QComboBox()
        self.kind_combo.addItem("Auto", "Auto")
        for kind, definition in self.definitions.items():
            self.kind_combo.addItem(definition["label"], kind)
        form.addRow("Plot type", self.kind_combo)
        center.addLayout(form)

        self.canvas = GraphBuilderCanvas()
        self.canvas.set_allowed_columns(self.table.columns)
        self.x_zone = self.canvas.x_zone
        self.y_zone = self.canvas.y_zone
        self.y2_zone = self.canvas.y2_zone
        self.group_zone = self.canvas.group_zone
        self.size_zone = self.canvas.size_zone
        self.shape_zone = self.canvas.shape_zone
        center.addWidget(self.canvas, 1)
        center.addWidget(self._build_more_variables_row(), 0)

        self.preview_status = QLabel("Preview")
        self.preview_status.setWordWrap(True)
        self.preview_status.setStyleSheet("color:#5a6270;")
        center.addWidget(self.preview_status)
        row.addLayout(center, 1)
        self._tabs.addTab(page, "Graph")
        self._tabs.tabBar().hide()

    def _build_more_variables_row(self) -> QWidget:
        self._more_scroll = QScrollArea()
        self._more_scroll.setWidgetResizable(True)
        self._more_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._more_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._more_scroll.setFixedHeight(86)
        container = QWidget()
        self._more_layout = QHBoxLayout(container)
        self._more_layout.setContentsMargins(2, 2, 2, 2)
        self._more_layout.setSpacing(8)
        self._more_layout.addStretch(1)
        self._more_scroll.setWidget(container)
        self._zone_wrappers: dict[ColumnDropZone, tuple[QWidget, QLabel]] = {}
        self.z_zone = self._add_row_zone("Z / third axis")
        self.facet_zone = self._add_row_zone("Facet / page")
        self.row_zone = self._add_row_zone("Row variable")
        self.column_zone = self._add_row_zone("Column variable")
        self.category_zone = self._add_row_zone("Category")
        self.count_zone = self._add_row_zone("Count")
        self.error_zone = self._add_row_zone("Bar error values")
        self.columns_zone = self._add_row_zone("Variables", width=240, multi=True)
        return self._more_scroll

    def _add_row_zone(self, label: str, *, width: int = 170, multi: bool = False) -> ColumnDropZone:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        label_widget = QLabel(label)
        label_widget.setStyleSheet("color:#5a6270; font-size:11px;")
        label_widget.setFixedWidth(width)
        zone = ColumnDropZone("(drag columns)", multi=multi)
        zone.setFixedWidth(width)
        zone.allowed_columns = set(self.table.columns)
        layout.addWidget(label_widget)
        layout.addWidget(zone)
        self._more_layout.insertWidget(self._more_layout.count() - 1, wrapper)
        self._zone_wrappers[zone] = (wrapper, label_widget)
        return zone

    def _connect_preview_signals(self) -> None:
        for combo in self.findChildren(QComboBox):
            combo.currentIndexChanged.connect(self._schedule_preview)
        for spin in self.findChildren(QSpinBox):
            spin.valueChanged.connect(self._schedule_preview)
        for box in self.findChildren(QCheckBox):
            box.stateChanged.connect(self._schedule_preview)
        for edit in self.findChildren(QLineEdit):
            edit.textChanged.connect(self._schedule_preview)

    # ------------------------------------------------------------------
    # Kind / roles
    # ------------------------------------------------------------------
    def _raw_roles(self) -> dict:
        return {key: list(widget.columns()) for key, widget in self._role_widgets.items()}

    def _live_roles(self) -> dict:
        kind = self._editor_kind()
        if kind == "Auto":
            allowed = {"x", "y", "y2", "group"}
        else:
            allowed = set(self.definitions.get(kind, {}).get("roles", ["x", "y"]))
        return {key: values for key, values in self._raw_roles().items() if key in allowed}

    def _roles_edited(self, *_args) -> None:
        if self._syncing:
            return
        self._update_roles()
        self._schedule_preview()

    def _kind_changed(self, *_args) -> None:
        if self._syncing:
            return
        self._update_roles()
        self._schedule_preview()

    def _set_editor_kind(self, kind: str) -> None:
        position = self.kind_combo.findData(kind)
        if position < 0:
            position = self.kind_combo.findData("Auto")
        if position < 0:
            position = 0
        blocked = self.kind_combo.blockSignals(True)
        self.kind_combo.setCurrentIndex(position)
        self.kind_combo.blockSignals(blocked)

    def _editor_kind(self) -> str:
        data = self.kind_combo.currentData()
        return str(data) if data else "Auto"

    def _current_kind(self) -> str:
        if self._editor_kind() != "Auto":
            return self._editor_kind()
        return self._infer_kind()

    def _is_numeric(self, column: str | None) -> bool:
        return bool(
            column
            and column in self.table.data.columns
            and dtypes.is_numeric(self.table.data[column].dtype)
        )

    def _infer_kind(self) -> str:
        raw = self._raw_roles()
        return self._infer_kind_from_roles({"x": raw.get("x"), "y": raw.get("y"), "z": raw.get("z")})

    def _infer_kind_from_roles(self, roles: dict) -> str:
        x_columns = roles.get("x") or []
        y_columns = roles.get("y") or []
        z_columns = roles.get("z") or []
        if z_columns and x_columns and y_columns:
            return "contour"
        if not x_columns or not y_columns:
            return "histogram"
        if self._is_numeric(x_columns[0]) and self._is_numeric(y_columns[0]):
            return "scatter"
        return "bar"

    def _element_kind(self, element: dict) -> str:
        kind = element.get("kind") or "Auto"
        if kind != "Auto":
            return str(kind)
        return self._infer_kind_from_roles(element.get("roles") or {})

    def _set_row_visible(self, widget, visible: bool) -> None:
        wrapper = self._zone_wrappers.get(widget)
        if wrapper is not None:
            wrapper[0].setVisible(visible)
            wrapper[1].setVisible(visible)
            return
        widget.setVisible(visible)
        form = getattr(self, "_form", None)
        label = form.labelForField(widget) if form is not None else None
        if label is not None:
            label.setVisible(visible)

    def _update_roles(self, *_args) -> None:
        if not hasattr(self, "canvas"):
            return
        editor_kind = self._editor_kind()
        if editor_kind == "Auto":
            canvas_roles = {"x", "y", "y2", "group"}
            option_roles: set[str] = set()
        else:
            roles = set(self.definitions.get(editor_kind, {}).get("roles", ["x", "y"]))
            canvas_roles = roles & self._canvas_roles
            option_roles = roles - self._canvas_roles
        for role in self._canvas_roles:
            self.canvas.set_role_visible(role, role in canvas_roles)
        for role, widget in self._role_widgets.items():
            if role in self._canvas_roles:
                continue
            self._set_row_visible(widget, role in option_roles)
        kind = self._current_kind()
        self.canvas.y_zone.set_multi(kind != "variability")

    # ------------------------------------------------------------------
    # Preview lifecycle
    # ------------------------------------------------------------------
    def _schedule_preview(self, *_args) -> None:
        self._preview_timer.start()

    def _close_preview_figure(self) -> None:
        if self._preview_figure is not None:
            try:
                import matplotlib.pyplot as plt

                plt.close(self._preview_figure)
            except Exception:
                pass
            self._preview_figure = None

    def _clear_preview(self) -> None:
        self._close_preview_figure()
        self._preview_canvas = None
        if hasattr(self, "canvas"):
            self.canvas.set_status("")
            self.canvas.show_placeholder()

    def _update_preview(self) -> None:
        if not hasattr(self, "canvas"):
            return
        roles = self._live_roles()
        has_roles = any(roles.values())
        if not has_roles and self._editor_kind() == "Auto":
            self._close_preview_figure()
            self._preview_canvas = None
            self.canvas.show_placeholder()
            self.canvas.set_status("")
            self.preview_status.setText("Preview")
            self.preview_status.setStyleSheet("color:#5a6270;")
            return
        element = {"kind": self._editor_kind(), "roles": roles, "options": {}}
        try:
            plots, _notes, _replay = self._plots_for_element(element)
        except Exception as exc:
            self._show_preview_error(str(exc))
            return
        if not plots:
            self._show_preview_error("No preview is available for this graph.")
            return
        try:
            figure = build_figure(plots[0])
        except Exception as exc:
            self._show_preview_error(str(exc))
            return
        self._close_preview_figure()
        self._preview_figure = figure
        self._preview_canvas = self.canvas.set_figure(figure)
        self.canvas.set_status("")
        if len(plots) > 1:
            self.preview_status.setText(f"Preview: showing 1 of {len(plots)} plots")
        else:
            self.preview_status.setText("Preview")
        self.preview_status.setStyleSheet("color:#5a6270;")

    def _show_preview_error(self, message: str) -> None:
        self._close_preview_figure()
        self._preview_canvas = None
        self.canvas.show_placeholder()
        self.canvas.set_status(message)
        self.preview_status.setText(f"Preview unavailable: {message}")
        self.preview_status.setStyleSheet("color:#a33;")

    # ------------------------------------------------------------------
    # Replay
    # ------------------------------------------------------------------
    @staticmethod
    def _set_zone_value(zone: ColumnDropZone, value) -> None:
        if value is None:
            zone.clear()
        elif isinstance(value, (list, tuple, set)):
            zone.set_columns([str(column) for column in value])
        else:
            zone.set_column(str(value))

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        kind = params.get("kind")
        self._syncing = True
        try:
            if kind:
                self._set_editor_kind(kind)
            x_value = params.get("x_columns") or params.get("x")
            y_value = params.get("y_columns") or params.get("y")
            if kind in {"box", "violin", "strip"}:
                x_value = x_value or params.get("group")
                y_value = y_value or params.get("column")
            if kind == "bar" and "error_column" not in params:
                legacy_error = params.get("error")
                if isinstance(legacy_error, str) and legacy_error in self.table.data.columns:
                    params["error_column"] = legacy_error
            self._set_zone_value(self.canvas.x_zone, x_value)
            self._set_zone_value(self.canvas.y_zone, y_value)
            for key, zone in self._role_widgets.items():
                if key in {"x", "y", "columns"} or key not in params:
                    continue
                self._set_zone_value(zone, params[key])
            if "columns" in params:
                self._set_zone_value(self.columns_zone, params.get("columns"))
        finally:
            self._syncing = False
        self._update_roles()
        self._schedule_preview()

    # ------------------------------------------------------------------
    # Computation
    # ------------------------------------------------------------------
    def _row_styles(self, index) -> dict:
        try:
            return {row_id: self.table.row_state(row_id) for row_id in index}
        except Exception:
            return {}

    @staticmethod
    def _job_suffix(x_columns: list[str], y_columns: list[str], x_name: str | None, y_name: str | None) -> str:
        if len(x_columns) <= 1 and len(y_columns) <= 1:
            return ""
        if len(x_columns) > 1 and len(y_columns) > 1:
            return f" \u2014 {x_name} vs {y_name}"
        if len(x_columns) > 1:
            return f" \u2014 {x_name}"
        return f" \u2014 {y_name}"

    @staticmethod
    def _role_one(element: dict, key: str) -> str | None:
        values = (element.get("roles") or {}).get(key) or []
        return values[0] if values else None

    def _plots_for_element(self, element: dict) -> tuple[list[PlotSpec], list[str]]:
        kind = self._element_kind(element)
        roles = element.get("roles") or {}
        data = self.table.plot_df()
        base_ids = self.table.plot_row_ids()
        x_columns = [column for column in roles.get("x", []) if column in data.columns]
        y_columns = [column for column in roles.get("y", []) if column in data.columns]
        y2 = self._role_one(element, "y2")
        z = self._role_one(element, "z")
        size = self._role_one(element, "size")
        group = self._role_one(element, "group")
        shape = self._role_one(element, "shape")
        facet = self._role_one(element, "facet")
        row_name = self._role_one(element, "row")
        column_name = self._role_one(element, "column")
        category = self._role_one(element, "category")
        count = self._role_one(element, "count")
        error_column = self._role_one(element, "error_column")
        params: dict = {}
        if shape:
            params["shape"] = shape
        bins = 0
        distribution_label = "None"
        method = "pearson"
        error_label = "Standard deviation"
        jobs: list[tuple[dict, str, pl.DataFrame]] = []
        matrix_columns = [column for column in roles.get("columns", []) if column in data.columns]

        if kind in {"histogram", "density"}:
            values = x_columns or y_columns
            if not values:
                raise ValueError("Choose a value column.")
            for value_column in values:
                job_params = dict(params)
                job_params.update({"column": value_column, "group": group})
                if kind == "histogram":
                    job_params["bins"] = bins if bins > 0 else "auto"
                    distribution_map = {
                        "Normal": "norm",
                        "Lognormal": "lognorm",
                        "Weibull": "weibull_min",
                        "Gamma": "gamma",
                        "Exponential": "expon",
                        "Beta": "beta",
                        "Uniform": "uniform",
                    }
                    distribution = distribution_map.get(distribution_label)
                    if distribution:
                        values_array = data[value_column].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
                        if len(values_array) >= 3:
                            try:
                                scipy_distribution = getattr(scipy_stats, distribution)
                                if distribution == "norm":
                                    fit_args = (float(values_array.mean()), float(values_array.std(ddof=1)))
                                else:
                                    fit_args = tuple(float(value) for value in scipy_distribution.fit(values_array))
                                job_params["distribution"] = distribution
                                job_params["scipy_distribution"] = distribution
                                job_params["fit_args"] = fit_args
                            except Exception:
                                pass
                elif kind == "density":
                    job_params["bins"] = bins if bins > 0 else "auto"
                suffix = self._job_suffix(values, [], value_column, None)
                jobs.append((job_params, suffix, data))
        elif kind in {"box", "violin", "strip"}:
            if not y_columns:
                raise ValueError("Choose a value (Y) column.")
            categories = x_columns
            if categories:
                for category_column in categories:
                    for value_column in y_columns:
                        job_params = dict(params)
                        job_params.update({"column": value_column, "x": category_column})
                        suffix = self._job_suffix(categories, y_columns, category_column, value_column)
                        jobs.append((job_params, suffix, data))
            else:
                for value_column in y_columns:
                    job_params = dict(params)
                    job_params.update({"column": value_column})
                    suffix = self._job_suffix([], y_columns, None, value_column)
                    jobs.append((job_params, suffix, data))
        elif kind in {"scatter", "bubble", "area", "line", "bar", "dotplot"}:
            if not x_columns or not y_columns:
                raise ValueError("Choose X and Y columns.")
            for x_column in x_columns:
                for y_column in y_columns:
                    job_params = dict(params)
                    job_params.update({"x": x_column, "y": y_column})
                    if kind in {"scatter", "bubble", "bar", "dotplot"}:
                        job_params["group"] = group
                    if kind in {"scatter", "bubble"}:
                        job_params["shape"] = shape
                    if kind == "bubble":
                        job_params["size"] = size
                    if kind in {"scatter", "line", "bar"} and y2 and y2 in data.columns and y2 != y_column:
                        job_params["y2"] = y2
                    if kind == "bar" and error_column and error_column in data.columns:
                        job_params["error_column"] = error_column
                    if kind == "area":
                        job_params["group"] = group
                    suffix = self._job_suffix(x_columns, y_columns, x_column, y_column)
                    jobs.append((job_params, suffix, data))
        elif kind == "variability":
            if not x_columns or not y_columns:
                raise ValueError("Choose one or more X columns and one Y column.")
            error_by_label = {
                "Standard deviation": "sd",
                "Standard error": "se",
                "95% CI": "ci",
                "Range": "range",
                "None": "none",
            }
            job_params = dict(params)
            job_params.update(
                {
                    "x": list(x_columns),
                    "y": y_columns[0],
                    "group": group,
                    "error": error_by_label.get(error_label, "sd"),
                }
            )
            jobs.append((job_params, "", data))
        elif kind in {"scatter3d", "line3d"}:
            if not x_columns or not y_columns or not z:
                raise ValueError("Choose X, Y, and Z columns.")
            job_params = dict(params)
            job_params.update({"x": x_columns[0], "y": y_columns[0], "z": z, "group": group})
            if kind == "scatter3d":
                job_params["size"] = size
            jobs.append((job_params, "", data))
        elif kind in {"heatmap", "contour", "surface"}:
            if not x_columns or not y_columns or not z:
                raise ValueError("Choose X, Y, and Z columns.")
            job_params = dict(params)
            job_params.update({"x": x_columns[0], "y": y_columns[0], "z": z})
            jobs.append((job_params, "", data))
        elif kind == "pie":
            category_column = category or (x_columns[0] if x_columns else None)
            if not category_column:
                raise ValueError("Choose a category column.")
            job_params = dict(params)
            job_params.update({"category": category_column})
            if count:
                job_params["count"] = count
            jobs.append((job_params, "", data))
        elif kind == "parallel_coordinates":
            if len(matrix_columns) < 2:
                raise ValueError("Check at least two variables.")
            job_params = dict(params)
            job_params.update({"columns": matrix_columns, "group": group})
            jobs.append((job_params, "", data))
        elif kind == "correlation_heatmap":
            numeric_columns = [column for column in matrix_columns if dtypes.is_numeric(data[column].dtype)]
            if len(numeric_columns) < 2:
                raise ValueError("Check at least two numeric variables.")
            job_params = dict(params)
            job_params.update({"columns": numeric_columns, "method": method})
            jobs.append((job_params, "", data))
        elif kind == "pairplot":
            numeric_columns = [column for column in matrix_columns if dtypes.is_numeric(data[column].dtype)]
            if len(numeric_columns) < 2:
                raise ValueError("Check at least two numeric variables.")
            job_params = dict(params)
            job_params.update({"columns": numeric_columns})
            jobs.append((job_params, "", data))
        elif kind == "mosaic":
            if not row_name or not column_name:
                raise ValueError("Choose row and column variables.")
            job_params = dict(params)
            job_params.update({"row": row_name, "column": column_name})
            jobs.append((job_params, "", data))
        elif kind == "pareto":
            category_column = category or (x_columns[0] if x_columns else None)
            if not category_column:
                raise ValueError("Choose a category column.")
            job_params = dict(params)
            if count:
                job_params.update({"category": category_column, "count": count})
                jobs.append((job_params, "", data))
            else:
                counts = (
                    data.select(
                        pl.col(category_column).cast(pl.Utf8).fill_null("(missing)").alias(category_column)
                    )
                    .group_by(category_column)
                    .len(name="Count")
                    .sort("Count", descending=True)
                )
                counts = counts.with_columns(
                    (pl.col("Count") / pl.col("Count").sum() * 100)
                    .cum_sum()
                    .alias("Cumulative Percent")
                )
                job_params.update(
                    {"category": category_column, "count": "Count", "cumulative": "Cumulative Percent"}
                )
                jobs.append((job_params, "", counts))
        else:
            raise ValueError("Unsupported plot type.")

        facet_levels = []
        notes = []
        if facet and facet in data.columns:
            levels = data[facet].unique().to_list()
            facet_levels = levels[:12]
            if len(levels) > 12:
                notes.append(f"Facet levels truncated to the first 12 of {len(levels)}.")
        entries: list[dict] = []
        for job_params, suffix, job_data in jobs:
            if facet_levels and facet in job_data.columns:
                for level in facet_levels:
                    if dtypes.is_missing(level):
                        mask = job_data[facet].is_null()
                        chunk = job_data.filter(mask)
                        level_label = "(missing)"
                    else:
                        mask = job_data[facet] == level
                        chunk = job_data.filter(mask)
                        level_label = level
                    if job_data is data:
                        flags = mask.fill_null(False).to_list()
                        chunk_ids = [row_id for row_id, flag in zip(base_ids, flags) if flag]
                    else:
                        chunk_ids = list(range(chunk.height))
                    entries.append(
                        {
                            "params": dict(job_params),
                            "data": chunk,
                            "row_ids": chunk_ids,
                            "title": f"{kind.title()}{suffix} \u2014 {facet} = {level_label}",
                            "facet": facet,
                            "facet_value": level,
                            "replay_data": None,
                        }
                    )
            else:
                entries.append(
                    {
                        "params": dict(job_params),
                        "data": job_data,
                        "row_ids": base_ids if job_data is data else list(range(job_data.height)),
                        "title": f"{kind.title()}{suffix}",
                        "facet": None,
                        "facet_value": None,
                        "replay_data": job_data if job_data is not data else None,
                    }
                )

        plots = [
            PlotSpec(
                kind=kind,
                params=dict(entry["params"]),
                title=entry["title"],
                data=entry["data"],
                row_ids=list(entry["row_ids"]),
                row_styles=self._row_styles(entry["row_ids"]),
            )
            for entry in entries
        ]
        replay: list[dict] = []
        for entry in entries:
            item = {
                "kind": kind,
                "params": dict(entry["params"]),
                "title": entry["title"],
            }
            if entry["facet"] is not None:
                item["facet"] = entry["facet"]
                item["facet_value"] = entry["facet_value"]
            if entry["replay_data"] is not None:
                item["columns"] = [str(column) for column in entry["replay_data"].columns]
                item["data"] = entry["replay_data"].to_dicts()
                item["row_ids"] = list(entry["row_ids"])
            replay.append(item)
        return plots, notes, replay

    def compute(self) -> AnalysisResult:
        element = {
            "kind": self._editor_kind(),
            "roles": self._live_roles(),
            "options": {},
        }
        if not any((element["roles"] or {}).values()):
            raise ValueError("Choose columns for at least one graph role.")
        plots, notes, replay = self._plots_for_element(element)
        if not plots:
            raise ValueError("No plot could be built from the selected columns.")
        if len(plots) > 12:
            notes.append(f"Plot count truncated to the first 12 of {len(plots)}.")
            plots = plots[:12]
            replay = replay[:12]
        first = plots[0]
        roles = element["roles"]
        result_params = dict(first.params)
        result_params["kind"] = first.kind
        if roles.get("x"):
            result_params["x_columns"] = list(roles["x"])
            result_params.setdefault("x", roles["x"][0])
        if roles.get("y"):
            result_params["y_columns"] = list(roles["y"])
            result_params.setdefault("y", roles["y"][0])
        if first.kind == "variability":
            result_params["x"] = list(roles.get("x") or [])
        if first.kind in {"correlation_heatmap", "pairplot", "parallel_coordinates"}:
            result_params["columns"] = list(roles.get("columns") or [])
        result_params["title"] = ""
        if replay:
            result_params["_replay_plots"] = replay
        result = AnalysisResult(
            title="Graph",
            analysis_type="plot",
            source_table=self.table.name,
            params=result_params,
        )
        result.plots.extend(plots)
        result.summary = f"Graph of {self.table.name}."
        if len(result.plots) > 1:
            result.summary += f" {len(result.plots)} plots."
        if notes:
            result.notes = " ".join(dict.fromkeys(notes))
        return result


class PlotEditDialog(IndependentDialog):
    """Edit every display setting of an existing plot without rebuilding the analysis."""

    MANAGED = (
        "x_label",
        "y_label",
        "z_label",
        "x_label_size",
        "y_label_size",
        "x_tick_size",
        "y_tick_size",
        "x_tick_rotation",
        "x_min",
        "x_max",
        "y_min",
        "y_max",
        "x_scale",
        "y_scale",
        "log_x",
        "log_y",
        "ref_lines",
        "ref_lines_x",
        "annotations",
        "legend_position",
        "marker_size",
        "bubble_scale",
        "jitter",
        "show_points",
        "smooth",
        "smooth_method",
        "bins",
        "method",
        "error",
        "error_column",
        "y1_show_points",
        "y1_show_line",
        "y2_show_points",
        "y2_show_line",
        "y1_color",
        "y2_color",
        "y1_line_width",
        "y2_line_width",
        "y2_marker_size",
        "distribution",
        "scipy_distribution",
        "fit_args",
    )

    _DISTRIBUTION_TO_SCIPY = {
        "Normal": "norm",
        "Lognormal": "lognorm",
        "Weibull": "weibull_min",
        "Gamma": "gamma",
        "Exponential": "expon",
        "Beta": "beta",
        "Uniform": "uniform",
    }

    _SCIPY_TO_LABEL = {
        "norm": "Normal",
        "normal": "Normal",
        "lognorm": "Lognormal",
        "lognormal": "Lognormal",
        "weibull_min": "Weibull",
        "gamma": "Gamma",
        "expon": "Exponential",
        "beta": "Beta",
        "uniform": "Uniform",
    }

    _ERROR_TO_KEY = {
        "Standard deviation": "sd",
        "Standard error": "se",
        "95% CI": "ci",
        "Range": "range",
        "None": "none",
    }

    _KEY_TO_ERROR = {value: key for key, value in _ERROR_TO_KEY.items()}

    def __init__(self, plot: PlotSpec, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Plot")
        self.resize(560, 720)
        self.plot = plot
        self.original = dict(plot.params or {})
        params = self.original
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        form = QFormLayout(container)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll.setWidget(container)
        outer.addWidget(scroll, 1)

        self.title_edit = QLineEdit(plot.title or "")
        self.x_label_edit = QLineEdit(str(params.get("x_label", "")))
        self.y_label_edit = QLineEdit(str(params.get("y_label", "")))
        self.z_label_edit = QLineEdit(str(params.get("z_label", "")))
        self.x_label_size_spin = QSpinBox()
        self.x_label_size_spin.setRange(0, 40)
        self.x_label_size_spin.setSpecialValueText("Auto")
        self.x_label_size_spin.setValue(int(params.get("x_label_size", 0) or 0))
        self.y_label_size_spin = QSpinBox()
        self.y_label_size_spin.setRange(0, 40)
        self.y_label_size_spin.setSpecialValueText("Auto")
        self.y_label_size_spin.setValue(int(params.get("y_label_size", 0) or 0))
        self.x_tick_size_spin = QSpinBox()
        self.x_tick_size_spin.setRange(0, 40)
        self.x_tick_size_spin.setSpecialValueText("Auto")
        try:
            x_tick_size = int(params.get("x_tick_size", 0) or 0)
        except (TypeError, ValueError):
            x_tick_size = 0
        self.x_tick_size_spin.setValue(max(0, min(40, x_tick_size)))
        self.y_tick_size_spin = QSpinBox()
        self.y_tick_size_spin.setRange(0, 40)
        self.y_tick_size_spin.setSpecialValueText("Auto")
        try:
            y_tick_size = int(params.get("y_tick_size", 0) or 0)
        except (TypeError, ValueError):
            y_tick_size = 0
        self.y_tick_size_spin.setValue(max(0, min(40, y_tick_size)))
        self.x_tick_rotation_spin = QSpinBox()
        self.x_tick_rotation_spin.setRange(-90, 90)
        self.x_tick_rotation_spin.setSuffix("\u00b0")
        rotation_value = params.get("x_tick_rotation")
        try:
            rotation = int(round(float(rotation_value)))
        except (TypeError, ValueError):
            rotation = 0
            rotation_value = None
        self.x_tick_rotation_spin.setValue(max(-90, min(90, rotation)))
        self.x_tick_rotation_auto = QCheckBox("Auto")
        self.x_tick_rotation_auto.setChecked(rotation_value in (None, ""))
        self.x_tick_rotation_spin.setEnabled(not self.x_tick_rotation_auto.isChecked())
        self.x_tick_rotation_auto.toggled.connect(
            lambda checked: self.x_tick_rotation_spin.setEnabled(not checked)
        )
        self.x_tick_rotation_row = QWidget()
        rotation_layout = QHBoxLayout(self.x_tick_rotation_row)
        rotation_layout.setContentsMargins(0, 0, 0, 0)
        rotation_layout.addWidget(self.x_tick_rotation_spin, 1)
        rotation_layout.addWidget(self.x_tick_rotation_auto)
        self.x_min_edit = QLineEdit("" if params.get("x_min") is None else str(params["x_min"]))
        self.x_max_edit = QLineEdit("" if params.get("x_max") is None else str(params["x_max"]))
        self.y_min_edit = QLineEdit("" if params.get("y_min") is None else str(params["y_min"]))
        self.y_max_edit = QLineEdit("" if params.get("y_max") is None else str(params["y_max"]))
        self.x_scale_combo = QComboBox()
        self.x_scale_combo.addItems(["Auto", "Linear", "Log"])
        self.y_scale_combo = QComboBox()
        self.y_scale_combo.addItems(["Auto", "Linear", "Log"])
        for combo, key, log_key in (
            (self.x_scale_combo, "x_scale", "log_x"),
            (self.y_scale_combo, "y_scale", "log_y"),
        ):
            value = params.get(key) or ("log" if params.get(log_key) else "auto")
            combo.setCurrentText({"log": "Log", "linear": "Linear"}.get(str(value).lower(), "Auto"))
        self.ref_lines_edit = QLineEdit(", ".join(str(value) for value in (params.get("ref_lines") or [])))
        self.ref_lines_x_edit = QLineEdit(", ".join(str(value) for value in (params.get("ref_lines_x") or [])))
        self.annotations_edit = QLineEdit(
            "; ".join(
                f'{item.get("x")},{item.get("y")},{item.get("text")}'
                for item in (params.get("annotations") or [])
                if isinstance(item, dict)
            )
        )
        self.legend_combo = QComboBox()
        self.legend_combo.addItems(["Best", "Upper right", "Upper left", "Lower right", "Lower left", "Outside right"])
        self.legend_combo.setCurrentText(str(params.get("legend_position") or "Best"))
        self.marker_spin = QSpinBox()
        self.marker_spin.setRange(1, 500)
        try:
            self.marker_spin.setValue(int(params.get("marker_size", 28)))
        except (TypeError, ValueError):
            self.marker_spin.setValue(28)
        self.bubble_scale_slider = QSlider(Qt.Orientation.Horizontal)
        self.bubble_scale_slider.setRange(25, 400)
        self.bubble_scale_slider.setSingleStep(5)
        try:
            bubble_scale = int(round(float(params.get("bubble_scale", 1.0)) * 100))
        except (TypeError, ValueError):
            bubble_scale = 100
        self.bubble_scale_slider.setValue(max(25, min(400, bubble_scale)))
        self.bubble_scale_value = QLabel(f"{self.bubble_scale_slider.value()}%")
        self.bubble_scale_slider.valueChanged.connect(
            lambda value: self.bubble_scale_value.setText(f"{value}%")
        )
        self.bubble_scale_container = QWidget()
        bubble_layout = QHBoxLayout(self.bubble_scale_container)
        bubble_layout.setContentsMargins(0, 0, 0, 0)
        bubble_layout.addWidget(self.bubble_scale_slider, 1)
        bubble_layout.addWidget(self.bubble_scale_value)
        self.y1_points_check = QCheckBox()
        self.y1_points_check.setChecked(bool(params.get("y1_show_points", plot.kind == "scatter")))
        self.y1_line_check = QCheckBox()
        self.y1_line_check.setChecked(bool(params.get("y1_show_line", plot.kind == "line")))
        self.y1_color_button = _ColorButton(params.get("y1_color"))
        self.y1_color_clear = QPushButton("Clear")
        self.y1_line_width_spin = QDoubleSpinBox()
        self.y1_line_width_spin.setRange(0.5, 6.0)
        self.y1_line_width_spin.setSingleStep(0.1)
        self.y1_line_width_spin.setValue(float(params.get("y1_line_width", 1.8) or 1.8))
        self.y2_points_check = QCheckBox()
        self.y2_points_check.setChecked(bool(params.get("y2_show_points", True)))
        self.y2_line_check = QCheckBox()
        self.y2_line_check.setChecked(bool(params.get("y2_show_line", True)))
        self.y2_color_button = _ColorButton(params.get("y2_color"))
        self.y2_color_clear = QPushButton("Clear")
        self.y2_line_width_spin = QDoubleSpinBox()
        self.y2_line_width_spin.setRange(0.5, 6.0)
        self.y2_line_width_spin.setSingleStep(0.1)
        self.y2_line_width_spin.setValue(float(params.get("y2_line_width", 1.8) or 1.8))
        self.y2_marker_size_spin = QSpinBox()
        self.y2_marker_size_spin.setRange(1, 30)
        self.y2_marker_size_spin.setValue(int(params.get("y2_marker_size", 5) or 5))
        self.y1_color_clear.clicked.connect(lambda: self.y1_color_button.set_color(""))
        self.y2_color_clear.clicked.connect(lambda: self.y2_color_button.set_color(""))
        self.y1_color_row = QWidget()
        y1_color_layout = QHBoxLayout(self.y1_color_row)
        y1_color_layout.setContentsMargins(0, 0, 0, 0)
        y1_color_layout.addWidget(self.y1_color_button, 1)
        y1_color_layout.addWidget(self.y1_color_clear)
        self.y2_color_row = QWidget()
        y2_color_layout = QHBoxLayout(self.y2_color_row)
        y2_color_layout.setContentsMargins(0, 0, 0, 0)
        y2_color_layout.addWidget(self.y2_color_button, 1)
        y2_color_layout.addWidget(self.y2_color_clear)
        self.bins_spin = QSpinBox()
        self.bins_spin.setRange(0, 500)
        bins = params.get("bins", "auto")
        try:
            self.bins_spin.setValue(int(bins) if bins not in (None, "auto") else 0)
        except (TypeError, ValueError):
            self.bins_spin.setValue(0)
        self.jitter_check = QCheckBox()
        self.jitter_check.setChecked(bool(params.get("jitter")))
        self.show_points_check = QCheckBox()
        self.show_points_check.setChecked(bool(params.get("show_points", True)))
        self.smooth_check = QCheckBox()
        self.smooth_check.setChecked(bool(params.get("smooth")))
        self.smooth_combo = QComboBox()
        self.smooth_combo.addItems(["Linear", "LOWESS", "Spline", "Moving average"])
        method = str(params.get("smooth_method") or "linear")
        self.smooth_combo.setCurrentText(next((label for label in ["Linear", "LOWESS", "Spline", "Moving average"] if label.lower() == method.lower()), "Linear"))

        self.method_combo = QComboBox()
        self.method_combo.addItems(["pearson", "spearman", "kendall"])
        self.method_combo.setCurrentText(str(params.get("method") or "pearson"))
        self.variability_error_combo = QComboBox()
        self.variability_error_combo.addItems(list(self._ERROR_TO_KEY))
        self.variability_error_combo.setCurrentText(
            self._KEY_TO_ERROR.get(str(params.get("error") or "sd"), "Standard deviation")
        )
        self.error_column_combo = ColumnDropCombo()
        self.error_column_combo.addItem("(none)", None)
        data = getattr(plot, "data", None)
        data_columns = list(getattr(data, "columns", []))
        for column in data_columns:
            self.error_column_combo.addItem(column, column)
        error_column = params.get("error_column") or params.get("error")
        if not isinstance(error_column, str) or error_column not in data_columns:
            error_column = None
        error_index = self.error_column_combo.findData(error_column)
        if error_index >= 0:
            self.error_column_combo.setCurrentIndex(error_index)
        self.distribution_combo = QComboBox()
        self.distribution_combo.addItems(["None", *self._DISTRIBUTION_TO_SCIPY])
        self.distribution_combo.setCurrentText(
            self._SCIPY_TO_LABEL.get(
                str(params.get("scipy_distribution") or params.get("distribution") or ""),
                "None",
            )
        )

        for label, widget in (
            ("Title", self.title_edit),
            ("X axis title", self.x_label_edit),
            ("Y axis title", self.y_label_edit),
            ("Z axis title", self.z_label_edit),
            ("X title size (0 = auto)", self.x_label_size_spin),
            ("Y title size (0 = auto)", self.y_label_size_spin),
            ("X value size (0 = auto)", self.x_tick_size_spin),
            ("Y value size (0 = auto)", self.y_tick_size_spin),
            ("X value rotation", self.x_tick_rotation_row),
            ("X minimum (blank = auto)", self.x_min_edit),
            ("X maximum (blank = auto)", self.x_max_edit),
            ("Y minimum (blank = auto)", self.y_min_edit),
            ("Y maximum (blank = auto)", self.y_max_edit),
            ("X scale", self.x_scale_combo),
            ("Y scale", self.y_scale_combo),
            ("Horizontal reference lines (Y)", self.ref_lines_edit),
            ("Vertical reference lines (X)", self.ref_lines_x_edit),
            ("Annotations: x,y,text; ...", self.annotations_edit),
            ("Legend position", self.legend_combo),
            ("Marker size", self.marker_spin),
            ("Histogram bins (0 = auto)", self.bins_spin),
        ):
            form.addRow(label, widget)
        self.bubble_scale_label = QLabel("Bubble size (%)")
        form.addRow(self.bubble_scale_label, self.bubble_scale_container)
        self.jitter_check.setText("Jitter points")
        self.show_points_check.setText("Show data points")
        self.smooth_check.setText("Add smoother")
        self.y1_points_check.setText("Y1 points")
        self.y1_line_check.setText("Y1 line")
        self.y2_points_check.setText("Y2 points")
        self.y2_line_check.setText("Y2 line")
        form.addRow("", self.jitter_check)
        form.addRow("", self.show_points_check)
        form.addRow("", self.smooth_check)
        form.addRow("", self.y1_points_check)
        form.addRow("", self.y1_line_check)
        self.y1_color_label = QLabel("Y1 color")
        form.addRow(self.y1_color_label, self.y1_color_row)
        self.y1_line_width_label = QLabel("Y1 line width")
        form.addRow(self.y1_line_width_label, self.y1_line_width_spin)
        form.addRow("", self.y2_points_check)
        form.addRow("", self.y2_line_check)
        self.y2_color_label = QLabel("Y2 color")
        form.addRow(self.y2_color_label, self.y2_color_row)
        self.y2_line_width_label = QLabel("Y2 line width")
        form.addRow(self.y2_line_width_label, self.y2_line_width_spin)
        self.y2_marker_size_label = QLabel("Y2 marker size")
        form.addRow(self.y2_marker_size_label, self.y2_marker_size_spin)
        form.addRow("Smoother", self.smooth_combo)
        self._has_y2 = plot.kind in {"scatter", "line", "bar"} and bool(params.get("y2"))
        self._has_y1 = plot.kind in {"scatter", "line"}
        self.bubble_scale_label.setVisible(plot.kind == "bubble")
        self.bubble_scale_container.setVisible(plot.kind == "bubble")
        for widget in (
            self.y1_points_check,
            self.y1_line_check,
            self.y1_color_label,
            self.y1_color_row,
            self.y1_line_width_label,
            self.y1_line_width_spin,
        ):
            widget.setVisible(self._has_y1)
        for widget in (
            self.y2_points_check,
            self.y2_line_check,
            self.y2_color_label,
            self.y2_color_row,
            self.y2_line_width_label,
            self.y2_line_width_spin,
            self.y2_marker_size_label,
            self.y2_marker_size_spin,
        ):
            widget.setVisible(self._has_y2)

        self.method_label = QLabel("Correlation method")
        form.addRow(self.method_label, self.method_combo)
        self.variability_label = QLabel("Variability error bars")
        form.addRow(self.variability_label, self.variability_error_combo)
        self.error_column_label = QLabel("Bar error values")
        form.addRow(self.error_column_label, self.error_column_combo)
        self.distribution_label = QLabel("Distribution fit")
        form.addRow(self.distribution_label, self.distribution_combo)
        if plot.kind != "correlation_heatmap":
            self.method_label.hide()
            self.method_combo.hide()
        if plot.kind != "variability":
            self.variability_label.hide()
            self.variability_error_combo.hide()
        if plot.kind != "bar":
            self.error_column_label.hide()
            self.error_column_combo.hide()
        if plot.kind != "histogram":
            self.distribution_label.hide()
            self.distribution_combo.hide()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.Reset
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Reset).clicked.connect(self._reset)
        from statstudio.ui.dialogs.help_topics import add_help_button, install_context_help

        add_help_button(buttons, self)
        install_context_help(self)
        outer.addWidget(buttons)
        self.result: tuple[str, dict] | None = None

    def _reset(self) -> None:
        for edit in (
            self.title_edit,
            self.x_label_edit,
            self.y_label_edit,
            self.z_label_edit,
            self.x_min_edit,
            self.x_max_edit,
            self.y_min_edit,
            self.y_max_edit,
            self.ref_lines_edit,
            self.ref_lines_x_edit,
            self.annotations_edit,
        ):
            edit.clear()
        self.x_label_size_spin.setValue(0)
        self.y_label_size_spin.setValue(0)
        self.x_tick_size_spin.setValue(0)
        self.y_tick_size_spin.setValue(0)
        self.x_tick_rotation_spin.setValue(0)
        self.x_tick_rotation_auto.setChecked(True)
        self.x_scale_combo.setCurrentText("Auto")
        self.y_scale_combo.setCurrentText("Auto")
        self.legend_combo.setCurrentText("Best")
        self.marker_spin.setValue(28)
        self.bubble_scale_slider.setValue(100)
        self.y1_points_check.setChecked(self.plot.kind == "scatter")
        self.y1_line_check.setChecked(self.plot.kind == "line")
        self.y1_color_button.set_color("")
        self.y1_line_width_spin.setValue(1.8)
        self.y2_points_check.setChecked(True)
        self.y2_line_check.setChecked(True)
        self.y2_color_button.set_color("")
        self.y2_line_width_spin.setValue(1.8)
        self.y2_marker_size_spin.setValue(5)
        self.bins_spin.setValue(0)
        self.jitter_check.setChecked(False)
        self.show_points_check.setChecked(True)
        self.smooth_check.setChecked(False)
        self.smooth_combo.setCurrentText("Linear")
        self.method_combo.setCurrentText("pearson")
        self.variability_error_combo.setCurrentText("Standard deviation")
        self.error_column_combo.setCurrentIndex(0)
        self.distribution_combo.setCurrentText("None")

    def _fit_distribution(self, scipy_name: str, column: str | None) -> tuple[float, ...] | None:
        data = getattr(self.plot, "data", None)
        if data is None or not column or column not in data.columns:
            return None
        values = data[column].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
        if len(values) < 3:
            return None
        try:
            distribution = getattr(scipy_stats, scipy_name)
            if scipy_name == "norm":
                return (float(values.mean()), float(values.std(ddof=1)))
            return tuple(float(value) for value in distribution.fit(values))
        except Exception:
            return None

    def accept(self) -> None:
        params = dict(self.original)
        for key in self.MANAGED:
            params.pop(key, None)
        for key, edit in (
            ("x_label", self.x_label_edit),
            ("y_label", self.y_label_edit),
            ("z_label", self.z_label_edit),
        ):
            value = edit.text().strip()
            if value:
                params[key] = value
        if self.x_label_size_spin.value() > 0:
            params["x_label_size"] = self.x_label_size_spin.value()
        if self.y_label_size_spin.value() > 0:
            params["y_label_size"] = self.y_label_size_spin.value()
        if self.x_tick_size_spin.value() > 0:
            params["x_tick_size"] = self.x_tick_size_spin.value()
        if self.y_tick_size_spin.value() > 0:
            params["y_tick_size"] = self.y_tick_size_spin.value()
        if not self.x_tick_rotation_auto.isChecked():
            params["x_tick_rotation"] = self.x_tick_rotation_spin.value()
        for key, edit in (
            ("x_min", self.x_min_edit),
            ("x_max", self.x_max_edit),
            ("y_min", self.y_min_edit),
            ("y_max", self.y_max_edit),
        ):
            value = _float_or_none(edit.text())
            if value is not None:
                params[key] = value
        for combo, key, log_key in (
            (self.x_scale_combo, "x_scale", "log_x"),
            (self.y_scale_combo, "y_scale", "log_y"),
        ):
            scale = combo.currentText().lower()
            if scale == "log":
                params[key] = "log"
                params[log_key] = True
            elif scale == "linear":
                params[key] = "linear"
        ref_lines = _float_list(self.ref_lines_edit.text())
        if ref_lines:
            params["ref_lines"] = ref_lines
        ref_lines_x = _float_list(self.ref_lines_x_edit.text())
        if ref_lines_x:
            params["ref_lines_x"] = ref_lines_x
        annotations = []
        for part in self.annotations_edit.text().split(";"):
            fields = [field.strip() for field in part.split(",")]
            if len(fields) >= 3:
                try:
                    annotations.append({"x": float(fields[0]), "y": float(fields[1]), "text": ",".join(fields[2:])})
                except ValueError:
                    continue
        if annotations:
            params["annotations"] = annotations
        legend_position = self.legend_combo.currentText()
        if legend_position and legend_position != "Best":
            params["legend_position"] = legend_position
        if self.marker_spin.value() != 28:
            params["marker_size"] = self.marker_spin.value()
        if self.plot.kind == "bubble":
            bubble_scale = self.bubble_scale_slider.value() / 100.0
            if abs(bubble_scale - 1.0) > 1e-9:
                params["bubble_scale"] = bubble_scale
            else:
                params.pop("bubble_scale", None)
        if self._has_y1:
            default_line = self.plot.kind == "line"
            default_points = self.plot.kind == "scatter"
            if self.y1_points_check.isChecked() != default_points:
                params["y1_show_points"] = self.y1_points_check.isChecked()
            else:
                params.pop("y1_show_points", None)
            if self.y1_line_check.isChecked() != default_line:
                params["y1_show_line"] = self.y1_line_check.isChecked()
            else:
                params.pop("y1_show_line", None)
            if self.y1_color_button.color():
                params["y1_color"] = self.y1_color_button.color()
            if abs(self.y1_line_width_spin.value() - 1.8) > 1e-9:
                params["y1_line_width"] = self.y1_line_width_spin.value()
        if self._has_y2:
            if not self.y2_points_check.isChecked():
                params["y2_show_points"] = False
            else:
                params.pop("y2_show_points", None)
            if not self.y2_line_check.isChecked():
                params["y2_show_line"] = False
            else:
                params.pop("y2_show_line", None)
            if self.y2_color_button.color():
                params["y2_color"] = self.y2_color_button.color()
            if abs(self.y2_line_width_spin.value() - 1.8) > 1e-9:
                params["y2_line_width"] = self.y2_line_width_spin.value()
            if self.y2_marker_size_spin.value() != 5:
                params["y2_marker_size"] = self.y2_marker_size_spin.value()
        bins = self.bins_spin.value()
        if bins > 0:
            params["bins"] = bins
        if self.jitter_check.isChecked():
            params["jitter"] = True
        if not self.show_points_check.isChecked():
            params["show_points"] = False
        if self.smooth_check.isChecked():
            params["smooth"] = True
            params["smooth_method"] = self.smooth_combo.currentText().lower()
        if self.plot.kind == "correlation_heatmap":
            params["method"] = self.method_combo.currentText()
        if self.plot.kind == "variability":
            params["error"] = self._ERROR_TO_KEY.get(self.variability_error_combo.currentText(), "sd")
        if self.plot.kind == "bar":
            error_column = self.error_column_combo.currentData()
            if error_column:
                params["error_column"] = error_column
        if self.plot.kind == "histogram":
            label = self.distribution_combo.currentText()
            scipy_name = self._DISTRIBUTION_TO_SCIPY.get(label)
            if scipy_name:
                column = params.get("column") or params.get("x")
                fit_args = self._fit_distribution(scipy_name, column)
                if fit_args is not None:
                    params["distribution"] = scipy_name
                    params["scipy_distribution"] = scipy_name
                    params["fit_args"] = fit_args
        self.result = (self.title_edit.text().strip(), params)
        super().accept()


class ColumnSwitcherDialog(IndependentDialog):
    """Swap the columns used by any role in existing plot specifications."""

    ROLE_KEYS = (
        "column",
        "x",
        "y",
        "y2",
        "z",
        "size",
        "group",
        "shape",
        "facet",
        "row",
        "category",
        "count",
        "error_column",
    )

    ROLE_LABELS = {
        "column": "Value",
        "x": "X",
        "y": "Y",
        "y2": "Y2",
        "z": "Z",
        "size": "Size",
        "group": "Group",
        "shape": "Shape",
        "facet": "Facet",
        "row": "Row",
        "category": "Category",
        "count": "Count",
        "error_column": "Error",
    }

    def __init__(self, table: DataTable, plots: list[PlotSpec], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Column Switcher")
        self.resize(560, 420)
        self.table = table
        self.plots = plots
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Choose a new column for any graph role. The plot page re-renders when you apply."))
        self.widget = QTableWidget()
        self.widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.widget.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.widget.setColumnCount(3)
        self.widget.setHorizontalHeaderLabels(["Graph", "Role", "Column"])
        self._rows: list[tuple[int, str, ColumnDropCombo]] = []
        rows: list[tuple[str, str, int, str]] = []
        for plot_index, plot in enumerate(plots):
            for key in self.ROLE_KEYS:
                value = plot.params.get(key)
                if isinstance(value, str) and value in table.columns:
                    rows.append((plot.title or plot.kind.title(), self.ROLE_LABELS.get(key, key), plot_index, key))
        self.widget.setRowCount(len(rows))
        for row, (title, role_label, plot_index, key) in enumerate(rows):
            self.widget.setItem(row, 0, QTableWidgetItem(title))
            self.widget.setItem(row, 1, QTableWidgetItem(role_label))
            combo = ColumnDropCombo()
            for column in table.columns:
                combo.addItem(column, column)
            current = self.plots[plot_index].params.get(key)
            index = combo.findData(current)
            if index >= 0:
                combo.setCurrentIndex(index)
            self.widget.setCellWidget(row, 2, combo)
            self._rows.append((plot_index, key, combo))
        self.widget.resizeColumnsToContents()
        self.widget.setColumnWidth(0, 200)
        row = QHBoxLayout()
        self.column_palette = ColumnDragList(table.columns)
        self.column_palette.setFixedWidth(170)
        row.addWidget(self.column_palette, 0)
        row.addWidget(self.widget, 1)
        layout.addLayout(row, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        from statstudio.ui.dialogs.help_topics import add_help_button, install_context_help

        add_help_button(buttons, self)
        install_context_help(self)
        layout.addWidget(buttons)
        self.result: list[dict] | None = None
        if not rows:
            self.widget.setRowCount(1)
            self.widget.setItem(0, 0, QTableWidgetItem("No switchable graph roles were found."))

    def accept(self) -> None:
        params_list = [dict(plot.params) for plot in self.plots]
        for plot_index, key, combo in self._rows:
            params_list[plot_index][key] = combo.currentData()
        self.result = params_list
        super().accept()
