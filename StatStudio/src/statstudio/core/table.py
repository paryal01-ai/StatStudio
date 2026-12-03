from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Iterable, Sequence

import numpy as np
import polars as pl

from statstudio.core import dtypes


ROW_ID = "__row_id__"


def _attach_rows(frame: pl.DataFrame, row_ids: list[int]) -> pl.DataFrame:
    """Tag a frame with the row ids it came from (used by the test helpers)."""
    frame._statstudio_row_ids = list(row_ids)
    return frame


@dataclass
class ColumnSpec:
    name: str
    data_type: str = "numeric"
    modeling_type: str = "continuous"
    formula: str | None = None
    format: str | None = None
    units: str = ""
    notes: str = ""
    missing_values: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ColumnSpec":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in payload.items() if k in known})


@dataclass
class TableScript:
    name: str
    code: str
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    analysis_type: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    journal_id: str = ""
    data_hash: str = ""
    role: str = "source"
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TableScript":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{key: value for key, value in payload.items() if key in known})


def coerce_frame(frame: Any) -> pl.DataFrame:
    """Return *frame* as a polars DataFrame."""
    if isinstance(frame, pl.DataFrame):
        return frame
    return pl.DataFrame(frame, infer_schema_length=None)


def format_value(spec: ColumnSpec | None, value: Any) -> str:
    """Render a cell using the column format with a safe fallback."""
    if value is None:
        return ""
    if dtypes.is_missing(value):
        return ""
    pattern = (spec.format or "").strip() if spec is not None else ""
    if pattern:
        try:
            if hasattr(value, "strftime") and "%" in pattern:
                return value.strftime(pattern)
            return format(value, pattern)
        except (TypeError, ValueError):
            pass
    if isinstance(value, (float, np.floating)):
        return f"{value: .6g}"
    return str(value)


def apply_missing_values(frame: pl.DataFrame, specs: dict[str, ColumnSpec]) -> pl.DataFrame:
    """Replace user-declared missing-value tokens without mutating raw data."""
    expressions = []
    for column, spec in specs.items():
        if not spec.missing_values or column not in frame.columns:
            continue
        tokens = list(spec.missing_values)
        if not tokens:
            continue
        expressions.append(
            pl.when(pl.col(column).is_in(tokens)).then(None).otherwise(pl.col(column)).alias(column)
        )
    if not expressions:
        return frame
    return frame.with_columns(expressions)


def _infer_data_type(dtype: Any) -> str:
    return dtypes.data_type(dtype)


def _infer_modeling_type(dtype: Any) -> str:
    return dtypes.modeling_type(dtype)


def infer_specs(df: pl.DataFrame, specs: dict[str, ColumnSpec] | None = None) -> dict[str, ColumnSpec]:
    specs = {key: ColumnSpec.from_dict(value.to_dict()) for key, value in (specs or {}).items()}
    schema = df.schema
    for column in df.columns:
        if column == ROW_ID:
            continue
        if column in specs:
            specs[column].name = str(column)
            continue
        dtype = schema.get(column)
        specs[column] = ColumnSpec(
            name=str(column),
            data_type=_infer_data_type(dtype),
            modeling_type=_infer_modeling_type(dtype),
        )
    return {name: specs[name] for name in df.columns if name != ROW_ID}


ROW_COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#ffff33", "#a65628", "#999999"]

def _encode_row_key(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return f"bool:{bool(value)}"
    if isinstance(value, (int, np.integer)):
        return f"int:{int(value)}"
    if isinstance(value, (float, np.floating)):
        return f"float:{float(value)!r}"
    return f"str:{value}"


def _decode_row_key(value: str) -> Any | None:
    if value.startswith("int:"):
        try:
            return int(value[4:])
        except ValueError:
            return None
    if value.startswith("float:"):
        try:
            return float(value[6:])
        except ValueError:
            return None
    if value.startswith("bool:"):
        return value[5:] == "True"
    if value.startswith("str:"):
        return value[4:]
    return None


ROW_MARKERS = ["circle", "square", "diamond", "triangle", "cross", "x"]


class DataTable:
    """A polars DataFrame plus column and row metadata."""

    def __init__(
        self,
        df: Any,
        name: str,
        source: str | None = None,
        specs: dict[str, ColumnSpec] | None = None,
        metadata: dict[str, Any] | None = None,
        row_filter: str | None = None,
        sort_spec: list[tuple[str, bool]] | None = None,
        excluded_rows: Iterable[Any] | None = None,
        hidden_columns: Iterable[str] | None = None,
        hidden_rows: Iterable[Any] | None = None,
        row_labels: dict[Any, str] | None = None,
        row_colors: dict[Any, str] | None = None,
        row_markers: dict[Any, str] | None = None,
        scripts: Iterable[TableScript] | None = None,
        formula_errors: dict[str, str] | None = None,
        modified: bool = False,
    ) -> None:
        is_lazy = isinstance(df, pl.LazyFrame)
        if is_lazy:
            work: pl.DataFrame | pl.LazyFrame = df
            column_names = list(work.collect_schema().names())
        else:
            work = coerce_frame(df)
            column_names = list(work.columns)
        original_names = [str(column) for column in column_names if column != ROW_ID]
        names: list[str] = []
        used: set[str] = set()
        for index, column in enumerate(original_names):
            base = str(column).strip() or f"Column {index + 1}"
            col_name = base
            suffix = 2
            while col_name in used:
                col_name = f"{base}_{suffix}"
                suffix += 1
            used.add(col_name)
            names.append(col_name)
        renames = {original: new for original, new in zip(original_names, names) if original != new}
        if renames:
            work = work.rename(renames)
        if specs:
            specs = {
                new_name: specs[original]
                for original, new_name in zip(original_names, names)
                if original in specs
            }
        provided_ids = getattr(df, "_statstudio_row_ids", None)
        existing_ids: list[int] | None = None
        if ROW_ID in column_names:
            if not is_lazy:
                try:
                    existing_ids = [int(value) for value in work[ROW_ID].to_list()]
                except (TypeError, ValueError):
                    existing_ids = None
            work = work.drop(ROW_ID)
        ids: list[int] | None = None
        if not is_lazy and provided_ids is not None and len(provided_ids) == work.height:
            try:
                ids = [int(value) for value in provided_ids]
            except (TypeError, ValueError):
                ids = None
        if ids is None and existing_ids is not None and len(existing_ids) == work.height:
            ids = existing_ids
        if ids is not None:
            work = work.with_columns(pl.Series(ROW_ID, ids, dtype=pl.Int64))
        else:
            work = work.with_row_index(ROW_ID).with_columns(pl.col(ROW_ID).cast(pl.Int64))
        self._eager: pl.DataFrame | None = None
        self._lazy: pl.LazyFrame | None = None
        self._height: int | None = None
        if is_lazy:
            self._lazy = work
        else:
            self._eager = work
            self._height = work.height
        self.name = name
        self.source = source
        schema_frame = pl.DataFrame(schema=work.collect_schema() if is_lazy else work.schema)
        self.specs = infer_specs(schema_frame, specs)
        self.metadata = dict(metadata or {})
        self.row_filter = row_filter
        self.sort_spec = list(sort_spec or [])
        self.excluded_rows = set(excluded_rows or [])
        self.hidden_columns = set(hidden_columns or [])
        self.hidden_rows = set(hidden_rows or [])
        self.row_labels = {k: str(v) for k, v in (row_labels or {}).items()}
        self.row_colors = {k: str(v) for k, v in (row_colors or {}).items()}
        self.row_markers = {k: str(v) for k, v in (row_markers or {}).items()}
        self.scripts = [TableScript.from_dict(script.to_dict()) for script in (scripts or [])]
        self.formula_errors: dict[str, str] = dict(formula_errors or {})
        self.modified = modified

    @property
    def _df(self) -> pl.DataFrame:
        return self._materialize()

    @_df.setter
    def _df(self, value: pl.DataFrame) -> None:
        self._eager = value
        self._lazy = None
        self._height = None if value is None else value.height

    def _materialize(self) -> pl.DataFrame:
        if self._eager is None:
            if self._lazy is None:
                self._eager = pl.DataFrame()
            else:
                try:
                    self._eager = self._lazy.collect(engine="streaming")
                except Exception:
                    self._eager = self._lazy.collect()
                self._lazy = None
            self._height = self._eager.height
        return self._eager

    def _row_count(self) -> int:
        if self._eager is not None:
            return self._eager.height
        if self._height is None:
            if self._lazy is None:
                self._height = 0
            else:
                try:
                    self._height = int(self._lazy.select(pl.len()).collect().item())
                except Exception:
                    self._height = self._materialize().height
        return self._height

    def _column_names(self) -> list[str]:
        if self._eager is not None:
            return list(self._eager.columns)
        if self._lazy is not None:
            return list(self._lazy.collect_schema().names())
        return []

    @property
    def data(self) -> pl.DataFrame:
        return _attach_rows(self._df.drop(ROW_ID), self._df[ROW_ID].to_list())

    def row_ids(self) -> list[int]:
        return self._df[ROW_ID].to_list()

    @property
    def columns(self) -> list[str]:
        return [column for column in self._column_names() if column != ROW_ID]

    @property
    def shape(self) -> tuple[int, int]:
        return (self._row_count(), len(self.columns))

    def __len__(self) -> int:
        return self._row_count()

    def spec(self, column: str) -> ColumnSpec:
        return self.specs[column]

    def set_modeling_type(self, column: str, modeling_type: str) -> None:
        if column not in self.specs:
            raise KeyError(column)
        self.specs[column].modeling_type = modeling_type
        self.modified = True

    def set_column_notes(self, column: str, notes: str) -> None:
        self.specs[column].notes = notes
        self.modified = True

    def set_formula(self, column: str, formula: str | None) -> bool:
        if column not in self.specs:
            raise KeyError(column)
        self.specs[column].formula = formula or None
        if not formula:
            self.formula_errors.pop(column, None)
        self.modified = True
        return self.recompute_formulas()

    def set_column_format(self, column: str, pattern: str | None) -> None:
        if column not in self.specs:
            raise KeyError(column)
        self.specs[column].format = pattern or None
        self.modified = True

    def set_missing_values(self, column: str, values: Sequence[Any]) -> None:
        if column not in self.specs:
            raise KeyError(column)
        self.specs[column].missing_values = list(values)
        self.modified = True

    def convert_column(self, column: str, data_type: str, modeling_type: str | None = None) -> int:
        """Convert a column's values to a new data type; returns the count of newly missing values."""
        if column not in self._df.columns:
            raise KeyError(column)
        series = self._df[column]
        before_missing = int(series.null_count())
        if data_type == "numeric":
            converted = series.cast(pl.Float64, strict=False)
        elif data_type == "date":
            converted = series.cast(pl.Utf8).str.to_datetime(strict=False)
        elif data_type == "categorical":
            converted = series.cast(pl.Utf8)
        else:
            converted = series.cast(pl.Utf8)
        self._df = self._df.with_columns(converted.alias(column))
        spec = self.specs[column]
        spec.data_type = data_type
        if modeling_type:
            spec.modeling_type = modeling_type
        elif data_type in {"text", "categorical"}:
            spec.modeling_type = "nominal"
        else:
            spec.modeling_type = "continuous"
        self.modified = True
        return max(0, int(converted.null_count()) - before_missing)

    def latest(self, column: str | None = None) -> pl.Series:
        if column is not None:
            return self._df[column]
        return self._df[self.columns[-1]]

    def _source_frame(self) -> pl.DataFrame:
        return apply_missing_values(self._df, self.specs)

    def _filtered(self) -> pl.DataFrame:
        frame = self._source_frame()
        if self.row_filter:
            from statstudio.core.formulas import evaluate_formula

            mask = evaluate_formula(frame.drop(ROW_ID), self.row_filter)
            if not isinstance(mask, pl.Series):
                raise ValueError("Filter must produce a boolean column expression.")
            frame = frame.with_columns(mask.alias("__mask__")).filter(pl.col("__mask__")).drop("__mask__")
        return frame

    def analysis_df(self, include_excluded: bool = False, honor_modeling: bool = False) -> pl.DataFrame:
        frame = self._filtered()
        if not include_excluded and self.excluded_rows:
            frame = frame.filter(~pl.col(ROW_ID).is_in(list(self.excluded_rows)))
        row_ids = frame[ROW_ID].to_list()
        if honor_modeling:
            frame = apply_modeling_types(frame.drop(ROW_ID), self.specs)
        else:
            frame = frame.drop(ROW_ID)
        return _attach_rows(frame, row_ids)

    def visible_df(self, include_excluded: bool = True) -> pl.DataFrame:
        """Visible rows: filter applied and hidden rows removed."""
        frame = self._filtered()
        drop = set(self.hidden_rows)
        if not include_excluded:
            drop |= set(self.excluded_rows)
        if drop:
            frame = frame.filter(~pl.col(ROW_ID).is_in(list(drop)))
        return _attach_rows(frame.drop(ROW_ID), frame[ROW_ID].to_list())

    def plot_rows(self) -> pl.DataFrame:
        """Rows used for plotting with internal row ids: filter applied, hidden and excluded removed."""
        frame = self._filtered()
        drop = set(self.excluded_rows) | set(self.hidden_rows)
        if drop:
            frame = frame.filter(~pl.col(ROW_ID).is_in(list(drop)))
        return frame

    def plot_df(self) -> pl.DataFrame:
        """Rows used for plotting: filter applied, hidden and excluded removed."""
        frame = self.plot_rows()
        return _attach_rows(frame.drop(ROW_ID), frame[ROW_ID].to_list())

    def plot_row_ids(self) -> list[int]:
        return self.plot_rows()[ROW_ID].to_list()

    def display_rows(self) -> pl.DataFrame:
        """Displayed rows with internal row ids, honoring the sort spec."""
        frame = self._filtered()
        for column, ascending in reversed(self.sort_spec):
            if column not in frame.columns:
                continue
            spec = self.specs.get(column)
            if spec is not None and spec.modeling_type == "continuous" and not dtypes.is_numeric(frame.schema[column]):
                frame = frame.with_columns(pl.col(column).cast(pl.Float64, strict=False).alias("__sort__"))
                frame = frame.sort("__sort__", descending=not ascending, nulls_last=True).drop("__sort__")
            else:
                frame = frame.sort(column, descending=not ascending, nulls_last=True)
        return frame

    def display_df(self) -> pl.DataFrame:
        frame = self.display_rows()
        return _attach_rows(frame.drop(ROW_ID), frame[ROW_ID].to_list())

    def display_row_ids(self) -> list[int]:
        return self.display_rows()[ROW_ID].to_list()

    def set_filter(self, expression: str | None) -> None:
        if expression:
            from statstudio.core.formulas import evaluate_formula

            mask = evaluate_formula(self._df.drop(ROW_ID), expression)
            if not isinstance(mask, pl.Series):
                raise ValueError("Filter must produce a boolean column expression.")
            if len(mask) != self._df.height:
                raise ValueError("Filter returned an unexpected number of rows.")
        self.row_filter = expression or None
        self.modified = True

    def sort_by(self, columns: Sequence[tuple[str, bool]]) -> None:
        for column, _ in columns:
            if column not in self._df.columns:
                raise KeyError(column)
        self.sort_spec = list(columns)
        self.modified = True

    def add_column(
        self,
        name: str,
        values: pl.Series | Sequence[Any] | np.ndarray,
        spec: ColumnSpec | None = None,
        formula: str | None = None,
    ) -> None:
        if name in self._df.columns:
            raise ValueError(f"Column {name!r} already exists.")
        series = _values_to_series(name, values, self._df.height)
        self._df = self._df.with_columns(series)
        if spec is None:
            dtype = self._df.schema[name]
            spec = ColumnSpec(
                name=name,
                data_type=_infer_data_type(dtype),
                modeling_type=_infer_modeling_type(dtype),
                formula=formula,
            )
        else:
            spec = ColumnSpec.from_dict(spec.to_dict())
        spec.name = name
        if formula is not None:
            spec.formula = formula
        self.specs[name] = spec
        self.modified = True

    def insert_column(
        self,
        name: str,
        values: pl.Series | Sequence[Any] | np.ndarray | None = None,
        position: int | None = None,
        spec: ColumnSpec | None = None,
    ) -> None:
        if name in self._df.columns:
            raise ValueError(f"Column {name!r} already exists.")
        if values is None:
            series = pl.Series(name, [None] * self._df.height)
        else:
            series = _values_to_series(name, values, self._df.height)
        self._df = self._df.with_columns(series)
        if position is not None:
            columns = [column for column in self._df.columns if column not in {name, ROW_ID}]
            position = max(0, min(int(position), len(columns)))
            columns.insert(position, name)
            self._df = self._df.select([ROW_ID] + columns)
        if spec is None:
            dtype = self._df.schema[name]
            spec = ColumnSpec(
                name=name,
                data_type=_infer_data_type(dtype),
                modeling_type=_infer_modeling_type(dtype),
            )
        else:
            spec = ColumnSpec.from_dict(spec.to_dict())
        spec.name = name
        self.specs[name] = spec
        self.modified = True

    def ensure_rows(self, count: int) -> None:
        missing = int(count) - self._df.height
        if missing > 0:
            add_rows(self, missing)

    def ensure_columns(self, count: int) -> None:
        while len(self.columns) < int(count):
            name = f"Column {len(self.columns) + 1}"
            while name in self._df.columns:
                name = f"{name} (2)"
            self.insert_column(name, pl.Series(name, [None] * self._df.height))

    def set_cells(self, updates: Iterable[tuple[Any, str, Any]], parse: bool = True, strict: bool = False) -> None:
        grouped: dict[str, list[tuple[Any, Any]]] = {}
        changed = False
        for row_id, column, value in updates:
            if column not in self._df.columns or column == ROW_ID:
                if strict:
                    raise KeyError(f"Cell target does not exist: row {row_id!r}, column {column!r}")
                continue
            spec = self.specs.get(column)
            if spec is not None and spec.formula:
                continue
            row_ids = set(self._df[ROW_ID].to_list())
            if row_id not in row_ids:
                if strict:
                    raise KeyError(f"Cell target does not exist: row {row_id!r}, column {column!r}")
                continue
            if parse and isinstance(value, str):
                dtype = self._df.schema[column]
                text = value.strip()
                if text == "":
                    value = None
                elif dtypes.is_integer(dtype):
                    try:
                        value = int(text)
                    except ValueError:
                        try:
                            value = float(text)
                        except ValueError:
                            continue
                elif dtypes.is_numeric(dtype):
                    try:
                        value = float(text)
                    except ValueError:
                        continue
                elif dtypes.is_temporal(dtype):
                    try:
                        value = datetime.fromisoformat(text)
                    except ValueError:
                        continue
            grouped.setdefault(column, []).append((row_id, value))
            changed = True
        for column, entries in grouped.items():
            expression = pl.col(column)
            for row_id, value in entries:
                expression = pl.when(pl.col(ROW_ID) == row_id).then(pl.lit(value)).otherwise(expression)
            self._df = self._df.with_columns(expression.alias(column))
        if changed:
            self.recompute_formulas()
            self.modified = True

    def replace_column(self, name: str, values: pl.Series | Sequence[Any]) -> None:
        if name not in self._df.columns:
            raise KeyError(name)
        series = _values_to_series(name, values, self._df.height)
        if len(series) != self._df.height:
            raise ValueError(
                f"Column '{name}' replacement has {len(series)} values but the table has {self._df.height} rows."
            )
        self._df = self._df.with_columns(series.alias(name))
        dtype = self._df.schema[name]
        self.specs[name].data_type = _infer_data_type(dtype)
        self.specs[name].modeling_type = _infer_modeling_type(dtype)
        self.specs[name].formula = None
        self.formula_errors.pop(name, None)
        self.recompute_formulas()
        self.modified = True

    def drop_columns(self, columns: Iterable[str]) -> None:
        from statstudio.core.formulas import formula_references_column

        columns = [c for c in columns if c in self._df.columns]
        self._df = self._df.drop(columns)
        for column in columns:
            self.specs.pop(column, None)
            self.hidden_columns.discard(column)
        for name, spec in self.specs.items():
            if spec.formula and any(formula_references_column(spec.formula, column) for column in columns):
                spec.formula = None
                self.formula_errors.pop(name, None)
        if self.row_filter and any(formula_references_column(self.row_filter, column) for column in columns):
            self.row_filter = None
        self.modified = True

    def rename_column(self, old: str, new: str) -> None:
        if old not in self._df.columns:
            raise KeyError(old)
        new = str(new).strip()
        if not new:
            raise ValueError("Column name cannot be empty.")
        if new in self._df.columns and new != old:
            raise ValueError(f"Column {new!r} already exists.")
        from statstudio.core.formulas import rename_column_in_formula

        self._df = self._df.rename({old: new})
        spec = self.specs.pop(old)
        spec.name = new
        self.specs[new] = spec
        for column_spec in self.specs.values():
            if column_spec.formula:
                column_spec.formula = rename_column_in_formula(column_spec.formula, old, new)
        if self.row_filter:
            self.row_filter = rename_column_in_formula(self.row_filter, old, new)
        if old in self.hidden_columns:
            self.hidden_columns.discard(old)
            self.hidden_columns.add(new)
        self.sort_spec = [(new if column == old else column, ascending) for column, ascending in self.sort_spec]
        self.modified = True

    def set_excluded(self, row_ids: Iterable[Any], excluded: bool = True) -> None:
        ids = set(row_ids)
        if excluded:
            self.excluded_rows.update(ids)
        else:
            self.excluded_rows.difference_update(ids)
        self.modified = True

    def clear_exclusions(self) -> None:
        self.excluded_rows.clear()
        self.modified = True

    # ---------------------------------------------------------- row states
    def set_hidden(self, row_ids: Iterable[Any], hidden: bool = True) -> None:
        ids = set(row_ids)
        if hidden:
            self.hidden_rows.update(ids)
        else:
            self.hidden_rows.difference_update(ids)
        self.modified = True

    def set_labels(self, row_ids: Iterable[Any], label: str) -> None:
        for row_id in row_ids:
            if label:
                self.row_labels[row_id] = str(label)
            else:
                self.row_labels.pop(row_id, None)
        self.modified = True

    def set_colors(self, row_ids: Iterable[Any], color: str) -> None:
        for row_id in row_ids:
            if color:
                self.row_colors[row_id] = str(color)
            else:
                self.row_colors.pop(row_id, None)
        self.modified = True

    def set_markers(self, row_ids: Iterable[Any], marker: str) -> None:
        for row_id in row_ids:
            if marker:
                self.row_markers[row_id] = str(marker)
            else:
                self.row_markers.pop(row_id, None)
        self.modified = True

    def clear_row_states(self) -> None:
        self.excluded_rows.clear()
        self.hidden_rows.clear()
        self.row_labels.clear()
        self.row_colors.clear()
        self.row_markers.clear()
        self.modified = True

    def row_state(self, row_id: Any) -> dict[str, Any]:
        return {
            "hidden": row_id in self.hidden_rows,
            "excluded": row_id in self.excluded_rows,
            "label": self.row_labels.get(row_id, ""),
            "color": self.row_colors.get(row_id, ""),
            "marker": self.row_markers.get(row_id, ""),
        }

    def prune_row_states(self) -> None:
        """Drop row-state entries whose rows no longer exist."""
        valid = set(self._df[ROW_ID].to_list())
        self.excluded_rows.intersection_update(valid)
        self.hidden_rows.intersection_update(valid)
        for mapping in (self.row_labels, self.row_colors, self.row_markers):
            for key in [k for k in mapping if k not in valid]:
                del mapping[key]

    # ------------------------------------------------------------- formulas
    def recompute_formulas(self) -> bool:
        """Recalculate formula columns in dependency order. Returns True if anything changed."""
        from statstudio.core.formulas import (
            FormulaError,
            find_formula_cycles,
            formula_dependencies,
            formula_evaluation_order,
            formula_to_series,
        )

        formula_columns = {c: s for c, s in self.specs.items() if s.formula and c in self._df.columns}
        if not formula_columns:
            return False
        changed = False
        cyclic: set[str] = set()
        for cycle in find_formula_cycles(formula_columns):
            message = "Circular formula reference: " + " -> ".join([*cycle, cycle[0]])
            for column in cycle:
                cyclic.add(column)
                self.formula_errors[column] = message
                if self._df[column].null_count() != self._df.height:
                    self._df = self._df.with_columns(pl.lit(None).alias(column))
                    changed = True
        if cyclic:
            for column, spec in formula_columns.items():
                if column in cyclic:
                    continue
                if formula_dependencies(spec.formula, formula_columns) & cyclic:
                    self.formula_errors[column] = "Formula depends on a circular formula reference."
                    if self._df[column].null_count() != self._df.height:
                        self._df = self._df.with_columns(pl.lit(None).alias(column))
                        changed = True
        for column in formula_evaluation_order(formula_columns):
            if column in cyclic:
                continue
            expression = self.specs[column].formula
            if not expression:
                continue
            try:
                series = formula_to_series(self._source_frame().drop(ROW_ID), expression, name=column)
            except FormulaError as exc:
                self.formula_errors[column] = str(exc)
                if self._df[column].null_count() != self._df.height:
                    self._df = self._df.with_columns(pl.lit(None).alias(column))
                    changed = True
                continue
            else:
                self.formula_errors.pop(column, None)
            if len(series) != self._df.height:
                continue
            if not self._df[column].equals(series):
                self._df = self._df.with_columns(series.alias(column))
                changed = True
        if changed:
            self.modified = True
        return changed

    def copy_rows(self, name: str | None = None) -> "DataTable":
        return self.copy(name=name)

    def copy(self, name: str | None = None) -> "DataTable":
        return DataTable(
            self._df.clone(),
            name=name or self.name,
            source=self.source,
            specs={k: ColumnSpec.from_dict(v.to_dict()) for k, v in self.specs.items()},
            metadata=dict(self.metadata),
            row_filter=self.row_filter,
            sort_spec=list(self.sort_spec),
            excluded_rows=set(self.excluded_rows),
            hidden_columns=set(self.hidden_columns),
            hidden_rows=set(self.hidden_rows),
            row_labels=dict(self.row_labels),
            row_colors=dict(self.row_colors),
            row_markers=dict(self.row_markers),
            scripts=list(self.scripts),
            formula_errors=dict(self.formula_errors),
            modified=self.modified,
        )

    def subset(self, rows: pl.Series | np.ndarray | None = None, columns: Sequence[str] | None = None, name: str | None = None) -> "DataTable":
        frame = self._filtered()
        if rows is not None:
            ids = rows.to_list() if isinstance(rows, pl.Series) else list(rows)
            frame = frame.filter(pl.col(ROW_ID).is_in([int(row_id) for row_id in ids]))
        if columns is not None:
            frame = frame.select([ROW_ID] + [column for column in columns if column != ROW_ID])
        frame = frame.drop(ROW_ID)
        selected = list(frame.columns)
        from statstudio.core.formulas import formula_references_column

        removed = set(self.specs) - set(selected)
        specs: dict[str, ColumnSpec] = {}
        for column in selected:
            if column not in self.specs:
                continue
            spec = ColumnSpec.from_dict(self.specs[column].to_dict())
            if spec.formula and any(formula_references_column(spec.formula, missing) for missing in removed):
                spec.formula = None
            specs[column] = spec
        return DataTable(
            frame,
            name=name or f"{self.name} Subset",
            source=f"Subset of {self.name}",
            specs=specs,
            metadata=dict(self.metadata),
        )

    def to_payload(self, data_file: str | None = None) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "data_file": data_file,
            "specs": {k: v.to_dict() for k, v in self.specs.items()},
            "metadata": self.metadata,
            "row_filter": self.row_filter,
            "sort_spec": self.sort_spec,
            "excluded_rows": list(self.excluded_rows),
            "hidden_columns": sorted(self.hidden_columns),
            "hidden_rows": list(self.hidden_rows),
            "row_labels": {_encode_row_key(k): v for k, v in self.row_labels.items()},
            "row_colors": {_encode_row_key(k): v for k, v in self.row_colors.items()},
            "row_markers": {_encode_row_key(k): v for k, v in self.row_markers.items()},
            "scripts": [script.to_dict() for script in self.scripts],
            "formula_errors": self.formula_errors,
        }

    @classmethod
    def from_payload(cls, df: Any, payload: dict[str, Any]) -> "DataTable":
        spec_payload = payload.get("specs", {})
        if not isinstance(spec_payload, dict):
            raise ValueError("Column specifications must be a mapping.")
        specs = {}
        for key, value in spec_payload.items():
            if not isinstance(value, dict):
                raise ValueError(f"Invalid column specification for {key!r}.")
            specs[str(key)] = ColumnSpec.from_dict(value)
        frame = coerce_frame(df)
        encoded_map = {}
        legacy_map = {}
        if ROW_ID in frame.columns:
            for row_id in frame[ROW_ID].to_list():
                encoded_map[_encode_row_key(row_id)] = row_id
                legacy_map[str(row_id)] = row_id
        else:
            for index, row_id in enumerate(range(frame.height)):
                encoded_map[_encode_row_key(index)] = index
                legacy_map[str(index)] = index

        def restore_ids(values: Iterable[Any]) -> list[Any]:
            return [legacy_map.get(str(v), v) for v in values or []]

        def restore_map(mapping: dict[str, Any]) -> dict[Any, Any]:
            restored = {}
            for key, value in (mapping or {}).items():
                if key in encoded_map:
                    restored[encoded_map[key]] = value
                    continue
                decoded = _decode_row_key(key)
                if decoded is not None and _encode_row_key(decoded) in encoded_map:
                    restored[encoded_map[_encode_row_key(decoded)]] = value
                else:
                    restored[legacy_map.get(str(key), key)] = value
            return restored

        return cls(
            frame,
            name=payload.get("name", "Table"),
            source=payload.get("source"),
            specs=specs,
            metadata=payload.get("metadata") or {},
            row_filter=payload.get("row_filter"),
            sort_spec=[tuple(v) for v in payload.get("sort_spec", [])],
            excluded_rows=restore_ids(payload.get("excluded_rows") or []),
            hidden_columns=payload.get("hidden_columns") or [],
            hidden_rows=restore_ids(payload.get("hidden_rows") or []),
            row_labels=restore_map(payload.get("row_labels") or {}),
            row_colors=restore_map(payload.get("row_colors") or {}),
            row_markers=restore_map(payload.get("row_markers") or {}),
            scripts=[TableScript.from_dict(item) for item in payload.get("scripts", [])],
            formula_errors=payload.get("formula_errors") or {},
        )


def _values_to_series(name: str, values: Any, length: int) -> pl.Series:
    if isinstance(values, pl.Series):
        series = values
        if len(series) != length:
            raise ValueError("New column length does not match table.")
        return series.alias(name)
    if isinstance(values, np.ndarray) and values.ndim == 1:
        if len(values) != length:
            raise ValueError("New column length does not match table.")
        return pl.Series(name, values.tolist())
    if hasattr(values, "tolist") and not isinstance(values, (str, bytes)):
        values = values.tolist()
    items = list(values)
    if len(items) != length:
        raise ValueError("New column length does not match table.")
    return pl.Series(name, items, strict=False)


def ensure_unique_name(name: str, existing: Iterable[str]) -> str:
    existing = set(existing)
    if name not in existing:
        return name
    index = 2
    while f"{name} {index}" in existing:
        index += 1
    return f"{name} {index}"


def restore_table(target: "DataTable", snapshot: "DataTable") -> None:
    target._df = snapshot._df.clone()
    target.name = snapshot.name
    target.source = snapshot.source
    target.specs = {k: ColumnSpec.from_dict(v.to_dict()) for k, v in snapshot.specs.items()}
    target.metadata = dict(snapshot.metadata)
    target.row_filter = snapshot.row_filter
    target.sort_spec = list(snapshot.sort_spec)
    target.excluded_rows = set(snapshot.excluded_rows)
    target.hidden_columns = set(snapshot.hidden_columns)
    target.hidden_rows = set(snapshot.hidden_rows)
    target.row_labels = dict(snapshot.row_labels)
    target.row_colors = dict(snapshot.row_colors)
    target.row_markers = dict(snapshot.row_markers)
    target.scripts = [TableScript.from_dict(script.to_dict()) for script in snapshot.scripts]
    target.formula_errors = dict(snapshot.formula_errors)
    target.modified = snapshot.modified


def apply_modeling_types(df: pl.DataFrame, specs: dict[str, ColumnSpec]) -> pl.DataFrame:
    """Coerce columns marked nominal/ordinal so analyses treat them as categorical."""
    frame = df
    expressions = []
    for column, spec in specs.items():
        if column not in frame.columns:
            continue
        if spec.modeling_type in {"nominal", "ordinal"}:
            dtype = frame.schema[column]
            if dtypes.is_numeric(dtype) and not dtypes.is_boolean(dtype):
                expressions.append(pl.col(column).cast(pl.Utf8).alias(column))
    if expressions:
        frame = frame.with_columns(expressions)
    return frame


def add_rows(target: "DataTable", count: int) -> None:
    if count <= 0:
        return
    columns: dict[str, Any] = {}
    schema = target._df.schema
    existing = target._df[ROW_ID].to_list()
    start = (max(existing) + 1) if existing else 0
    new_ids = list(range(start, start + count))
    columns[ROW_ID] = pl.Series(ROW_ID, new_ids, dtype=pl.Int64)
    for column_name in target.columns:
        dtype = schema[column_name]
        if dtypes.is_numeric(dtype):
            columns[column_name] = pl.Series(column_name, [None] * count, dtype=pl.Float64)
        elif dtypes.is_temporal(dtype):
            columns[column_name] = pl.Series(column_name, [None] * count, dtype=dtype)
        else:
            columns[column_name] = pl.Series(column_name, [None] * count, dtype=pl.Utf8)
    blank = pl.DataFrame(columns)
    target._df = pl.concat([target._df, blank.select(target._df.columns)], how="vertical_relaxed")
    target.recompute_formulas()
    target.modified = True
