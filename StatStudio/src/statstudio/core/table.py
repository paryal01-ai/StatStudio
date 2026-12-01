from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Iterable, Sequence

import math

import numpy as np
import pandas as pd
from pandas.api import types as ptypes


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


def format_value(spec: ColumnSpec | None, value: Any) -> str:
    """Render a cell using the column format with a safe fallback."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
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


def apply_missing_values(frame: pd.DataFrame, specs: dict[str, ColumnSpec]) -> pd.DataFrame:
    """Replace user-declared missing-value tokens without mutating raw data."""
    result = frame
    for column, spec in specs.items():
        if not spec.missing_values or column not in result.columns:
            continue
        tokens = list(spec.missing_values)
        if not tokens:
            continue
        if result is frame:
            result = frame.copy()
        result[column] = result[column].replace(tokens, np.nan)
    return result


def _infer_data_type(series: pd.Series) -> str:
    if ptypes.is_bool_dtype(series.dtype):
        return "categorical"
    if ptypes.is_numeric_dtype(series.dtype):
        return "numeric"
    if ptypes.is_datetime64_any_dtype(series.dtype):
        return "date"
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical"
    return "text"


def _infer_modeling_type(series: pd.Series) -> str:
    if ptypes.is_numeric_dtype(series.dtype) and not ptypes.is_bool_dtype(series.dtype):
        return "continuous"
    if ptypes.is_datetime64_any_dtype(series.dtype):
        return "continuous"
    return "nominal"


def infer_specs(df: pd.DataFrame, specs: dict[str, ColumnSpec] | None = None) -> dict[str, ColumnSpec]:
    specs = {key: ColumnSpec.from_dict(value.to_dict()) for key, value in (specs or {}).items()}
    for column in df.columns:
        if column in specs:
            specs[column].name = str(column)
            continue
        series = df[column]
        specs[column] = ColumnSpec(
            name=str(column),
            data_type=_infer_data_type(series),
            modeling_type=_infer_modeling_type(series),
        )
    return {name: specs[name] for name in df.columns}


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
    """A DataFrame plus column and row metadata."""

    def __init__(
        self,
        df: pd.DataFrame,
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
        df = df.copy()
        original_names = [str(column) for column in df.columns]
        names: list[str] = []
        used: set[str] = set()
        for index, column in enumerate(df.columns):
            base = str(column).strip() or f"Column {index + 1}"
            col_name = base
            suffix = 2
            while col_name in used:
                col_name = f"{base}_{suffix}"
                suffix += 1
            used.add(col_name)
            names.append(col_name)
        df.columns = names
        if specs:
            specs = {
                new_name: specs[original]
                for original, new_name in zip(original_names, names)
                if original in specs
            }
        if df.index.has_duplicates:
            df = df.reset_index(drop=True)
        self._df = df
        self.name = name
        self.source = source
        self.specs = infer_specs(df, specs)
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
    def data(self) -> pd.DataFrame:
        return self._df

    @property
    def columns(self) -> list[str]:
        return [str(c) for c in self._df.columns]

    @property
    def shape(self) -> tuple[int, int]:
        return self._df.shape

    def __len__(self) -> int:
        return len(self._df)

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
        before_missing = int(series.isna().sum())
        if data_type == "numeric":
            converted = pd.to_numeric(series, errors="coerce")
        elif data_type == "date":
            converted = pd.to_datetime(series, errors="coerce")
        elif data_type == "categorical":
            converted = series.astype(object).where(series.notna(), None)
        else:
            converted = series.astype(object).where(series.notna(), None)
            converted = converted.map(lambda value: value if pd.isna(value) else str(value))
        self._df[column] = converted
        spec = self.specs[column]
        spec.data_type = data_type
        if modeling_type:
            spec.modeling_type = modeling_type
        elif data_type in {"text", "categorical"}:
            spec.modeling_type = "nominal"
        else:
            spec.modeling_type = "continuous"
        self.modified = True
        return max(0, int(converted.isna().sum()) - before_missing)

    def latest(self, column: str | None = None) -> pd.Series:
        if column is not None:
            return self._df[column]
        return self._df.iloc[:, -1]

    def _source_frame(self) -> pd.DataFrame:
        return apply_missing_values(self._df, self.specs)

    def _filtered(self) -> pd.DataFrame:
        frame = self._source_frame()
        if self.row_filter:
            from statstudio.core.formulas import evaluate_formula

            mask = evaluate_formula(frame, self.row_filter)
            if not isinstance(mask, pd.Series):
                raise ValueError("Filter must produce a boolean column expression.")
            frame = frame.loc[mask.fillna(False).astype(bool)]
        return frame

    def analysis_df(self, include_excluded: bool = False, honor_modeling: bool = False) -> pd.DataFrame:
        frame = self._filtered()
        if not include_excluded and self.excluded_rows:
            frame = frame.loc[~frame.index.isin(self.excluded_rows)]
        if honor_modeling:
            frame = apply_modeling_types(frame, self.specs)
            frame.attrs["modeling_types"] = {
                column: spec.modeling_type
                for column, spec in self.specs.items()
                if column in frame.columns
            }
        return frame

    def visible_df(self, include_excluded: bool = True) -> pd.DataFrame:
        """Visible rows: filter applied and hidden rows removed.

        Excluded rows remain visible in the data table, so they are kept unless
        ``include_excluded`` is explicitly False.
        """
        frame = self._filtered()
        drop = set(self.hidden_rows)
        if not include_excluded:
            drop |= set(self.excluded_rows)
        if drop:
            frame = frame.loc[~frame.index.isin(drop)]
        return frame

    def plot_df(self) -> pd.DataFrame:
        """Rows used for plotting: filter applied, hidden and excluded removed."""
        frame = self._filtered()
        drop = set(self.excluded_rows) | set(self.hidden_rows)
        if drop:
            frame = frame.loc[~frame.index.isin(drop)]
        return frame

    def display_df(self) -> pd.DataFrame:
        frame = self._filtered()
        for column, ascending in reversed(self.sort_spec):
            if column not in frame.columns:
                continue
            spec = self.specs.get(column)
            if (
                spec is not None
                and spec.modeling_type == "continuous"
                and not ptypes.is_numeric_dtype(frame[column])
            ):
                key = "__statstudio_sort_key__"
                work = frame.copy()
                work[key] = pd.to_numeric(work[column], errors="coerce")
                work = work.sort_values(key, ascending=ascending, kind="stable", na_position="last")
                frame = work.drop(columns=[key])
            else:
                frame = frame.sort_values(column, ascending=ascending, kind="stable", na_position="last")
        return frame

    def set_filter(self, expression: str | None) -> None:
        if expression:
            from statstudio.core.formulas import evaluate_formula

            mask = evaluate_formula(self._df, expression)
            if not isinstance(mask, pd.Series):
                raise ValueError("Filter must produce a boolean column expression.")
            mask = mask.reindex(self._df.index, fill_value=False).fillna(False).astype(bool)
            if len(mask) != len(self._df):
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
        values: pd.Series | Sequence[Any] | np.ndarray,
        spec: ColumnSpec | None = None,
        formula: str | None = None,
    ) -> None:
        if name in self._df.columns:
            raise ValueError(f"Column {name!r} already exists.")
        if isinstance(values, pd.Series):
            if len(values) == len(self._df):
                if values.index.equals(self._df.index):
                    series = values
                else:
                    series = pd.Series(values.to_numpy(), index=self._df.index)
            else:
                series = values
        else:
            series = pd.Series(list(values), index=self._df.index)
        if len(series) != len(self._df):
            raise ValueError("New column length does not match table.")
        self._df[name] = series
        if spec is None:
            spec = ColumnSpec(
                name=name,
                data_type=_infer_data_type(series),
                modeling_type=_infer_modeling_type(series),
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
        values: pd.Series | Sequence[Any] | np.ndarray | None = None,
        position: int | None = None,
        spec: ColumnSpec | None = None,
    ) -> None:
        if name in self._df.columns:
            raise ValueError(f"Column {name!r} already exists.")
        if values is None:
            series = pd.Series([None] * len(self._df), index=self._df.index, dtype=object)
        elif isinstance(values, pd.Series):
            if len(values) == len(self._df):
                series = pd.Series(values.to_numpy(), index=self._df.index) if not values.index.equals(self._df.index) else values
            else:
                raise ValueError("New column length does not match table.")
        else:
            series = pd.Series(list(values), index=self._df.index)
        if len(series) != len(self._df):
            raise ValueError("New column length does not match table.")
        self._df[name] = series
        if position is not None:
            columns = list(self._df.columns)
            columns.remove(name)
            position = max(0, min(int(position), len(columns)))
            columns.insert(position, name)
            self._df = self._df.loc[:, columns]
        if spec is None:
            spec = ColumnSpec(
                name=name,
                data_type=_infer_data_type(series),
                modeling_type=_infer_modeling_type(series),
            )
        else:
            spec = ColumnSpec.from_dict(spec.to_dict())
        spec.name = name
        self.specs[name] = spec
        self.modified = True

    def ensure_rows(self, count: int) -> None:
        missing = int(count) - len(self._df)
        if missing > 0:
            add_rows(self, missing)

    def ensure_columns(self, count: int) -> None:
        while len(self._df.columns) < int(count):
            name = f"Column {len(self._df.columns) + 1}"
            while name in self._df.columns:
                name = f"{name} (2)"
            self.insert_column(name, pd.Series(np.nan, index=self._df.index, dtype=float))

    def set_cells(self, updates: Iterable[tuple[Any, str, Any]], parse: bool = True, strict: bool = False) -> None:
        changed = False
        for row_id, column, value in updates:
            if row_id not in self._df.index or column not in self._df.columns:
                if strict:
                    raise KeyError(f"Cell target does not exist: row {row_id!r}, column {column!r}")
                continue
            spec = self.specs.get(column)
            if spec is not None and spec.formula:
                continue
            if parse and isinstance(value, str):
                series = self._df[column]
                text = value.strip()
                if text == "":
                    value = np.nan if ptypes.is_numeric_dtype(series.dtype) else None
                elif ptypes.is_numeric_dtype(series.dtype):
                    try:
                        value = float(text)
                    except ValueError:
                        continue
                elif ptypes.is_datetime64_any_dtype(series.dtype):
                    value = pd.to_datetime(text, errors="coerce")
                if ptypes.is_integer_dtype(self._df[column].dtype):
                    if isinstance(value, float) and not math.isnan(value) and value.is_integer():
                        value = int(value)
                    elif isinstance(value, float) and not math.isnan(value):
                        self._df[column] = self._df[column].astype(float)
            self._df.at[row_id, column] = value
            changed = True
        if changed:
            self.recompute_formulas()
            self.modified = True

    def replace_column(self, name: str, values: pd.Series | Sequence[Any]) -> None:
        if name not in self._df.columns:
            raise KeyError(name)
        if isinstance(values, pd.Series):
            if len(values) != len(self._df):
                raise ValueError(
                    f"Column '{name}' replacement has {len(values)} values but the table has {len(self._df)} rows."
                )
            if values.index.equals(self._df.index):
                series = values
            else:
                series = pd.Series(values.to_numpy(), index=self._df.index)
        else:
            items = list(values)
            if len(items) != len(self._df):
                raise ValueError(
                    f"Column '{name}' replacement has {len(items)} values but the table has {len(self._df)} rows."
                )
            series = pd.Series(items, index=self._df.index)
        self._df[name] = series
        self.specs[name].data_type = _infer_data_type(self._df[name])
        self.specs[name].modeling_type = _infer_modeling_type(self._df[name])
        self.specs[name].formula = None
        self.formula_errors.pop(name, None)
        self.recompute_formulas()
        self.modified = True

    def drop_columns(self, columns: Iterable[str]) -> None:
        from statstudio.core.formulas import formula_references_column

        columns = [c for c in columns if c in self._df.columns]
        self._df = self._df.drop(columns=columns)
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

        self._df = self._df.rename(columns={old: new})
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
        valid = set(self._df.index)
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
                if not self._df[column].isna().all():
                    self._df[column] = np.nan
                    changed = True
        if cyclic:
            for column, spec in formula_columns.items():
                if column in cyclic:
                    continue
                if formula_dependencies(spec.formula, formula_columns) & cyclic:
                    self.formula_errors[column] = "Formula depends on a circular formula reference."
                    if not self._df[column].isna().all():
                        self._df[column] = np.nan
                        changed = True
        for column in formula_evaluation_order(formula_columns):
            if column in cyclic:
                continue
            expression = self.specs[column].formula
            if not expression:
                continue
            try:
                series = formula_to_series(self._source_frame(), expression, name=column)
            except FormulaError as exc:
                self.formula_errors[column] = str(exc)
                if not self._df[column].isna().all():
                    self._df[column] = np.nan
                    changed = True
                continue
            else:
                self.formula_errors.pop(column, None)
            series = series.reindex(self._df.index)
            if not self._df[column].equals(series):
                self._df[column] = series
                changed = True
        if changed:
            self.modified = True
        return changed

    def copy_rows(self, name: str | None = None) -> "DataTable":
        return self.copy(name=name)

    def copy(self, name: str | None = None) -> "DataTable":
        return DataTable(
            self._df.copy(),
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

    def subset(self, rows: pd.Series | np.ndarray | None = None, columns: Sequence[str] | None = None, name: str | None = None) -> "DataTable":
        frame = self.analysis_df(include_excluded=True)
        if rows is not None:
            frame = frame.loc[rows]
        if columns is not None:
            frame = frame.loc[:, list(columns)]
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
        result = DataTable(
            frame.reset_index(drop=True),
            name=name or f"{self.name} Subset",
            source=f"Subset of {self.name}",
            specs=specs,
            metadata=dict(self.metadata),
        )
        return result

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
    def from_payload(cls, df: pd.DataFrame, payload: dict[str, Any]) -> "DataTable":
        spec_payload = payload.get("specs", {})
        if not isinstance(spec_payload, dict):
            raise ValueError("Column specifications must be a mapping.")
        specs = {}
        for key, value in spec_payload.items():
            if not isinstance(value, dict):
                raise ValueError(f"Invalid column specification for {key!r}.")
            specs[str(key)] = ColumnSpec.from_dict(value)
        encoded_map = {_encode_row_key(row_id): row_id for row_id in df.index}
        legacy_map = {str(row_id): row_id for row_id in df.index}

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
            df,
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


def ensure_unique_name(name: str, existing: Iterable[str]) -> str:
    existing = set(existing)
    if name not in existing:
        return name
    index = 2
    while f"{name} {index}" in existing:
        index += 1
    return f"{name} {index}"


def restore_table(target: "DataTable", snapshot: "DataTable") -> None:
    target._df = snapshot._df.copy()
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


def apply_modeling_types(df: pd.DataFrame, specs: dict[str, ColumnSpec]) -> pd.DataFrame:
    """Coerce columns marked nominal/ordinal so analyses treat them as categorical."""
    frame = df.copy()
    for column, spec in specs.items():
        if column not in frame.columns:
            continue
        if spec.modeling_type in {"nominal", "ordinal"}:
            series = frame[column]
            if ptypes.is_numeric_dtype(series.dtype) and not ptypes.is_bool_dtype(series.dtype):
                def label(value: Any) -> Any:
                    if pd.isna(value):
                        return None
                    if isinstance(value, (float, np.floating)) and float(value).is_integer():
                        return str(int(value))
                    return str(value)

                frame[column] = series.map(label).astype(object)
    return frame


def add_rows(target: "DataTable", count: int) -> None:
    if count <= 0:
        return
    start = len(target._df)
    new_index = pd.RangeIndex(start, start + count)
    if len(target._df) and new_index.intersection(target._df.index).size:
        numeric_index = [int(v) for v in target._df.index if isinstance(v, (int, np.integer))]
        start = max(numeric_index, default=start) + 1
        new_index = pd.RangeIndex(start, start + count)
    data: dict[str, pd.Series] = {}
    for column_name in target._df.columns:
        series = target._df[column_name]
        if ptypes.is_numeric_dtype(series.dtype) and not ptypes.is_bool_dtype(series.dtype):
            data[column_name] = pd.Series(np.nan, index=new_index, dtype=float)
        elif ptypes.is_datetime64_any_dtype(series.dtype):
            data[column_name] = pd.Series(pd.NaT, index=new_index, dtype=series.dtype)
        else:
            data[column_name] = pd.Series(None, index=new_index, dtype=object)
    blank = pd.DataFrame(data, index=new_index)
    target._df = pd.concat([target._df, blank])
    target.recompute_formulas()
    target.modified = True
