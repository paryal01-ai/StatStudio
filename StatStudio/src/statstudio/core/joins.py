from __future__ import annotations

from typing import Sequence

import polars as pl

from statstudio.core.formulas import formula_dependencies, rename_column_in_formula
from statstudio.core.table import ColumnSpec, DataTable, ensure_unique_name


class JoinError(ValueError):
    pass


def _copy_spec(spec: ColumnSpec, name: str, renames: dict[str, str] | None = None) -> ColumnSpec:
    copied = ColumnSpec.from_dict(spec.to_dict())
    copied.name = name
    for old, new in (renames or {}).items():
        if copied.formula:
            copied.formula = rename_column_in_formula(copied.formula, old, new)
    return copied


def _merge_specs(
    result_columns: Sequence[str],
    left: DataTable,
    right: DataTable,
    suffixes: tuple[str, str],
) -> dict[str, ColumnSpec]:
    specs: dict[str, ColumnSpec] = {}
    left_renames = {
        str(name): f"{name}{suffixes[0]}"
        for name in left.specs
        if f"{name}{suffixes[0]}" in result_columns
    }
    right_renames = {
        str(name): f"{name}{suffixes[1]}"
        for name in right.specs
        if f"{name}{suffixes[1]}" in result_columns
    }
    for column in result_columns:
        source = None
        renames: dict[str, str] = {}
        if column in left.specs:
            source = left.specs[column]
            renames = left_renames
        elif column in right.specs:
            source = right.specs[column]
            renames = right_renames
        else:
            for base, suffix in ((str(name), suffixes[0]) for name in left.specs):
                if column == f"{base}{suffix}" and base in left.specs:
                    source = left.specs[base]
                    renames = left_renames
                    break
            if source is None:
                for base, suffix in ((str(name), suffixes[1]) for name in right.specs):
                    if column == f"{base}{suffix}" and base in right.specs:
                        source = right.specs[base]
                        renames = right_renames
                        break
        if source is not None:
            copied = _copy_spec(source, column, renames)
            if copied.formula and not formula_dependencies(copied.formula, result_columns).issubset(result_columns):
                copied.formula = None
            specs[column] = copied
    return specs


def _append_specs(result_columns: Sequence[str], tables: Sequence[DataTable]) -> dict[str, ColumnSpec]:
    specs: dict[str, ColumnSpec] = {}
    for column in result_columns:
        candidates = [table.specs[column] for table in tables if column in table.specs]
        if not candidates:
            continue
        copied = _copy_spec(candidates[0], column)
        formulas = [candidate.formula for candidate in candidates]
        if len(candidates) != len(tables) or not all(formula == formulas[0] for formula in formulas):
            copied.formula = None
        if copied.formula and not formula_dependencies(copied.formula, result_columns).issubset(result_columns):
            copied.formula = None
        specs[column] = copied
    return specs


def _rename_overlaps(
    left_frame: pl.DataFrame,
    right_frame: pl.DataFrame,
    left_keys: Sequence[str],
    right_keys: Sequence[str],
    suffixes: tuple[str, str],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    overlap = (set(left_frame.columns) & set(right_frame.columns)) - set(left_keys) - set(right_keys)
    if not overlap:
        return left_frame, right_frame
    left_frame = left_frame.rename({column: f"{column}{suffixes[0]}" for column in overlap})
    right_frame = right_frame.rename({column: f"{column}{suffixes[1]}" for column in overlap})
    return left_frame, right_frame


def merge_tables(
    left: DataTable,
    right: DataTable,
    how: str = "inner",
    on: Sequence[str] | None = None,
    left_on: Sequence[str] | None = None,
    right_on: Sequence[str] | None = None,
    suffixes: tuple[str, str] = ("_x", "_y"),
    name: str | None = None,
    existing_names: Sequence[str] = (),
) -> DataTable:
    how = how.lower()
    if how not in {"inner", "left", "right", "outer", "cross"}:
        raise JoinError(f"Unsupported join type: {how}")
    left_frame = left.analysis_df(include_excluded=True)
    right_frame = right.analysis_df(include_excluded=True)
    on_list: list[str] = []
    left_keys: list[str] = []
    right_keys: list[str] = []
    if how != "cross":
        on_list = [on] if isinstance(on, str) else list(on or [])
        if on_list and (left_on or right_on):
            raise JoinError("Specify either 'on' or left_on/right_on, not both.")
        if on_list:
            missing = [c for c in on_list if c not in left_frame.columns or c not in right_frame.columns]
            if missing:
                raise JoinError(f"Join columns missing: {', '.join(missing)}")
            left_keys = right_keys = on_list
        else:
            left_keys = [left_on] if isinstance(left_on, str) else list(left_on or [])
            right_keys = [right_on] if isinstance(right_on, str) else list(right_on or [])
            if not left_keys or not right_keys:
                raise JoinError("Choose at least one join column.")
            if len(left_keys) != len(right_keys):
                raise JoinError("Left and right key lists must have the same length.")
            missing_left = [c for c in left_keys if c not in left_frame.columns]
            missing_right = [c for c in right_keys if c not in right_frame.columns]
            if missing_left or missing_right:
                raise JoinError(f"Missing keys: left={missing_left}, right={missing_right}")
        left_frame, right_frame = _rename_overlaps(left_frame, right_frame, left_keys, right_keys, suffixes)
        if on_list:
            result = left_frame.join(right_frame, on=on_list, how="full" if how == "outer" else how, coalesce=True)
        else:
            result = left_frame.join(
                right_frame,
                left_on=left_keys,
                right_on=right_keys,
                how="full" if how == "outer" else how,
                coalesce=False,
                suffix=suffixes[1],
            )
    else:
        result = left_frame.join(right_frame, how="cross", suffix=suffixes[1])

    base = name or f"{left.name} + {right.name}"
    base = ensure_unique_name(base, existing_names)
    metadata = dict(left.metadata)
    metadata.update(right.metadata)
    table = DataTable(
        result,
        name=base,
        source=f"Join({how}) {left.name}, {right.name}",
        specs=_merge_specs(list(result.columns), left, right, suffixes),
        metadata=metadata,
    )
    key_left = list(on or left_on or [])
    key_right = list(on or right_on or [])
    many_to_many = False
    if how != "cross" and key_left and key_right:
        left_duplicates = left_frame.select(key_left).is_duplicated().any() if all(k in left_frame.columns for k in key_left) else False
        right_duplicates = right_frame.select(key_right).is_duplicated().any() if all(k in right_frame.columns for k in key_right) else False
        many_to_many = bool(left_duplicates and right_duplicates)
    table.metadata["join"] = {
        "how": how,
        "on": list(on or []),
        "left_on": list(left_on or []),
        "right_on": list(right_on or []),
        "left_table": left.name,
        "right_table": right.name,
        "many_to_many": many_to_many,
        "rows": len(table),
    }
    return table


def append_tables(tables: Sequence[DataTable], name: str, existing_names: Sequence[str] = ()) -> DataTable:
    if len(tables) < 2:
        raise JoinError("Choose at least two tables to append.")
    frames = []
    source_column = "__source_table__"
    original_columns = {str(column) for table in tables for column in table.analysis_df(include_excluded=True).columns}
    while source_column in original_columns:
        source_column = f"_{source_column}"
    for table in tables:
        frame = table.analysis_df(include_excluded=True)
        frame = frame.with_columns(pl.lit(table.name).alias(source_column))
        frames.append(frame)
    result = pl.concat(frames, how="diagonal_relaxed")
    result = result.drop(source_column)
    base = ensure_unique_name(name, existing_names)
    return DataTable(
        result,
        name=base,
        source=f"Append {', '.join(t.name for t in tables)}",
        specs=_append_specs(list(result.columns), tables),
        metadata=dict(tables[0].metadata),
    )


def preview_merge(
    left: DataTable,
    right: DataTable,
    how: str = "inner",
    on: Sequence[str] | None = None,
    left_on: Sequence[str] | None = None,
    right_on: Sequence[str] | None = None,
) -> tuple[pl.DataFrame, str]:
    try:
        result = merge_tables(left, right, how=how, on=on, left_on=left_on, right_on=right_on)
    except Exception as exc:
        return pl.DataFrame(), str(exc)
    message = f"{len(result)} rows x {len(result.columns)} columns"
    if result.metadata.get("join", {}).get("many_to_many"):
        message += " — warning: both key sets contain duplicates, so this is a many-to-many join."
    return result.data.head(25), message
