from __future__ import annotations

from typing import Sequence

import pandas as pd

from statstudio.core.table import DataTable, ensure_unique_name


class JoinError(ValueError):
    pass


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
    left_frame = left.analysis_df(include_excluded=True).reset_index(drop=True)
    right_frame = right.analysis_df(include_excluded=True).reset_index(drop=True)
    if how != "cross":
        if on and (left_on or right_on):
            raise JoinError("Specify either 'on' or left_on/right_on, not both.")
        if on:
            missing = [c for c in on if c not in left_frame.columns or c not in right_frame.columns]
            if missing:
                raise JoinError(f"Join columns missing: {', '.join(missing)}")
            left_keys = right_keys = list(on)
        else:
            left_keys = list(left_on or [])
            right_keys = list(right_on or [])
            if not left_keys or not right_keys:
                raise JoinError("Choose at least one join column.")
            if len(left_keys) != len(right_keys):
                raise JoinError("Left and right key lists must have the same length.")
            missing_left = [c for c in left_keys if c not in left_frame.columns]
            missing_right = [c for c in right_keys if c not in right_frame.columns]
            if missing_left or missing_right:
                raise JoinError(
                    f"Missing keys: left={missing_left}, right={missing_right}"
                )
        result = pd.merge(
            left_frame,
            right_frame,
            how=how,
            left_on=left_keys if not on else None,
            right_on=right_keys if not on else None,
            on=list(on) if on else None,
            suffixes=list(suffixes),
            validate=None,
            indicator=False,
        )
    else:
        result = left_frame.merge(right_frame, how="cross", suffixes=list(suffixes))

    base = name or f"{left.name} + {right.name}"
    base = ensure_unique_name(base, existing_names)
    table = DataTable(result, name=base, source=f"Join({how}) {left.name}, {right.name}")
    left_keys = list(on or left_on or [])
    right_keys = list(on or right_on or [])
    many_to_many = False
    if how != "cross" and left_keys and right_keys:
        left_duplicates = left_frame.duplicated(subset=left_keys).any() if all(k in left_frame.columns for k in left_keys) else False
        right_duplicates = right_frame.duplicated(subset=right_keys).any() if all(k in right_frame.columns for k in right_keys) else False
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
        frame = table.analysis_df(include_excluded=True).reset_index(drop=True)
        frame[source_column] = table.name
        frames.append(frame)
    all_columns: list[str] = []
    for frame in frames:
        for column in frame.columns:
            if column not in all_columns:
                all_columns.append(column)
    frames = [frame.reindex(columns=all_columns) for frame in frames]
    result = pd.concat(frames, ignore_index=True, sort=False)
    result = result.drop(columns=[source_column], errors="ignore")
    base = ensure_unique_name(name, existing_names)
    return DataTable(result, name=base, source=f"Append {', '.join(t.name for t in tables)}")


def preview_merge(
    left: DataTable,
    right: DataTable,
    how: str = "inner",
    on: Sequence[str] | None = None,
    left_on: Sequence[str] | None = None,
    right_on: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, str]:
    try:
        result = merge_tables(left, right, how=how, on=on, left_on=left_on, right_on=right_on)
    except Exception as exc:
        return pd.DataFrame(), str(exc)
    message = f"{len(result)} rows x {len(result.columns)} columns"
    if result.metadata.get("join", {}).get("many_to_many"):
        message += " — warning: both key sets contain duplicates, so this is a many-to-many join."
    return result.data.head(25), message
