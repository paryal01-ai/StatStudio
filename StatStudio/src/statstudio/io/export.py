from __future__ import annotations

import os
import re
import tempfile

import numpy as np
from pathlib import Path
from typing import Callable

import pandas as pd

from statstudio.core.table import DataTable


class ExportError(ValueError):
    pass


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_NUMERIC_LITERAL = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_HANDLE = re.compile(r"^@[A-Za-z0-9_.]+$")


def _is_formula_like(value: str) -> bool:
    cleaned = _CONTROL_CHARS.sub("", value).strip()
    if not cleaned:
        return False
    if cleaned.startswith("="):
        return True
    if cleaned[0] not in "+-@":
        return False
    if _NUMERIC_LITERAL.match(cleaned):
        return False
    if cleaned[0] == "@" and _HANDLE.match(cleaned):
        return False
    return True


def _spreadsheet_safe(frame: pd.DataFrame) -> pd.DataFrame:
    """Neutralize strings that spreadsheets could interpret as formulas."""
    safe = frame.copy()
    for column in safe.columns:
        series = safe[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        safe[column] = series.map(
            lambda value: f"'{value}"
            if isinstance(value, str) and _is_formula_like(value)
            else value
        )
    return safe


def _json_safe(frame: pd.DataFrame) -> pd.DataFrame:
    safe = frame.copy()
    numeric = safe.select_dtypes(include=[np.number])
    if not numeric.empty:
        safe[numeric.columns] = numeric.replace([np.inf, -np.inf], np.nan)
    return safe


def atomic_write(path: str | Path, writer: Callable[[Path], None]) -> Path:
    """Write through a sibling temporary file so failures preserve the old export."""
    path = Path(path)
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{path.stem}-",
            suffix=path.suffix,
            dir=path.parent,
        )
    except OSError as exc:
        raise ExportError(f"Could not create the export file: {exc}") from exc
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        writer(temp_path)
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
    return path


def export_table(
    table: DataTable,
    path: str | Path,
    *,
    include_excluded: bool = True,
    sheet_name: str = "Data",
    encoding: str = "utf-8",
) -> Path:
    path = Path(path)
    suffix = path.suffix.lower()
    frame = table.visible_df(include_excluded=include_excluded)
    visible_columns = [column for column in table.columns if column not in table.hidden_columns]
    frame = frame.loc[:, visible_columns]
    if suffix in {".csv", ".tsv", ".txt"}:
        separator = "," if suffix == ".csv" else "\t"

        def write(target: Path) -> None:
            _spreadsheet_safe(frame).to_csv(target, index=False, sep=separator, encoding=encoding)

    elif suffix == ".xls":
        raise ExportError("Legacy .xls export is not supported. Save as .xlsx instead.")

    elif suffix == ".xlsx":

        def write(target: Path) -> None:
            _spreadsheet_safe(frame).to_excel(target, index=False, sheet_name=sheet_name[:31] or "Data")

    elif suffix == ".xlsm":
        raise ExportError("Macro-enabled .xlsm export is not supported. Save as .xlsx instead.")

    elif suffix in {".parquet", ".pq"}:

        def write(target: Path) -> None:
            frame.to_parquet(target, index=False)

    elif suffix == ".json":

        def write(target: Path) -> None:
            _json_safe(frame).to_json(target, orient="records", indent=2, date_format="iso")

    else:
        raise ExportError(f"Unsupported export type: {suffix or 'unknown'}")
    return atomic_write(path, write)


def export_dataframe(frame: pd.DataFrame, path: str | Path, encoding: str = "utf-8") -> Path:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv", ".txt"}:

        def write(target: Path) -> None:
            _spreadsheet_safe(frame).to_csv(target, index=False, sep="," if suffix == ".csv" else "\t", encoding=encoding)

    elif suffix == ".xls":
        raise ExportError("Legacy .xls export is not supported. Save as .xlsx instead.")

    elif suffix == ".xlsx":

        def write(target: Path) -> None:
            _spreadsheet_safe(frame).to_excel(target, index=False)

    elif suffix == ".xlsm":
        raise ExportError("Macro-enabled .xlsm export is not supported. Save as .xlsx instead.")

    elif suffix in {".parquet", ".pq"}:

        def write(target: Path) -> None:
            frame.to_parquet(target, index=False)

    elif suffix == ".json":

        def write(target: Path) -> None:
            _json_safe(frame).to_json(target, orient="records", indent=2, date_format="iso")

    else:
        raise ExportError(f"Unsupported export type: {suffix or 'unknown'}")
    return atomic_write(path, write)
