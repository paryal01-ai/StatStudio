from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Callable

import pandas as pd

from statstudio.core.table import DataTable


class ExportError(ValueError):
    pass


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _spreadsheet_safe(frame: pd.DataFrame) -> pd.DataFrame:
    """Neutralize strings that spreadsheets could interpret as formulas."""
    safe = frame.copy()
    for column in safe.columns:
        series = safe[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        safe[column] = series.map(
            lambda value: f"'{value}"
            if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES)
            else value
        )
    return safe


def atomic_write(path: str | Path, writer: Callable[[Path], None]) -> Path:
    """Write through a sibling temporary file so failures preserve the old export."""
    path = Path(path)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.stem}-",
        suffix=path.suffix,
        dir=path.parent,
    )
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
) -> Path:
    path = Path(path)
    suffix = path.suffix.lower()
    frame = table.visible_df(include_excluded=include_excluded)
    visible_columns = [column for column in table.columns if column not in table.hidden_columns]
    frame = frame.loc[:, visible_columns]
    if suffix in {".csv", ".tsv", ".txt"}:
        separator = "," if suffix == ".csv" else "\t"

        def write(target: Path) -> None:
            _spreadsheet_safe(frame).to_csv(target, index=False, sep=separator)

    elif suffix == ".xls":
        raise ExportError("Legacy .xls export is not supported. Save as .xlsx instead.")

    elif suffix in {".xlsx", ".xlsm"}:

        def write(target: Path) -> None:
            _spreadsheet_safe(frame).to_excel(target, index=False, sheet_name=sheet_name[:31] or "Data")

    elif suffix in {".parquet", ".pq"}:

        def write(target: Path) -> None:
            frame.to_parquet(target, index=False)

    elif suffix == ".json":

        def write(target: Path) -> None:
            frame.to_json(target, orient="records", indent=2, date_format="iso")

    else:
        raise ExportError(f"Unsupported export type: {suffix or 'unknown'}")
    return atomic_write(path, write)


def export_dataframe(frame: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv", ".txt"}:

        def write(target: Path) -> None:
            _spreadsheet_safe(frame).to_csv(target, index=False, sep="," if suffix == ".csv" else "\t")

    elif suffix == ".xls":
        raise ExportError("Legacy .xls export is not supported. Save as .xlsx instead.")

    elif suffix in {".xlsx", ".xlsm"}:

        def write(target: Path) -> None:
            _spreadsheet_safe(frame).to_excel(target, index=False)

    elif suffix in {".parquet", ".pq"}:

        def write(target: Path) -> None:
            frame.to_parquet(target, index=False)

    elif suffix == ".json":

        def write(target: Path) -> None:
            frame.to_json(target, orient="records", indent=2, date_format="iso")

    else:
        raise ExportError(f"Unsupported export type: {suffix or 'unknown'}")
    return atomic_write(path, write)
