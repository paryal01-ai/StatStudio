from __future__ import annotations

import os
import re
import tempfile

import numpy as np
from pathlib import Path
from typing import Callable

import polars as pl

from statstudio.core import dtypes
from statstudio.core.table import DataTable, coerce_frame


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


def _spreadsheet_safe(frame: pl.DataFrame) -> pl.DataFrame:
    """Neutralize strings that spreadsheets could interpret as formulas."""
    expressions = []
    for column in frame.columns:
        dtype = frame.schema[column]
        if not (dtypes.is_string(dtype) or dtypes.is_categorical(dtype)):
            continue
        values = frame[column].to_list()
        expressions.append(
            pl.Series(
                column,
                [
                    f"'{value}" if isinstance(value, str) and _is_formula_like(value) else value
                    for value in values
                ],
                strict=False,
            )
        )
    if expressions:
        return frame.with_columns(expressions)
    return frame


def _json_safe(frame: pl.DataFrame) -> pl.DataFrame:
    expressions = []
    for column in frame.columns:
        if dtypes.is_float(frame.schema[column]):
            expressions.append(
                pl.when(pl.col(column).is_infinite()).then(None).otherwise(pl.col(column)).alias(column)
            )
    if expressions:
        return frame.with_columns(expressions)
    return frame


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


def _write_csv(frame: pl.DataFrame, target: Path, separator: str, encoding: str) -> None:
    frame.write_csv(target, separator=separator)
    if encoding.lower().replace("-", "") != "utf8":
        text = target.read_text(encoding="utf-8")
        target.write_text(text, encoding=encoding)


def _excel_value(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _write_excel(frame: pl.DataFrame, target: Path, sheet_name: str) -> None:
    from openpyxl import Workbook

    workbook = Workbook(write_only=True)
    worksheet = workbook.create_sheet(title=(sheet_name[:31] or "Data"))
    worksheet.append(list(frame.columns))
    for row in frame.iter_rows():
        worksheet.append([_excel_value(value) for value in row])
    workbook.save(target)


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
    frame = frame.select(visible_columns)
    if suffix in {".csv", ".tsv", ".txt"}:
        separator = "," if suffix == ".csv" else "\t"

        def write(target: Path) -> None:
            _write_csv(_spreadsheet_safe(frame), target, separator, encoding)

    elif suffix == ".xls":
        raise ExportError("Legacy .xls export is not supported. Save as .xlsx instead.")

    elif suffix == ".xlsx":

        def write(target: Path) -> None:
            _write_excel(_spreadsheet_safe(frame), target, sheet_name)

    elif suffix == ".xlsm":
        raise ExportError("Macro-enabled .xlsm export is not supported. Save as .xlsx instead.")

    elif suffix in {".parquet", ".pq"}:

        def write(target: Path) -> None:
            frame.write_parquet(target)

    elif suffix == ".json":

        def write(target: Path) -> None:
            _json_safe(frame).write_json(target)

    else:
        raise ExportError(f"Unsupported export type: {suffix or 'unknown'}")
    return atomic_write(path, write)


def export_dataframe(frame: pl.DataFrame, path: str | Path, encoding: str = "utf-8") -> Path:
    frame = coerce_frame(frame)
    path = Path(path)
    suffix = path.suffix.lower()
    output_encoding = encoding
    if suffix in {".csv", ".tsv", ".txt"}:

        def write(target: Path) -> None:
            _write_csv(_spreadsheet_safe(frame), target, "," if suffix == ".csv" else "\t", output_encoding)

    elif suffix == ".xls":
        raise ExportError("Legacy .xls export is not supported. Save as .xlsx instead.")

    elif suffix == ".xlsx":

        def write(target: Path) -> None:
            _write_excel(_spreadsheet_safe(frame), target, "Data")

    elif suffix == ".xlsm":
        raise ExportError("Macro-enabled .xlsm export is not supported. Save as .xlsx instead.")

    elif suffix in {".parquet", ".pq"}:

        def write(target: Path) -> None:
            frame.write_parquet(target)

    elif suffix == ".json":

        def write(target: Path) -> None:
            _json_safe(frame).write_json(target)

    else:
        raise ExportError(f"Unsupported export type: {suffix or 'unknown'}")
    return atomic_write(path, write)
