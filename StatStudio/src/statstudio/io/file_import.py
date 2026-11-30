from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from statstudio.core.table import DataTable


class FileImportError(ValueError):
    pass


MAX_IMPORT_BYTES = 4 * 1024 * 1024 * 1024
MAX_CLIPBOARD_CHARS = 512 * 1024 * 1024


@dataclass
class CSVOptions:
    delimiter: str | None = None
    encoding: str | None = None
    header: int | None = 0
    decimal: str = "."
    thousands: str | None = None
    na_values: list[str] | None = None


def _clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    names: list[str] = []
    used: set[str] = set()
    for index, column in enumerate(frame.columns):
        name = str(column).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"Column {index + 1}"
        if name in used:
            base = name
            suffix = 2
            while f"{base}_{suffix}" in used:
                suffix += 1
            name = f"{base}_{suffix}"
        used.add(name)
        names.append(name)
    frame.columns = names
    return frame


def _is_blank(value: Any) -> bool:
    if pd.isna(value):
        return True
    return isinstance(value, str) and value.strip() == ""


def _trim_empty_edges(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop fully empty trailing rows and columns from clipboard-style data."""
    if frame.empty:
        return frame
    while len(frame.columns) and frame.iloc[:, -1].map(_is_blank).all():
        frame = frame.iloc[:, :-1]
    while len(frame.index) and frame.iloc[-1].map(_is_blank).all():
        frame = frame.iloc[:-1]
    return frame


def _convert_date_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Best-effort date detection for text columns."""
    for column in frame.columns:
        series = frame[column]
        if series.dtype != object:
            continue
        non_missing = series.dropna()
        if non_missing.empty:
            continue
        sample = non_missing.head(200).astype(str)
        date_shape = (
            r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}"
            r"|\d{1,2}[-/][A-Za-z]{3,}[-/]\d{2,4}"
        )
        if not sample.str.contains(r"[-/]", regex=True).all():
            continue
        if not sample.str.contains(date_shape, regex=True).all():
            continue
        parsed = pd.to_datetime(series, errors="coerce")
        if parsed.notna().sum() == len(non_missing):
            frame[column] = parsed
    return frame


def _detect_encoding(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            head = handle.read(4)
    except OSError:
        return None
    if head.startswith(b"\xff\xfe") or head.startswith(b"\xfe\xff"):
        return "utf-16"
    if head.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    return None


def _read_csv(path: Path, options: CSVOptions) -> pd.DataFrame:
    if options.encoding:
        encodings = [options.encoding]
    else:
        detected = _detect_encoding(path)
        encodings = [detected] if detected else ["utf-8-sig", "utf-8", "cp1252"]
    last_error: Exception | None = None
    for index, encoding in enumerate(encodings):
        if encoding is None:
            continue
        try:
            kwargs: dict[str, Any] = {
                "encoding": encoding,
                "decimal": options.decimal,
                "thousands": options.thousands,
            }
            if options.delimiter:
                kwargs["sep"] = options.delimiter
            else:
                kwargs["sep"] = None
                kwargs["engine"] = "python"
            if options.header is None:
                kwargs["header"] = None
                kwargs["names"] = None
            else:
                kwargs["header"] = options.header
            if options.na_values:
                kwargs["na_values"] = options.na_values
            if options.header is None:
                frame = pd.read_csv(path, **kwargs)
                frame.columns = [f"Column {i + 1}" for i in range(frame.shape[1])]
            else:
                frame = pd.read_csv(path, **kwargs)
            if index:
                warnings.warn(
                    f"Could not decode {path.name} as UTF-8; falling back to {encoding}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return _convert_date_columns(frame)
        except UnicodeError as exc:
            last_error = exc
            continue
        except Exception as exc:
            raise FileImportError(f"Could not read {path.name}: {exc}") from exc
    raise FileImportError(f"Could not decode {path.name}: {last_error}")


def read_file(path: str | Path, options: CSVOptions | None = None, sheet_name: str | int = 0) -> DataTable:
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    if size > MAX_IMPORT_BYTES:
        raise FileImportError(f"File is too large to import safely: {path.name}.")
    try:
        return _read_file(path, options, sheet_name)
    except FileImportError:
        raise
    except Exception as exc:
        raise FileImportError(f"Could not read {path.name}: {exc}") from exc


def _read_file(path: Path, options: CSVOptions | None = None, sheet_name: str | int = 0) -> DataTable:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv", ".txt"}:
        if suffix == ".tsv" and (options is None or not options.delimiter):
            options = replace(options, delimiter="\t") if options else CSVOptions(delimiter="\t")
        frame = _read_csv(path, options or CSVOptions())
    elif suffix in {".xlsx", ".xlsm", ".xls"}:
        frame = pd.read_excel(path, sheet_name=sheet_name)
    elif suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
    elif suffix in {".json", ".jsonl"}:
        frame = pd.read_json(path, lines=suffix == ".jsonl")
    elif suffix == ".dta":
        frame = pd.read_stata(path)
        for candidate in ("index", ""):
            if candidate in frame.columns and pd.api.types.is_integer_dtype(frame[candidate]):
                if frame[candidate].tolist() == list(range(len(frame))):
                    frame = frame.drop(columns=[candidate])
                    break
    elif suffix == ".sav":
        try:
            frame = pd.read_spss(path)
        except Exception as exc:
            raise FileImportError("Reading SPSS files requires the 'pyreadstat' package.") from exc
    elif suffix in {".sas7bdat", ".xpt"}:
        frame = pd.read_sas(path)
    else:
        raise FileImportError(f"Unsupported file type: {suffix or 'unknown'}")
    frame = _clean_frame(frame)
    table = DataTable(frame, name=path.stem, source=str(path))
    table.metadata["import"] = {"path": str(path), "suffix": suffix}
    return table


def parse_clipboard_frame(text: str, delimiter: str | None = None, header: bool = True) -> pd.DataFrame:
    if not text or not text.strip():
        raise FileImportError("The clipboard is empty.")
    if len(text) > MAX_CLIPBOARD_CHARS:
        raise FileImportError("Clipboard data is too large to import safely.")
    kwargs: dict[str, Any] = {"sep": delimiter, "engine": "python"}
    if delimiter is None:
        kwargs["sep"] = None
    if header:
        kwargs["header"] = 0
    else:
        kwargs["header"] = None
    try:
        frame = pd.read_csv(pd.io.common.StringIO(text), **kwargs)
    except Exception as exc:
        raise FileImportError(f"Could not parse clipboard data: {exc}") from exc
    if not header:
        frame.columns = [f"Column {i + 1}" for i in range(frame.shape[1])]
    return _clean_frame(_trim_empty_edges(frame))


def read_clipboard() -> DataTable:
    try:
        frame = pd.read_clipboard()
    except Exception as exc:
        raise FileImportError(f"Could not read the clipboard: {exc}") from exc
    return DataTable(_clean_frame(frame), name="Clipboard", source="Clipboard")


def excel_sheet_names(path: str | Path) -> list[str]:
    try:
        with pd.ExcelFile(path) as excel:
            return list(excel.sheet_names)
    except Exception:
        return []


def guess_delimiter(path: str | Path) -> str:
    path = Path(path)
    try:
        sample = path.read_text(encoding="utf-8", errors="replace")[:8192]
    except Exception:
        return ","
    counts = {sep: sample.count(sep) for sep in [",", "\t", ";", "|"]}
    return max(counts, key=counts.get) if any(counts.values()) else ","


def safe_column_names(columns: list[str]) -> list[str]:
    result = []
    for column in columns:
        cleaned = re.sub(r"\s+", " ", str(column)).strip()
        result.append(cleaned or "Column")
    return result
