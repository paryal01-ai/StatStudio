from __future__ import annotations

import io
import warnings
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import polars as pl

from statstudio.core import dtypes
from statstudio.core.performance import downcast_frame
from statstudio.core.table import DataTable


class FileImportError(ValueError):
    pass


MAX_IMPORT_BYTES = 4 * 1024 * 1024 * 1024
MAX_CLIPBOARD_CHARS = 512 * 1024 * 1024
LAZY_IMPORT_BYTES = 64 * 1024 * 1024

_DATE_SHAPE = re.compile(
    r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}"
    r"|\d{1,2}[-/][A-Za-z]{3,}[-/]\d{2,4}"
)


@dataclass
class CSVOptions:
    delimiter: str | None = None
    encoding: str | None = None
    header: int | None = 0
    decimal: str = "."
    thousands: str | None = None
    na_values: list[str] | None = None


def _unique_columns(columns: Iterable[Any]) -> list[str]:
    names: list[str] = []
    used: set[str] = set()
    for index, column in enumerate(columns):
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
    return names


def _clean_frame(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    columns = dtypes.schema_names(dtypes.frame_schema(frame))
    names = _unique_columns(columns)
    renames = {
        original: name
        for original, name in zip(columns, names)
        if name != original
    }
    if renames:
        frame = frame.rename(renames)
    return frame


def _is_blank(value: Any) -> bool:
    if value is None or dtypes.is_missing(value):
        return True
    return isinstance(value, str) and value.strip() == ""


def _trim_empty_edges(frame: pl.DataFrame) -> pl.DataFrame:
    """Drop fully empty trailing rows and columns from clipboard-style data."""
    if frame.height == 0:
        return frame
    while frame.width:
        last = frame.columns[-1]
        if all(_is_blank(value) for value in frame[last].to_list()):
            frame = frame.drop(last)
        else:
            break
    while frame.height:
        last_row = frame.tail(1).rows()[0]
        if all(_is_blank(value) for value in last_row):
            frame = frame.slice(0, frame.height - 1)
        else:
            break
    return frame


def _convert_date_columns(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Best-effort date detection for text columns."""
    is_lazy = isinstance(frame, pl.LazyFrame)
    schema = dtypes.frame_schema(frame)
    expressions = []
    for column in schema.names():
        if not dtypes.is_string(schema.get(column)):
            continue
        if is_lazy:
            sample_series = frame.select(pl.col(column).drop_nulls().head(200)).collect().to_series()
        else:
            sample_series = frame[column].drop_nulls().head(200)
        values = [str(value) for value in sample_series.to_list() if str(value).strip() != ""]
        if not values:
            continue
        if not all(_DATE_SHAPE.search(value) for value in values):
            continue
        parsed = pl.col(column).cast(pl.Utf8).str.to_datetime(strict=False)
        if is_lazy:
            try:
                unmatched = frame.select(
                    (parsed.is_null().sum() - pl.col(column).is_null().sum()).alias("__unmatched__")
                ).collect().item()
            except Exception:
                continue
            if unmatched == 0:
                expressions.append(parsed.alias(column))
        else:
            parsed_series = frame[column].cast(pl.Utf8).str.to_datetime(strict=False)
            if parsed_series.null_count() == frame[column].null_count():
                expressions.append(parsed.alias(column))
    if expressions:
        return frame.with_columns(expressions)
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


def _is_schema_parse_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "csv parsing" in message or (
        "could not parse" in message and "dtype" in message
    )


def _rewind_source(source: Any) -> None:
    seek = getattr(source, "seek", None)
    if callable(seek):
        try:
            seek(0)
        except (OSError, ValueError):
            pass


def _read_csv_with_inference_retry(source: Any, kwargs: dict[str, Any]) -> pl.DataFrame:
    """Read CSV data, retrying with full-file inference on type conflicts.

    Polars infers a schema from a limited sample by default.  A column that
    looks numeric in the sample can then fail when a later row contains a
    decimal, a missing-value token, or whitespace.  Retry those cases with
    full-file inference so the whole column gets the correct dtype.
    """

    def read(infer_schema_length: int | None) -> pl.DataFrame:
        _rewind_source(source)
        options = dict(kwargs)
        options["infer_schema_length"] = infer_schema_length
        return pl.read_csv(source, **options)

    try:
        return read(10000)
    except Exception as exc:
        if not _is_schema_parse_error(exc):
            raise
        try:
            return read(None)
        except Exception as retry_exc:
            raise FileImportError(
                "Could not parse CSV data. The file may mix text and numbers, "
                "use unexpected missing-value tokens, or contain thousands separators. "
                "Try adjusting the delimiter, encoding, or missing-value tokens in the "
                f"CSV import options. Details: {retry_exc}"
            ) from retry_exc


def _read_csv_frame(source: Any, options: CSVOptions, separator: str, encoding: str | None) -> pl.DataFrame:
    kwargs: dict[str, Any] = {
        "separator": separator,
        "has_header": options.header is not None,
        "decimal_comma": options.decimal == ",",
    }
    if options.header:
        kwargs["skip_rows"] = int(options.header)
    if options.na_values:
        kwargs["null_values"] = list(options.na_values)
    if encoding is not None:
        kwargs["encoding"] = encoding
    frame = _read_csv_with_inference_retry(source, kwargs)
    if options.header is None:
        frame = frame.rename({column: f"Column {index + 1}" for index, column in enumerate(frame.columns)})
    return _convert_date_columns(frame)


def _read_csv(path: Path, options: CSVOptions) -> pl.DataFrame:
    separator = options.delimiter or guess_delimiter(path)
    if len(separator) != 1:
        separator = separator[0] if separator else ","
    if options.encoding and options.encoding.lower().replace("-", "") not in {"utf8", "utf8sig"}:
        try:
            text = path.read_text(encoding=options.encoding, errors="strict")
        except (UnicodeError, LookupError) as exc:
            raise FileImportError(f"Could not decode {path.name}: {exc}") from exc
        return _read_csv_frame(io.StringIO(text), options, separator, None)
    detected = _detect_encoding(path)
    if detected:
        try:
            text = path.read_text(encoding=detected)
        except (UnicodeError, LookupError) as exc:
            raise FileImportError(f"Could not decode {path.name}: {exc}") from exc
        return _read_csv_frame(io.StringIO(text), options, separator, None)
    try:
        text = path.read_text(encoding="utf-8")
        return _read_csv_frame(io.StringIO(text), options, separator, None)
    except UnicodeError:
        pass
    except FileImportError:
        raise
    except Exception as exc:
        raise FileImportError(f"Could not read {path.name}: {exc}") from exc
    try:
        text = path.read_text(encoding="cp1252")
    except (UnicodeError, LookupError) as exc:
        raise FileImportError(f"Could not decode {path.name}: {exc}") from exc
    warnings.warn(f"Falling back to cp1252 decoding for {path.name}.", RuntimeWarning)
    return _read_csv_frame(io.StringIO(text), options, separator, None)


def _read_xlsx(path: Path, sheet_name: str | int) -> pl.DataFrame:
    try:
        from openpyxl import load_workbook
    except Exception as exc:  # pragma: no cover
        raise FileImportError("Reading Excel files requires the 'openpyxl' package.") from exc
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if isinstance(sheet_name, int):
            names = workbook.sheetnames
            workbook_sheet = workbook[names[sheet_name]]
        elif sheet_name in workbook.sheetnames:
            workbook_sheet = workbook[sheet_name]
        else:
            workbook_sheet = workbook[workbook.sheetnames[0]]
        rows = list(workbook_sheet.iter_rows(values_only=True))
    finally:
        workbook.close()
    if not rows:
        return pl.DataFrame()
    header = [f"Column {index + 1}" if value is None else str(value) for index, value in enumerate(rows[0])]
    data = rows[1:]
    columns = {
        name: [row[index] if index < len(row) else None for row in data]
        for index, name in enumerate(header)
    }
    return _coerce_columns(columns)


def _coerce_columns(columns: dict[str, list]) -> pl.DataFrame:
    try:
        return pl.DataFrame(columns, infer_schema_length=None, strict=False)
    except Exception:
        coerced = {name: [None if value is None else str(value) for value in values] for name, values in columns.items()}
        return pl.DataFrame(coerced)


def _read_xls(path: Path, sheet_name: str | int) -> pl.DataFrame:
    try:
        import xlrd
    except Exception as exc:
        raise FileImportError("Reading legacy .xls files requires the 'xlrd' package.") from exc
    book = xlrd.open_workbook(path)
    if isinstance(sheet_name, int):
        sheet = book.sheet_by_index(sheet_name)
    elif sheet_name in book.sheet_names():
        sheet = book.sheet_by_name(sheet_name)
    else:
        sheet = book.sheet_by_index(0)
    rows = [sheet.row_values(index) for index in range(sheet.nrows)]
    if not rows:
        return pl.DataFrame()
    header = [f"Column {index + 1}" if value in (None, "") else str(value) for index, value in enumerate(rows[0])]
    data = rows[1:]
    columns = {
        name: [row[index] if index < len(row) else None for row in data]
        for index, name in enumerate(header)
    }
    return _coerce_columns(columns)


def _read_stat(path: Path, suffix: str) -> pl.DataFrame:
    try:
        import pyreadstat
    except Exception as exc:
        raise FileImportError("Reading SPSS/SAS/Stata files requires the 'pyreadstat' package.") from exc
    if suffix == ".dta":
        frame, _ = pyreadstat.read_dta(str(path), output_format="polars")
    elif suffix == ".sav":
        frame, _ = pyreadstat.read_sav(str(path), output_format="polars")
    elif suffix == ".sas7bdat":
        frame, _ = pyreadstat.read_sas7bdat(str(path), output_format="polars")
    else:
        frame, _ = pyreadstat.read_xport(str(path), output_format="polars")
    for candidate in ("index", ""):
        if candidate in frame.columns:
            try:
                values = frame[candidate].to_list()
            except Exception:
                continue
            if values == list(range(len(values))):
                frame = frame.drop(candidate)
                break
    return frame


def _scan_csv(path: Path, options: CSVOptions) -> pl.LazyFrame | None:
    """Build a lazy CSV scan for large UTF-8 files, or None to fall back to eager."""
    separator = options.delimiter or guess_delimiter(path)
    if len(separator) != 1:
        separator = separator[0] if separator else ","
    if options.encoding and options.encoding.lower().replace("-", "") not in {"utf8", "utf8sig"}:
        return None
    if _detect_encoding(path):
        return None
    kwargs: dict[str, Any] = {
        "separator": separator,
        "has_header": options.header is not None,
        # Lazy scans cannot recover from a late type conflict, so inspect the
        # whole file when inferring the schema.
        "infer_schema_length": None,
        "decimal_comma": options.decimal == ",",
    }
    if options.header:
        kwargs["skip_rows"] = int(options.header)
    if options.na_values:
        kwargs["null_values"] = list(options.na_values)
    try:
        frame = pl.scan_csv(path, **kwargs)
        frame.select(pl.len()).collect()
    except Exception:
        return None
    if options.header is None:
        names = dtypes.schema_names(dtypes.frame_schema(frame))
        frame = frame.rename({column: f"Column {index + 1}" for index, column in enumerate(names)})
    return _convert_date_columns(frame)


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
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    use_lazy = size > LAZY_IMPORT_BYTES
    if suffix in {".csv", ".tsv", ".txt"}:
        if suffix == ".tsv" and (options is None or not options.delimiter):
            options = replace(options, delimiter="\t") if options else CSVOptions(delimiter="\t")
        resolved = options or CSVOptions()
        frame: pl.DataFrame | pl.LazyFrame | None = _scan_csv(path, resolved) if use_lazy else None
        if frame is None:
            frame = _read_csv(path, resolved)
    elif suffix in {".xlsx", ".xlsm"}:
        frame = _read_xlsx(path, sheet_name)
    elif suffix == ".xls":
        frame = _read_xls(path, sheet_name)
    elif suffix in {".parquet", ".pq"}:
        frame = pl.scan_parquet(path) if use_lazy else pl.read_parquet(path)
    elif suffix == ".json":
        frame = pl.read_json(path)
    elif suffix == ".jsonl":
        frame = pl.scan_ndjson(path) if use_lazy else pl.read_ndjson(path)
    elif suffix in {".dta", ".sav", ".sas7bdat", ".xpt"}:
        frame = _read_stat(path, suffix)
    else:
        raise FileImportError(f"Unsupported file type: {suffix or 'unknown'}")
    frame = downcast_frame(_clean_frame(frame))
    table = DataTable(frame, name=path.stem, source=str(path))
    table.metadata["import"] = {"path": str(path), "suffix": suffix}
    return table


def parse_clipboard_frame(text: str, delimiter: str | None = None, header: bool = True) -> pl.DataFrame:
    if not text or not text.strip():
        raise FileImportError("The clipboard is empty.")
    if len(text) > MAX_CLIPBOARD_CHARS:
        raise FileImportError("Clipboard data is too large to import safely.")
    separator = delimiter or guess_delimiter_text(text)
    if len(separator) != 1:
        separator = separator[0] if separator else ","
    try:
        frame = _read_csv_with_inference_retry(
            io.StringIO(text),
            {"separator": separator, "has_header": header},
        )
    except Exception as exc:
        raise FileImportError(f"Could not parse clipboard data: {exc}") from exc
    if not header:
        frame = frame.rename({column: f"Column {index + 1}" for index, column in enumerate(frame.columns)})
    return _clean_frame(_trim_empty_edges(frame))


def _clipboard_text() -> str:
    try:
        import pyperclip

        return pyperclip.paste()
    except Exception:
        try:
            import tkinter

            root = tkinter.Tk()
            root.withdraw()
            text = root.clipboard_get()
            root.destroy()
            return text
        except Exception as exc:
            raise OSError(str(exc)) from exc


def read_clipboard() -> DataTable:
    try:
        text = _clipboard_text()
    except Exception as exc:
        raise FileImportError(f"Could not read the clipboard: {exc}") from exc
    return DataTable(parse_clipboard_frame(text), name="Clipboard", source="Clipboard")


def excel_sheet_names(path: str | Path) -> list[str]:
    path = Path(path)
    suffix = path.suffix.lower()
    try:
        if suffix in {".xlsx", ".xlsm"}:
            from openpyxl import load_workbook

            workbook = load_workbook(path, read_only=True)
            try:
                return list(workbook.sheetnames)
            finally:
                workbook.close()
        if suffix == ".xls":
            import xlrd

            return list(xlrd.open_workbook(path).sheet_names())
    except Exception:
        return []
    return []


def guess_delimiter_text(sample: str) -> str:
    counts = {sep: sample.count(sep) for sep in [",", "\t", ";", "|"]}
    return max(counts, key=counts.get) if any(counts.values()) else ","


def guess_delimiter(path: str | Path) -> str:
    path = Path(path)
    try:
        sample = path.read_text(encoding="utf-8", errors="replace")[:8192]
    except Exception:
        return ","
    return guess_delimiter_text(sample)


def safe_column_names(columns: list[str]) -> list[str]:
    result = []
    for column in columns:
        cleaned = re.sub(r"\s+", " ", str(column)).strip()
        result.append(cleaned or "Column")
    return result
