from __future__ import annotations

import io
import json
import os
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from statstudio.core.archive import validate_archive
from statstudio.core.table import DataTable

TABLE_SUFFIX = ".stbl"
TABLE_FORMAT = "statstudio-table"
CURRENT_TABLE_VERSION = 1


class TableFileError(ValueError):
    pass


def _validate_table_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TableFileError("The table payload is not a JSON object.")
    if payload.get("format") != TABLE_FORMAT:
        raise TableFileError("Not a StatStudio table file.")
    try:
        version = int(payload.get("version", 1))
    except (TypeError, ValueError) as exc:
        raise TableFileError("The table file has an invalid version.") from exc
    if version < 1:
        raise TableFileError(f"Unsupported table version: {version}.")
    if version > CURRENT_TABLE_VERSION:
        raise TableFileError(
            f"This table uses version {version}, but this build supports up to "
            f"version {CURRENT_TABLE_VERSION}. Please update StatStudio."
        )
    return payload


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, set):
        return list(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _sanitize_json(value: Any) -> Any:
    """Replace non-finite floats so the payload is strict-JSON serializable."""
    if isinstance(value, dict):
        return {key: _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def save_table(table: DataTable, path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() != TABLE_SUFFIX:
        path = path.with_suffix(TABLE_SUFFIX)
    try:
        zip_fd, zip_name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".zip.tmp", dir=path.parent)
        os.close(zip_fd)
        parquet_fd, parquet_name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".parquet.tmp", dir=path.parent)
        os.close(parquet_fd)
    except OSError as exc:
        raise TableFileError(f"Could not create the table file: {exc}") from exc
    tmp_zip = Path(zip_name)
    tmp_parquet = Path(parquet_name)
    try:
        table.data.write_parquet(tmp_parquet)
        payload = {
            "format": TABLE_FORMAT,
            "version": CURRENT_TABLE_VERSION,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "table": table.to_payload("data/table.parquet"),
        }
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(tmp_parquet, "data/table.parquet")
            archive.writestr("table.json", json.dumps(_sanitize_json(payload), indent=2, default=_json_default))
        os.replace(tmp_zip, path)
    finally:
        for temp_path in (tmp_zip, tmp_parquet):
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return path


def load_table(path: str | Path) -> DataTable:
    path = Path(path)
    try:
        with zipfile.ZipFile(path, "r") as archive:
            validate_archive(archive, TableFileError)
            try:
                raw = archive.read("table.json")
            except KeyError as exc:
                raise TableFileError("The table file is missing table.json.") from exc
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise TableFileError("The table file contains invalid JSON.") from exc
            payload = _validate_table_payload(payload)
            table_payload = payload.get("table")
            if not isinstance(table_payload, dict):
                raise TableFileError("The table definition is not a JSON object.")
            data_file = table_payload.get("data_file")
            if not isinstance(data_file, str) or not data_file:
                raise TableFileError("The table file is missing its data payload.")
            try:
                frame = pl.read_parquet(io.BytesIO(archive.read(data_file)))
            except Exception as exc:
                raise TableFileError(f"Could not read table data {data_file!r}: {exc}") from exc
            legacy_index = [column for column in frame.columns if column.startswith("__index_level_")]
            if legacy_index:
                frame = frame.drop(legacy_index)
    except zipfile.BadZipFile as exc:
        raise TableFileError(f"Could not read table file: {exc}") from exc
    try:
        return DataTable.from_payload(frame, table_payload)
    except (TypeError, ValueError, KeyError, AttributeError, IndexError) as exc:
        raise TableFileError(f"Invalid table definition: {exc}") from exc
