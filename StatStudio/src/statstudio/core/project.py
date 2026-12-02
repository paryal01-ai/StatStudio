from __future__ import annotations

import io
import json
import os
import tempfile
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import polars as pl

from statstudio.core.archive import validate_archive
from statstudio.core.table import DataTable, ensure_unique_name


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, set):
        return list(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


PROJECT_SUFFIX = ".sst"
PROJECT_FORMAT = "statstudio-project"
CURRENT_PROJECT_VERSION = 2
_MIN_PROJECT_VERSION = 1


class ProjectFileError(ValueError):
    pass


def _sanitize_connection(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop credentials before a connection profile is persisted."""
    from statstudio.io.odbc import _scrub_extra

    secret_keys = {
        "pwd",
        "password",
        "pass",
        "connection_string",
        "connectionstring",
        "token",
        "access_token",
        "accesstoken",
        "api_key",
        "apikey",
        "secret",
        "client_secret",
        "clientsecret",
        "credential",
        "credentials",
        "private_key",
        "privatekey",
    }

    def clean(value: Any, key: str = "") -> Any:
        normalized = key.strip().lower()
        if normalized in secret_keys:
            return ""
        if normalized == "extra":
            return _scrub_extra(value) if isinstance(value, str) else ""
        if isinstance(value, dict):
            return {item_key: clean(item_value, str(item_key)) for item_key, item_value in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    return clean(payload)


def _migrate_project_payload(payload: dict[str, Any], version: int) -> dict[str, Any]:
    migrated = dict(payload)
    if version < 2:
        migrated.setdefault("reports", [])
        migrated.setdefault("scripts", {})
        migrated.setdefault("journal", [])
        migrated.setdefault("connections", [])
    migrated["version"] = CURRENT_PROJECT_VERSION
    return migrated


def _validate_project_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ProjectFileError("The project payload is not a JSON object.")
    if payload.get("format") != PROJECT_FORMAT:
        raise ProjectFileError("Not a StatStudio project file.")
    try:
        version = int(payload.get("version", 1))
    except (TypeError, ValueError) as exc:
        raise ProjectFileError("The project file has an invalid version.") from exc
    if version < _MIN_PROJECT_VERSION:
        raise ProjectFileError(f"Unsupported project version: {version}.")
    if version > CURRENT_PROJECT_VERSION:
        raise ProjectFileError(
            f"This project uses version {version}, but this build supports up to "
            f"version {CURRENT_PROJECT_VERSION}. Please update StatStudio."
        )
    for key, expected in (
        ("tables", list),
        ("reports", list),
        ("scripts", dict),
        ("journal", list),
        ("connections", list),
    ):
        value = payload.get(key, expected())
        if not isinstance(value, expected):
            raise ProjectFileError(f"The project field {key!r} has an invalid structure.")
        payload[key] = value
    for item in payload["tables"]:
        if not isinstance(item, dict):
            raise ProjectFileError("The project contains an invalid table definition.")
    for item in payload["reports"]:
        if not isinstance(item, dict):
            raise ProjectFileError("The project contains an invalid report definition.")
    for item in payload["journal"]:
        if not isinstance(item, dict):
            raise ProjectFileError("The project contains an invalid journal entry.")
    for item in payload["connections"]:
        if not isinstance(item, dict):
            raise ProjectFileError("The project contains an invalid connection definition.")
    payload["connections"] = [_sanitize_connection(item) for item in payload["connections"]]
    return _migrate_project_payload(payload, version)


@dataclass
class ReportRecord:
    title: str
    html: str
    kind: str = ""
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    source_table: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    data_hash: str = ""
    analysis_version: int = 1
    code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "html": self.html,
            "kind": self.kind,
            "created": self.created,
            "source_table": self.source_table,
            "params": self.params,
            "data_hash": self.data_hash,
            "analysis_version": self.analysis_version,
            "code": self.code,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ReportRecord":
        params = payload.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ValueError("Report parameters must be a JSON object.")
        return cls(
            title=payload.get("title", "Report"),
            html=payload.get("html", ""),
            kind=payload.get("kind", ""),
            created=payload.get("created", ""),
            source_table=payload.get("source_table", ""),
            params=params,
            data_hash=payload.get("data_hash", ""),
            analysis_version=int(payload.get("analysis_version", 1)),
            code=payload.get("code", ""),
        )


@dataclass
class JournalEntry:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    sequence: int = 0
    kind: str = "analysis"
    operation: str = ""
    title: str = ""
    source_tables: list[str] = field(default_factory=list)
    result_table: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    code: str = ""
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    data_hashes: dict[str, str] = field(default_factory=dict)
    undone: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "sequence": self.sequence,
            "kind": self.kind,
            "operation": self.operation,
            "title": self.title,
            "source_tables": list(self.source_tables),
            "result_table": self.result_table,
            "params": self.params,
            "code": self.code,
            "created": self.created,
            "data_hashes": self.data_hashes,
            "undone": self.undone,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "JournalEntry":
        params = payload.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ValueError("Journal parameters must be a JSON object.")
        source_tables = payload.get("source_tables")
        if not isinstance(source_tables, list):
            raise ValueError("Journal source tables must be a JSON array.")
        return cls(
            id=payload.get("id") or uuid.uuid4().hex,
            sequence=int(payload.get("sequence", 0)),
            kind=payload.get("kind", "analysis"),
            operation=payload.get("operation", ""),
            title=payload.get("title", ""),
            source_tables=list(source_tables),
            result_table=payload.get("result_table", ""),
            params=params,
            code=payload.get("code", ""),
            created=payload.get("created", ""),
            data_hashes=payload.get("data_hashes") or {},
            undone=bool(payload.get("undone", False)),
        )


@dataclass
class Project:
    name: str = "Untitled Project"
    path: Path | None = None
    tables: list[DataTable] = field(default_factory=list)
    reports: list[ReportRecord] = field(default_factory=list)
    scripts: dict[str, str] = field(default_factory=dict)
    journal: list[JournalEntry] = field(default_factory=list)
    connections: list[dict[str, Any]] = field(default_factory=list)

    def table_names(self) -> list[str]:
        return [table.name for table in self.tables]

    def unique_name(self, name: str) -> str:
        return ensure_unique_name(name, self.table_names())

    def add_table(self, table: DataTable, name: str | None = None) -> DataTable:
        if name:
            table.name = name
        table.name = self.unique_name(table.name)
        self.tables.append(table)
        return table

    def get_table(self, name: str) -> DataTable:
        for table in self.tables:
            if table.name == name:
                return table
        raise KeyError(name)

    def find_table(self, name: str) -> DataTable | None:
        try:
            return self.get_table(name)
        except KeyError:
            return None

    def remove_table(self, table: DataTable | str) -> None:
        if isinstance(table, str):
            table = self.get_table(table)
        self.tables = [t for t in self.tables if t is not table]

    def remove_tables(self, tables: Iterable[DataTable]) -> None:
        ids = {id(t) for t in tables}
        self.tables = [t for t in self.tables if id(t) not in ids]

    def rename_table(self, table: DataTable, new_name: str) -> None:
        new_name = new_name.strip()
        if not new_name:
            raise ValueError("Table name cannot be empty.")
        others = [t.name for t in self.tables if t is not table]
        if new_name in others:
            raise ValueError(f"A table named {new_name!r} already exists.")
        table.name = new_name

    def duplicate_table(self, table: DataTable, new_name: str | None = None) -> DataTable:
        clone = table.copy(name=new_name or f"{table.name} Copy")
        clone.name = self.unique_name(clone.name)
        self.tables.append(clone)
        return clone

    def add_report(self, report: ReportRecord) -> None:
        self.reports.append(report)

    def remove_report(self, report: ReportRecord) -> None:
        self.reports = [item for item in self.reports if item is not report]

    def add_journal(self, entry: JournalEntry) -> JournalEntry:
        entry.sequence = len(self.journal) + 1
        self.journal.append(entry)
        return entry

    def add_connection(self, payload: dict[str, Any]) -> None:
        sanitized = _sanitize_connection(payload)
        self.connections = [
            item for item in self.connections if item.get("name") != sanitized.get("name")
        ]
        self.connections.append(sanitized)

    def save(self, path: str | Path) -> Path:
        if path is None:
            raise ValueError("Provide a path to save this project; it has not been saved before.")
        path = Path(path)
        if path.suffix.lower() != PROJECT_SUFFIX:
            path = path.with_suffix(PROJECT_SUFFIX)
        table_payloads = []
        reports = [r.to_dict() for r in self.reports]
        zip_fd, zip_name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".zip.tmp", dir=path.parent)
        os.close(zip_fd)
        parquet_fd, parquet_name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".parquet.tmp", dir=path.parent)
        os.close(parquet_fd)
        tmp_zip = Path(zip_name)
        tmp_parquet = Path(parquet_name)
        try:
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for index, table in enumerate(self.tables):
                    data_file = f"data/table_{index}.parquet"
                    frame = table.data
                    frame.write_parquet(tmp_parquet)
                    archive.write(tmp_parquet, data_file)
                    table_payloads.append(table.to_payload(data_file))
                payload = {
                    "format": PROJECT_FORMAT,
                    "version": CURRENT_PROJECT_VERSION,
                    "name": self.name,
                    "tables": table_payloads,
                    "reports": reports,
                    "scripts": self.scripts,
                    "journal": [entry.to_dict() for entry in self.journal],
                    "connections": [_sanitize_connection(item) for item in self.connections],
                    "saved_at": datetime.now().isoformat(timespec="seconds"),
                }
                archive.writestr(
                    "project.json",
                    json.dumps(payload, indent=2, default=_json_default),
                )
            os.replace(tmp_zip, path)
        finally:
            for temp_path in (tmp_zip, tmp_parquet):
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        self.path = path
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        path = Path(path)
        try:
            with zipfile.ZipFile(path, "r") as archive:
                validate_archive(archive, ProjectFileError)
                try:
                    raw = archive.read("project.json")
                except KeyError as exc:
                    raise ProjectFileError("The project file is missing project.json.") from exc
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ProjectFileError("The project file contains invalid JSON.") from exc
                payload = _validate_project_payload(payload)
                tables = []
                for item in payload.get("tables", []):
                    data_file = item.get("data_file")
                    if not isinstance(data_file, str) or not data_file:
                        raise ProjectFileError("The project contains a table without a data payload or with an invalid payload name.")
                    try:
                        frame = pl.read_parquet(io.BytesIO(archive.read(data_file)))
                    except Exception as exc:
                        raise ProjectFileError(
                            f"Could not read table data {data_file!r}: {exc}"
                        ) from exc
                    legacy_index = [column for column in frame.columns if column.startswith("__index_level_")]
                    if legacy_index:
                        frame = frame.drop(legacy_index)
                    try:
                        tables.append(DataTable.from_payload(frame, item))
                    except (TypeError, ValueError, KeyError, AttributeError, IndexError) as exc:
                        raise ProjectFileError(f"Invalid table definition: {exc}") from exc
        except zipfile.BadZipFile as exc:
            raise ProjectFileError(f"Could not read project file: {exc}") from exc
        try:
            reports = [ReportRecord.from_dict(item) for item in payload.get("reports", [])]
            journal = [JournalEntry.from_dict(item) for item in payload.get("journal", [])]
        except (TypeError, ValueError, KeyError, AttributeError, IndexError) as exc:
            raise ProjectFileError(f"Invalid project report or journal entry: {exc}") from exc
        for report in reports:
            if not isinstance(report.params, dict):
                raise ProjectFileError("A project report has invalid parameters.")
        for entry in journal:
            if not isinstance(entry.params, dict):
                raise ProjectFileError("A project journal entry has invalid parameters.")
        project = cls(
            name=payload.get("name", path.stem),
            path=path,
            tables=tables,
            reports=reports,
            scripts=payload.get("scripts", {}),
            journal=journal,
            connections=[_sanitize_connection(item) for item in payload.get("connections", [])],
        )
        return project

    def close(self) -> None:
        self.tables.clear()
        self.reports.clear()
        self.scripts.clear()
        self.journal.clear()
        self.connections.clear()
        self.path = None
