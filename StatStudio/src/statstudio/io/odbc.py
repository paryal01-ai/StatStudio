from __future__ import annotations

import getpass
import re
from dataclasses import asdict, dataclass
from decimal import Decimal
from datetime import date, datetime
from typing import Any, Callable

import polars as pl

from statstudio.core.table import DataTable

try:  # pragma: no cover - optional runtime dependency
    import pyodbc
except Exception:  # pragma: no cover
    pyodbc = None  # type: ignore[assignment]

try:  # pragma: no cover - optional runtime dependency
    import keyring
except Exception:  # pragma: no cover
    keyring = None  # type: ignore[assignment]


SERVICE_NAME = "statstudio-odbc"
_SENSITIVE_KEYS = {
    "pwd",
    "password",
    "uid",
    "user",
    "user id",
    "username",
    "pass",
    "token",
    "access token",
    "accesstoken",
    "api key",
    "apikey",
    "secret",
    "client secret",
    "clientsecret",
    "credential",
    "credentials",
    "private key",
    "privatekey",
}
_WRITE_KEYWORDS = re.compile(
    r"\b(insert|update|delete|merge|upsert|drop|alter|create|truncate|grant|revoke|call|exec|execute|"
    r"attach|detach|vacuum|into|set|copy|replace|lock|begin|commit|rollback|savepoint)\b",
    re.IGNORECASE,
)
_SIDE_EFFECT_FUNCTIONS = re.compile(
    r"\b(?:dblink(?:_\w+)?|pg_read_file|pg_read_binary_file|pg_ls_dir|lo_import|lo_export|nextval|setval|"
    r"xp_cmdshell|sp_executesql|openrowset|opendatasource|load_file)\b",
    re.IGNORECASE,
)


class OdbcError(RuntimeError):
    pass


def _odbc_value(value: str) -> str:
    text = str(value)
    if any(character in text for character in ";{}") or text != text.strip():
        return "{" + text.replace("}", "}}") + "}"
    return text


def _odbc_driver(value: str) -> str:
    return "{" + str(value).replace("}", "}}") + "}"


def _split_odbc_extra(extra: str) -> list[str]:
    """Split ODBC key/value pairs on semicolons outside braced values."""
    text = str(extra or "").replace("\r", ";").replace("\n", ";")
    parts: list[str] = []
    start = 0
    depth = 0
    index = 0
    while index < len(text):
        character = text[index]
        if character == "{":
            depth += 1
        elif character == "}" and depth:
            depth -= 1
        elif character == ";" and depth == 0:
            parts.append(text[start:index])
            start = index + 1
        index += 1
    parts.append(text[start:])
    return parts


def _scrub_extra(extra: str) -> str:
    parts = []
    for part in _split_odbc_extra(extra):
        if not part.strip():
            continue
        key = part.split("=", 1)[0].strip().lower()
        if key in _SENSITIVE_KEYS:
            continue
        parts.append(part.strip())
    return ";".join(parts)


def quote_identifier(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


_quote_identifier = quote_identifier


def validate_read_query(query: str) -> str:
    text = str(query or "").strip()
    if not text:
        raise OdbcError("Enter a SQL query.")
    body = text[:-1].rstrip() if text.endswith(";") else text
    masked = _mask_sql_literals(body)
    if ";" in masked:
        raise OdbcError("Only one read-only SQL statement can be previewed or imported at a time.")
    first = masked.lstrip().split(None, 1)[0].lower()
    if first not in {"select", "with", "show", "describe", "desc", "explain"}:
        raise OdbcError("Only read-only SELECT/WITH/EXPLAIN queries are allowed.")
    if _WRITE_KEYWORDS.search(masked):
        raise OdbcError("The SQL query contains a statement that can modify the database.")
    if _SIDE_EFFECT_FUNCTIONS.search(masked):
        raise OdbcError("The SQL query contains a potentially side-effecting database function.")
    return text


def _mask_sql_literals(text: str) -> str:
    """Replace string literals and comments with spaces so blocklist checks ignore them."""
    result: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        character = text[index]
        if character == "'":
            result.append(" ")
            index += 1
            while index < length:
                if text[index] == "'":
                    if index + 1 < length and text[index + 1] == "'":
                        result.append("  ")
                        index += 2
                        continue
                    result.append(" ")
                    index += 1
                    break
                result.append(" ")
                index += 1
        elif character == '"':
            result.append(" ")
            index += 1
            while index < length:
                if text[index] == '"':
                    if index + 1 < length and text[index + 1] == '"':
                        result.append("  ")
                        index += 2
                        continue
                    result.append(" ")
                    index += 1
                    break
                result.append(" ")
                index += 1
        elif character == "-" and index + 1 < length and text[index + 1] == "-":
            while index < length and text[index] != "\n":
                result.append(" ")
                index += 1
        elif character == "/" and index + 1 < length and text[index + 1] == "*":
            result.append("  ")
            index += 2
            while index < length and not (text[index] == "*" and index + 1 < length and text[index + 1] == "/"):
                result.append(" ")
                index += 1
            result.append("  ")
            index += 2
        else:
            result.append(character)
            index += 1
    return "".join(result)


@dataclass
class OdbcProfile:
    name: str = "New Connection"
    dsn: str = ""
    driver: str = ""
    server: str = ""
    database: str = ""
    username: str = ""
    password: str = ""
    trusted_connection: bool = False
    extra: str = ""
    use_dsn: bool = True
    remember_password: bool = False

    def connection_string(self) -> str:
        if self.use_dsn and self.dsn:
            parts = [f"DSN={_odbc_value(self.dsn)}"]
            if self.username:
                parts.append(f"UID={_odbc_value(self.username)}")
            if self.password:
                parts.append(f"PWD={_odbc_value(self.password)}")
            if self.extra:
                cleaned = _scrub_extra(self.extra)
                if cleaned:
                    parts.append(cleaned)
            return ";".join(parts) + ";"
        if not self.driver:
            raise OdbcError("Choose an ODBC driver or a DSN.")
        parts = [f"DRIVER={_odbc_driver(self.driver)}"]
        if self.server:
            parts.append(f"SERVER={_odbc_value(self.server)}")
        if self.database:
            parts.append(f"DATABASE={_odbc_value(self.database)}")
        if self.trusted_connection:
            parts.append("Trusted_Connection=yes")
        else:
            if self.username:
                parts.append(f"UID={_odbc_value(self.username)}")
            if self.password:
                parts.append(f"PWD={_odbc_value(self.password)}")
        if self.extra:
            cleaned = _scrub_extra(self.extra)
            if cleaned:
                parts.append(cleaned)
        return ";".join(parts) + ";"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["password"] = ""
        payload["extra"] = _scrub_extra(self.extra)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OdbcProfile":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        profile = cls(**{k: v for k, v in payload.items() if k in known})
        if profile.remember_password:
            profile.password = load_password(profile.name) or ""
        return profile


def available_drivers() -> list[str]:
    if pyodbc is None:
        return []
    try:
        return list(pyodbc.drivers())
    except Exception:
        return []


def available_dsns() -> dict[str, str]:
    if pyodbc is None:
        return {}
    try:
        return dict(pyodbc.dataSources())
    except Exception:
        return {}


def default_username() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return ""


def _require_pyodbc() -> None:
    if pyodbc is None:
        raise OdbcError("pyodbc is not installed. Install it with: pip install pyodbc")


def _frame_from_rows(rows: Any, columns: list[str]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame({name: [] for name in columns})
    data = {name: [row[index] for row in rows] for index, name in enumerate(columns)}
    try:
        return pl.DataFrame(data, infer_schema_length=None)
    except Exception:
        return pl.DataFrame(
            {name: [None if value is None else str(value) for value in values] for name, values in data.items()}
        )


def _coerce_frame(frame: pl.DataFrame) -> pl.DataFrame:
    """Convert driver-native scalar types (Decimal, date) into polars-friendly types."""
    for column in frame.columns:
        dtype = frame.schema[column]
        is_decimal = dtype == pl.Object or str(dtype).lower().startswith("decimal")
        if dtype != pl.Object and not is_decimal:
            continue
        values = frame[column].to_list()
        non_missing = [value for value in values if value is not None]
        if not non_missing:
            continue
        sample = non_missing[:100]
        if all(isinstance(value, Decimal) for value in sample):
            try:
                if all(float(value) == value for value in sample):
                    converted = [float(value) if value is not None else None for value in values]
                    frame = frame.with_columns(pl.Series(column, converted, dtype=pl.Float64))
            except Exception:
                pass
        elif all(isinstance(value, (date, datetime)) for value in sample):
            try:
                frame = frame.with_columns(pl.Series(column, values).cast(pl.Datetime, strict=False))
            except Exception:
                pass
    return frame


def connect(profile: OdbcProfile, timeout: int = 15):
    _require_pyodbc()
    try:
        return pyodbc.connect(profile.connection_string(), timeout=timeout)
    except Exception as exc:
        message = str(exc)
        if profile.password:
            message = message.replace(profile.password, "***")
        raise OdbcError(message) from exc


def test_connection(profile: OdbcProfile) -> tuple[bool, str]:
    try:
        connection = connect(profile)
    except Exception as exc:
        return False, str(exc)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("SELECT 1")
            cursor.fetchone()
        finally:
            try:
                cursor.close()
            except Exception:
                pass
        return True, "Connection successful."
    except Exception as exc:
        return False, str(exc)
    finally:
        try:
            connection.close()
        except Exception:
            pass


def list_schemas(profile: OdbcProfile) -> list[str]:
    connection = connect(profile)
    cursor = None
    try:
        cursor = connection.cursor()
        schemas = set()
        for row in cursor.tables(tableType="TABLE"):
            schema = row.table_schem or ""
            if schema:
                schemas.add(str(schema))
        return sorted(schemas)
    finally:
        try:
            if cursor is not None:
                cursor.close()
        except Exception:
            pass
        connection.close()


def list_tables(profile: OdbcProfile) -> list[dict[str, str]]:
    connection = connect(profile)
    cursor = None
    try:
        cursor = connection.cursor()
        tables = []
        for row in cursor.tables():
            table_type = (row.table_type or "").upper()
            if "TABLE" not in table_type and "VIEW" not in table_type:
                continue
            tables.append(
                {
                    "schema": str(row.table_schem or ""),
                    "table": str(row.table_name or ""),
                    "type": str(row.table_type or ""),
                }
            )
        return sorted(tables, key=lambda item: (item["schema"], item["table"]))
    finally:
        try:
            if cursor is not None:
                cursor.close()
        except Exception:
            pass
        connection.close()


def preview_query(
    profile: OdbcProfile,
    query: str,
    limit: int = 100,
    cancel: Callable[[], bool] | None = None,
) -> pl.DataFrame:
    query = validate_read_query(query)
    try:
        limit_value = int(limit)
    except (TypeError, ValueError) as exc:
        raise OdbcError("Preview limit must be an integer.") from exc
    if limit_value < 0:
        raise OdbcError("Preview limit cannot be negative.")
    if cancel is not None and cancel():
        raise OdbcError("Query cancelled.")
    connection = connect(profile)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(query)
        if cancel is not None and cancel():
            raise OdbcError("Query cancelled.")
        if cursor.description is None:
            return pl.DataFrame()
        columns = [item[0] for item in cursor.description]
        if limit_value == 0:
            return pl.DataFrame({name: [] for name in columns})
        rows = cursor.fetchmany(limit_value)
        return _coerce_frame(_frame_from_rows(rows, columns))
    except OdbcError:
        raise
    except Exception as exc:
        raise OdbcError(str(exc)) from exc
    finally:
        try:
            if cursor is not None:
                cursor.close()
        except Exception:
            pass
        connection.close()


def import_query(
    profile: OdbcProfile,
    query: str,
    name: str = "ODBC Query",
    chunk_size: int = 50_000,
    row_limit: int | None = None,
    cancel: Callable[[], bool] | None = None,
) -> DataTable:
    query = validate_read_query(query)
    try:
        chunk_size = int(chunk_size)
    except (TypeError, ValueError) as exc:
        raise OdbcError("Chunk size must be an integer.") from exc
    if chunk_size <= 0:
        raise OdbcError("Chunk size must be positive.")
    try:
        row_limit_value = int(row_limit) if row_limit is not None else None
    except (TypeError, ValueError) as exc:
        raise OdbcError("Row limit must be an integer.") from exc
    if row_limit_value is not None and row_limit_value < 0:
        raise OdbcError("Row limit cannot be negative.")
    if cancel is not None and cancel():
        raise OdbcError("Query cancelled.")
    connection = connect(profile)
    frames: list[pl.DataFrame] = []
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(query)
        if cursor.description is None:
            raise OdbcError("The query did not return a result set.")
        columns = [item[0] for item in cursor.description]
        remaining = row_limit_value
        while True:
            if cancel is not None and cancel():
                raise OdbcError("Query cancelled.")
            if remaining == 0:
                break
            batch_size = min(chunk_size, remaining) if remaining is not None else chunk_size
            rows = cursor.fetchmany(batch_size)
            if not rows:
                break
            frames.append(_frame_from_rows(rows, columns))
            if remaining is not None:
                remaining -= len(rows)
            if sum(f.height for f in frames) > 20_000_000:
                raise OdbcError("Result set is too large to load into memory.")
        frame = pl.concat(frames, how="vertical_relaxed") if frames else pl.DataFrame({name: [] for name in columns})
        frame = _coerce_frame(frame)
    except OdbcError:
        raise
    except Exception as exc:
        raise OdbcError(str(exc)) from exc
    finally:
        try:
            if cursor is not None:
                cursor.close()
        except Exception:
            pass
        connection.close()
    table = DataTable(frame, name=name, source=f"ODBC: {profile.name}")
    table.metadata["odbc"] = {"profile": profile.name, "query": query}
    return table


def import_table(
    profile: OdbcProfile,
    schema: str,
    table_name: str,
    limit: int | None = None,
) -> DataTable:
    try:
        limit_value = int(limit) if limit is not None else None
    except (TypeError, ValueError) as exc:
        raise OdbcError("Row limit must be an integer.") from exc
    if limit_value is not None and limit_value < 0:
        raise OdbcError("Row limit cannot be negative.")
    qualified = (
        f"{_quote_identifier(schema)}.{_quote_identifier(table_name)}"
        if schema
        else _quote_identifier(table_name)
    )
    query = f"SELECT * FROM {qualified}"
    return import_query(profile, query, name=table_name, row_limit=limit_value)


def save_password(profile: OdbcProfile) -> None:
    if keyring is None:
        return
    try:
        keyring.set_password(SERVICE_NAME, profile.name, profile.password)
    except Exception:
        pass


def load_password(profile_name: str) -> str | None:
    if keyring is None:
        return None
    try:
        return keyring.get_password(SERVICE_NAME, profile_name)
    except Exception:
        return None


def delete_password(profile_name: str) -> None:
    if keyring is None:
        return
    try:
        keyring.delete_password(SERVICE_NAME, profile_name)
    except Exception:
        pass
