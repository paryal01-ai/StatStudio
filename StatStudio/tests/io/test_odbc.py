from __future__ import annotations
from statstudio.core import dtypes

import polars as pl
import pytest

from statstudio.io import odbc


def test_dsn_connection_string():
    profile = odbc.OdbcProfile(name="Test", use_dsn=True, dsn="MyDSN", username="user", password="secret")
    connection = profile.connection_string()
    assert "DSN=MyDSN" in connection
    assert "UID=user" in connection
    assert "PWD=secret" in connection


def test_driver_connection_string():
    profile = odbc.OdbcProfile(
        name="Test",
        use_dsn=False,
        driver="PostgreSQL Unicode",
        server="localhost",
        database="demo",
        username="user",
        password="secret",
    )
    connection = profile.connection_string()
    assert "DRIVER={PostgreSQL Unicode}" in connection
    assert "SERVER=localhost" in connection
    assert "DATABASE=demo" in connection


def test_password_not_serialized():
    profile = odbc.OdbcProfile(name="Test", password="secret")
    assert profile.to_dict()["password"] == ""


def test_connection_values_are_escaped():
    profile = odbc.OdbcProfile(
        name="Test",
        use_dsn=False,
        driver="SQL Server",
        server="host;port=1433",
        database="db",
        username="user",
        password="p;w}d",
    )
    connection = profile.connection_string()
    assert "SERVER={host;port=1433}" in connection
    assert "PWD={p;w}}d}" in connection


def test_extra_credentials_are_not_serialized():
    profile = odbc.OdbcProfile(name="Test", extra="Encrypt=yes;PWD=secret")
    payload = profile.to_dict()
    assert payload["extra"] == "Encrypt=yes"
    assert "secret" not in str(payload)


def test_preview_only_accepts_read_only_queries():
    assert odbc.validate_read_query("SELECT * FROM t").startswith("SELECT")
    with pytest.raises(odbc.OdbcError, match="read-only"):
        odbc.validate_read_query("DELETE FROM t")
    with pytest.raises(odbc.OdbcError, match="one read-only"):
        odbc.validate_read_query("SELECT 1; DROP TABLE t")
    with pytest.raises(odbc.OdbcError, match="modify"):
        odbc.validate_read_query("WITH x AS (SELECT 1) DELETE FROM t")


def test_token_like_extra_credentials_are_not_serialized():
    profile = odbc.OdbcProfile(
        name="Test",
        extra="Encrypt=yes;AccessToken=abc;ApiKey=def;ClientSecret=ghi",
    )
    payload = profile.to_dict()
    assert payload["extra"] == "Encrypt=yes"
    assert "abc" not in str(payload)
    assert "def" not in str(payload)
    assert "ghi" not in str(payload)


def test_preview_rejects_side_effecting_functions():
    with pytest.raises(odbc.OdbcError, match="side-effecting"):
        odbc.validate_read_query("SELECT pg_read_file('/etc/passwd')")
    with pytest.raises(odbc.OdbcError, match="side-effecting"):
        odbc.validate_read_query("SELECT nextval('seq')")


def test_preview_rejects_dblink_variants_and_write_keywords():
    for query in (
        "SELECT dblink_exec('conn', 'DELETE FROM t')",
        "SELECT dblink_connect('conn')",
        "SELECT dblink_send_query('conn', 'x')",
        "SET search_path = public",
        "COPY t FROM '/tmp/x'",
        "SELECT * FROM t FOR UPDATE",
    ):
        with pytest.raises(odbc.OdbcError):
            odbc.validate_read_query(query)


def test_coerce_frame_preserves_high_precision_decimals():
    from decimal import Decimal

    precise = Decimal("1234567890123456789012345678.9012345678")
    frame = pl.DataFrame({"amount": [precise, Decimal("1.5")]})
    converted = odbc._coerce_frame(frame)
    assert converted["amount"].to_list()[0] == precise
    assert not dtypes.is_float(converted["amount"].dtype)


def test_coerce_frame_converts_lossless_decimals():
    from decimal import Decimal

    frame = pl.DataFrame({"amount": [Decimal("1.25"), Decimal("2.5")]})
    converted = odbc._coerce_frame(frame)
    assert dtypes.is_float(converted["amount"].dtype)
    assert converted["amount"].tolist() == [1.25, 2.5]


def test_coerce_frame_does_not_drop_late_non_dates():
    from datetime import date

    frame = pl.DataFrame({"when": pl.Series([date(2024, 1, 1), date(2024, 1, 2), "not a date"], dtype=pl.Object)})
    converted = odbc._coerce_frame(frame)
    assert converted["when"].tolist() == [date(2024, 1, 1), date(2024, 1, 2), "not a date"]


def test_import_table_rejects_non_numeric_limit():
    profile = odbc.OdbcProfile(name="Test", use_dsn=True, dsn="MyDSN")
    with pytest.raises(odbc.OdbcError, match="integer"):
        odbc.import_table(profile, "", "t", limit="many")


def test_preview_query_can_be_cancelled_before_connecting():
    profile = odbc.OdbcProfile(name="Test", use_dsn=True, dsn="MyDSN")
    with pytest.raises(odbc.OdbcError, match="cancelled"):
        odbc.preview_query(profile, "SELECT 1", cancel=lambda: True)


def test_coerce_frame_marks_decimal_as_numeric():
    from decimal import Decimal

    frame = pl.DataFrame({"amount": [Decimal("0.1"), Decimal("0.2")]})
    converted = odbc._coerce_frame(frame)
    assert dtypes.is_numeric(converted["amount"].dtype)
    assert dtypes.data_type(converted["amount"].dtype) == "numeric"
    assert dtypes.modeling_type(converted["amount"].dtype) == "continuous"
