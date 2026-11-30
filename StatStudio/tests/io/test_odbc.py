from __future__ import annotations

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
