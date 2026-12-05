from __future__ import annotations

import polars as pl
import pytest

from statstudio.io.export import export_table
from statstudio.io.file_import import parse_clipboard_frame, read_file


def test_csv_roundtrip(tmp_path, sample_table):
    path = tmp_path / "data.csv"
    export_table(sample_table, path)
    imported = read_file(path)
    assert imported.name == "data"
    assert imported.data.shape == sample_table.data.shape
    assert imported.columns == sample_table.columns


def test_export_omits_hidden_columns_and_keeps_excluded_rows(tmp_path, sample_table):
    sample_table.hidden_columns.add("z")
    sample_table.excluded_rows.add(sample_table.data.index[0])
    path = tmp_path / "visible.csv"
    export_table(sample_table, path)
    imported = read_file(path)
    assert "z" not in imported.columns
    assert len(imported) == len(sample_table.data)


def test_excel_roundtrip(tmp_path, sample_table):
    path = tmp_path / "data.xlsx"
    export_table(sample_table, path)
    imported = read_file(path)
    assert imported.data.shape == sample_table.data.shape


def test_parquet_roundtrip(tmp_path, sample_table):
    path = tmp_path / "data.parquet"
    export_table(sample_table, path)
    imported = read_file(path)
    assert imported.data.shape == sample_table.data.shape


def test_json_roundtrip(tmp_path, sample_table):
    path = tmp_path / "data.json"
    export_table(sample_table, path)
    imported = read_file(path)
    assert imported.data.shape == sample_table.data.shape
    assert imported.columns == sample_table.columns


def test_stata_import(tmp_path):
    import polars as pl
    from statstudio.io.file_import import read_file

    import pyreadstat

    path = tmp_path / "data.dta"
    pyreadstat.write_dta(pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).to_pandas(), path)
    table = read_file(path)
    assert table.shape == (3, 2)


def test_clipboard_headers_ignore_trailing_empty_columns():
    frame = parse_clipboard_frame("A\tB\t\n1\t2\t\n3\t4\t\n", None, True)
    assert list(frame.columns) == ["A", "B"]
    assert frame.shape == (2, 2)


def test_clipboard_header_only_keeps_column_names():
    frame = parse_clipboard_frame("A\tB\n", None, True)
    assert list(frame.columns) == ["A", "B"]
    assert frame.empty


def test_clean_frame_uniquifies_generated_suffixes():
    from statstudio.io.file_import import _unique_columns

    assert _unique_columns(["A", "A", "A_2"]) == ["A", "A_2", "A_2_2"]


def test_tsv_read_does_not_mutate_options(tmp_path):
    from statstudio.io.file_import import CSVOptions, read_file

    path = tmp_path / "data.tsv"
    path.write_text("a\tb\n1\t2\n")
    options = CSVOptions()
    read_file(path, options)
    assert options.delimiter is None


def test_unsupported_file_raises_file_import_error(tmp_path):
    from statstudio.io.file_import import FileImportError, read_file

    path = tmp_path / "data.unknown"
    path.write_text("x")
    with pytest.raises(FileImportError):
        read_file(path)


def test_csv_export_neutralizes_formula_strings(tmp_path):
    from statstudio.core.table import DataTable

    table = DataTable(
        pl.DataFrame(
            {
                "value": [
                    "=1+1",
                    " =CMD()",
                    "\x00=CMD()",
                    "+cmd|' /C calc'!A0",
                    "-2",
                    "+15551234",
                    "@user",
                    "safe",
                ]
            }
        ),
        "T",
    )
    path = tmp_path / "formulas.csv"
    export_table(table, path)
    text = path.read_text(encoding="utf-8")
    assert "'=1+1" in text
    assert "' =CMD()" in text
    assert "'\x00=CMD()" in text
    assert "'+cmd|' /C calc'!A0" in text
    assert "'-2" not in text
    assert "'+15551234" not in text
    assert "'@user" not in text
    assert "safe" in text


def test_read_file_rejects_oversized_file(tmp_path, monkeypatch):
    import statstudio.io.file_import as file_import

    path = tmp_path / "large.csv"
    path.write_text("x\n1\n", encoding="utf-8")
    monkeypatch.setattr(file_import, "MAX_IMPORT_BYTES", 1)
    with pytest.raises(file_import.FileImportError, match="too large"):
        read_file(path)


def test_clipboard_rejects_oversized_text(monkeypatch):
    import statstudio.io.file_import as file_import

    monkeypatch.setattr(file_import, "MAX_CLIPBOARD_CHARS", 1)
    with pytest.raises(file_import.FileImportError, match="too large"):
        parse_clipboard_frame("a,b\n1,2\n", None, True)


def test_read_file_detects_utf16_bom(tmp_path):
    path = tmp_path / "utf16.csv"
    path.write_bytes("name,value\n\u00e9,1\n".encode("utf-16"))
    table = read_file(path)
    assert table.data["name"].tolist() == ["\u00e9"]


def test_read_file_uses_cp1252_fallback_with_warning(tmp_path):
    path = tmp_path / "cp1252.csv"
    path.write_bytes(b"name,value\n\xe9,1\n")
    with pytest.warns(RuntimeWarning, match="cp1252"):
        table = read_file(path)
    assert table.data["name"].tolist() == ["\u00e9"]


def _write_late_type_csv(path, last_value):
    lines = ["value"] + [str(index) for index in range(10_000)] + [last_value]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_csv_late_decimal_uses_full_schema_inference(tmp_path):
    from statstudio.core import dtypes

    path = _write_late_type_csv(tmp_path / "late.csv", "1.5")
    table = read_file(path)
    assert dtypes.is_float(table.data["value"].dtype)
    assert table.data["value"].to_list()[-1] == 1.5


def test_csv_late_missing_token_uses_full_schema_inference(tmp_path):
    from statstudio.core import dtypes

    path = _write_late_type_csv(tmp_path / "late_missing.csv", "NA")
    table = read_file(path)
    assert dtypes.is_string(table.data["value"].dtype)
    assert table.data["value"].to_list()[-1] == "NA"


def test_lazy_csv_late_type_change_uses_full_schema_inference(tmp_path, monkeypatch):
    import statstudio.io.file_import as file_import
    from statstudio.core import dtypes

    monkeypatch.setattr(file_import, "LAZY_IMPORT_BYTES", 0)
    path = _write_late_type_csv(tmp_path / "late_lazy.csv", "1.5")
    table = read_file(path)
    assert table._lazy is not None
    assert dtypes.is_float(table.data["value"].dtype)
    assert table.data["value"].to_list()[-1] == 1.5


def test_clipboard_late_type_change_uses_full_schema_inference():
    from statstudio.core import dtypes

    text = "\n".join(["value"] + [str(index) for index in range(10_000)] + ["NA"])
    frame = parse_clipboard_frame(text)
    assert dtypes.is_string(frame["value"].dtype)


def test_read_file_handles_windows_bom_and_crlf(tmp_path):
    path = tmp_path / "windows.csv"
    path.write_bytes("\ufeffa,b\r\n1,x\r\n2,y\r\n".encode("utf-8"))
    table = read_file(path)
    assert table.columns == ["a", "b"]
    assert table.data["a"].to_list() == [1, 2]
    assert table.data["b"].to_list() == ["x", "y"]


def test_read_clipboard_wraps_errors(monkeypatch):
    import statstudio.io.file_import as file_import

    def boom():
        raise RuntimeError("no clipboard")

    monkeypatch.setattr(file_import, "_clipboard_text", boom)
    with pytest.raises(file_import.FileImportError, match="clipboard"):
        file_import.read_clipboard()


def test_large_files_load_lazily(tmp_path, monkeypatch):
    import statstudio.io.file_import as file_import

    monkeypatch.setattr(file_import, "LAZY_IMPORT_BYTES", 0)
    csv_path = tmp_path / "large.csv"
    csv_path.write_text("a,b\n1,x\n2,y\n3,z\n")
    parquet_path = tmp_path / "large.parquet"
    pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).write_parquet(parquet_path)

    for path in (csv_path, parquet_path):
        table = file_import.read_file(path)
        assert table._lazy is not None
        assert table.shape == (3, 2)
        assert table.data["a"].to_list() == [1, 2, 3]
        assert table._lazy is None


def test_downcast_setting_shrinks_imported_columns(tmp_path, monkeypatch):
    monkeypatch.setenv("STATSTUDIO_DOWNCAST", "1")
    path = tmp_path / "values.parquet"
    pl.DataFrame({"i": [1, 2, 3], "f": [1.5, 2.5, 3.5]}).write_parquet(path)
    table = read_file(path)
    schema = table.data.schema
    assert schema["i"] == pl.Int32
    assert schema["f"] == pl.Float32


def test_downcast_setting_keeps_wide_integers(tmp_path, monkeypatch):
    monkeypatch.setenv("STATSTUDIO_DOWNCAST", "1")
    path = tmp_path / "wide.parquet"
    pl.DataFrame({"i": [1, 3_000_000_000]}).write_parquet(path)
    table = read_file(path)
    assert table.data.schema["i"] == pl.Int64
