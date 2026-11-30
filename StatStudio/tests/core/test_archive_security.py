from __future__ import annotations

import json
import zipfile

import pytest

from statstudio.core import archive
from statstudio.core.project import Project, ProjectFileError
from statstudio.io.table_io import TableFileError, load_table


def test_project_load_rejects_table_without_data_payload(tmp_path):
    path = tmp_path / "broken.sst"
    with zipfile.ZipFile(path, "w") as handle:
        handle.writestr(
            "project.json",
            json.dumps(
                {
                    "format": "statstudio-project",
                    "version": 2,
                    "name": "Broken",
                    "tables": [{"name": "T"}],
                }
            ),
        )
    with pytest.raises(ProjectFileError, match="without a data payload"):
        Project.load(path)


def test_project_load_wraps_corrupt_parquet(tmp_path):
    path = tmp_path / "corrupt.sst"
    with zipfile.ZipFile(path, "w") as handle:
        handle.writestr(
            "project.json",
            json.dumps(
                {
                    "format": "statstudio-project",
                    "version": 2,
                    "name": "Corrupt",
                    "tables": [{"name": "T", "data_file": "data/table_0.parquet"}],
                }
            ),
        )
        handle.writestr("data/table_0.parquet", b"not parquet")
    with pytest.raises(ProjectFileError, match="Could not read table data"):
        Project.load(path)


def test_project_load_rejects_invalid_collection_types(tmp_path):
    path = tmp_path / "bad.sst"
    with zipfile.ZipFile(path, "w") as handle:
        handle.writestr(
            "project.json",
            json.dumps({"format": "statstudio-project", "version": 2, "tables": {}}),
        )
    with pytest.raises(ProjectFileError, match="invalid structure"):
        Project.load(path)


def test_archive_member_limit(tmp_path, monkeypatch):
    path = tmp_path / "many.zip"
    with zipfile.ZipFile(path, "w") as handle:
        for index in range(4):
            handle.writestr(f"f{index}", b"")
    monkeypatch.setattr(archive, "MAX_ARCHIVE_MEMBERS", 2)
    with zipfile.ZipFile(path) as handle:
        with pytest.raises(ValueError, match="too many members"):
            archive.validate_archive(handle)


def test_table_load_wraps_corrupt_parquet(tmp_path):
    path = tmp_path / "bad.stbl"
    with zipfile.ZipFile(path, "w") as handle:
        handle.writestr(
            "table.json",
            json.dumps(
                {
                    "format": "statstudio-table",
                    "version": 1,
                    "table": {"name": "T", "data_file": "data/table.parquet"},
                }
            ),
        )
        handle.writestr("data/table.parquet", b"not parquet")
    with pytest.raises(TableFileError, match="Could not read table data"):
        load_table(path)


def test_project_load_rejects_non_string_data_file(tmp_path):
    path = tmp_path / "bad-name.sst"
    with zipfile.ZipFile(path, "w") as handle:
        handle.writestr(
            "project.json",
            json.dumps(
                {
                    "format": "statstudio-project",
                    "version": 2,
                    "name": "Bad",
                    "tables": [{"name": "T", "data_file": 123}],
                }
            ),
        )
    with pytest.raises(ProjectFileError, match="invalid payload name"):
        Project.load(path)


def test_archive_rejects_extreme_compression_ratio(tmp_path):
    path = tmp_path / "bomb.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        handle.writestr("data.bin", b"\0" * (archive.MIN_RATIO_CHECK_BYTES + 1024))
    with zipfile.ZipFile(path) as handle:
        with pytest.raises(ValueError, match="compression ratio"):
            archive.validate_archive(handle)
