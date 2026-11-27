from __future__ import annotations

import json
import zipfile

import pytest

from statstudio.core.project import Project, ProjectFileError, ReportRecord
from statstudio.core.table import DataTable


def test_project_roundtrip(tmp_path, sample_frame):
    project = Project(name="Demo")
    project.add_table(DataTable(sample_frame, "Sample"))
    project.add_report(ReportRecord(title="Report", html="<html>hello</html>", kind="test", source_table="Sample"))
    path = project.save(tmp_path / "demo.sst")
    loaded = Project.load(path)
    assert loaded.name == "Demo"
    assert len(loaded.tables) == 1
    assert loaded.tables[0].data.shape == sample_frame.shape
    assert loaded.reports[0].title == "Report"


def test_project_names_are_unique(sample_frame):
    project = Project()
    first = project.add_table(DataTable(sample_frame, "Sample"))
    second = project.add_table(DataTable(sample_frame, "Sample"))
    assert first.name == "Sample"
    assert second.name == "Sample 2"


def test_project_load_rejects_unknown_format_and_future_version(tmp_path):
    bad_format = tmp_path / "bad-format.sst"
    with zipfile.ZipFile(bad_format, "w") as archive:
        archive.writestr("project.json", json.dumps({"format": "other", "version": 2}))
    with pytest.raises(ProjectFileError):
        Project.load(bad_format)

    future = tmp_path / "future.sst"
    with zipfile.ZipFile(future, "w") as archive:
        archive.writestr("project.json", json.dumps({"format": "statstudio-project", "version": 999}))
    with pytest.raises(ProjectFileError):
        Project.load(future)


def test_project_load_migrates_version_one(tmp_path):
    path = tmp_path / "legacy.sst"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "project.json",
            json.dumps({"format": "statstudio-project", "version": 1, "name": "Legacy"}),
        )
    loaded = Project.load(path)
    assert loaded.name == "Legacy"
    assert loaded.tables == []
    assert loaded.journal == []


def test_project_save_keeps_existing_file_when_replace_fails(tmp_path, sample_frame, monkeypatch):
    project = Project(name="Atomic")
    project.add_table(DataTable(sample_frame, "Sample"))
    path = project.save(tmp_path / "atomic.sst")
    original = path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr("statstudio.core.project.os.replace", fail_replace)
    project.name = "Changed"
    with pytest.raises(OSError):
        project.save(path)
    assert path.read_bytes() == original
    assert list(tmp_path.glob(".*.zip.tmp")) == []
