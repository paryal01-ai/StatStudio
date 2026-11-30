from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_project_metadata_declares_author_and_gpl_license():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]
    assert project["authors"] == [{"name": "P Aryal"}]
    assert project["license"] == "GPL-3.0-or-later"
    assert project["license-files"] == ["LICENSE"]
    assert metadata["build-system"]["requires"] == ["setuptools>=77"]


def test_docs_do_not_claim_removed_or_unverified_entry_points():
    examples_readme = (ROOT / "examples" / "README.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    help_text = (ROOT / "src" / "statstudio" / "resources" / "help_topics.json").read_text(encoding="utf-8")
    assert "Help > Examples" not in examples_readme
    assert "cross-checked against\n  `lifelines`" not in readme
    assert "The generator requires validation/parity/data/titanic.csv" not in help_text


def test_gpl_license_text_is_present():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "GNU GENERAL PUBLIC LICENSE" in license_text
    assert "Version 3, 29 June 2007" in license_text
    assert "END OF TERMS AND CONDITIONS" in license_text


def test_repository_root_pyproject_supports_direct_git_install():
    root_metadata = tomllib.loads((ROOT.parent / "pyproject.toml").read_text(encoding="utf-8"))
    project = root_metadata["project"]
    assert project["name"] == "statstudio"
    assert root_metadata["tool"]["setuptools"]["package-dir"][""] == "StatStudio/src"
    assert root_metadata["tool"]["setuptools"]["packages"]["find"]["where"] == ["StatStudio/src"]
