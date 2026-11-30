from __future__ import annotations

import zipfile

import pandas as pd

from statstudio.io.docx import write_docx


def test_write_docx(tmp_path):
    path = write_docx(
        tmp_path / "report.docx",
        "Test Report",
        [
            ("heading", "Section"),
            ("paragraph", "Some text about the analysis."),
            ("table", pd.DataFrame({"A": [1, 2], "B": ["x", "y"]})),
        ],
        author="Analyst",
        subtitle="Subtitle",
    )
    assert path.exists()
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        assert "word/document.xml" in names
        assert "[Content_Types].xml" in names
        document = archive.read("word/document.xml").decode("utf-8")
        assert "Test Report" in document
        assert "Section" in document


def test_write_docx_strips_illegal_xml_control_characters(tmp_path):
    from xml.etree import ElementTree

    path = write_docx(
        tmp_path / "control.docx",
        "Title\x00\x08\x0b",
        [("paragraph", "bad\x01text"), ("table", pd.DataFrame({"A": ["x\x02y"]}))],
    )
    with zipfile.ZipFile(path) as archive:
        document = archive.read("word/document.xml")
    ElementTree.fromstring(document)
    text = document.decode("utf-8")
    assert "Title" in text
    assert "badtext" in text
    assert "xy" in text
    assert "\x00" not in text
