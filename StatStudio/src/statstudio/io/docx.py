from __future__ import annotations

import io
import os
import re
import struct
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from xml.sax.saxutils import escape

import numpy as np
import polars as pl

from statstudio.core import dtypes

_ILLEGAL_XML_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _xml_text(value: Any) -> str:
    return escape(_ILLEGAL_XML_CHARS.sub("", str(value)))


def _cell_text(value: Any) -> str:
    if isinstance(value, (list, tuple, np.ndarray, set)):
        return str(list(value))
    if value is None or dtypes.is_missing(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value)

_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Default Extension="png" ContentType="image/png"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

_ROOT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

_DOC_HEADER = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
<w:body>"""

_DOC_FOOTER = """<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134"/></w:sectPr></w:body></w:document>"""


def _paragraph(text: str, bold: bool = False, size: int | None = None) -> str:
    run_props = ""
    if bold or size:
        pieces = []
        if bold:
            pieces.append("<w:b/>")
        if size:
            pieces.append(f'<w:sz w:val="{size}"/>')
        run_props = f"<w:rPr>{''.join(pieces)}</w:rPr>"
    return f"<w:p><w:r>{run_props}<w:t xml:space=\"preserve\">{_xml_text(text)}</w:t></w:r></w:p>"


def _table(frame: pl.DataFrame, max_rows: int = 500) -> str:
    if frame is None or frame.height == 0:
        return _paragraph("(no rows)")
    display = frame.head(max_rows)
    truncated = frame.height > max_rows
    border = '<w:tblBorders><w:top w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/><w:left w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/><w:bottom w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/><w:right w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/><w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/><w:insideV w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/></w:tblBorders>'
    rows = []
    header = "".join(f"<w:tc><w:p><w:r><w:rPr><w:b/></w:rPr><w:t xml:space='preserve'>{_xml_text(c)}</w:t></w:r></w:p></w:tc>" for c in display.columns)
    rows.append(f"<w:tr>{header}</w:tr>")
    for row in display.iter_rows():
        cells = []
        for value in row:
            text = _cell_text(value)
            cells.append(f"<w:tc><w:p><w:r><w:t xml:space=\"preserve\">{_xml_text(text)}</w:t></w:r></w:p></w:tc>")
        rows.append(f"<w:tr>{''.join(cells)}</w:tr>")
    table_xml = f"<w:tbl><w:tblPr>{border}</w:tblPr>{''.join(rows)}</w:tbl>"
    if truncated:
        table_xml += _paragraph(f"Showing the first {max_rows} of {frame.height} rows; the on-screen report shows the same limit.")
    return table_xml


def _image_paragraph(rel_id: str, width_emu: int, height_emu: int, index: int) -> str:
    return (
        '<w:p><w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{width_emu}" cy="{height_emu}"/>'
        f'<wp:docPr id="{index}" name="Picture {index}"/>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic><pic:nvPicPr>'
        f'<pic:cNvPr id="{index}" name="image{index}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width_emu}" cy="{height_emu}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
        '</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
    )


_PNG_DPI = 130
_EMU_PER_INCH = 914400


def _png_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    return 0, 0


def _image_size(data: bytes) -> tuple[int, int]:
    pixels_x, pixels_y = _png_dimensions(data)
    if not pixels_x or not pixels_y:
        return 0, 0
    return int(pixels_x * _EMU_PER_INCH / _PNG_DPI), int(pixels_y * _EMU_PER_INCH / _PNG_DPI)


def _figures_to_png(figures: Iterable[Any]) -> list[tuple[bytes, int, int]]:
    images = []
    for figure in figures:
        try:
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png", dpi=_PNG_DPI, bbox_inches="tight")
            data = buffer.getvalue()
            width, height = _image_size(data)
            images.append((data, width, height))
        except Exception:
            images.append((b"", 0, 0))
    return images


def write_docx(
    path: str | Path,
    title: str,
    blocks: list[tuple[str, Any]],
    figures: Iterable[Any] = (),
    author: str = "",
    subtitle: str = "",
) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".docx":
        path = path.with_suffix(".docx")
    images = _figures_to_png(figures)
    body: list[str] = []
    body.append(_paragraph(title, bold=True, size=36))
    if subtitle:
        body.append(_paragraph(subtitle, size=24))
    if author:
        body.append(_paragraph(f"Author: {author}"))
    body.append(_paragraph(f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}"))
    image_index = 0
    image_rels = []
    for kind, payload in blocks:
        if kind == "heading":
            body.append(_paragraph(payload, bold=True, size=28))
        elif kind == "paragraph":
            body.append(_paragraph(payload))
        elif kind == "table":
            body.append(_table(payload))
            body.append(_paragraph(""))
        elif kind in {"image", "image_data"}:
            if kind == "image":
                data, width, height = images[image_index] if image_index < len(images) else (b"", 0, 0)
            else:
                data = payload
                width, height = _image_size(data)
            if data and width and height:
                rel_id = f"rId{10 + image_index}"
                max_width = 5486400
                if width > max_width:
                    height = int(height * max_width / width)
                    width = max_width
                body.append(_image_paragraph(rel_id, width, height, image_index + 1))
                image_rels.append((rel_id, f"media/image{image_index + 1}.png", data))
            else:
                body.append(_paragraph("[Plot unavailable]"))
            image_index += 1
    # Any remaining figures are appended at the end.
    while image_index < len(images):
        data, width, height = images[image_index]
        if not data or not width or not height:
            image_index += 1
            continue
        rel_id = f"rId{10 + image_index}"
        max_width = 5486400
        if width > max_width:
            height = int(height * max_width / width)
            width = max_width
        body.append(_image_paragraph(rel_id, width, height, image_index + 1))
        image_rels.append((rel_id, f"media/image{image_index + 1}.png", data))
        image_index += 1
    document = _DOC_HEADER + "".join(body) + _DOC_FOOTER
    rels = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>', '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">']
    for rel_id, target, _ in image_rels:
        rels.append(f'<Relationship Id="{rel_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>')
    rels.append("</Relationships>")
    try:
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".docx", dir=path.parent)
        os.close(fd)
    except OSError as exc:
        raise ValueError(f"Could not create the report file: {exc}") from exc
    temp_path = Path(temp_name)
    try:
        with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", _CONTENT_TYPES)
            archive.writestr("_rels/.rels", _ROOT_RELS)
            archive.writestr("word/document.xml", document)
            archive.writestr("word/_rels/document.xml.rels", "".join(rels))
            for _, target, data in image_rels:
                archive.writestr(f"word/{target}", data)
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
    return path
