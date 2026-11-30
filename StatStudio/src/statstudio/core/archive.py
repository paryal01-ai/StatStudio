from __future__ import annotations

import zipfile

MAX_ARCHIVE_MEMBERS = 10_000
MAX_ARCHIVE_BYTES = 4 * 1024 * 1024 * 1024
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_COMPRESSION_RATIO = 1_000
MIN_RATIO_CHECK_BYTES = 16 * 1024 * 1024


def validate_archive(archive: zipfile.ZipFile, error_type: type[Exception] = ValueError) -> None:
    infos = archive.infolist()
    if len(infos) > MAX_ARCHIVE_MEMBERS:
        raise error_type("The archive contains too many members.")
    total = 0
    for info in infos:
        if info.file_size > MAX_ARCHIVE_BYTES:
            raise error_type(f"Archive member {info.filename!r} is too large.")
        if (
            info.file_size >= MIN_RATIO_CHECK_BYTES
            and info.compress_size > 0
            and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO
        ):
            raise error_type(f"Archive member {info.filename!r} has an unsafe compression ratio.")
        total += info.file_size
        if total > MAX_ARCHIVE_BYTES:
            raise error_type("The archive expands to more data than StatStudio can safely load.")
    for name in ("project.json", "table.json"):
        try:
            info = archive.getinfo(name)
        except KeyError:
            continue
        if info.file_size > MAX_JSON_BYTES:
            raise error_type(f"{name} is too large.")
