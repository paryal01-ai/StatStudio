from __future__ import annotations

import shutil
from pathlib import Path

LIBRARIES = (
    "libEGL.so.1",
    "libGL.so.1",
    "libGLX.so.0",
    "libGLdispatch.so.0",
)
LIBRARY_DIRS = (
    Path("/usr/lib/x86_64-linux-gnu"),
    Path("/lib/x86_64-linux-gnu"),
    Path("/usr/lib64"),
    Path("/lib64"),
    Path("/usr/lib"),
    Path("/lib"),
)
FONTS = (
    "DejaVuSans.ttf",
    "DejaVuSans-Bold.ttf",
)
FONT_DIRS = (
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/dejavu"),
    Path("/usr/share/fonts"),
)


def _find(name: str, directories: tuple[Path, ...]) -> Path:
    for directory in directories:
        candidate = directory / name
        if candidate.is_file():
            return candidate.resolve()
    searched = ", ".join(str(directory) for directory in directories)
    raise FileNotFoundError(f"Could not find {name}; searched {searched}")


def stage_runtime(staging: Path) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    lib_dir = staging / "lib"
    font_dir = staging / "fonts"
    lib_dir.mkdir(parents=True, exist_ok=True)
    font_dir.mkdir(parents=True, exist_ok=True)

    binaries = []
    for name in LIBRARIES:
        destination = lib_dir / name
        shutil.copy2(_find(name, LIBRARY_DIRS), destination)
        binaries.append((str(destination), "."))

    datas = []
    for name in FONTS:
        destination = font_dir / name
        shutil.copy2(_find(name, FONT_DIRS), destination)
        datas.append((str(destination), "fonts"))

    return binaries, datas
