from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape


def _configure_fontconfig() -> None:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    fonts = base / "fonts"
    if not fonts.is_dir():
        return

    cache_root = os.environ.get("XDG_CACHE_HOME")
    if cache_root:
        cache = Path(cache_root) / "statstudio" / "fontconfig"
    else:
        user = getattr(os, "getuid", lambda: "user")()
        cache = Path(tempfile.gettempdir()) / f"statstudio-{user}" / "fontconfig"

    try:
        cache.mkdir(parents=True, exist_ok=True)
        config = cache / "fonts.conf"
        config.write_text(
            '<?xml version="1.0"?>\n'
            "<fontconfig>\n"
            f"  <dir>{escape(str(fonts))}</dir>\n"
            f"  <cachedir>{escape(str(cache))}</cachedir>\n"
            "</fontconfig>\n",
            encoding="utf-8",
        )
    except OSError:
        return

    os.environ.setdefault("FONTCONFIG_FILE", str(config))
    os.environ.setdefault("FONTCONFIG_PATH", str(cache))


_configure_fontconfig()

from statstudio.app import main  # noqa: E402

main()
