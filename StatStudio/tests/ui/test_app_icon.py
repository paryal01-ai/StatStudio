from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from statstudio.app import ICON_PATH, application_icon


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_application_icon_loads(app):
    assert ICON_PATH.is_file()
    assert ICON_PATH.with_suffix(".ico").is_file()

    icon = application_icon()

    assert not icon.isNull()
    assert icon.availableSizes()
    assert not icon.pixmap(32, 32).isNull()
    assert not icon.pixmap(256, 256).isNull()
