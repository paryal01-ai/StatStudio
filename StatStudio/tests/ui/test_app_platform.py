from __future__ import annotations

import statstudio.app as app


def _prepare_wayland(monkeypatch, plugin_root, *, wayland: bool, xcb: bool) -> None:
    platforms = plugin_root / "platforms"
    platforms.mkdir()
    if wayland:
        (platforms / "libqwayland-egl.so").touch()
    if xcb:
        (platforms / "libqxcb.so").touch()
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(app.sys, "platform", "linux")
    monkeypatch.setattr(app.QLibraryInfo, "path", staticmethod(lambda _path: str(plugin_root)))


def test_configure_qt_platform_falls_back_to_xcb_without_wayland(monkeypatch, tmp_path):
    _prepare_wayland(monkeypatch, tmp_path, wayland=False, xcb=True)

    app._configure_qt_platform()

    assert app.os.environ["QT_QPA_PLATFORM"] == "xcb"


def test_configure_qt_platform_keeps_wayland_when_plugin_exists(monkeypatch, tmp_path):
    _prepare_wayland(monkeypatch, tmp_path, wayland=True, xcb=True)

    app._configure_qt_platform()

    assert "QT_QPA_PLATFORM" not in app.os.environ


def test_configure_qt_platform_respects_explicit_backend(monkeypatch, tmp_path):
    _prepare_wayland(monkeypatch, tmp_path, wayland=False, xcb=True)
    monkeypatch.setenv("QT_QPA_PLATFORM", "wayland")

    app._configure_qt_platform()

    assert app.os.environ["QT_QPA_PLATFORM"] == "wayland"
