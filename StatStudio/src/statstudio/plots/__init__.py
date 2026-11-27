from __future__ import annotations

import importlib


def __getattr__(name: str):
    if name in {"PLOT_DEFINITIONS", "build_figure", "save_figure"}:
        registry = importlib.import_module(f"{__name__}.registry")
        value = getattr(registry, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({"PLOT_DEFINITIONS", "build_figure", "save_figure", *globals()})


__all__ = ["PLOT_DEFINITIONS", "build_figure", "save_figure"]
