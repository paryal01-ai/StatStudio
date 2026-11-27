from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings

from statstudio.ui.theme import SETTINGS_APPLICATION, SETTINGS_ORGANIZATION

RECENT_PROJECTS_KEY = "recent/projects"
RECENT_COMMANDS_KEY = "recent/commands"
FAVORITE_COMMANDS_KEY = "hub/favorites"


def _settings() -> QSettings:
    return QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION)


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    try:
        return [str(item) for item in value if str(item)]
    except TypeError:
        return []


def recent_projects(limit: int = 8) -> list[str]:
    paths = _as_list(_settings().value(RECENT_PROJECTS_KEY, []))
    unique: list[str] = []
    for path in paths:
        if path not in unique:
            unique.append(path)
    return unique[:limit]


def remember_project(path: str | Path, limit: int = 8) -> None:
    if not path:
        return
    value = str(Path(path).expanduser().resolve())
    paths = [item for item in recent_projects(10000) if item != value]
    paths.insert(0, value)
    _settings().setValue(RECENT_PROJECTS_KEY, paths[:limit])


def forget_project(path: str | Path) -> None:
    value = str(Path(path).expanduser().resolve())
    paths = [item for item in recent_projects(10000) if item != value]
    _settings().setValue(RECENT_PROJECTS_KEY, paths)


def recent_commands(limit: int = 12) -> list[str]:
    values = _as_list(_settings().value(RECENT_COMMANDS_KEY, []))
    unique: list[str] = []
    for value in values:
        if value not in unique:
            unique.append(value)
    return unique[:limit]


def remember_command(command_id: str, limit: int = 12) -> None:
    if not command_id:
        return
    values = [item for item in recent_commands(10000) if item != command_id]
    values.insert(0, command_id)
    _settings().setValue(RECENT_COMMANDS_KEY, values[:limit])


def favorite_commands() -> list[str]:
    return _as_list(_settings().value(FAVORITE_COMMANDS_KEY, []))


def toggle_favorite(command_id: str) -> bool:
    values = favorite_commands()
    if command_id in values:
        values = [item for item in values if item != command_id]
        _settings().setValue(FAVORITE_COMMANDS_KEY, values)
        return False
    values.append(command_id)
    _settings().setValue(FAVORITE_COMMANDS_KEY, values)
    return True
