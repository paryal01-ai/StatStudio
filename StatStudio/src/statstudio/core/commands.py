from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class Command:
    label: str
    undo: Callable[[], None]
    redo: Callable[[], None]


class CommandStack:
    def __init__(self, limit: int = 100) -> None:
        self.limit = limit
        self._undo: list[Command] = []
        self._redo: list[Command] = []

    def _trim(self, stack: list[Command]) -> None:
        while len(stack) > self.limit:
            stack.pop(0)

    def push(self, command: Command) -> None:
        self._undo.append(command)
        self._trim(self._undo)
        self._redo.clear()

    def record(self, label: str, before: Callable[[], None], after: Callable[[], None]) -> None:
        self.push(Command(label=label, undo=before, redo=after))

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo_label(self) -> str | None:
        return self._undo[-1].label if self._undo else None

    def redo_label(self) -> str | None:
        return self._redo[-1].label if self._redo else None

    def undo(self) -> str | None:
        if not self._undo:
            return None
        command = self._undo.pop()
        try:
            command.undo()
        except Exception:
            self._undo.append(command)
            raise
        self._redo.append(command)
        self._trim(self._redo)
        return command.label

    def redo(self) -> str | None:
        if not self._redo:
            return None
        command = self._redo.pop()
        try:
            command.redo()
        except Exception:
            self._redo.append(command)
            raise
        self._undo.append(command)
        self._trim(self._undo)
        return command.label

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()
