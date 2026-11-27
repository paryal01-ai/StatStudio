from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QWidget

from statstudio.ui.jobs import FunctionJob


def run_with_progress(
    parent: QWidget | None,
    title: str,
    function: Callable[[Callable[[], bool]], Any],
) -> tuple[bool, Any, str]:
    """Compatibility helper for CLI/tests; GUI actions should use jobs.start_job."""
    from PySide6.QtWidgets import QProgressDialog

    job = FunctionJob(lambda token, _progress: function(token.is_cancelled))
    progress = QProgressDialog(title, "Cancel", 0, 0, parent)
    progress.setWindowTitle(title)
    progress.setMinimumDuration(0)
    progress.setAutoClose(False)
    progress.setAutoReset(False)
    state: dict[str, Any] = {"result": None, "error": "", "cancelled": False}
    loop = QEventLoop()

    def completed(result) -> None:
        state["result"] = result
        loop.quit()

    def failed(message: str, _details: str) -> None:
        state["error"] = message
        loop.quit()

    def cancelled() -> None:
        state["cancelled"] = True
        loop.quit()

    job.result_ready.connect(completed)
    job.failed.connect(failed)
    job.cancelled.connect(cancelled)
    progress.canceled.connect(job.cancel)
    job.start()
    progress.show()
    loop.exec()
    progress.close()
    if state["error"]:
        return False, None, str(state["error"])
    if state["cancelled"]:
        return False, None, ""
    return True, state["result"], ""
