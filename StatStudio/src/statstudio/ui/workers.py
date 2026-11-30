from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QWidget

from statstudio.ui.jobs import FunctionJob, release_job, track_job


def run_with_progress(
    parent: QWidget | None,
    title: str,
    function: Callable[[Callable[[], bool]], Any],
) -> tuple[bool, Any, str]:
    """Compatibility helper for CLI/tests; GUI actions should use jobs.start_job."""
    from PySide6.QtWidgets import QProgressDialog

    job = FunctionJob(lambda token, _progress: function(token.is_cancelled))
    track_job(job)
    progress = QProgressDialog(title, "Cancel", 0, 0, parent)
    progress.setWindowTitle(title)
    progress.setMinimumDuration(0)
    progress.setAutoClose(False)
    progress.setAutoReset(False)
    state: dict[str, Any] = {"result": None, "error": "", "cancelled": False, "finished": False}
    loop = QEventLoop()

    def completed(result) -> None:
        state["result"] = result
        state["finished"] = True
        loop.quit()

    def failed(message: str, _details: str) -> None:
        state["error"] = message
        state["finished"] = True
        loop.quit()

    def cancelled() -> None:
        state["cancelled"] = True
        state["finished"] = True
        loop.quit()

    def cleanup() -> None:
        release_job(job)
        job.deleteLater()

    def cancel_clicked() -> None:
        if state["finished"]:
            return
        state["cancelled"] = True
        job.cancel()
        loop.quit()

    job.result_ready.connect(completed)
    job.failed.connect(failed)
    job.cancelled.connect(cancelled)
    job.finished.connect(cleanup)
    progress.canceled.connect(cancel_clicked)
    job.start()
    progress.show()
    loop.exec()
    progress.close()
    if job.isRunning():
        job.cancel()
        job.wait(1000)
    if state["error"]:
        return False, None, str(state["error"])
    if state["cancelled"]:
        return False, None, ""
    return True, state["result"], ""
