from __future__ import annotations

import threading
import time
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import QProgressDialog, QWidget
from shiboken6 import isValid

_ACTIVE_JOBS: set[FunctionJob] = set()

ProgressCallback = Callable[[int, int, str], None]
JobFunction = Callable[["JobToken", ProgressCallback], Any]


def active_job_count() -> int:
    """Return the number of background jobs that have not finished releasing yet."""
    return len(_ACTIVE_JOBS)


def track_job(job: FunctionJob) -> None:
    _ACTIVE_JOBS.add(job)


def release_job(job: FunctionJob) -> None:
    _ACTIVE_JOBS.discard(job)




def cancel_active_jobs(timeout_ms: int = 5000) -> list[FunctionJob]:
    """Cancel active jobs and wait briefly so Qt does not tear down running threads."""
    jobs = list(_ACTIVE_JOBS)
    for job in jobs:
        job.cancel()
    deadline = time.monotonic() + max(0, timeout_ms) / 1000.0
    for job in jobs:
        remaining = max(0, int((deadline - time.monotonic()) * 1000))
        if remaining == 0:
            break
        job.wait(remaining)
    return [job for job in jobs if job.isRunning()]


class JobCancelled(Exception):
    pass


class JobToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self.is_cancelled():
            raise JobCancelled()


class FunctionJob(QThread):
    progress = Signal(int, int, str)
    result_ready = Signal(object)
    failed = Signal(str, str)
    cancelled = Signal()

    def __init__(self, function: JobFunction, parent=None) -> None:
        super().__init__(parent)
        self.function = function
        self.token = JobToken()
        self._last_report = 0.0

    def cancel(self) -> None:
        self.token.cancel()
        self.requestInterruption()

    def _report(self, done: int, total: int, message: str = "") -> None:
        now = time.monotonic()
        if now - self._last_report < 0.05 and done not in {0, total}:
            return
        self._last_report = now
        self.progress.emit(int(done), int(total), str(message))

    def run(self) -> None:
        try:
            self.token.check()
            result = self.function(self.token, self._report)
        except JobCancelled:
            self.cancelled.emit()
            return
        except Exception as exc:
            self.failed.emit(str(exc), traceback.format_exc())
            return
        if self.token.is_cancelled() or self.isInterruptionRequested():
            self.cancelled.emit()
            return
        self.result_ready.emit(result)


class JobHandle:
    def __init__(self, parent: QWidget | None, job: FunctionJob, progress: QProgressDialog) -> None:
        self.parent = parent
        self.job = job
        self.progress = progress
        self.cancelled = False
        self._finished = False

    def cancel(self) -> None:
        self.cancelled = True
        self.job.cancel()
        self.progress.setLabelText("Finishing the current calculation...")
        self.progress.setCancelButton(None)

    def close_progress(self) -> None:
        if self._finished:
            return
        self._finished = True
        if isValid(self.progress):
            self.progress.close()


def start_job(
    parent: QWidget | None,
    title: str,
    function: JobFunction,
    *,
    on_result: Callable[[Any], None],
    on_error: Callable[[str, str], None] | None = None,
    on_cancelled: Callable[[], None] | None = None,
    determinate: bool = False,
) -> JobHandle:
    job = FunctionJob(function)
    _ACTIVE_JOBS.add(job)
    progress = QProgressDialog(title, "Cancel", 0, 0 if not determinate else 100, parent)
    progress.setWindowTitle(title)
    progress.setWindowModality(Qt.WindowModality.WindowModal)
    progress.setMinimumDuration(0)
    progress.setAutoClose(False)
    progress.setAutoReset(False)
    handle = JobHandle(parent, job, progress)

    def parent_alive() -> bool:
        return parent is None or isValid(parent)

    def result_ready(result: Any) -> None:
        if handle.cancelled or not parent_alive():
            handle.close_progress()
            if handle.cancelled and parent_alive() and on_cancelled is not None:
                on_cancelled()
            return
        handle.close_progress()
        on_result(result)

    def failed(message: str, details: str) -> None:
        if handle.cancelled or not parent_alive():
            handle.close_progress()
            if handle.cancelled and parent_alive() and on_cancelled is not None:
                on_cancelled()
            return
        handle.close_progress()
        if on_error is not None:
            on_error(message, details)
        elif parent is not None:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.critical(parent, title, f"{message}\n\n{details}".strip())

    def cancelled() -> None:
        handle.close_progress()
        if parent_alive() and on_cancelled is not None:
            on_cancelled()

    def update_progress(done: int, total: int, message: str) -> None:
        if not isValid(progress):
            return
        if total > 0:
            progress.setRange(0, total)
            progress.setValue(min(done, total))
        else:
            progress.setRange(0, 0)
        if message:
            progress.setLabelText(message)

    job.progress.connect(update_progress)
    job.result_ready.connect(result_ready)
    job.failed.connect(failed)
    job.cancelled.connect(cancelled)

    def release() -> None:
        _ACTIVE_JOBS.discard(job)
        job.deleteLater()

    job.finished.connect(release)
    progress.canceled.connect(handle.cancel)
    job.start()
    progress.show()
    return handle
