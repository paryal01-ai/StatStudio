from __future__ import annotations

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
)

from statstudio.core.parallel import (
    DEFAULT_MAX_WORKERS,
    SETTINGS_APPLICATION,
    SETTINGS_KEY,
    SETTINGS_ORGANIZATION,
    available_cores,
)
from statstudio.core.performance import DOWNCAST_KEY


class PerformanceDialog(QDialog):
    """Configure the number of CPU cores available for heavy calculations."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Performance")
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Choose how many CPU cores StatStudio may use for heavy calculations. "
            "Polars parallelises internally; this setting caps the workers used by "
            "scikit-learn cross-validation, learning curves, and forest models."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color:#5a6270;")
        layout.addWidget(intro)

        form = QFormLayout()
        self._cores = QComboBox(self)
        total = available_cores()
        auto = min(total, DEFAULT_MAX_WORKERS)
        self._cores.addItem(f"Auto ({auto} of {total})", "auto")
        for count in range(1, total + 1):
            label = f"{count} core" if count == 1 else f"{count} cores"
            self._cores.addItem(label, str(count))
        form.addRow("CPU cores:", self._cores)
        self._downcast = QCheckBox(
            "Reduce memory on import by downcasting numeric columns "
            "(Int64 to Int32, Float64 to Float32)",
            self,
        )
        self._downcast.setToolTip(
            "Applied when files are imported. Float32 has less precision; leave "
            "disabled when exact numeric results are required."
        )
        form.addRow("Memory:", self._downcast)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.setMinimumWidth(420)
        self._load()

    def _load(self) -> None:
        settings = QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION)
        value = settings.value(SETTINGS_KEY, "auto")
        index = self._cores.findData(str(value))
        self._cores.setCurrentIndex(max(0, index))
        downcast = settings.value(DOWNCAST_KEY, False)
        if isinstance(downcast, str):
            downcast = downcast.strip().lower() in {"1", "true", "yes", "on"}
        self._downcast.setChecked(bool(downcast))

    def accept(self) -> None:
        settings = QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION)
        settings.setValue(SETTINGS_KEY, self._cores.currentData())
        settings.setValue(DOWNCAST_KEY, self._downcast.isChecked())
        super().accept()
