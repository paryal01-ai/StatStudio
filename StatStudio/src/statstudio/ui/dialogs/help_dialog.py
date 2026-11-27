from __future__ import annotations

from PySide6.QtCore import Qt, QUrl
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from statstudio.feature_help import (
    HelpCatalog,
    HelpTopic,
    load_help_catalog,
    render_topic,
    search_topics,
)
from statstudio.ui.dialogs.window import IndependentDialog


class FeatureHelpDialog(IndependentDialog):
    def __init__(
        self,
        catalog: HelpCatalog | None = None,
        parent: QWidget | None = None,
        *,
        topic_id: str | None = None,
    ) -> None:
        super().__init__(parent, window_type=Qt.WindowType.Window)
        self.catalog = catalog or load_help_catalog()
        self.current_topic: HelpTopic | None = None
        self.setWindowTitle("StatStudio Help")
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setMinimumSize(780, 520)
        self.resize(980, 680)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 10)
        layout.setSpacing(8)

        heading = QLabel("Help and feature reference")
        heading.setStyleSheet("font-size:16px; font-weight:600; color:#24364b;")
        layout.addWidget(heading)

        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText("Search features, methods, menu commands, or Python libraries…")
        self.search.textChanged.connect(self._refresh_results)
        self.search.returnPressed.connect(self._select_first)
        filters.addWidget(self.search, 1)
        self.category = QComboBox()
        self.category.addItem("All categories")
        self.category.addItems(self.catalog.category_titles)
        self.category.currentIndexChanged.connect(self._refresh_results)
        filters.addWidget(self.category)
        layout.addLayout(filters)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.results = QListWidget()
        self.results.setMinimumWidth(270)
        self.results.setAlternatingRowColors(False)
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results.currentItemChanged.connect(self._show_current)
        splitter.addWidget(self.results)

        self.content = QTextBrowser()
        self.content.setOpenLinks(False)
        self.content.setOpenExternalLinks(False)
        self.content.anchorClicked.connect(self._anchor_clicked)
        splitter.addWidget(self.content)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 640])
        layout.addWidget(splitter, 1)

        footer = QHBoxLayout()
        self.count_label = QLabel()
        self.count_label.setStyleSheet("color:#657386;")
        footer.addWidget(self.count_label)
        footer.addStretch(1)
        self.quick_button = QPushButton("Quick start")
        self.quick_button.clicked.connect(lambda: self.show_topic("quick-start"))
        footer.addWidget(self.quick_button)
        self.copy_button = QPushButton("Copy automation example")
        self.copy_button.clicked.connect(self._copy_scripting)
        footer.addWidget(self.copy_button)
        self.minimize_button = QPushButton("Minimize")
        self.minimize_button.setToolTip("Minimize Help so you can work in the main window while keeping help open.")
        self.minimize_button.clicked.connect(self.showMinimized)
        footer.addWidget(self.minimize_button)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        layout.addLayout(footer)

        self._refresh_results()
        if topic_id:
            self.show_topic(topic_id)
        self.search.setFocus()

    def _category_title(self) -> str:
        index = self.category.currentIndex()
        return self.category.currentText() if index > 0 else ""

    def _refresh_results(self) -> None:
        previous = self.current_topic.id if self.current_topic else ""
        self.results.clear()
        topics = search_topics(self.catalog, self.search.text(), self._category_title())
        for topic in topics:
            item = QListWidgetItem(topic.title)
            item.setData(Qt.ItemDataRole.UserRole, topic.id)
            item.setToolTip(f"{topic.category}\n{topic.summary}")
            self.results.addItem(item)
        count = len(topics)
        self.count_label.setText(f"{count} topic" + ("" if count == 1 else "s"))
        if not topics:
            self.current_topic = None
            self.content.setHtml(self._empty_html())
            self.copy_button.setEnabled(False)
            return
        if previous:
            for row in range(self.results.count()):
                item = self.results.item(row)
                if item.data(Qt.ItemDataRole.UserRole) == previous:
                    self.results.setCurrentRow(row)
                    break
        if self.current_topic is None or self._current_id() != previous:
            self._select_first()

    def _current_id(self) -> str:
        item = self.results.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item is not None else ""

    def _select_first(self) -> None:
        if self.results.count():
            self.results.setCurrentRow(0)

    def _show_current(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        if current is None:
            self.current_topic = None
            self.content.clear()
            self.copy_button.setEnabled(False)
            return
        topic_id = str(current.data(Qt.ItemDataRole.UserRole))
        topic = self.catalog.topic(topic_id)
        if topic is None:
            return
        self.current_topic = topic
        self.content.setHtml(render_topic(topic, self.catalog))
        self.content.verticalScrollBar().setValue(0)
        self.copy_button.setEnabled(bool(topic.scripting))

    def show_topic(self, topic_id: str) -> bool:
        for row in range(self.results.count()):
            item = self.results.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == topic_id:
                self.results.setCurrentRow(row)
                return True
        topic = self.catalog.topic(topic_id)
        if topic is None:
            return False
        self.search.blockSignals(True)
        self.category.blockSignals(True)
        self.search.clear()
        self.category.setCurrentIndex(0)
        self.search.blockSignals(False)
        self.category.blockSignals(False)
        self._refresh_results()
        for row in range(self.results.count()):
            item = self.results.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == topic_id:
                self.results.setCurrentRow(row)
                return True
        return False

    def _anchor_clicked(self, url: QUrl) -> None:
        target = url.toString()
        if target.startswith("topic:"):
            self.show_topic(target[len("topic:") :])

    def _copy_scripting(self) -> None:
        if self.current_topic is None or not self.current_topic.scripting:
            return
        QApplication.clipboard().setText(self.current_topic.scripting)
        self.count_label.setText("Automation example copied")

    def _empty_html(self) -> str:
        return (
            "<html><body style='font-family:sans-serif;color:#405064;padding:18px;'>"
            "<h2>No matching help topics</h2>"
            "<p>Try a method name such as <b>regression</b>, <b>Cpk</b>, or <b>Box-Cox</b>; "
            "a menu label such as <b>Join</b>; or a library such as <b>statsmodels</b>.</p>"
            "<p>Clear the search box or choose <b>All categories</b> to browse every topic.</p>"
            "</body></html>"
        )
