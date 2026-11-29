from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from statstudio.io.sample_data import sample_names
from statstudio.ui import icons
from statstudio.ui.recent import recent_projects

_QUICK_ACTIONS = (
    ("analyze.descriptive", "analyze", "Explore Data", "Summaries, distributions, and normality checks."),
    ("analyze.ttest", "analyze", "Compare Groups", "t tests, ANOVA, and nonparametric comparisons."),
    ("analyze.regression", "graph", "Fit a Model", "Simple or multiple regression models."),
    ("graph.builder", "graph", "Build a Graph", "Create linked, interactive graphs."),
    ("analyze.quality", "quality", "Control Charts", "Monitor processes with SPC control charts."),
    ("doe.custom", "doe", "Design DOE", "Create a custom or factorial experiment."),
)


class DropZone(QFrame):
    files_dropped = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dropZone")
        self.setAcceptDrops(True)
        self.setMinimumSize(250, 170)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(7)
        icon_label = QLabel()
        icon_label.setPixmap(icons.icon("import").pixmap(32, 32))
        icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon_label)
        self.icon_label = icon_label
        title = QLabel("Drop data to begin")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setProperty("role", "h3")
        layout.addWidget(title)
        hint = QLabel("CSV, Excel, Parquet, JSON, or text files")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setWordWrap(True)
        hint.setProperty("role", "muted")
        layout.addWidget(hint)
        browse = QPushButton("Choose files")
        browse.setProperty("quiet", "true")
        browse.setCursor(Qt.CursorShape.PointingHandCursor)
        browse.clicked.connect(self._browse)
        layout.addWidget(browse, 0, Qt.AlignmentFlag.AlignHCenter)

    def _browse(self) -> None:
        window = self.window()
        handler = getattr(window, "_import_file", None)
        if callable(handler):
            handler()

    def refresh_icons(self) -> None:
        self.icon_label.setPixmap(icons.icon("import").pixmap(32, 32))

    def _set_active(self, active: bool) -> None:
        self.setProperty("dragActive", active)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasUrls():
            self._set_active(True)
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragLeaveEvent(self, event) -> None:  # type: ignore[override]
        self._set_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # type: ignore[override]
        self._set_active(False)
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)


class HomeActionCard(QFrame):
    activated = Signal(str)

    def __init__(
        self,
        command_id: str,
        icon_name: str,
        title: str,
        description: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.command_id = command_id
        self.setProperty("cardAction", True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(104)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(13, 11, 13, 11)
        layout.setSpacing(5)
        top = QHBoxLayout()
        top.setSpacing(8)
        image = QLabel()
        image.setPixmap(icons.icon(icon_name).pixmap(20, 20))
        image.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        top.addWidget(image)
        self.icon_name = icon_name
        self.image_label = image
        title_label = QLabel(title)
        title_label.setProperty("role", "h3")
        title_label.setWordWrap(True)
        title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        top.addWidget(title_label, 1)
        layout.addLayout(top)
        description_label = QLabel(description)
        description_label.setWordWrap(True)
        description_label.setProperty("role", "muted")
        description_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(description_label, 1)
        self.setToolTip(description)

    def _activate(self) -> None:
        self.activated.emit(self.command_id)

    def refresh_icons(self) -> None:
        self.image_label.setPixmap(icons.icon(self.icon_name).pixmap(20, 20))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._activate()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space}:
            self._activate()
            event.accept()
            return
        super().keyPressEvent(event)

    def enterEvent(self, event) -> None:  # type: ignore[override]
        self.setProperty("active", True)
        self.style().unpolish(self)
        self.style().polish(self)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self.setProperty("active", False)
        self.style().unpolish(self)
        self.style().polish(self)
        super().leaveEvent(event)


class WelcomePage(QWidget):
    open_project_requested = Signal()
    new_project_requested = Signal()
    import_requested = Signal()
    new_table_requested = Signal()
    sample_requested = Signal(str)
    recent_project_requested = Signal(str)
    search_requested = Signal(str)
    command_requested = Signal(str)
    files_dropped = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("homePage")
        self.setAcceptDrops(True)
        self._recent_commands: list[tuple[str, str]] = []
        self._icon_buttons: list[tuple[QPushButton, str]] = []
        self._action_cards: list[HomeActionCard] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        page = QWidget()
        page.setObjectName("homePage")
        page_layout = QHBoxLayout(page)
        page_layout.setContentsMargins(26, 22, 26, 26)
        page_layout.addStretch(1)
        content = QWidget()
        content.setMaximumWidth(1180)
        content.setMinimumWidth(720)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(16)
        page_layout.addWidget(content, 1)
        page_layout.addStretch(1)
        scroll.setWidget(page)

        layout.addWidget(self._build_hero())
        columns = QHBoxLayout()
        columns.setSpacing(16)
        columns.addWidget(self._build_recent_card(), 3)
        columns.addWidget(self._build_quick_card(), 4)
        layout.addLayout(columns)
        layout.addWidget(self._build_samples_card())
        self.recent_commands_card = self._build_recent_commands_card()
        layout.addWidget(self.recent_commands_card)
        footer = QLabel("Tip: press F1 for searchable help, or Ctrl+/ to find any command.")
        footer.setProperty("role", "muted")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(footer)
        layout.addStretch(1)
        self.refresh()

    def _icon_button(self, text: str, icon_name: str, **properties) -> QPushButton:
        button = QPushButton(text)
        icons.set_button_icon(button, icon_name)
        for key, value in properties.items():
            button.setProperty(key, value)
        self._icon_buttons.append((button, icon_name))
        return button

    def _build_hero(self) -> QWidget:
        hero = QFrame()
        hero.setObjectName("homeHero")
        row = QHBoxLayout(hero)
        row.setContentsMargins(26, 24, 24, 24)
        row.setSpacing(24)

        left = QVBoxLayout()
        left.setSpacing(9)
        eyebrow = QLabel("STATSTUDIO ANALYST WORKSPACE")
        eyebrow.setProperty("role", "eyebrow")
        left.addWidget(eyebrow)
        title = QLabel("Make sense of your data.")
        title.setProperty("role", "heroTitle")
        title.setWordWrap(True)
        left.addWidget(title)
        subtitle = QLabel(
            "Import data, run rigorous analyses, design experiments, and share clear, rerunnable reports."
        )
        subtitle.setProperty("role", "heroSubtitle")
        subtitle.setWordWrap(True)
        left.addWidget(subtitle)

        actions = QHBoxLayout()
        actions.setSpacing(7)
        open_button = self._icon_button("Open Project", "open", primary="true")
        open_button.clicked.connect(self.open_project_requested.emit)
        actions.addWidget(open_button)
        import_button = self._icon_button("Import Data", "import")
        import_button.clicked.connect(self.import_requested.emit)
        actions.addWidget(import_button)
        new_button = self._icon_button("New Table", "table")
        new_button.clicked.connect(self.new_table_requested.emit)
        actions.addWidget(new_button)
        actions.addStretch(1)
        left.addLayout(actions)

        search_row = QHBoxLayout()
        search_row.setSpacing(6)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search analyses and commands, e.g. t test, control chart, DOE")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.returnPressed.connect(self._search)
        search_row.addWidget(self.search_edit, 1)
        search_button = self._icon_button("Search", "search", primary="true")
        search_button.clicked.connect(self._search)
        search_row.addWidget(search_button)
        left.addLayout(search_row)
        row.addLayout(left, 1)

        self.drop_zone = DropZone()
        self.drop_zone.files_dropped.connect(self.files_dropped.emit)
        row.addWidget(self.drop_zone, 0)
        return hero

    def _section_title(self, title: str, subtitle: str = "") -> QWidget:
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        label = QLabel(title)
        label.setProperty("role", "h2")
        layout.addWidget(label)
        if subtitle:
            detail = QLabel(subtitle)
            detail.setProperty("role", "muted")
            layout.addWidget(detail)
        return holder

    def _build_recent_card(self) -> QWidget:
        card = QFrame()
        card.setProperty("card", True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(15, 13, 15, 13)
        layout.setSpacing(8)
        layout.addWidget(self._section_title("Recent projects", "Continue where you left off."))
        self.recent_layout = QVBoxLayout()
        self.recent_layout.setSpacing(2)
        layout.addLayout(self.recent_layout)
        self.recent_empty = QLabel("No recent projects yet. Open a project or start with sample data below.")
        self.recent_empty.setWordWrap(True)
        self.recent_empty.setProperty("role", "muted")
        layout.addWidget(self.recent_empty)
        layout.addStretch(1)
        new_project = self._icon_button("New Project", "plus", quiet="true")
        new_project.clicked.connect(self.new_project_requested.emit)
        layout.addWidget(new_project, 0, Qt.AlignmentFlag.AlignLeft)
        return card

    def _build_quick_card(self) -> QWidget:
        card = QFrame()
        card.setProperty("card", True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(15, 13, 15, 13)
        layout.setSpacing(10)
        layout.addWidget(self._section_title("Start something", "Common analyst workflows, one click away."))
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        for index, (command_id, icon_name, title, description) in enumerate(_QUICK_ACTIONS):
            item = HomeActionCard(command_id, icon_name, title, description)
            item.activated.connect(self.command_requested.emit)
            self._action_cards.append(item)
            grid.addWidget(item, index // 2, index % 2)
        layout.addLayout(grid)
        return card

    def _build_samples_card(self) -> QWidget:
        card = QFrame()
        card.setProperty("card", True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(15, 13, 15, 13)
        layout.setSpacing(9)
        layout.addWidget(self._section_title("Explore sample data", "Ready-to-use datasets and examples."))
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(7)
        for index, name in enumerate(sample_names()):
            button = self._icon_button(name, "table", sample="true")
            button.setToolTip(f"Load the {name} sample dataset")
            button.clicked.connect(lambda _checked=False, sample=name: self.sample_requested.emit(sample))
            grid.addWidget(button, index // 3, index % 3)
        layout.addLayout(grid)
        return card

    def _build_recent_commands_card(self) -> QWidget:
        card = QFrame()
        card.setProperty("card", True)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(15, 11, 15, 11)
        layout.setSpacing(10)
        label = QLabel("Recently used")
        label.setProperty("role", "h3")
        layout.addWidget(label)
        self.recent_commands_layout = QHBoxLayout()
        self.recent_commands_layout.setSpacing(6)
        layout.addLayout(self.recent_commands_layout, 1)
        card.setVisible(False)
        return card

    def set_recent_commands(self, commands: list[tuple[str, str]]) -> None:
        self._recent_commands = list(commands)
        self.refresh_recent_commands()

    def refresh_recent_commands(self) -> None:
        while self.recent_commands_layout.count():
            item = self.recent_commands_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for command_id, title in self._recent_commands[:8]:
            button = QPushButton(title)
            button.setProperty("commandChip", "true")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _checked=False, cid=command_id: self.command_requested.emit(cid))
            self.recent_commands_layout.addWidget(button)
        self.recent_commands_layout.addStretch(1)
        self.recent_commands_card.setVisible(bool(self._recent_commands))

    def refresh_icons(self) -> None:
        self.drop_zone.refresh_icons()
        for card in self._action_cards:
            card.refresh_icons()
        for button, icon_name in self._icon_buttons:
            button.setIcon(icons.action_icon(icon_name))

    def refresh(self) -> None:
        while self.recent_layout.count():
            item = self.recent_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        projects = recent_projects()
        self.recent_empty.setVisible(not projects)
        for path in projects:
            project_path = Path(path)
            exists = project_path.exists()
            name = project_path.name or path
            label = f"{name} (missing)" if not exists else name
            button = QPushButton(label)
            button.setProperty("recentProject", "true")
            button.setToolTip(path)
            button.setMinimumHeight(36)
            button.clicked.connect(
                lambda _checked=False, value=path: self.recent_project_requested.emit(value)
            )
            self.recent_layout.addWidget(button)
        self.set_recent_commands(
            [
                (command_id, title)
                for command_id, title in self._recent_commands
                if command_id and title
            ]
        )

    def _search(self) -> None:
        self.search_requested.emit(self.search_edit.text().strip())

    def focus_search(self) -> None:
        self.search_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.search_edit.selectAll()

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # type: ignore[override]
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)
