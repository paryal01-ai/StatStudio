from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from statstudio.ui import icons
from statstudio.ui.command_catalog import HubCommand
from statstudio.ui.dialogs.window import IndependentDialog
from statstudio.ui.recent import favorite_commands, recent_commands, toggle_favorite

_ALL = "All commands"
_FAVORITES = "Favorites"
_RECENT = "Recent"
_CATEGORY_ORDER = ("Data", "Compare", "Model", "Quality", "DOE", "Graphs", "Reports", "Scripting", "Workspace")
_CATEGORY_ICONS = {
    "Data": "table",
    "Compare": "analyze",
    "Model": "graph",
    "Quality": "quality",
    "DOE": "doe",
    "Graphs": "graph",
    "Reports": "report",
    "Scripting": "script",
    "Workspace": "home",
}


def _score(command: HubCommand, tokens: list[str]) -> int:
    if not tokens:
        return 1
    title = command.title.lower()
    haystack = " ".join(
        [
            title,
            command.description.lower(),
            command.category.lower(),
            command.menu_path.lower(),
            " ".join(command.keywords).lower(),
        ]
    )
    if not all(token in haystack for token in tokens):
        return 0
    score = 10
    for token in tokens:
        if title.startswith(token):
            score += 8
        elif token in title:
            score += 5
        elif token in command.category.lower():
            score += 3
        elif token in command.menu_path.lower():
            score += 1
    return score


class AnalysisHubDialog(IndependentDialog):
    def __init__(
        self,
        commands: dict[str, HubCommand],
        parent: QWidget | None = None,
        *,
        initial_query: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Analysis Hub")
        self.resize(940, 640)
        self.commands = commands
        self.chosen_id: str | None = None
        self._category = _ALL
        self._items: dict[str, QTreeWidgetItem] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        heading = QLabel("Analysis Hub")
        heading.setProperty("role", "h2")
        layout.addWidget(heading)
        hint = QLabel("Find an analysis, graph, design, report, or workspace command.")
        hint.setProperty("role", "muted")
        layout.addWidget(hint)

        self.search = QLineEdit()
        self.search.setObjectName("hubSearch")
        self.search.setPlaceholderText("Search by task, method, menu name, or keyword")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._refresh_commands)
        self.search.returnPressed.connect(self._open_selected)
        layout.addWidget(self.search)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.categories = QListWidget()
        self.categories.setObjectName("hubCategories")
        self.categories.setFixedWidth(170)
        self.categories.currentItemChanged.connect(self._category_changed)
        splitter.addWidget(self.categories)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)
        self.tree = QTreeWidget()
        self.tree.setObjectName("hubCommands")
        self.tree.setHeaderLabels(["Command", "Description"])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(False)
        self.tree.setSelectionMode(QTreeWidget.SelectionMode.SingleSelection)
        self.tree.setIconSize(QSize(18, 18))
        self.tree.setColumnWidth(0, 285)
        self.tree.header().setStretchLastSection(True)
        self.tree.itemActivated.connect(lambda *_: self._open_selected())
        self.tree.itemDoubleClicked.connect(lambda *_: self._open_selected())
        self.tree.currentItemChanged.connect(self._selection_changed)
        right_layout.addWidget(self.tree, 1)
        self.empty = QLabel("No commands match this search.")
        self.empty.setObjectName("emptyStateTitle")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setProperty("role", "muted")
        self.empty.setVisible(False)
        right_layout.addWidget(self.empty, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        self.detail = QFrame()
        self.detail.setProperty("card", True)
        detail_layout = QHBoxLayout(self.detail)
        detail_layout.setContentsMargins(12, 8, 12, 8)
        self.detail_text = QLabel("Select a command to see its menu location.")
        self.detail_text.setWordWrap(True)
        self.detail_text.setProperty("role", "muted")
        detail_layout.addWidget(self.detail_text, 1)
        self.pin_button = QPushButton(icons.action_icon("pin"), "Pin")
        self.pin_button.setProperty("quiet", "true")
        self.pin_button.clicked.connect(self._toggle_pin)
        detail_layout.addWidget(self.pin_button)
        layout.addWidget(self.detail)

        buttons = QHBoxLayout()
        self.status = QLabel("")
        self.status.setProperty("role", "muted")
        buttons.addWidget(self.status, 1)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.reject)
        buttons.addWidget(close_button)
        open_button = QPushButton("Open Command")
        open_button.setProperty("primary", "true")
        open_button.clicked.connect(self._open_selected)
        buttons.addWidget(open_button)
        layout.addLayout(buttons)

        self._build_categories()
        self.search.setText(initial_query)
        self._refresh_commands()
        QTimer.singleShot(0, self.search.setFocus)

    def _build_categories(self) -> None:
        self.categories.clear()
        for label in (_ALL, _FAVORITES, _RECENT, *_CATEGORY_ORDER):
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, label)
            if label in _CATEGORY_ICONS:
                item.setIcon(icons.action_icon(_CATEGORY_ICONS[label]))
            self.categories.addItem(item)
        self.categories.setCurrentRow(0)

    def _category_changed(self, current, _previous) -> None:
        if current is None:
            return
        self._category = str(current.data(Qt.ItemDataRole.UserRole) or _ALL)
        self._refresh_commands()

    def _matching(self) -> list[HubCommand]:
        tokens = [token for token in self.search.text().lower().split() if token]
        favorites = set(favorite_commands())
        recent = recent_commands()
        if self._category == _FAVORITES:
            candidates = [command for command in self.commands.values() if command.id in favorites]
        elif self._category == _RECENT:
            candidates = [self.commands[cid] for cid in recent if cid in self.commands]
        elif self._category == _ALL:
            candidates = list(self.commands.values())
        else:
            candidates = [command for command in self.commands.values() if command.category == self._category]
        scored = [(command, _score(command, tokens)) for command in candidates]
        scored = [(command, score) for command, score in scored if score]
        if self._category == _RECENT:
            order = {cid: index for index, cid in enumerate(recent)}
            scored.sort(key=lambda pair: order.get(pair[0].id, 9999))
        else:
            scored.sort(
                key=lambda pair: (
                    -pair[1],
                    _CATEGORY_ORDER.index(pair[0].category)
                    if pair[0].category in _CATEGORY_ORDER
                    else 99,
                    pair[0].title.lower(),
                )
            )
        return [command for command, _score_value in scored]

    def _refresh_commands(self, *_args) -> None:
        selected_id = self._selected_id()
        self.tree.clear()
        self._items.clear()
        commands = self._matching()
        for command in commands:
            item = QTreeWidgetItem([command.title, command.description])
            item.setData(0, Qt.ItemDataRole.UserRole, command.id)
            item.setToolTip(0, command.menu_path)
            item.setToolTip(1, command.description)
            item.setIcon(0, icons.action_icon(_CATEGORY_ICONS.get(command.category, "command")))
            self.tree.addTopLevelItem(item)
            self._items[command.id] = item
        self.tree.setVisible(bool(commands))
        self.empty.setVisible(not commands)
        if commands:
            item = self._items.get(selected_id or "") or self.tree.topLevelItem(0)
            self.tree.setCurrentItem(item)
            if selected_id is None:
                item.setSelected(True)
        else:
            self._selection_changed(None, None)
        self.status.setText(f"{len(commands)} command{'s' if len(commands) != 1 else ''}")

    def _selected_id(self) -> str | None:
        item = self.tree.currentItem()
        return str(item.data(0, Qt.ItemDataRole.UserRole)) if item is not None else None

    def _selection_changed(self, current, _previous) -> None:
        command = self.commands.get(self._selected_id() or "")
        if command is None:
            self.detail_text.setText("Select a command to see its menu location.")
            self.pin_button.setEnabled(False)
            self.pin_button.setText("Pin")
            return
        self.detail_text.setText(f"{command.description}\n{command.menu_path}")
        favorites = set(favorite_commands())
        pinned = command.id in favorites
        self.pin_button.setEnabled(True)
        self.pin_button.setText("Unpin" if pinned else "Pin")
        self.pin_button.setIcon(icons.action_icon("pin"))

    def _toggle_pin(self) -> None:
        command_id = self._selected_id()
        if not command_id:
            return
        toggle_favorite(command_id)
        self._refresh_commands()

    def _open_selected(self) -> None:
        command_id = self._selected_id()
        if not command_id:
            return
        self.chosen_id = command_id
        self.accept()
