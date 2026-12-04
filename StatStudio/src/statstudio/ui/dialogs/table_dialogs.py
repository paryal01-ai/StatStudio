from __future__ import annotations

from typing import Any

import polars as pl
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from statstudio.core import dtypes
from statstudio.core.formula_catalog import FormulaEntry, entries_by_category
from statstudio.core.formulas import evaluate_formula, validate_formula
from statstudio.core.joins import append_tables, merge_tables, preview_merge
from statstudio.core.project import Project
from statstudio.core.table import DataTable
from statstudio.core.transform import (
    recode_column,
    replace_missing,
    split_table,
    stack_table,
    subset_columns,
    unstack_table,
)
from statstudio.ui.dialogs.base import (
    BaseDialog,
    CheckList,
    combo_value,
    show_frame,
    text_value,
)
from statstudio.ui.dialogs.window import IndependentDialog
from statstudio.ui.formula_editor import FormulaHighlighter, FormulaTextEdit, completion_model


def _quote(value: str) -> str:
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _missing_values(text: str) -> list[Any]:
    values: list[Any] = []
    for part in (text or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            number = float(part)
            values.append(int(number) if number.is_integer() else number)
        except ValueError:
            values.append(part)
    return values


class JoinDialog(BaseDialog):
    def __init__(self, project: Project, left: DataTable, parent=None) -> None:
        super().__init__(left, f"Merge {left.name}", parent)
        self.project = project
        others = [t.name for t in project.tables if t is not left]
        self.right_combo = self.add_combo("Right table", others)
        self.how_combo = self.add_combo("Join type", ["inner", "left", "right", "outer", "cross"], default="inner")
        common = [c for c in left.columns if any(c in t.columns for t in project.tables if t is not left)]
        self.left_keys = self.add_multi("Left keys", left.columns, common[:1])
        right_table = project.find_table(others[0]) if others else None
        self.right_keys = CheckList(right_table.columns if right_table else [], common[:1])
        self.right_keys.setMaximumHeight(150)
        self.add_row("Right keys", self.right_keys)
        self.right_combo.currentTextChanged.connect(self._right_changed)
        self.preview_button = QPushButton("Preview merge")
        self.preview_button.clicked.connect(self._preview)
        self.add_row("", self.preview_button)
        self.name_edit = self.add_text("Result table name", f"{left.name} Merge")

    def _right_changed(self, name: str) -> None:
        right = self.project.find_table(name)
        self.right_keys.clear()
        if right is None:
            return
        for column in right.columns:
            from PySide6.QtCore import Qt
            from PySide6.QtWidgets import QListWidgetItem

            item = QListWidgetItem(column)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.right_keys.addItem(item)

    def _keys(self) -> tuple[list[str], list[str]]:
        return self.left_keys.checked_items(), self.right_keys.checked_items()

    def _preview(self) -> None:
        right = self.project.find_table(combo_value(self.right_combo) or "")
        if right is None:
            QMessageBox.warning(self, "Preview", "Choose a right table.")
            return
        left_keys, right_keys = self._keys()
        frame, message = preview_merge(
            self.table,
            right,
            how=combo_value(self.how_combo) or "inner",
            left_on=left_keys,
            right_on=right_keys,
        )
        show_frame(self, "Merge Preview", frame, message)

    def compute(self) -> DataTable:
        right = self.project.find_table(combo_value(self.right_combo) or "")
        if right is None:
            raise ValueError("Choose a right table.")
        how = combo_value(self.how_combo) or "inner"
        left_keys, right_keys = self._keys()
        if not left_keys or not right_keys:
            raise ValueError("Check at least one key column on each side.")
        if len(left_keys) != len(right_keys):
            raise ValueError("Check the same number of left and right key columns.")
        return merge_tables(
            self.table,
            right,
            how=how,
            left_on=left_keys,
            right_on=right_keys,
            name=text_value(self.name_edit) or None,
            existing_names=self.project.table_names(),
        )


class AppendDialog(BaseDialog):
    def __init__(self, project: Project, first: DataTable, parent=None) -> None:
        super().__init__(first, "Append Tables", parent)
        self.project = project
        self.tables = CheckList([t.name for t in project.tables], [t.name for t in project.tables])
        self.tables.setMaximumHeight(170)
        self.add_row("Tables to append", self.tables)
        self.name_edit = self.add_text("Result table name", f"{first.name} Appended")

    def compute(self) -> DataTable:
        names = self.tables.checked_items()
        if len(names) < 2:
            raise ValueError("Check at least two tables.")
        tables = [self.project.get_table(name) for name in names]
        return append_tables(tables, text_value(self.name_edit) or "Appended", self.project.table_names())


class FormulaDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "New Formula Column", parent)
        self.setMinimumWidth(920)
        self.resize(980, 640)
        self.name_edit = self.add_text("Column name", "New Column")
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("Common formulas and columns"))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search functions, categories, or columns")
        self.search_edit.textChanged.connect(self._filter_entries)
        left_layout.addWidget(self.search_edit)
        self.function_tree = QTreeWidget()
        self.function_tree.setHeaderLabels(["Name", "Signature"])
        self.function_tree.setRootIsDecorated(True)
        self.function_tree.itemSelectionChanged.connect(self._show_entry)
        self.function_tree.itemDoubleClicked.connect(lambda *_: self._insert_selected())
        left_layout.addWidget(self.function_tree, 1)
        self.detail_label = QLabel("Select a function to see its description and example.")
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet("color:#5a6270;")
        left_layout.addWidget(self.detail_label)
        insert_function = QPushButton("Insert selected")
        insert_function.clicked.connect(self._insert_selected)
        left_layout.addWidget(insert_function)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("Formula"))
        self.expression_edit = FormulaTextEdit()
        self.expression_edit.setPlaceholderText('Example: log(col("Revenue")) + 2')
        self.expression_edit.setMinimumHeight(140)
        right_layout.addWidget(self.expression_edit, 1)
        self._highlighter = FormulaHighlighter(self.expression_edit.document())
        self._completion_model, self._completion_insert = completion_model(list(self.table.columns))
        completer = QCompleter(self._completion_model, self)
        self.expression_edit.set_completer(completer, self._completion_insert)
        picker_row = QHBoxLayout()
        picker_row.addWidget(QLabel("Insert column"))
        self.column_edit_combo = QComboBox()
        self.column_edit_combo.addItems(list(self.table.columns))
        picker_row.addWidget(self.column_edit_combo, 1)
        insert_column = QPushButton("Insert")
        insert_column.clicked.connect(self._insert_column_reference)
        picker_row.addWidget(insert_column)
        right_layout.addLayout(picker_row)
        hint = QLabel("Type to see autocomplete, or press Ctrl+Space. Formulas are validated before the column is created.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#5a6270;")
        right_layout.addWidget(hint)
        self.preview_label = QLabel("")
        self.preview_label.setWordWrap(True)
        right_layout.addWidget(self.preview_label)
        preview_button = QPushButton("Preview")
        preview_button.clicked.connect(self._preview)
        right_layout.addWidget(preview_button)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([360, 560])
        self.add_row("Formula builder", splitter)
        self._entry_data: dict[QTreeWidgetItem, tuple[str, str, str]] = {}
        self._build_tree()

    def _build_tree(self) -> None:
        self.function_tree.clear()
        self._entry_data.clear()
        for category, entries in entries_by_category(self.table.columns).items():
            category_item = QTreeWidgetItem([category, ""])
            category_item.setExpanded(True)
            self.function_tree.addTopLevelItem(category_item)
            for entry in entries:
                if isinstance(entry, FormulaEntry):
                    name, signature, description, example = entry.name, entry.signature, entry.description, entry.example
                else:
                    name, example = entry
                    signature, description = 'col("name")', "Insert a reference to this column."
                child = QTreeWidgetItem([name, signature])
                child.setData(0, Qt.ItemDataRole.UserRole, (name, signature, description, example))
                category_item.addChild(child)
                self._entry_data[child] = (description, example, category)
        if self.function_tree.topLevelItemCount():
            self.function_tree.topLevelItem(0).setSelected(True)

    def _selected_item(self) -> QTreeWidgetItem | None:
        items = self.function_tree.selectedItems()
        return items[0] if items else None

    def _show_entry(self) -> None:
        item = self._selected_item()
        data = item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        if not data:
            self.detail_label.setText("Select a function to see its description and example.")
            return
        name, signature, description, example = data
        self.detail_label.setText(f"<b>{name}</b><br>{signature}<br>{description}<br><code>{example}</code>")

    def _filter_entries(self, text: str) -> None:
        needle = text.strip().lower()
        for index in range(self.function_tree.topLevelItemCount()):
            category = self.function_tree.topLevelItem(index)
            visible_children = 0
            for child_index in range(category.childCount()):
                child = category.child(child_index)
                data = child.data(0, Qt.ItemDataRole.UserRole) or ("", "", "", "")
                haystack = f"{category.text(0)} {child.text(0)} {data[2]} {data[3]}".lower()
                matched = not needle or needle in haystack
                child.setHidden(not matched)
                visible_children += int(matched)
            category.setHidden(visible_children == 0)

    def _insert_selected(self) -> None:
        item = self._selected_item()
        data = item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        if not data:
            return
        template = data[3]
        cursor = self.expression_edit.textCursor()
        cursor.insertText(template)
        self.expression_edit.setTextCursor(cursor)
        self.expression_edit.setFocus()

    def _insert_column_reference(self) -> None:
        column = self.column_edit_combo.currentText().strip()
        if not column:
            return
        cursor = self.expression_edit.textCursor()
        cursor.insertText(f'col("{column}")')
        self.expression_edit.setTextCursor(cursor)
        self.expression_edit.setFocus()

    def _preview(self) -> None:
        expression = self.expression_edit.toPlainText().strip()
        ok, message = validate_formula(self.table.data, expression)
        self.preview_label.setText(message)
        self.preview_label.setStyleSheet("color:#2e7d32;" if ok else "color:#a33;")

    def compute(self) -> tuple[str, str]:
        name = text_value(self.name_edit)
        expression = self.expression_edit.toPlainText().strip()
        if not name:
            raise ValueError("Enter a column name.")
        if name in self.table.columns:
            raise ValueError("A column with that name already exists.")
        if not expression:
            raise ValueError("Enter a formula.")
        ok, message = validate_formula(self.table.data, expression)
        if not ok:
            raise ValueError(message)
        return name, expression


class FilterDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Filter Rows", parent)
        self.expression_edit = self.add_text("Filter expression", table.row_filter or "")
        self.expression_edit.setPlaceholderText('Example: col("Region") == "West" and Revenue > 1000')
        self.quick_column = self.add_combo("Quick filter column", table.columns)
        self.quick_operator = self.add_combo(
            "Operator",
            ["==", "!=", ">", ">=", "<", "<=", "contains", "starts with", "ends with", "is missing", "is not missing"],
            default="==",
        )
        self.quick_value = self.add_text("Value", "")
        self.logic_combo = self.add_combo("Combine with", ["and", "or"], default="and")
        append_button = QPushButton("Append condition")
        append_button.clicked.connect(self._append_condition)
        self.add_row("", append_button)
        self.preview_label = QLabel("")
        self.add_row("Preview", self.preview_label)
        preview_button = QPushButton("Preview")
        preview_button.clicked.connect(self._preview)
        self.add_row("", preview_button)

    def _snippet(self) -> str:
        column = combo_value(self.quick_column) or ""
        operator = combo_value(self.quick_operator) or "=="
        raw_value = text_value(self.quick_value)
        target = f'col("{column}")'
        if operator == "is missing":
            return f"is_missing({target})"
        if operator == "is not missing":
            return f"notnull({target})"
        if operator in {"contains", "starts with", "ends with"}:
            function = {"contains": "contains", "starts with": "startswith", "ends with": "endswith"}[operator]
            return f'{function}({target}, {_quote(raw_value)})'
        if dtypes.is_numeric(self.table.data[column].dtype):
            value = raw_value
        else:
            value = _quote(raw_value)
        return f"{target} {operator} {value}"

    def _append_condition(self) -> None:
        snippet = self._snippet()
        current = text_value(self.expression_edit)
        logic = combo_value(self.logic_combo) or "and"
        if current:
            combined = f"({current}) {logic} ({snippet})"
        else:
            combined = snippet
        self.expression_edit.setText(combined)

    def _preview(self) -> None:
        expression = text_value(self.expression_edit)
        try:
            if not expression:
                self.preview_label.setText(f"No filter; {self.table.data.height} rows.")
                return
            mask = evaluate_formula(self.table.data, expression)
            if not isinstance(mask, pl.Series):
                raise ValueError("Expression must return a boolean column.")
            count = int(mask.fill_null(False).cast(pl.Boolean).sum())
            self.preview_label.setText(f"{count} of {self.table.data.height} rows match.")
            self.preview_label.setStyleSheet("color:#2e7d32;")
        except Exception as exc:
            self.preview_label.setText(str(exc))
            self.preview_label.setStyleSheet("color:#a33;")

    def compute(self) -> str | None:
        expression = text_value(self.expression_edit)
        if expression:
            mask = evaluate_formula(self.table.data, expression)
            if not isinstance(mask, pl.Series):
                raise ValueError("Expression must return a boolean column.")
        return expression or None


class SplitDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Split Table", parent)
        self.column_combo = self.add_combo("Split by", table.columns)

    def compute(self) -> list[DataTable]:
        return split_table(self.table, combo_value(self.column_combo) or self.table.columns[0])


class StackDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Stack Columns", parent)
        self.id_columns = self.add_multi("Identifier columns", table.columns, [])
        self.value_columns = self.add_multi("Value columns", table.columns, table.columns[:1])
        self.var_edit = self.add_text("Variable column name", "Variable")
        self.value_edit = self.add_text("Value column name", "Value")
        self.name_edit = self.add_text("Result table name", f"{table.name} Stacked")

    def compute(self) -> DataTable:
        ids = self.id_columns.checked_items()
        values = self.value_columns.checked_items()
        if not values:
            raise ValueError("Check at least one value column.")
        return stack_table(
            self.table,
            ids,
            values,
            text_value(self.var_edit) or "Variable",
            text_value(self.value_edit) or "Value",
            text_value(self.name_edit) or None,
        )


class UnstackDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Unstack Column", parent)
        self.index_columns = self.add_multi("Index columns", table.columns, [])
        self.column_combo = self.add_combo("Column to spread", table.columns)
        self.value_combo = self.add_combo("Value column", [c for c in table.columns if dtypes.is_numeric(table.data[c].dtype)] or table.columns)
        self.aggregate_combo = self.add_combo("Aggregate", ["mean", "sum", "count", "min", "max", "first", "last"], default="mean")
        self.name_edit = self.add_text("Result table name", f"{table.name} Unstacked")

    def compute(self) -> DataTable:
        index = self.index_columns.checked_items()
        if not index:
            raise ValueError("Check at least one index column.")
        return unstack_table(
            self.table,
            index,
            combo_value(self.column_combo) or "",
            combo_value(self.value_combo) or "",
            combo_value(self.aggregate_combo) or "mean",
            text_value(self.name_edit) or None,
        )


class SubsetColumnsDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Subset Columns", parent)
        self.columns = CheckList(table.columns, table.columns)
        self.columns.setMaximumHeight(220)
        self.add_row("Columns", self.columns)
        self.name_edit = self.add_text("Result table name", f"{table.name} Subset")

    def compute(self) -> DataTable:
        columns = self.columns.checked_items()
        if not columns:
            raise ValueError("Check at least one column.")
        return subset_columns(self.table, columns, text_value(self.name_edit) or None)


class RecodeDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Recode Column", parent)
        self.column_combo = self.add_combo("Column", table.columns)
        self.mapping_edit = self.add_text("Mapping (old=new; ...)", "")
        self.mapping_edit.setPlaceholderText("e.g. Yes=1; No=0; Unknown=missing")
        self.default_edit = self.add_text("Default for unmapped", "")
        self.new_name_edit = self.add_text("New column name (blank = replace)", "")
        self.add_row("", QLabel("Use one old=new pair per line or separate pairs with semicolons."))

    def _parse_value(self, value: str) -> Any:
        text = value.strip()
        if text.lower() in {"missing", "na", "nan", "null", ""}:
            return None
        try:
            return int(text)
        except ValueError:
            pass
        try:
            return float(text)
        except ValueError:
            return text

    def _mapping(self) -> dict[Any, Any]:
        text = text_value(self.mapping_edit)
        pieces = []
        for line in text.replace(";", "\n").splitlines():
            if line.strip():
                pieces.append(line)
        mapping = {}
        for piece in pieces:
            if "=" not in piece:
                raise ValueError(f"Invalid mapping: {piece!r}")
            old, new = piece.split("=", 1)
            mapping[self._parse_value(old)] = self._parse_value(new)
        if not mapping:
            raise ValueError("Enter at least one mapping.")
        return mapping

    def compute(self) -> DataTable:
        column = combo_value(self.column_combo) or self.table.columns[0]
        default = self._parse_value(text_value(self.default_edit)) if text_value(self.default_edit) else None
        new_name = text_value(self.new_name_edit) or None
        return recode_column(
            self.table,
            column,
            self._mapping(),
            default=default,
            new_name=new_name,
            keep_unmapped=not bool(text_value(self.default_edit)),
        )


class MissingDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Replace Missing Values", parent)
        self.column_combo = self.add_combo("Column", table.columns)
        self.value_edit = self.add_text("Replacement value", "0")
        self.new_name_edit = self.add_text("New column name (blank = replace)", "")

    def compute(self) -> DataTable:
        value_text = text_value(self.value_edit)
        try:
            value: Any = float(value_text)
            if value.is_integer():
                value = int(value)
        except ValueError:
            value = value_text
        return replace_missing(
            self.table,
            combo_value(self.column_combo) or "",
            value,
            text_value(self.new_name_edit) or None,
        )


class NewTableDialog(BaseDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(None, "New Data Table", parent)
        self.name_edit = self.add_text("Table name", "Untitled Table")
        self.add_label(
            "Creates a blank table with no rows and one numeric column named Column 1. "
            "Type or paste data to add rows and columns automatically."
        )

    def compute(self) -> DataTable:
        name = text_value(self.name_edit) or "Untitled Table"
        frame = pl.DataFrame(schema={"Column 1": pl.Float64})
        return DataTable(frame, name=name)


class NewColumnDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Add Column", parent)
        self.name_edit = self.add_text("Column name", "New Column")
        self.type_combo = self.add_combo("Data type", ["numeric", "text", "date"], default="numeric")
        self.default_edit = self.add_text("Default value (optional)", "")

    def compute(self) -> tuple[str, str, str]:
        name = text_value(self.name_edit)
        if not name:
            raise ValueError("Enter a column name.")
        if name in self.table.columns:
            raise ValueError("A column with that name already exists.")
        return name, combo_value(self.type_combo) or "numeric", text_value(self.default_edit)


class ColumnPropertiesDialog(BaseDialog):
    def __init__(self, table: DataTable, column: str, parent=None) -> None:
        super().__init__(table, f"Column Properties: {column}", parent)
        self.column = column
        spec = table.specs[column]
        self.name_edit = self.add_text("Column name", column)
        self.modeling_combo = self.add_combo("Modeling type", ["continuous", "nominal", "ordinal"], default=spec.modeling_type)
        self.data_type_combo = self.add_combo("Data type", ["numeric", "categorical", "text", "date"], default=spec.data_type)
        self.units_edit = self.add_text("Units", spec.units)
        self.notes_edit = self.add_text("Notes", spec.notes)
        self.formula_edit = self.add_text("Formula", spec.formula or "")
        self.format_edit = self.add_text("Display format (e.g. .2f or %Y-%m-%d)", spec.format or "")
        self.missing_edit = self.add_text("Missing value tokens (comma-separated)", ", ".join(str(value) for value in spec.missing_values))

    def compute(self) -> dict[str, Any]:
        name = text_value(self.name_edit)
        if not name:
            raise ValueError("Enter a column name.")
        data_type = combo_value(self.data_type_combo) or "numeric"
        return {
            "name": name,
            "modeling_type": dtypes.normalize_modeling_type(
                data_type, combo_value(self.modeling_combo)
            ),
            "data_type": data_type,
            "units": text_value(self.units_edit),
            "notes": text_value(self.notes_edit),
            "formula": text_value(self.formula_edit) or None,
            "format": text_value(self.format_edit) or None,
            "missing_values": _missing_values(text_value(self.missing_edit)),
        }


class ImportPreviewDialog(BaseDialog):
    def __init__(self, table: DataTable, path: str, parent=None) -> None:
        super().__init__(table, "Import Preview", parent)
        self.source_table = table
        self.name_edit = self.add_text("Table name", table.name)
        self.add_label(f"{path}\n{len(table)} rows x {len(table.columns)} columns")
        preview = QTableWidget()
        preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        display = table.data.head(25)
        preview.setRowCount(display.height)
        preview.setColumnCount(display.width)
        preview.setHorizontalHeaderLabels([str(c) for c in display.columns])
        for row in range(display.height):
            values = display.row(row)
            for col, value in enumerate(values):
                preview.setItem(row, col, QTableWidgetItem("" if dtypes.is_missing(value) else str(value)))
        preview.resizeColumnsToContents()
        self.add_row("Preview", preview)

    def compute(self) -> DataTable:
        self.source_table.name = text_value(self.name_edit) or self.source_table.name
        return self.source_table


class PasteDialog(BaseDialog):
    def __init__(self, text: str, parent=None, default_header: bool = True) -> None:
        super().__init__(None, "Paste Data", parent)
        self.text = text
        self.delimiter_combo = self.add_combo("Delimiter", ["Auto", "Tab", "Comma", "Semicolon", "Pipe"], default="Auto")
        self.header_check = self.add_bool("First row contains column names", default_header)
        self.preview = QTableWidget()
        self.preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview.setMaximumHeight(180)
        self.preview.setMinimumWidth(520)
        self.add_row("Preview", self.preview)
        self.delimiter_combo.currentTextChanged.connect(self._refresh_preview)
        self.header_check.toggled.connect(self._refresh_preview)
        self._refresh_preview()

    def _delimiter(self) -> str | None:
        return {
            "Auto": None,
            "Tab": "\t",
            "Comma": ",",
            "Semicolon": ";",
            "Pipe": "|",
        }.get(combo_value(self.delimiter_combo) or "Auto")

    def _refresh_preview(self) -> None:
        from statstudio.io.file_import import parse_clipboard_frame

        try:
            frame = parse_clipboard_frame(self.text, self._delimiter(), self.header_check.isChecked())
        except Exception:
            self.preview.clear()
            self.preview.setRowCount(0)
            self.preview.setColumnCount(0)
            return
        display = frame.head(8)
        self.preview.setRowCount(display.height)
        self.preview.setColumnCount(display.width)
        self.preview.setHorizontalHeaderLabels([str(c) for c in display.columns])
        for row in range(display.height):
            values = display.row(row)
            for col, value in enumerate(values):
                self.preview.setItem(row, col, QTableWidgetItem("" if dtypes.is_missing(value) else str(value)))

    def compute(self) -> pl.DataFrame:
        from statstudio.io.file_import import parse_clipboard_frame

        return parse_clipboard_frame(self.text, self._delimiter(), self.header_check.isChecked())


class CSVOptionsDialog(BaseDialog):
    def __init__(self, path: str, parent=None) -> None:
        super().__init__(None, "CSV Import Options", parent)
        from statstudio.io.file_import import guess_delimiter

        self.add_label(f"Importing: {path}")
        guessed = guess_delimiter(path)
        names = {"Comma": ",", "Tab": "\t", "Semicolon": ";", "Pipe": "|", "Auto": ""}
        default = {v: k for k, v in names.items()}.get(guessed, "Auto")
        self.delimiter_combo = self.add_combo("Delimiter", list(names.keys()), default=default)
        self.encoding_combo = self.add_combo("Encoding", ["Auto", "utf-8", "utf-8-sig", "latin-1"], default="Auto")
        self.header_check = self.add_bool("First row contains column names", True)
        self.decimal_combo = self.add_combo("Decimal separator", [".", ","], default=".")
        self.thousands_combo = self.add_combo("Thousands separator", ["None", ",", "."], default="None")
        self.na_edit = self.add_text("Missing value tokens (comma separated)", "")

    def compute(self):
        from statstudio.io.file_import import CSVOptions

        names = {"Comma": ",", "Tab": "\t", "Semicolon": ";", "Pipe": "|", "Auto": ""}
        delimiter = names.get(combo_value(self.delimiter_combo) or "Auto", "") or None
        encoding = combo_value(self.encoding_combo)
        thousands = combo_value(self.thousands_combo)
        na_values = [part.strip() for part in text_value(self.na_edit).split(",") if part.strip()]
        return CSVOptions(
            delimiter=delimiter,
            encoding=None if encoding in {None, "Auto"} else encoding,
            header=0 if self.header_check.isChecked() else None,
            decimal=combo_value(self.decimal_combo) or ".",
            thousands=None if thousands in {None, "None"} else thousands,
            na_values=na_values or None,
        )


class RenameTableDialog(BaseDialog):
    def __init__(self, current: str, parent=None) -> None:
        super().__init__(None, "Rename Table", parent)
        self.name_edit = self.add_text("Table name", current)

    def compute(self) -> str:
        value = text_value(self.name_edit)
        if not value:
            raise ValueError("Enter a table name.")
        return value


class DuplicateTableDialog(BaseDialog):
    def __init__(self, suggested: str, parent=None) -> None:
        super().__init__(None, "Duplicate Table", parent)
        self.name_edit = self.add_text("New table name", suggested)

    def compute(self) -> str:
        value = text_value(self.name_edit)
        if not value:
            raise ValueError("Enter a table name.")
        return value


class StandardizeDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Standardize Columns", parent)

        numeric = [c for c in table.columns if dtypes.is_numeric(table.data[c].dtype)]
        self.columns = self.add_multi("Columns to standardize", numeric, numeric)
        self.columns.setMaximumHeight(160)
        self.suffix_edit = self.add_text("Suffix for new columns", "_z")

    def compute(self) -> tuple[list[str], str]:
        columns = self.columns.checked_items()
        if not columns:
            raise ValueError("Check at least one column.")
        return columns, text_value(self.suffix_edit) or "_z"



class FindReplaceDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Find and Replace", parent)
        self.columns = CheckList(table.columns, table.columns)
        self.columns.setMaximumHeight(150)
        self.add_row("Columns", self.columns)
        self.find_edit = self.add_text("Find", "")
        self.replace_edit = self.add_text("Replace with", "")
        self.regex_check = self.add_bool("Use regular expressions", False)
        self.case_check = self.add_bool("Match case", True)
        self.whole_check = self.add_bool("Match whole cell", False)

    def compute(self) -> tuple[list[str], str, str, bool, bool, bool]:
        columns = self.columns.checked_items()
        if not columns:
            raise ValueError("Check at least one column.")
        find = text_value(self.find_edit)
        if not find:
            raise ValueError("Enter text to find.")
        return columns, find, text_value(self.replace_edit), self.regex_check.isChecked(), self.case_check.isChecked(), self.whole_check.isChecked()


def _parse_recode_value(text: str) -> Any:
    lowered = text.strip().lower()
    if lowered in {"missing", "na", "nan", "null", ""}:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


class SimpleRecodeDialog(IndependentDialog):
    """Map the distinct values of one column to new values (in place)."""

    def __init__(self, table: DataTable, column: str, existing: dict | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Recode Values: {column}")
        self.resize(520, 500)
        self.table = table
        self.column = column
        existing = existing or {}
        layout = QVBoxLayout(self)
        label = QLabel(f"Map each value of {column!r} to a new value. Leave a row blank to keep the original value.")
        label.setWordWrap(True)
        layout.addWidget(label)
        values = table.data[column].drop_nulls().unique().to_list()
        values.sort(key=str)
        truncated = len(values) > 500
        if truncated:
            counts = table.data[column].drop_nulls().value_counts(sort=True).head(500)
            values = counts.get_column(column).to_list()
            note = QLabel("This column has more than 500 distinct values; only the 500 most frequent are shown.")
            note.setWordWrap(True)
            note.setStyleSheet("color:#a35a00;")
            layout.addWidget(note)
        self.widget = QTableWidget(len(values), 2)
        self.widget.setHorizontalHeaderLabels(["Value", "New value"])
        self._olds: list[Any] = []
        for row, value in enumerate(values):
            old_item = QTableWidgetItem(str(value))
            old_item.setFlags(old_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.widget.setItem(row, 0, old_item)
            if value in existing:
                current = existing[value]
                text = "missing" if current is None else str(current)
            else:
                text = ""
            self.widget.setItem(row, 1, QTableWidgetItem(text))
            self._olds.append(value)
        self.widget.resizeColumnsToContents()
        layout.addWidget(self.widget, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        from statstudio.ui.dialogs.help_topics import add_help_button, install_context_help

        add_help_button(buttons, self)
        install_context_help(self)
        layout.addWidget(buttons)
        self.result: dict | None = None

    def accept(self) -> None:
        mapping: dict = {}
        for row, old in enumerate(self._olds):
            item = self.widget.item(row, 1)
            text = item.text().strip() if item is not None else ""
            if not text:
                continue
            mapping[old] = _parse_recode_value(text)
        self.result = mapping
        super().accept()


class ColumnManagerDialog(BaseDialog):
    """Edit data types, modeling types, units, and notes for many columns at once."""

    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Column Manager", parent)
        self.setMinimumWidth(880)
        self.resize(940, 560)
        self.widget = QTableWidget(len(table.columns), 7)
        self.widget.setHorizontalHeaderLabels(["Column", "Data Type", "Modeling Type", "Units", "Display Format", "Missing Values", "Notes"])
        self.widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.widget.verticalHeader().setVisible(False)
        self._types: dict[str, QComboBox] = {}
        self._modeling: dict[str, QComboBox] = {}
        self._rows: dict[str, int] = {}
        self._recodes: dict[str, dict] = {}
        for row, column in enumerate(table.columns):
            spec = table.specs[column]
            name_item = QTableWidgetItem(column)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.widget.setItem(row, 0, name_item)
            type_combo = QComboBox()
            type_combo.addItems(["numeric", "categorical", "text", "date"])
            type_combo.setCurrentText(spec.data_type)
            self.widget.setCellWidget(row, 1, type_combo)
            model_combo = QComboBox()
            model_combo.addItems(["continuous", "nominal", "ordinal"])
            model_combo.setCurrentText(spec.modeling_type)
            self.widget.setCellWidget(row, 2, model_combo)
            self.widget.setItem(row, 3, QTableWidgetItem(spec.units))
            self.widget.setItem(row, 4, QTableWidgetItem(spec.format or ""))
            self.widget.setItem(row, 5, QTableWidgetItem(", ".join(str(value) for value in spec.missing_values)))
            self.widget.setItem(row, 6, QTableWidgetItem(spec.notes))
            self._types[column] = type_combo
            self._modeling[column] = model_combo
            self._rows[column] = row
        self.widget.resizeColumnsToContents()
        self.widget.setColumnWidth(0, 160)
        self.widget.setColumnWidth(4, 120)
        self.widget.setColumnWidth(5, 120)
        self.widget.setColumnWidth(6, 220)
        self.add_row("Columns", self.widget)
        recode_button = QPushButton("Recode selected column values...")
        recode_button.clicked.connect(self._recode_selected)
        self.add_row("", recode_button)
        self.recode_label = QLabel("No pending recodes.")
        self.recode_label.setWordWrap(True)
        self.recode_label.setStyleSheet("color:#5a6270;")
        self.add_row("", self.recode_label)

    def _selected_column(self) -> str | None:
        model = self.widget.selectionModel()
        if model is None:
            return None
        rows = model.selectedRows()
        if not rows:
            return None
        item = self.widget.item(rows[0].row(), 0)
        return item.text() if item is not None else None

    def _recode_selected(self) -> None:
        column = self._selected_column()
        if not column:
            QMessageBox.information(self, "Recode", "Select a column row first.")
            return
        dialog = SimpleRecodeDialog(self.table, column, self._recodes.get(column), self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result is None:
            return
        if dialog.result:
            self._recodes[column] = dialog.result
        else:
            self._recodes.pop(column, None)
        self.recode_label.setText(f"Pending recodes: {', '.join(sorted(self._recodes)) or 'none'}")

    def compute(self) -> dict[str, Any]:
        specs: dict[str, dict[str, str]] = {}
        for column, row in self._rows.items():
            units_item = self.widget.item(row, 3)
            format_item = self.widget.item(row, 4)
            missing_item = self.widget.item(row, 5)
            notes_item = self.widget.item(row, 6)
            specs[column] = {
                "data_type": self._types[column].currentText(),
                "modeling_type": self._modeling[column].currentText(),
                "units": units_item.text().strip() if units_item is not None else "",
                "format": format_item.text().strip() or None if format_item is not None else None,
                "missing_values": _missing_values(missing_item.text() if missing_item is not None else ""),
                "notes": notes_item.text().strip() if notes_item is not None else "",
            }
        return {"specs": specs, "recodes": dict(self._recodes)}

class SortDialog(BaseDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Multi-Column Sort", parent)
        self.setMinimumWidth(520)
        self.columns = table.columns
        self.rows = QTableWidget(max(3, min(6, len(self.columns))), 2)
        self.rows.setHorizontalHeaderLabels(["Column", "Direction"])
        self.rows.verticalHeader().setVisible(False)
        self.rows.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        for row in range(self.rows.rowCount()):
            combo = QComboBox()
            combo.addItem("(none)", None)
            for column in self.columns:
                combo.addItem(column, column)
            self.rows.setCellWidget(row, 0, combo)
            direction = QComboBox()
            direction.addItems(["Ascending", "Descending"])
            self.rows.setCellWidget(row, 1, direction)
        self.add_row("Sort keys", self.rows)
        buttons = QHBoxLayout()
        add_button = QPushButton("Add key")
        add_button.clicked.connect(self._add_row)
        remove_button = QPushButton("Remove key")
        remove_button.clicked.connect(self._remove_row)
        buttons.addWidget(add_button)
        buttons.addWidget(remove_button)
        buttons.addStretch(1)
        holder = QWidget()
        holder.setLayout(buttons)
        self.add_row("", holder)

    def _add_row(self) -> None:
        row = self.rows.rowCount()
        self.rows.insertRow(row)
        combo = QComboBox()
        combo.addItem("(none)", None)
        for column in self.columns:
            combo.addItem(column, column)
        self.rows.setCellWidget(row, 0, combo)
        direction = QComboBox()
        direction.addItems(["Ascending", "Descending"])
        self.rows.setCellWidget(row, 1, direction)

    def _remove_row(self) -> None:
        rows = sorted({index.row() for index in self.rows.selectedIndexes()}, reverse=True)
        for row in rows:
            self.rows.removeRow(row)

    def compute(self) -> list[tuple[str, bool]]:
        spec: list[tuple[str, bool]] = []
        seen: set[str] = set()
        for row in range(self.rows.rowCount()):
            combo = self.rows.cellWidget(row, 0)
            direction = self.rows.cellWidget(row, 1)
            if not isinstance(combo, QComboBox) or not isinstance(direction, QComboBox):
                continue
            column = combo.currentData()
            if not column or column in seen:
                continue
            seen.add(column)
            spec.append((str(column), direction.currentText() == "Ascending"))
        if not spec:
            raise ValueError("Choose at least one sort column.")
        return spec

