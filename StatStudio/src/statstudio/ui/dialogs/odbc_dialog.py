from __future__ import annotations

import polars as pl
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from statstudio.core import dtypes
from statstudio.core.project import Project
from statstudio.io import odbc
from statstudio.ui.dialogs.window import IndependentDialog
from statstudio.ui.jobs import start_job


class ODBCDialog(IndependentDialog):
    def __init__(self, project: Project, parent=None) -> None:
        super().__init__(parent)
        self.project = project
        self.result = None
        self.import_profile = None
        self.import_query = ""
        self.setWindowTitle("Import from ODBC")
        self.resize(800, 650)
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)

        connection_tab = QWidget()
        connection_layout = QVBoxLayout(connection_tab)
        form = QFormLayout()
        connection_layout.addLayout(form)
        self.saved_combo = QComboBox()
        self.saved_combo.addItem("(new connection)", None)
        for saved in project.connections:
            if saved.get("name"):
                self.saved_combo.addItem(saved["name"], saved["name"])
        form.addRow("Saved connection", self.saved_combo)
        self.name_edit = QLineEdit("New Connection")
        form.addRow("Connection name", self.name_edit)
        self.use_dsn_check = QCheckBox("Use a DSN")
        self.use_dsn_check.setChecked(True)
        form.addRow("", self.use_dsn_check)
        self.dsn_combo = QComboBox()
        form.addRow("DSN", self.dsn_combo)
        self.driver_combo = QComboBox()
        form.addRow("Driver", self.driver_combo)
        self.server_edit = QLineEdit()
        self.database_edit = QLineEdit()
        self.user_edit = QLineEdit()
        self.password_edit = QLineEdit()
        self.password_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.trusted_check = QCheckBox("Trusted connection")
        self.extra_edit = QLineEdit()
        self.remember_check = QCheckBox("Remember password in OS keyring")
        for label, widget in [
            ("Server", self.server_edit),
            ("Database", self.database_edit),
            ("Username", self.user_edit),
            ("Password", self.password_edit),
            ("", self.trusted_check),
            ("Extra options", self.extra_edit),
            ("", self.remember_check),
        ]:
            form.addRow(label, widget)
        button_row = QHBoxLayout()
        test_button = QPushButton("Test connection")
        test_button.clicked.connect(self._test)
        refresh_button = QPushButton("Refresh drivers / DSNs")
        refresh_button.clicked.connect(self._refresh_sources)
        button_row.addWidget(test_button)
        button_row.addWidget(refresh_button)
        button_row.addStretch(1)
        connection_layout.addLayout(button_row)
        self.connection_status = QLabel("")
        self.connection_status.setWordWrap(True)
        connection_layout.addWidget(self.connection_status)
        tabs.addTab(connection_tab, "Connection")

        browse_tab = QWidget()
        browse_layout = QVBoxLayout(browse_tab)
        browse_row = QHBoxLayout()
        self.schema_combo = QComboBox()
        self.schema_combo.currentTextChanged.connect(self._filter_table_list)
        browse_row.addWidget(QLabel("Schema"))
        browse_row.addWidget(self.schema_combo)
        browse_button = QPushButton("Load tables")
        browse_button.clicked.connect(self._load_tables)
        browse_row.addWidget(browse_button)
        browse_row.addStretch(1)
        browse_layout.addLayout(browse_row)
        self.table_list = QListWidget()
        self.table_list.itemDoubleClicked.connect(self._choose_table)
        browse_layout.addWidget(self.table_list, 1)
        use_table_button = QPushButton("Use selected table in SQL")
        use_table_button.clicked.connect(lambda: self._choose_table(self.table_list.currentItem()))
        browse_layout.addWidget(use_table_button)
        tabs.addTab(browse_tab, "Browse")

        query_tab = QWidget()
        query_layout = QVBoxLayout(query_tab)
        self._tables: list[dict[str, str]] = []
        self.query_edit = QPlainTextEdit()
        self.query_edit.setPlaceholderText("SELECT * FROM schema.table")
        self.query_edit.setPlainText("SELECT 1")
        query_layout.addWidget(self.query_edit, 1)
        preview_row = QHBoxLayout()
        preview_row.addWidget(QLabel("Preview rows"))
        self.limit_spin = QSpinBox()
        self.limit_spin.setRange(1, 10000)
        self.limit_spin.setValue(100)
        preview_row.addWidget(self.limit_spin)
        preview_button = QPushButton("Preview query")
        preview_button.clicked.connect(self._preview)
        preview_row.addWidget(preview_button)
        preview_row.addStretch(1)
        query_layout.addLayout(preview_row)
        self.preview_table = QTableWidget()
        query_layout.addWidget(self.preview_table, 1)
        tabs.addTab(query_tab, "SQL Query")

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Imported table name"))
        self.table_name_edit = QLineEdit("ODBC Query")
        name_row.addWidget(self.table_name_edit, 1)
        layout.addLayout(name_row)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Import")
        self.buttons.accepted.connect(self._import)
        self.buttons.rejected.connect(self.reject)
        from statstudio.ui.dialogs.help_topics import add_help_button, install_context_help

        add_help_button(self.buttons, self)
        install_context_help(self)
        layout.addWidget(self.buttons)
        self._refresh_sources()
        self.use_dsn_check.toggled.connect(self._toggle_dsn)
        self.saved_combo.currentIndexChanged.connect(self._load_saved_profile)
        self._toggle_dsn(self.use_dsn_check.isChecked())

    def _load_saved_profile(self, index: int) -> None:
        name = self.saved_combo.currentData()
        if not name:
            return
        payload = next((item for item in self.project.connections if item.get("name") == name), None)
        if not payload:
            return
        profile = odbc.OdbcProfile.from_dict(payload)
        self.name_edit.setText(profile.name)
        self.use_dsn_check.setChecked(profile.use_dsn)
        if profile.dsn:
            dsn_index = self.dsn_combo.findData(profile.dsn)
            if dsn_index >= 0:
                self.dsn_combo.setCurrentIndex(dsn_index)
        if profile.driver:
            driver_index = self.driver_combo.findText(profile.driver)
            if driver_index >= 0:
                self.driver_combo.setCurrentIndex(driver_index)
        self.server_edit.setText(profile.server)
        self.database_edit.setText(profile.database)
        self.user_edit.setText(profile.username)
        self.password_edit.setText(profile.password)
        self.trusted_check.setChecked(profile.trusted_connection)
        self.extra_edit.setText(profile.extra)
        self.remember_check.setChecked(profile.remember_password)
        self._toggle_dsn(profile.use_dsn)

    def _toggle_dsn(self, use_dsn: bool) -> None:
        self.dsn_combo.setEnabled(use_dsn)
        for widget in (self.driver_combo, self.server_edit, self.database_edit):
            widget.setEnabled(not use_dsn)

    def _refresh_sources(self) -> None:
        drivers = odbc.available_drivers()
        dsns = odbc.available_dsns()
        previous_driver = self.driver_combo.currentText()
        previous_dsn = self.dsn_combo.currentData()
        self.driver_combo.clear()
        self.driver_combo.addItems(drivers)
        self.dsn_combo.clear()
        for name, driver in dsns.items():
            self.dsn_combo.addItem(f"{name} ({driver})", name)
        if previous_driver in drivers:
            self.driver_combo.setCurrentText(previous_driver)
        if previous_dsn in dsns:
            index = self.dsn_combo.findData(previous_dsn)
            if index >= 0:
                self.dsn_combo.setCurrentIndex(index)
        if not drivers and not dsns:
            self.connection_status.setText(
                "No ODBC drivers or DSNs were detected. Install unixODBC and a database driver "
                "(for example PostgreSQL, MySQL, or SQLite ODBC), then refresh."
            )
            self.connection_status.setStyleSheet("color:#a33;")
        else:
            self.connection_status.setText(f"{len(drivers)} driver(s), {len(dsns)} DSN(s) detected.")
            self.connection_status.setStyleSheet("color:#2e7d32;")

    def _profile(self) -> odbc.OdbcProfile:
        return odbc.OdbcProfile(
            name=self.name_edit.text().strip() or "Connection",
            dsn=self.dsn_combo.currentData() or "",
            driver=self.driver_combo.currentText(),
            server=self.server_edit.text().strip(),
            database=self.database_edit.text().strip(),
            username=self.user_edit.text().strip(),
            password=self.password_edit.text(),
            trusted_connection=self.trusted_check.isChecked(),
            extra=self.extra_edit.text().strip(),
            use_dsn=self.use_dsn_check.isChecked(),
            remember_password=self.remember_check.isChecked(),
        )

    def _test(self) -> None:
        profile = self._profile()

        def finished(result) -> None:
            ok, message = result
            self.connection_status.setText(message)
            self.connection_status.setStyleSheet("color:#2e7d32;" if ok else "color:#a33;")

        def failed(message: str, _details: str) -> None:
            self.connection_status.setText(message)
            self.connection_status.setStyleSheet("color:#a33;")

        start_job(
            self,
            "Testing Connection",
            lambda token, progress: odbc.test_connection(profile),
            on_result=finished,
            on_error=failed,
        )

    def _load_tables(self) -> None:
        profile = self._profile()

        def finished(tables) -> None:
            schemas = sorted({item["schema"] for item in tables if item["schema"]})
            self._tables = tables
            self.schema_combo.blockSignals(True)
            self.schema_combo.clear()
            self.schema_combo.addItem("")
            self.schema_combo.addItems(schemas)
            self.schema_combo.blockSignals(False)
            self._filter_table_list("")
            QMessageBox.information(self, "ODBC", f"Loaded {len(tables)} tables/views.")

        start_job(
            self,
            "Loading Tables",
            lambda token, progress: odbc.list_tables(profile),
            on_result=finished,
            on_error=lambda message, details: QMessageBox.critical(self, "ODBC", f"{message}\n\n{details}".strip()),
        )

    def _filter_table_list(self, schema: str) -> None:
        self.table_list.clear()
        for item in self._tables:
            if schema and item.get("schema") != schema:
                continue
            label = f"{item['schema']}.{item['table']}" if item.get("schema") else item["table"]
            self.table_list.addItem(label)
            self.table_list.item(self.table_list.count() - 1).setData(Qt.ItemDataRole.UserRole, item)

    def _choose_table(self, item) -> None:
        if item is None:
            return
        payload = item.data(Qt.ItemDataRole.UserRole) or {}
        schema = str(payload.get("schema") or "")
        table_name = str(payload.get("table") or item.text().split(".")[-1])
        qualified = (
            f"{odbc.quote_identifier(schema)}.{odbc.quote_identifier(table_name)}"
            if schema
            else odbc.quote_identifier(table_name)
        )
        self.query_edit.setPlainText(f"SELECT * FROM {qualified}")
        self.table_name_edit.setText(table_name)

    def _show_preview(self, frame: pl.DataFrame) -> None:
        self.preview_table.clear()
        self.preview_table.setRowCount(frame.height)
        self.preview_table.setColumnCount(frame.width)
        self.preview_table.setHorizontalHeaderLabels([str(c) for c in frame.columns])
        for row in range(frame.height):
            values = frame.row(row)
            for col, value in enumerate(values):
                text = "" if dtypes.is_missing(value) else str(value)
                self.preview_table.setItem(row, col, QTableWidgetItem(text))
        self.preview_table.resizeColumnsToContents()

    def _preview(self) -> None:
        profile = self._profile()
        query = self.query_edit.toPlainText()
        limit = self.limit_spin.value()
        start_job(
            self,
            "Previewing Query",
            lambda token, progress: odbc.preview_query(profile, query, limit, cancel=token.is_cancelled),
            on_result=self._show_preview,
            on_error=lambda message, details: QMessageBox.critical(self, "Preview failed", f"{message}\n\n{details}".strip()),
        )

    def _import(self) -> None:
        query = self.query_edit.toPlainText().strip()
        if not query:
            QMessageBox.warning(self, "ODBC", "Enter a SQL query.")
            return
        profile = self._profile()
        table_name = self.table_name_edit.text().strip() or "ODBC Query"

        def finished(table) -> None:
            if profile.remember_password:
                odbc.save_password(profile)
            self.project.add_connection(profile.to_dict())
            self.result = table
            self.import_profile = profile.to_dict()
            self.import_query = query
            self.accept()

        start_job(
            self,
            "Importing from ODBC",
            lambda token, progress: odbc.import_query(profile, query, table_name, cancel=token.is_cancelled),
            on_result=finished,
            on_error=lambda message, details: QMessageBox.critical(self, "Import failed", f"{message}\n\n{details}".strip()),
        )
