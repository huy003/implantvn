"""Slicer/PythonQt dialog for inspecting and installing clinician-authored JSON."""
from __future__ import annotations

from pathlib import Path

from ivn import real_setup as setup
from ..logic import real_unlock
from ..logic.real_unlock_editor import RealUnlockEditor


class RealSetupDialog:
    def __init__(self, parent=None) -> None:
        import qt

        self.editor = RealUnlockEditor()
        self.widget = qt.QDialog(parent)
        self.widget.setWindowTitle("Thiết lập catalog và mở khóa ca thật")
        self.widget.setModal(True)
        self.widget.resize(850, 580)
        layout = qt.QVBoxLayout(self.widget)
        warning = qt.QLabel(setup.WARNING)
        warning.setStyleSheet("font-weight:bold; color:#a34400; background:#fff2d8; padding:6px;")
        layout.addWidget(warning)
        help_text = qt.QLabel(
            "Chọn catalog có nguồn hãng và bản sao đã được bác sĩ duyệt. Mỗi mục cần approved_value "
            "và approved_at (ISO). Chỉ dùng preset_source = REAL_CASE_UNLOCK_APPROVED sau khi duyệt. "
            "Đề xuất không được tính. Không dùng để điều trị.")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self.files = {}
        for key, label in (("catalog", "Chọn catalog và kit…"), ("unlock", "Chọn 29 ngưỡng…")):
            row = qt.QHBoxLayout()
            button = qt.QPushButton(label)
            button.clicked.connect(lambda _checked=False, name=key: self._choose(name))
            row.addWidget(button)
            self.files[key] = qt.QLabel()
            self.files[key].setTextFormat(qt.Qt.PlainText)
            row.addWidget(self.files[key], 1)
            layout.addLayout(row)
        self.table = qt.QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Mục", "Trạng thái", "Chi tiết kiểm tra"])
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.setColumnWidth(0, 328)
        self.table.setColumnWidth(1, 95)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)
        self.status = qt.QLabel()
        self.status.setTextFormat(qt.Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        footer = qt.QHBoxLayout()
        templates = qt.QPushButton("Tạo hai file mẫu…")
        templates.clicked.connect(self._templates)
        footer.addWidget(templates)
        footer.addStretch(1)
        self.save_button = qt.QPushButton("Lưu cấu hình cục bộ…")
        self.save_button.clicked.connect(self._save)
        footer.addWidget(self.save_button)
        close = qt.QPushButton("Đóng")
        close.clicked.connect(self.widget.reject)
        footer.addWidget(close)
        layout.addLayout(footer)
        self.refresh()

    def refresh(self) -> None:
        import qt

        for key, label in self.files.items():
            source, target = self.editor.sources[key], self.editor.targets[key]
            label.setText(source.name + ("  ·  Chưa lưu" if key in self.editor.pending else ""))
            label.setToolTip(f"Nguồn {source}\nĐích {target}")
        rows = self.editor.checks()
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            title = real_unlock.label_of(row.key) if row.key in real_unlock.TID_BY_KEY else row.key
            for col, text in enumerate((title, row.status, row.detail)):
                item = qt.QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(index, col, item)
        self.table.resizeRowsToContents()
        self.save_button.setEnabled(self.editor.can_save())
        errors = sum(row.status != "Hợp lệ" for row in rows)
        self.status.setText(
            f"Còn {errors} mục thiếu hoặc lỗi. Cần đủ hai file hợp lệ để lưu." if errors else
            "Hai file hợp lệ về cấu trúc. Việc lưu không phê duyệt kế hoạch hoặc các bước của ca.")

    def _choose(self, name: str) -> None:
        import qt

        path = qt.QFileDialog.getOpenFileName(self.widget, "Chọn cấu hình", "", "JSON (*.json)")
        if path:
            self.editor.load(name, Path(path))
            self.refresh()

    def _templates(self) -> None:
        import qt

        folder = qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục lưu mẫu chưa duyệt")
        if folder:
            try:
                setup.write_templates(Path(folder))
                self.status.setText("Đã tạo hai mẫu chưa duyệt. Điền trên bản sao rồi chọn lại từng file.")
            except (ValueError, OSError) as exc:
                self.status.setText(str(exc))

    def _save(self) -> None:
        import qt

        destinations = "\n".join(str(self.editor.targets[k]) for k in sorted(self.editor.pending))
        answer = qt.QMessageBox.question(
            self.widget, "Xác nhận lưu", "Ghi cấu hình đã kiểm tra và thay thế file nếu có?\n" + destinations,
            qt.QMessageBox.Yes | qt.QMessageBox.No, qt.QMessageBox.No)
        if answer != qt.QMessageBox.Yes:
            return
        try:
            self.editor.save()
        except (ValueError, OSError) as exc:
            self.refresh()
            self.status.setText(f"Lỗi khi lưu. Kiểm tra lại từng file. {exc}")
        else:
            self.refresh()
            self.status.setText("Đã lưu. Mở lại ca để nạp cấu hình và rà soát các bước.")
