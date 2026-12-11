"""A11-07: panel Qt "Đóng lưới IOS hở (ESTIMATED)" (thuần trình bày; số liệu ở logic.ios_close_step)."""
from __future__ import annotations

from typing import Any, Callable, Optional

try:
    import qt  # type: ignore

    _HAS_QT = True
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..logic.ios_close_step import LABEL_VI, close_bundle_meshes, report_lines

BUTTON_TEXT = "Đóng lưới IOS hở (ESTIMATED)"
_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"


class IOSClosePanel:
    def __init__(self, session: Any, shell_refresh: Optional[Callable[[], None]] = None) -> None:
        self.session = session
        self._shell_refresh = shell_refresh
        self.widget: Any = None
        self.button: Any = None
        self.label: Any = None
        self.report_text: Any = None
        if _HAS_QT:
            self._build()

    def _build(self) -> None:
        box = qt.QGroupBox("Đóng lưới IOS hở cho CAD (offset/SDF/thân máng)")
        lay = qt.QVBoxLayout(box)
        self.label = qt.QLabel(LABEL_VI)
        self.label.setWordWrap(True)
        self.label.setStyleSheet(_STYLE)
        self.button = qt.QPushButton(BUTTON_TEXT)
        self.button.clicked.connect(lambda _c=False: self.on_close_clicked())
        self.report_text = qt.QTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setMinimumHeight(110)
        lay.addWidget(self.label)
        lay.addWidget(self.button)
        lay.addWidget(self.report_text)
        self.widget = box

    def on_close_clicked(self) -> str:
        """Chạy đóng lưới trên ca đang nạp; trả chữ báo cáo (cũng hiện trong panel). Không bao giờ duyệt bước."""
        bundle = getattr(self.session, "demo_bundle", None)
        if bundle is None or not getattr(bundle, "meshes", None):
            text = "Chưa có ca/lưới IOS nào được nạp."
        else:
            text = "\n".join(report_lines(close_bundle_meshes(bundle, force=True)))
        if self.report_text is not None:
            self.report_text.setPlainText(text)
        if self._shell_refresh is not None:
            self._shell_refresh()
        return text

    def refresh(self) -> None:
        pass
