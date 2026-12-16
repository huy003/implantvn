"""A11-07: panel Qt "Đóng lưới IOS hở (ESTIMATED)" (thuần trình bày; số liệu ở logic.ios_close_step)."""
from __future__ import annotations

from typing import Any, Callable, Optional

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QGroupBox")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..logic.ios_close_step import LABEL_VI, close_bundle_meshes, report_lines

BUTTON_TEXT = "Đóng lưới IOS hở (ESTIMATED)"
_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"
_MISSING = object()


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

    def _block_reason(self) -> Optional[str]:
        """Fail closed when clinician mode, QC intake gate, or Step 4 access is not satisfied."""
        sess = self.session
        if sess is None:
            return "BLOCKED: Thiếu phiên làm việc để đóng lưới IOS."
        layers = getattr(sess, "layers", _MISSING)
        if layers is not _MISSING and getattr(layers, "mode", None) != "clinician":
            return "BLOCKED: Chế độ tư vấn chỉ đọc — không đóng hoặc sửa lưới IOS."
        gate = getattr(sess, "gate", _MISSING)
        if gate is not _MISSING and getattr(gate, "is_intake_blocked", None) is not False:
            return "BLOCKED: Hồ sơ đang bị khóa QC đầu vào — không đóng hoặc sửa lưới IOS."
        step_avail = getattr(sess, "step_available", None)
        if callable(step_avail) and not step_avail(4):
            return "BLOCKED: Bước 4 chưa mở — chưa được phép đóng lưới IOS."
        return None

    def on_close_clicked(self) -> str:
        """Chạy đóng lưới trên ca đang nạp; trả chữ báo cáo (cũng hiện trong panel). Không bao giờ duyệt bước."""
        reason = self._block_reason()
        if reason is not None:
            if self.report_text is not None:
                self.report_text.setPlainText(reason)
            self.refresh()
            return reason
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
        if self.button is None:
            return
        reason = self._block_reason()
        bundle = getattr(self.session, "demo_bundle", None)
        has_meshes = bundle is not None and bool(getattr(bundle, "meshes", None))
        self.button.setEnabled(reason is None and has_meshes)
        if hasattr(self.button, "setToolTip"):
            self.button.setToolTip(reason or "")
