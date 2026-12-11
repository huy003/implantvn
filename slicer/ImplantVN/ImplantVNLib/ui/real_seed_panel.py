"""Bước 5, ca THẬT (A11-14): bác sĩ nhập nền (platform) + trục + D/L implant = mốc L8 (nhập số CBCT_LPS, mm)."""
from __future__ import annotations

from typing import Any, Callable

try:  # pragma: no cover - chỉ có trong Slicer
    import qt  # type: ignore

    _HAS_QT = True
except ImportError:  # pragma: no cover
    qt = None
    _HAS_QT = False


class RealSeedPanel:
    def __init__(self, session: Any, actor_provider: Callable[[], str], on_change: Callable[[], None]) -> None:
        self.session, self._actor, self._on_change = session, actor_provider, on_change
        self.widget = None
        if not _HAS_QT:
            return
        box = qt.QGroupBox("Đặt vị trí implant (ca thật, mốc L8) – nhập số CBCT_LPS")
        lay = qt.QGridLayout(box)

        def spin(lo: float, hi: float, step: float, val: float = 0.0) -> Any:
            s = qt.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(3)
            s.setSingleStep(step)
            s.setValue(val)
            return s

        self.platform = [spin(-2000, 2000, 0.5) for _ in range(3)]
        self.axis = [spin(-1, 1, 0.05, v) for v in (0.0, 0.0, 1.0)]
        self.diameter, self.length = spin(0.1, 100, 0.1, 4.0), spin(0.1, 100, 0.5, 10.0)
        lay.addWidget(qt.QLabel("Nền implant (L, P, S mm)"), 0, 0)
        lay.addWidget(qt.QLabel("Trục platform→chóp (hướng)"), 1, 0)
        lay.addWidget(qt.QLabel("Đường kính / chiều dài (mm)"), 2, 0)
        for i in range(3):
            lay.addWidget(self.platform[i], 0, i + 1)
            lay.addWidget(self.axis[i], 1, i + 1)
        lay.addWidget(self.diameter, 2, 1)
        lay.addWidget(self.length, 2, 2)
        self.button = qt.QPushButton("Đặt vị trí implant (ca thật)")
        self.button.clicked.connect(lambda _c=False: self.place())
        lay.addWidget(self.button, 3, 0, 1, 4)
        self.status = qt.QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status, 4, 0, 1, 4)
        self.widget = box

    def place(self) -> None:
        try:
            self.session.set_real_implant_seed(
                [s.value for s in self.platform], [s.value for s in self.axis], self.diameter.value, self.length.value, self._actor())
            self.status.setText("Đã đặt nền & trục implant (L8). Bước 7 sẽ mở khi đủ các mục còn thiếu.")
        except Exception as exc:  # noqa: BLE001
            self.status.setText(f"BLOCKED: {exc}")
        self._on_change()

    def refresh(self) -> None:
        if self.widget is not None:
            self.widget.setVisible(self.session.is_real_case())
            self.widget.setEnabled(self.session.step_available(5))
