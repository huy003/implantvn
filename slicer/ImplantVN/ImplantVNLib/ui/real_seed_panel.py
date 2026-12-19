"""Bước 5, ca THẬT (A11-14): bác sĩ nhập nền (platform) + trục + D/L implant = mốc L8 (nhập số CBCT_LPS, mm)."""
from __future__ import annotations

from typing import Any, Callable

from ..logic.implant_edit import ESTIMATED_POSE_VI, PlacementEditError, estimated_view_pose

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
        self._bundle = None
        self._seed = None
        if not _HAS_QT:
            return
        box = qt.QGroupBox("Vị trí implant ban đầu")
        if hasattr(box, "setToolTip") and callable(box.setToolTip):
            box.setToolTip("Mốc tham chiếu ban đầu (mã kiểm định: L8 · CBCT_LPS, mm)")
        lay = qt.QGridLayout(box)

        def spin(lo: float, hi: float, step: float, val: float = 0.0) -> Any:
            s = qt.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(3)
            s.setSingleStep(step)
            s.setValue(val)
            s.setMaximumWidth(115)
            return s

        self.platform = [spin(-5000, 5000, 0.5) for _ in range(3)]
        self.axis = [spin(-1, 1, 0.05) for _ in range(3)]
        self.diameter, self.length = spin(0.1, 100, 0.1), spin(0.1, 100, 0.5)
        lay.addWidget(qt.QLabel("Nền implant tọa độ 3D (X / Y / Z, mm)"), 0, 0, 1, 3)
        frame_tip = "Hệ tọa độ CBCT_LPS (mm)"
        for spin_w in self.platform:
            if hasattr(spin_w, "setToolTip"):
                spin_w.setToolTip(frame_tip)
        lay.addWidget(qt.QLabel("Hướng từ nền đến chóp (X / Y / Z)"), 2, 0, 1, 3)
        lay.addWidget(qt.QLabel("Đường kính / chiều dài (mm)"), 4, 0, 1, 3)
        for i in range(3):
            lay.setColumnStretch(i, 1)
            lay.addWidget(self.platform[i], 1, i)
            lay.addWidget(self.axis[i], 3, i)
        lay.addWidget(self.diameter, 5, 0)
        lay.addWidget(self.length, 5, 1)
        self.button = qt.QPushButton("Xác nhận vị trí ban đầu")
        if hasattr(self.button, "setToolTip") and callable(self.button.setToolTip):
            self.button.setToolTip("Xác nhận mốc vị trí implant ban đầu (mã kiểm định: L8)")
        self.button.clicked.connect(lambda _c=False: self.place())
        lay.addWidget(self.button, 6, 0, 1, 3)
        self.status = qt.QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status, 7, 0, 1, 3)
        self.widget = box

    def place(self) -> None:
        try:
            self.session.set_real_implant_seed(
                [s.value for s in self.platform], [s.value for s in self.axis], self.diameter.value, self.length.value, self._actor())
            self.refresh()
        except Exception as exc:  # noqa: BLE001
            self.status.setText(f"BLOCKED: {exc}")
        self._on_change()

    def refresh(self) -> None:
        if self.widget is None:
            return
        real = self.session.is_real_case()
        self.widget.setVisible(real)
        self.widget.setEnabled(real and self.session.layers.mode == "clinician" and self.session.step_available(5))
        bundle = self.session.demo_bundle if real else None
        seed = self.session.real_seed if real else None
        if bundle is self._bundle and seed is self._seed:
            return
        self._bundle, self._seed = bundle, seed
        if bundle is None:
            return
        try:
            pose = seed if seed is not None else estimated_view_pose(bundle)
        except PlacementEditError as exc:
            self.status.setText(str(exc))
            return
        for sp, value in zip(self.platform + self.axis, (*pose.platform_lps, *pose.axis_lps)):
            sp.setValue(value)
        self.diameter.setValue(pose.diameter_mm)
        self.length.setValue(pose.length_mm)
        if seed is None:
            self.status.setText(f"{ESTIMATED_POSE_VI} · Tâm CBCT và kích thước minh họa. Bác sĩ kiểm tra trước khi xác nhận.")
        else:
            self.status.setText("Đã đặt vị trí ban đầu. Có thể kéo/xoay implant ở Bước 7 khi bước này mở.")
            if hasattr(self.status, "setToolTip") and callable(self.status.setToolTip):
                self.status.setToolTip("Đã đặt mốc L8 (CBCT_LPS, mm)")
