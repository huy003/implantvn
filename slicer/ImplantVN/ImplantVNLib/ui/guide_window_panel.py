"""A11-05: panel Qt "Cửa sổ kiểm tra máng" (thuần trình bày; mọi phép tính ở logic.guide_window_step / ivn.guide_window).

Nút "Thêm cửa sổ", spin box X/Y/Z, "Áp kích thước", "Xóa cửa sổ", "Tự sinh cửa sổ (mỗi 3 răng)", "Dựng máng nháp";
nhãn ESTIMATED / bsr_observed / cần bác sĩ duyệt luôn hiển thị. Không có nút duyệt: máng chỉ là nháp.
"""
from __future__ import annotations

from typing import Any, Callable, List, Optional

try:
    import qt  # type: ignore

    _HAS_QT = True
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..logic.guide_window_step import GuideBuildContext, GuideWindowStep, GuideWindowStepError, synthetic_demo_context

_LABEL_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"


class GuideWindowPanel:
    """Widget cửa sổ máng; ``context_provider`` trả ``GuideBuildContext`` (mặc định: phantom tổng hợp)."""

    def __init__(self, context_provider: Optional[Callable[[], GuideBuildContext]] = None,
                 step: Optional[GuideWindowStep] = None,
                 on_change: Optional[Callable[[], None]] = None) -> None:
        self.on_change = on_change
        self.context_provider = context_provider or synthetic_demo_context
        self.step = step
        self.widget: Any = None
        self.size_spins: List[Any] = []
        self.window_combo: Any = None
        self.info_text: Any = None
        self.status_label: Any = None
        self.add_btn: Any = None
        self.apply_btn: Any = None
        self.remove_btn: Any = None
        self.auto_btn: Any = None
        self.build_btn: Any = None
        if _HAS_QT:
            self._build()

    def _ensure_step(self) -> GuideWindowStep:
        if self.step is None:
            self.step = GuideWindowStep()
        return self.step

    def _build(self) -> None:
        box = qt.QGroupBox("Cửa sổ kiểm tra máng + hốc sleeve bậc thang (A11-05, NHÁP)")
        lay = qt.QVBoxLayout(box)
        self.status_label = qt.QLabel("ESTIMATED | bsr_observed | cần bác sĩ duyệt | RESEARCH ONLY")
        self.status_label.setStyleSheet(_LABEL_STYLE)
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)
        row = qt.QHBoxLayout()
        for name in ("X", "Y", "Z"):
            row.addWidget(qt.QLabel(name))
            sp = qt.QDoubleSpinBox()
            sp.setRange(0.1, 1000.0)    # giới hạn hợp lệ dữ liệu BSR (0, 1000] (BSP!0x140b27cc0)
            sp.setDecimals(2)
            sp.setSingleStep(0.5)
            sp.setSuffix(" mm")
            self.size_spins.append(sp)
            row.addWidget(sp)
        lay.addLayout(row)
        self.window_combo = qt.QComboBox()
        self.window_combo.currentIndexChanged.connect(lambda _i: self._on_select())
        lay.addWidget(self.window_combo)
        btns = qt.QHBoxLayout()
        self.add_btn = qt.QPushButton("Thêm cửa sổ")
        self.apply_btn = qt.QPushButton("Áp kích thước")
        self.remove_btn = qt.QPushButton("Xóa cửa sổ")
        self.auto_btn = qt.QPushButton("Tự sinh cửa sổ (mỗi 3 răng)")
        self.build_btn = qt.QPushButton("Dựng máng nháp")
        self.add_btn.clicked.connect(lambda _c=False: self.on_add())
        self.apply_btn.clicked.connect(lambda _c=False: self.on_apply_size())
        self.remove_btn.clicked.connect(lambda _c=False: self.on_remove())
        self.auto_btn.clicked.connect(lambda _c=False: self.on_auto())
        self.build_btn.clicked.connect(lambda _c=False: self.on_build())
        for b in (self.add_btn, self.apply_btn, self.remove_btn, self.auto_btn, self.build_btn):
            btns.addWidget(b)
        lay.addLayout(btns)
        self.info_text = qt.QPlainTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMinimumHeight(110)
        lay.addWidget(self.info_text)
        self.widget = box
        self.refresh()

    # --- hành động (gọi được cả khi không có Qt: trả thông điệp) ---------
    def _selected_id(self) -> Optional[int]:
        st = self._ensure_step()
        if self.window_combo is None or self.window_combo.currentIndex < 0:
            return st.windows[-1].window_id if st.windows else None
        idx = int(self.window_combo.currentIndex)
        return st.windows[idx].window_id if 0 <= idx < len(st.windows) else None

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()

    def _report(self, msg: str) -> str:
        if self.info_text is not None:
            self.refresh(extra=msg)
        return msg

    def on_add(self) -> str:
        st = self._ensure_step()
        ctx = self.context_provider()
        center = tuple(float(x) for x in ctx.footprint.origin_lps)
        if ctx.teeth:
            center = tuple(0.5 * (a + b) for a, b in zip(ctx.teeth[0].mesial_lps, ctx.teeth[0].distal_lps))
        try:
            d = st.add_window(center, x_axis_lps=ctx.window_x_axis_lps, up_axis_lps=ctx.insertion_axis_lps)
        except GuideWindowStepError as exc:
            return self._report(f"LỖI: {exc}")
        self._changed()
        return self._report(f"Đã thêm cửa sổ #{d.window_id} (kích thước preset bsr_observed, cần bác sĩ chỉnh/duyệt)")

    def on_apply_size(self) -> str:
        st = self._ensure_step()
        wid = self._selected_id()
        if wid is None:
            return self._report("Chưa có cửa sổ")
        try:
            st.set_size(wid, [float(sp.value) for sp in self.size_spins])
        except GuideWindowStepError as exc:
            return self._report(f"LỖI: {exc}")
        self._changed()
        return self._report(f"Đã đổi kích thước cửa sổ #{wid}")

    def on_remove(self) -> str:
        st = self._ensure_step()
        wid = self._selected_id()
        if wid is None:
            return self._report("Chưa có cửa sổ")
        st.remove_window(wid)
        self._changed()
        return self._report(f"Đã xóa cửa sổ #{wid}")

    def on_auto(self) -> str:
        st = self._ensure_step()
        try:
            out = st.auto_generate(self.context_provider(), start_index=0)
        except GuideWindowStepError as exc:
            return self._report(f"LỖI: {exc}")
        self._changed()
        return self._report(f"Tự sinh {len(out)} cửa sổ (ESTIMATED: kích thước BSR L3, vị trí [CXM] — bác sĩ kiểm)")

    def on_build(self) -> str:
        st = self._ensure_step()
        try:
            res = st.build(self.context_provider())
            st.show_in_scene(res)
        except GuideWindowStepError as exc:
            return self._report(str(exc))
        return self._report("Đã dựng máng NHÁP (chưa duyệt)")

    def _on_select(self) -> None:
        st = self._ensure_step()
        wid = self._selected_id()
        if wid is None or not self.size_spins:
            return
        for w in st.windows:
            if w.window_id == wid:
                for sp, v in zip(self.size_spins, w.size_mm):
                    sp.blockSignals(True)
                    sp.setValue(v)
                    sp.blockSignals(False)

    def refresh(self, extra: str = "") -> None:
        if self.widget is None:
            return
        st = self._ensure_step()
        self.window_combo.blockSignals(True)
        self.window_combo.clear()
        for w in st.windows:
            self.window_combo.addItem(f"Cửa sổ #{w.window_id} ({w.source})")
        if st.windows:
            self.window_combo.setCurrentIndex(len(st.windows) - 1)
        self.window_combo.blockSignals(False)
        if not st.windows:
            for sp, v in zip(self.size_spins, st.default_size()):
                sp.setValue(v)
        self._on_select()
        lines = st.summary_lines()
        if extra:
            lines.append(extra)
        self.info_text.setPlainText("\n".join(lines))
