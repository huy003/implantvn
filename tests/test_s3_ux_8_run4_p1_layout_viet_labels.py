"""Regression tests for S3-UX-8 (Run #4 P1/P2 layout & Vietnamese label fixes).

Covers:
1. P1 #2: DrillProtocolPanel compact Vietnamese headers, full tooltips, min-height >= 175,
   and horizontal-scroll / ResizeToContents policy inside a 374px sidebar.
2. P1 #3: SinusPanel Caldwell-Luc QFormLayout wrapping & dynamic wrapped status height;
   StudioCaseQcDashboard drawer floor/scroll/button height preventing clipped 'Bước 7';
   StudioChrome auto-collapse on case switch, reopen, and active 'Kiểm định' tab.
3. P1 #4: Clean Vietnamese case labels in case_qc_dashboard meta header & studio_chrome
   _CASE_LABELS_VI; localized clinician QC reasons/tokens in ProstheticPanel (preserving
   machine diagnostics & UNKNOWN (QC_UNAVAILABLE)) and MultiImplantPanel (preserving
   QC_UNAVAILABLE); ProstheticPanel._input_key() invalidating last_ci_ratio_qc and
   last_custom_abutment_qc on draft_implant_pose / current_real_pose changes; Vietnamese
   MRML combo display labels keeping node IDs and internal node names untouched.
4. P2 #4: Multi-implant markup glyph down-scaling, slice projection off, and 2D MPR
   interaction ring suppression for R/G/Y slice views.
5. Python 3.9 AST cleanliness across all 6 edited UI files.
"""
from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_DIR = ROOT / "slicer" / "ImplantVN"
for _p in (str(ROOT), str(EXTENSION_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_CLEANUP_EXACT = frozenset({"qt", "ctk", "slicer", "vtk", "ImplantVNLib"})
_CLEANUP_PREFIXES = ("qt.", "ctk.", "slicer.", "vtk.", "ImplantVNLib.")

_EDITED_UI_FILES: Tuple[str, ...] = (
    "slicer/ImplantVN/ImplantVNLib/ui/drill_protocol_panel.py",
    "slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py",
    "slicer/ImplantVN/ImplantVNLib/ui/case_qc_dashboard.py",
    "slicer/ImplantVN/ImplantVNLib/ui/studio_chrome.py",
    "slicer/ImplantVN/ImplantVNLib/ui/prosthetic_panel.py",
    "slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py",
)


def _is_tracked(name: str) -> bool:
    return name in _CLEANUP_EXACT or name.startswith(_CLEANUP_PREFIXES)


@pytest.fixture(scope="module", autouse=True)
def _restore_sys_modules():
    before = {k: v for k, v in sys.modules.items() if _is_tracked(k)}
    parent_attrs = {k: set(vars(v).keys()) for k, v in before.items() if hasattr(v, "__dict__")}
    try:
        yield
    finally:
        for name in list(sys.modules):
            if _is_tracked(name):
                if name in before:
                    sys.modules[name] = before[name]
                else:
                    removed = sys.modules.pop(name, None)
                    if "." in name:
                        parent_name, child_name = name.rsplit(".", 1)
                        parent_mod = before.get(parent_name)
                        if (
                            parent_mod is not None
                            and child_name not in parent_attrs.get(parent_name, set())
                            and getattr(parent_mod, child_name, None) is removed
                        ):
                            delattr(parent_mod, child_name)
        for name, mod in before.items():
            if name not in sys.modules:
                sys.modules[name] = mod


class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: List[Callable[..., Any]] = []

    def connect(self, cb: Callable[..., Any]) -> None:
        self._cbs.append(cb)

    def disconnect(self, cb: Callable[..., Any]) -> None:
        self._cbs = [x for x in self._cbs if x is not cb]

    def emit(self, *args: Any) -> None:
        for cb in list(self._cbs):
            cb(*args)


class _FakeWidget:
    NoFrame = 0

    def __init__(self, text: str = "", parent: Any = None) -> None:
        self.parent = parent
        self.text = str(text)
        self.object_name = ""
        self.tooltip = ""
        self.stylesheet = ""
        self.visible = True
        self.enabled = True
        self.checked = False
        self.collapsed = False
        self.word_wrap = False
        self.text_format: Any = None
        self.min_height: Optional[int] = None
        self.max_height: Optional[int] = None
        self.size_policy: Optional[Tuple[Any, Any]] = None
        self.v_scroll_policy: Any = None
        self.h_scroll_policy: Any = None
        self.resizable: Optional[bool] = None
        self.frame_shape: Any = None
        self.inner_widget: Any = None
        self.auto_fill: Optional[bool] = None
        self.update_geom_count = 0
        self.properties: Dict[str, Any] = {}
        self.clicked = _FakeSignal()
        self.toggled = _FakeSignal()
        self.currentChanged = _FakeSignal()
        self.textChanged = _FakeSignal()
        self.currentIndexChanged = _FakeSignal()
        self.valueChanged = _FakeSignal()
        self.currentIndex = 0
        self.value = 0.0
        self.deleted = False

    def setText(self, val: str) -> None:
        self.text = str(val)

    def setObjectName(self, name: str) -> None:
        self.object_name = str(name)

    def setToolTip(self, tip: str) -> None:
        self.tooltip = str(tip)

    def setStyleSheet(self, qss: str) -> None:
        self.stylesheet = str(qss)

    def setVisible(self, flag: bool) -> None:
        self.visible = bool(flag)

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setCheckable(self, _flag: bool) -> None:
        pass

    def setChecked(self, flag: bool) -> None:
        val = bool(flag)
        if val != self.checked:
            self.checked = val
            self.toggled.emit(val)

    def click(self) -> None:
        self.checked = not self.checked
        self.clicked.emit(False)
        self.toggled.emit(self.checked)

    def setFixedHeight(self, h: int) -> None:
        self.min_height = int(h)
        self.max_height = int(h)

    def setMinimumHeight(self, h: int) -> None:
        self.min_height = int(h)

    def setMaximumHeight(self, h: int) -> None:
        self.max_height = int(h)

    def setSizePolicy(self, h: Any, v: Any) -> None:
        self.size_policy = (h, v)

    def setWordWrap(self, flag: bool) -> None:
        self.word_wrap = bool(flag)

    def setTextFormat(self, fmt: Any) -> None:
        self.text_format = fmt

    def setVerticalScrollBarPolicy(self, pol: Any) -> None:
        self.v_scroll_policy = pol

    def setHorizontalScrollBarPolicy(self, pol: Any) -> None:
        self.h_scroll_policy = pol

    def setWidgetResizable(self, flag: bool) -> None:
        self.resizable = bool(flag)

    def setFrameShape(self, shape: int) -> None:
        self.frame_shape = shape

    def setWidget(self, w: Any) -> None:
        self.inner_widget = w

    def setAutoFillBackground(self, flag: bool) -> None:
        self.auto_fill = bool(flag)

    def setProperty(self, name: str, val: Any) -> None:
        self.properties[name] = val

    def updateGeometry(self) -> None:
        self.update_geom_count += 1

    def setWindowTitle(self, title: str) -> None:
        self._window_title = title

    def clear(self) -> None:
        self.text = ""

    def connect(self, *_a: Any, **_kw: Any) -> None:
        pass

    def disconnect(self, *_a: Any, **_kw: Any) -> None:
        pass

    def deleteLater(self) -> None:
        self.deleted = True

    def addItems(self, _items: Any) -> None:
        pass

    def setCurrentIndex(self, idx: int) -> None:
        self.currentIndex = int(idx)


class _FakeLayout:
    WrapAllRows = 1

    def __init__(self, _parent: Any = None) -> None:
        self.items: List[Any] = []
        self.margins: Any = None
        self.spacing: Any = None
        self.v_spacing: Any = None
        self.h_spacing: Any = None
        self.row_wrap_policy: Any = None

    def setContentsMargins(self, *args: Any) -> None:
        self.margins = args

    def setSpacing(self, s: int) -> None:
        self.spacing = s

    def setVerticalSpacing(self, s: int) -> None:
        self.v_spacing = s

    def setHorizontalSpacing(self, s: int) -> None:
        self.h_spacing = s

    def setRowWrapPolicy(self, p: Any) -> None:
        self.row_wrap_policy = p

    def addWidget(self, w: Any, *_a: Any) -> None:
        self.items.append(w)

    def addLayout(self, lay: Any) -> None:
        self.items.append(lay)

    def addRow(self, *args: Any) -> None:
        self.items.extend(args)

    def addStretch(self, _s: int = 1) -> None:
        pass


# ---------------------------------------------------------------------------
# 1. P1 #2: DrillProtocolPanel compact headers, tooltips & table sizing
# ---------------------------------------------------------------------------
def test_p1_2_drill_protocol_table_compact_headers_tooltips_and_sidebar_sizing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import drill_protocol_panel as dpp

    class _Header:
        def __init__(self) -> None:
            self.hidden = False
            self.stretch_last = True
            self.default_section_size: Optional[int] = None
            self.min_section_size: Optional[int] = None
            self.alignment: Any = None
            self.resize_mode: Any = None

        def hide(self) -> None:
            self.hidden = True

        def setDefaultSectionSize(self, px: int) -> None:
            self.default_section_size = int(px)

        def setStretchLastSection(self, flag: bool) -> None:
            self.stretch_last = bool(flag)

        def setMinimumSectionSize(self, px: int) -> None:
            self.min_section_size = int(px)

        def setDefaultAlignment(self, align: Any) -> None:
            self.alignment = align

        def setSectionResizeMode(self, mode: Any) -> None:
            self.resize_mode = mode

    class _TableItem:
        def __init__(self, text: str) -> None:
            self.text = text
            self.tooltip = ""

        def setToolTip(self, tip: str) -> None:
            self.tooltip = tip

    class _Table(_FakeWidget):
        def __init__(self) -> None:
            super().__init__()
            self.rowCount = 0
            self.columnCount = 0
            self.headers: List[str] = []
            self.header_items: Dict[int, _TableItem] = {}
            self.cells: Dict[Tuple[int, int], _TableItem] = {}
            self.h_scroll_mode: Any = None
            self.elide_mode: Any = None
            self.resized_cols = 0
            self.resized_rows = 0
            self._vh = _Header()
            self._hh = _Header()

        def setEditTriggers(self, _v: Any) -> None:
            pass

        def setSelectionBehavior(self, _v: Any) -> None:
            pass

        def setSelectionMode(self, _v: Any) -> None:
            pass

        def setSortingEnabled(self, _v: bool) -> None:
            pass

        def verticalHeader(self) -> _Header:
            return self._vh

        def horizontalHeader(self) -> _Header:
            return self._hh

        def setHorizontalScrollMode(self, mode: Any) -> None:
            self.h_scroll_mode = mode

        def setTextElideMode(self, mode: Any) -> None:
            self.elide_mode = mode

        def setColumnCount(self, n: int) -> None:
            self.columnCount = int(n)

        def setRowCount(self, n: int) -> None:
            self.rowCount = int(n)

        def setHorizontalHeaderLabels(self, labels: List[str]) -> None:
            self.headers = list(labels)

        def setHorizontalHeaderItem(self, col: int, item: _TableItem) -> None:
            self.header_items[col] = item

        def setItem(self, row: int, col: int, item: _TableItem) -> None:
            self.cells[(row, col)] = item

        def resizeColumnsToContents(self) -> None:
            self.resized_cols += 1

        def resizeRowsToContents(self) -> None:
            self.resized_rows += 1

        def setCurrentCell(self, _r: int, _c: int) -> None:
            pass

    fake_qt = ModuleType("qt")
    fake_qt.Qt = NS(PlainText=0, ScrollBarAsNeeded=1, ElideNone=3, AlignCenter=4)
    fake_qt.QAbstractItemView = NS(NoEditTriggers=0, SelectRows=1, SingleSelection=1, ScrollPerPixel=2)
    fake_qt.QHeaderView = NS(ResizeToContents=3)
    fake_qt.QSizePolicy = NS(Ignored=0, Fixed=1, Expanding=2, Preferred=3)
    fake_qt.QWidget = _FakeWidget
    fake_qt.QLabel = _FakeWidget
    fake_qt.QVBoxLayout = _FakeLayout
    fake_qt.QTableWidget = _Table
    fake_qt.QTableWidgetItem = _TableItem
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    panel = dpp.DrillProtocolPanel()
    try:
        tbl = panel.table
        assert tbl.min_height >= 175
        assert tbl.h_scroll_policy == fake_qt.Qt.ScrollBarAsNeeded
        assert tbl.h_scroll_mode == fake_qt.QAbstractItemView.ScrollPerPixel
        assert tbl.elide_mode == fake_qt.Qt.ElideNone
        assert tbl._hh.stretch_last is False
        assert tbl._hh.resize_mode == fake_qt.QHeaderView.ResizeToContents
        assert tbl._vh.hidden is True
        assert tbl._vh.default_section_size == 26
        assert tbl.headers == ["#", "Mã", "Loại", "Ø (mm)", "Dài", "Sâu", "Chóp", "Cữ"]
        for col, item in tbl.header_items.items():
            assert item.tooltip and len(item.tooltip) > len(item.text), col

        # Compact RPM mapping supported too
        assert dpp._compact_drill_header("RPM")[0] == "RPM"
        assert "vòng/phút" in dpp._compact_drill_header("rpm")[1]

        # Refresh preserves compact headers + tooltips + row/col resize
        monkeypatch.setattr(dpp, "build_drilling_sequence", lambda *_a, **_kw: object())
        monkeypatch.setattr(
            dpp,
            "build_drill_protocol_table",
            lambda _seq: {
                "title": "ESTIMATED · Kit",
                "source": "sim",
                "headers": [
                    "Bước",
                    "Mã mũi",
                    "Loại",
                    "Ø (mm)",
                    "Dài làm việc (mm)",
                    "Sâu danh định (mm)",
                    "Sâu tới chóp mũi (mm)",
                    "Cao cữ (mm)",
                ],
                "rows": [
                    [str(i), f"D{i}", "xoắn", "2.0", "16", "10", "11", "6"]
                    for i in range(1, 5)
                ],
            },
        )
        monkeypatch.setattr(dpp, "evaluate_drilling_sequence_with_preset", lambda *_a, **_kw: (None, None, None))
        monkeypatch.setattr(dpp, "format_drill_sequence_qc_status", lambda *_a, **_kw: "QC nháp")
        panel.refresh(None, None, None, None, opening_direction_lps=(0.0, 0.0, 1.0))
        assert tbl.headers == ["#", "Mã", "Loại", "Ø (mm)", "Dài", "Sâu", "Chóp", "Cữ"]
        assert tbl.header_items[4].tooltip == "Chiều dài làm việc của mũi khoan (mm)"
        assert tbl.header_items[5].tooltip == "Độ sâu khoan danh định qua ống dẫn (mm)"
        assert tbl.rowCount == 4
        assert tbl.resized_cols >= 1
        assert tbl.resized_rows >= 1
    finally:
        panel.dispose()


# ---------------------------------------------------------------------------
# 2. P1 #3: SinusPanel Caldwell-Luc wrapping + QC drawer height & auto-collapse
# ---------------------------------------------------------------------------
def test_p1_3_sinus_window_box_wrapping_and_dynamic_status_height(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import sinus_panel as sp

    forms: List[_FakeLayout] = []

    class _Form(_FakeLayout):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self.parent = parent
            forms.append(self)

    fake_qt = ModuleType("qt")
    fake_qt.Qt = NS(PlainText=0)
    fake_qt.QSizePolicy = NS(Ignored=0, Fixed=1, Expanding=2, Preferred=3, Minimum=4)
    fake_qt.QFormLayout = _Form
    fake_qt.QVBoxLayout = _FakeLayout
    fake_qt.QHBoxLayout = _FakeLayout
    fake_qt.QGroupBox = _FakeWidget
    fake_qt.QWidget = _FakeWidget
    fake_qt.QLabel = _FakeWidget
    fake_qt.QLineEdit = _FakeWidget
    fake_qt.QComboBox = _FakeWidget
    fake_qt.QPushButton = _FakeWidget
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    monkeypatch.setitem(sys.modules, "slicer", NS(mrmlScene=object()))
    monkeypatch.setattr(sp.SinusPanel, "refresh", lambda self: None)

    panel = sp.SinusPanel(lambda: None)
    win_forms = [f for f in forms if f.parent is panel._window_box]
    assert len(win_forms) == 1
    wf = win_forms[0]
    assert wf.row_wrap_policy == _FakeLayout.WrapAllRows
    assert wf.margins == (8, 10, 8, 10)
    assert wf.v_spacing == 6
    assert wf.h_spacing == 6
    assert panel._window_box.size_policy == (fake_qt.QSizePolicy.Ignored, fake_qt.QSizePolicy.Minimum)
    assert panel._window_status.word_wrap is True
    assert panel._window_status.size_policy == (fake_qt.QSizePolicy.Ignored, fake_qt.QSizePolicy.Minimum)

    long_status = (
        "QC cửa sổ mở xoang bên: CHƯA ĐỦ DỮ LIỆU\n"
        "Cần bác sĩ đo trực tiếp bề dày thành xương ngoài và kiểm tra mạch máu trước khi tiếp cận."
    )
    panel._clear_lateral_window_qc(text=long_status)
    assert panel._window_status.text == long_status
    assert panel._window_status.min_height is not None and panel._window_status.min_height >= 44
    assert panel._window_status.update_geom_count >= 1

    panel._clear_lateral_window_qc(text="")
    assert panel._window_status.min_height == 0


def test_p1_3_qc_dashboard_drawer_height_and_auto_collapse_on_case_switch_and_audit_tab() -> None:
    from ImplantVNLib.ui import case_qc_dashboard as qcd
    from ImplantVNLib.ui import studio_chrome as chrome

    fake_qt = NS(
        Qt=NS(ScrollBarAsNeeded=1, ScrollBarAlwaysOff=2),
        QSizePolicy=NS(Ignored=0, Fixed=1, Expanding=2, Preferred=3, Minimum=4),
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QScrollArea=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )

    drawer = qcd.StudioCaseQcDashboard(qt_module=fake_qt, max_height=280)
    assert drawer.widget.max_height == 280
    assert drawer.widget.min_height == 260
    assert drawer.cards_scroll.min_height == 180
    assert drawer.cards_scroll.v_scroll_policy == fake_qt.Qt.ScrollBarAsNeeded
    assert drawer.cards_scroll.h_scroll_policy == fake_qt.Qt.ScrollBarAlwaysOff
    assert drawer.card_rows["implant_bone"]["nav_btn"].min_height >= 22
    assert drawer.card_rows["implant_bone"]["nav_btn"].size_policy == (
        fake_qt.QSizePolicy.Fixed,
        fake_qt.QSizePolicy.Fixed,
    )

    class _FakeTabs:
        def __init__(self) -> None:
            self._idx = 0
            self._labels = ["Quy trình", "Kiểm định / Audit", "AI Đề xuất (Nháp)"]
            self.currentChanged = _FakeSignal()

        @property
        def currentIndex(self) -> int:
            return self._idx

        def tabText(self, idx: int) -> str:
            return self._labels[idx]

        def setCurrentIndex(self, idx: int) -> None:
            self._idx = int(idx)
            self.currentChanged.emit(self._idx)

    tabs = _FakeTabs()
    b_lower = NS(case_key="real_lower", case_id="L1", pathway="mandible", is_clinic=False)
    b_upper = NS(case_key="real_upper", case_id="U1", pathway="maxilla", is_clinic=False)
    b_lower_reopen = NS(case_key="real_lower", case_id="L1", pathway="mandible", is_clinic=False)
    session = NS(demo_bundle=b_lower, is_clinic_case=lambda: False)
    listeners: List[Callable[[], Any]] = []
    shell = NS(
        session=session,
        _tabs=tabs,
        chairside=NS(advanced=NS(checked=False, toggled=_FakeSignal())),
        add_refresh_listener=listeners.append,
        remove_refresh_listener=lambda cb: listeners.remove(cb) if cb in listeners else None,
    )
    ctrl = chrome.StudioChrome(
        _FakeWidget(),
        shell,
        NS(setLayout=lambda _v: None),
        None,
        qt_module=fake_qt,
    )
    try:
        ctrl.sync()
        assert ctrl.qc_drawer.widget.visible is False
        # Opens cleanly on Quy trình tab (index 0)
        assert ctrl.toggle_qc_dashboard(True) is True
        assert ctrl.qc_drawer.widget.visible is True
        assert ctrl.topbar.qc_btn.checked is True

        # Auto-collapses on case switch real_lower -> real_upper
        session.demo_bundle = b_upper
        ctrl.sync()
        assert ctrl._show_qc_drawer is False
        assert ctrl.qc_drawer.widget.visible is False
        assert ctrl.topbar.qc_btn.checked is False

        # Opens again, then auto-collapses on reopen (new bundle instance with same case_key)
        assert ctrl.toggle_qc_dashboard(True) is True
        session.demo_bundle = b_lower_reopen
        ctrl.sync()
        assert ctrl._show_qc_drawer is False
        assert ctrl.qc_drawer.widget.visible is False

        # Opens on Quy trình tab, then auto-collapses when switching to Kiểm định / Audit tab
        assert ctrl.toggle_qc_dashboard(True) is True
        tabs.setCurrentIndex(1)
        assert ctrl._show_qc_drawer is False
        assert ctrl.qc_drawer.widget.visible is False
        assert ctrl.topbar.qc_btn.checked is False

        # Refuses duplicate top drawer while Kiểm định tab stays active
        assert ctrl.toggle_qc_dashboard(True) is False
        assert ctrl.qc_drawer.widget.visible is False

        # Switching back to Quy trình allows opening top drawer again
        tabs.setCurrentIndex(0)
        assert ctrl.toggle_qc_dashboard(True) is True
        assert ctrl.qc_drawer.widget.visible is True
    finally:
        ctrl.dispose()
    assert tabs.currentChanged._cbs == []


# ---------------------------------------------------------------------------
# 3. P1 #4: Clean Vietnamese labels, token localization & pose invalidation
# ---------------------------------------------------------------------------
def test_p1_4_case_labels_vi_and_qc_meta_header_hide_raw_bundle_keys() -> None:
    from ImplantVNLib.ui import case_qc_dashboard as qcd
    from ImplantVNLib.ui import studio_chrome as chrome

    assert chrome._CASE_LABELS_VI["real_lower"] == "Hàm dưới (Ca mẫu)"
    assert chrome._CASE_LABELS_VI["real_upper"] == "Hàm trên (Ca mẫu)"
    # Legacy V2-55 / S3-UX-3 pins preserved
    lower_s = NS(demo_bundle=NS(case_key="real_lower", pathway="mandible"), is_clinic_case=lambda: False)
    upper_s = NS(demo_bundle=NS(case_key="real_upper", pathway="maxilla"), is_clinic_case=lambda: False)
    assert chrome.format_case_status(lower_s) == "real_lower · Hàm dưới"
    assert chrome.format_case_clinician_label(lower_s) == "Ca mẫu hàm dưới"

    st_lower = qcd.build_case_qc_dashboard_state(lower_s)
    st_upper = qcd.build_case_qc_dashboard_state(upper_s)
    meta_lower = qcd._format_meta_label_vi(st_lower)
    meta_upper = qcd._format_meta_label_vi(st_upper)
    assert meta_lower.startswith("Hàm dưới (Ca mẫu) · ")
    assert meta_upper.startswith("Hàm trên (Ca mẫu) · ")
    assert "real_lower" not in meta_lower
    assert "real_upper" not in meta_upper
    assert "Hàm dưới · Hàm dưới" not in meta_lower


def test_p1_4_prosthetic_panel_localization_and_pose_drag_invalidation() -> None:
    from ivn.phi_f06_guard import validate_clean_identifier
    from ImplantVNLib.ui import prosthetic_panel as pp

    raw_abt = (
        "QC trụ phục hình Ti-base: FAIL · draft_ai · nguồn bsr_observed · bone_level · "
        "Lý do: MARGIN_EXPOSED_SUPRAGINGIVAL, INDEXING_CLEARANCE_UNVERIFIED, "
        "SOFT_TISSUE_OVERCOMPRESSION"
    )
    vi_abt = pp._localize_prosthetic_qc_text_vi(raw_abt)
    for raw_tok in (
        "MARGIN_EXPOSED_SUPRAGINGIVAL",
        "INDEXING_CLEARANCE_UNVERIFIED",
        "SOFT_TISSUE_OVERCOMPRESSION",
        "bsr_observed",
        "bone_level",
        "draft_ai",
    ):
        assert raw_tok not in vi_abt, raw_tok
    assert "viền đường hoàn tất lộ trên nướu ngoài dự kiến" in vi_abt
    assert "khe chống xoay chưa được xác minh" in vi_abt
    assert "cổ trụ ép mô mềm quá mức" in vi_abt
    for line in vi_abt.splitlines():
        assert "/" not in line
        assert validate_clean_identifier(line, field_name="vi_line", ascii_only=False, max_len=1024) == line

    # Preserves UNKNOWN (QC_UNAVAILABLE) and ANATOMICAL_CI_RATIO_EXCEEDED for legacy tests
    assert pp._localize_prosthetic_qc_text_vi("UNKNOWN (QC_UNAVAILABLE)") == "UNKNOWN (QC_UNAVAILABLE)"
    ci_txt = pp._localize_prosthetic_qc_text_vi(
        "Lý do: ANATOMICAL_CI_RATIO_EXCEEDED · nguồn ivn_estimated_no_bsr_formula",
        preserve_ci_codes=True,
    )
    assert "tỷ lệ mão-implant giải phẫu vượt ngưỡng" in ci_txt
    assert "ANATOMICAL_CI_RATIO_EXCEEDED" in ci_txt
    assert "ivn_estimated_no_bsr_formula" not in ci_txt

    # Persona C: changing draft_implant_pose in demo_mode immediately invalidates both QC caches
    pose_a = NS(platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, -1.0))
    pose_b = NS(platform_lps=(1.0, 0.0, 0.0), axis_lps=(0.0, 0.0, -1.0))
    session = NS(
        demo_bundle=object(),
        demo_mode=True,
        current_step=6,
        real_fdi_confirmed=46,
        draft_implant_pose=pose_a,
        current_real_pose=lambda: pose_a,
        is_real_case=lambda: True,
    )
    pan = pp.ProstheticPanel.__new__(pp.ProstheticPanel)
    pan.session = session
    pan._ios_provider = lambda: None
    pan._inputs = pan._input_key()
    pan._auto_note = _FakeWidget()
    pan.widget = None
    pan.report_text = None
    pan._tibase_node = None
    pan._tibase_auto = False
    pan._draft_nodes = {}
    pan._print_future = None
    pan._ios_observers = []
    pan._drop_crown = Mock()
    pan._drop_print = Mock()
    pan._drop_custom_abutment_qc = Mock()
    pan._drop_margin_preview = Mock()
    pan._unwatch_ios = Mock()
    pan.dispose = Mock()
    pan.last_ci_ratio_qc = object()
    pan.last_custom_abutment_qc = object()

    session.draft_implant_pose = pose_b
    pan.refresh()
    pan.dispose.assert_called_once()


def test_p1_4_multi_implant_reason_localization_and_mrml_display_labels() -> None:
    from ImplantVNLib.ui import multi_implant_panel as mip

    raw_pap = (
        "QC mào xương: UNKNOWN · draft_ai · nguồn bsr_observed · bone_level · "
        "Lý do: PLATFORM_SINK_TOO_SHALLOW, PLATFORM_SINK_TOO_DEEP, "
        "PAPILLA_EVIDENCE_UNAVAILABLE, PAPILLA_EVIDENCE_UNVERIFIED, "
        "BUCCAL_DIRECTION_UNVERIFIED"
    )
    vi_pap = mip._format_clinician_vi_text(raw_pap)
    for tok in (
        "PLATFORM_SINK_TOO_SHALLOW",
        "PLATFORM_SINK_TOO_DEEP",
        "PAPILLA_EVIDENCE_UNAVAILABLE",
        "PAPILLA_EVIDENCE_UNVERIFIED",
        "BUCCAL_DIRECTION_UNVERIFIED",
        "bsr_observed",
        "bone_level",
        "draft_ai",
    ):
        assert tok not in vi_pap, tok
    assert "bệ implant đặt quá nông trên mào xương" in vi_pap
    assert "bệ implant đặt quá sâu dưới mào xương" in vi_pap
    assert "chưa có dữ liệu đánh giá gai nướu" in vi_pap
    assert "bằng chứng gai nướu chưa được xác minh" in vi_pap
    assert "chưa xác minh hướng má ngoài" in vi_pap
    assert "QC_UNAVAILABLE" in mip._format_clinician_vi_text("UNKNOWN (QC_UNAVAILABLE)")

    # MRML combo display labels localized without mutating node ID or GetName()
    expected = {
        "axis": "Mốc hướng lắp (3 điểm)",
        "buccal": "Mốc hướng má ngoài (2 điểm)",
        "centers": "Tâm từng đơn vị mão",
        "samples": "Điểm thành trong Ti-base",
        "gingiva": "Lưới nướu",
        "opposing": "Lưới hàm đối",
        "left": "Răng kề đầu",
        "right": "Răng kề cuối",
    }
    for raw_name, vi_label in expected.items():
        assert mip.format_mrml_node_label_vi(raw_name) == vi_label

    class _FakeLineEdit:
        def __init__(self) -> None:
            self.text = ""
            self.read_only = False
            self.blocked = False

        def setReadOnly(self, flag: bool) -> None:
            self.read_only = bool(flag)

        def blockSignals(self, flag: bool) -> None:
            self.blocked = bool(flag)

        def setText(self, val: str) -> None:
            self.text = val

    le = _FakeLineEdit()
    inner = NS(editable=False, setEditable=lambda f: setattr(inner, "editable", bool(f)), lineEdit=lambda: le)
    box = _FakeWidget()
    box.comboBox = lambda: inner
    fake_node = NS(GetID=lambda: "vtkMRMLMarkupsFiducialNode_7", GetName=lambda: "samples")

    mp = object.__new__(mip.MultiImplantPanel)
    mp._disposed = False
    mp._qt = NS(QTimer=NS(singleShot=lambda _ms, fn: fn()))
    mp._node_display_labels = {}
    mp._node_combo_delegates = {}
    mp._configure_mrml_combo_vi(mp._qt, box, "samples")
    mp._sync_mrml_combo_display_vi("samples", fake_node, box)
    assert fake_node.GetID() == "vtkMRMLMarkupsFiducialNode_7"
    assert fake_node.GetName() == "samples"
    assert mp._node_display_labels["samples"] == "Điểm thành trong Ti-base"
    assert le.read_only is True
    assert le.text == "Điểm thành trong Ti-base"
    assert box.tooltip == "Điểm thành trong Ti-base"


# ---------------------------------------------------------------------------
# 4. P2 #4: Multi-implant MPR ring glyphs scaled down & transform ring hidden
# ---------------------------------------------------------------------------
def test_p2_4_multi_implant_markup_glyph_downscale_and_mpr_ring_suppression() -> None:
    from ImplantVNLib.ui import multi_implant_panel as mip

    calls: List[Tuple[str, Any]] = []
    disp = NS(
        SetTextScale=lambda v: calls.append(("text_scale", v)),
        SetPropertiesLabelVisibility=lambda v: calls.append(("prop_lbl", v)),
        SetPointLabelsVisibility=lambda v: calls.append(("pt_lbl", v)),
        SetUseGlyphScale=lambda v: calls.append(("use_glyph_scale", v)),
        SetGlyphSize=lambda v: calls.append(("glyph_size", v)),
        SetSliceProjection=lambda v: calls.append(("slice_proj", v)),
        SetOpacity=lambda v: calls.append(("opacity", v)),
    )
    node = NS(GetDisplayNode=lambda: disp)

    for key in ("axis", "centers", "samples"):
        calls.clear()
        mip._quiet_markups_display(node, key)
        assert ("text_scale", 0.0) in calls
        assert ("prop_lbl", False) in calls
        assert ("pt_lbl", False) in calls
        assert ("use_glyph_scale", False) in calls
        assert ("glyph_size", mip._MARKUP_GLYPH_SIZE_MM) in calls
        assert ("slice_proj", False) in calls
        assert ("opacity", mip._MARKUP_OPACITY) in calls

    # 'buccal' keeps text labels untouched (legacy Run #2 contract) while still scaling MPR glyphs down
    assert "buccal" not in mip._QUIET_MARKUPS_KEYS
    calls.clear()
    mip._quiet_markups_display(node, "buccal")
    assert calls == []
    mip._scale_down_markup_glyphs(node, "buccal")
    assert ("use_glyph_scale", False) in calls
    assert ("glyph_size", mip._MARKUP_GLYPH_SIZE_MM) in calls
    assert ("slice_proj", False) in calls
    assert ("opacity", mip._MARKUP_OPACITY) in calls
    assert all(name not in ("text_scale", "prop_lbl", "pt_lbl") for name, _ in calls)

    # Fallback SetGlyphScale when SetUseGlyphScale/SetGlyphSize unavailable
    scale_calls: List[float] = []
    disp_legacy = NS(SetGlyphScale=scale_calls.append)
    mip._quiet_markups_display(NS(GetDisplayNode=lambda: disp_legacy), "samples")
    assert scale_calls == [mip._MARKUP_GLYPH_SCALE_PCT]

    # _handles suppresses 2D MPR transform interaction rings on both secondary & primary editors
    ring_calls: List[Tuple[str, bool]] = []

    def _make_scene(tag: str) -> Any:
        tdisp = NS(
            SetEditorSliceIntersectionVisibility=lambda v: ring_calls.append((tag, bool(v))),
            SetEditorScalingSliceEnabled=lambda _v: None,
        )
        return NS(
            set_handles_visible=lambda _v: None,
            transform_node=NS(GetDisplayNode=lambda: tdisp),
        )

    primary_ed = NS(scene=_make_scene("primary"))
    sec_ed = NS(scene=_make_scene("secondary"))
    mp = object.__new__(mip.MultiImplantPanel)
    mp.active = lambda: True
    mp.drag_selected = NS(checked=True)
    mp.editors = {45: sec_ed}
    mp.editor = primary_ed
    mp.owner = NS(editor=primary_ed, handles_check=NS(checked=True), _handles_allowed=lambda _e: True)
    mp._handles(0)
    assert ("secondary", False) in ring_calls
    assert ("primary", False) in ring_calls


# ---------------------------------------------------------------------------
# 5. Python 3.9 AST syntax cleanliness across all 6 edited UI files
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rel_path", _EDITED_UI_FILES)
def test_edited_ui_files_parse_py39_ast(rel_path: str) -> None:
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path, feature_version=(3, 9))
    assert isinstance(tree, ast.Module)
