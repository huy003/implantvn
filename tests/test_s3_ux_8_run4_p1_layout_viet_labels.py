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
    "slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py",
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
    monkeypatch.setitem(sys.modules, "ctk", ModuleType("ctk"))  # headless ctk lacking ctkCollapsibleButton
    monkeypatch.setitem(sys.modules, "slicer", NS(mrmlScene=object()))
    monkeypatch.setattr(sp.SinusPanel, "refresh", lambda self: None)

    panel = sp.SinusPanel(lambda: None)
    assert isinstance(panel._draft, _FakeWidget)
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
    assert "bệ implant đặt quá sâu dưới mào xương" in vi_pap
    assert "chưa có dữ liệu đánh giá gai nướu" in vi_pap
    assert "bằng chứng gai nướu chưa được xác minh" in vi_pap
    assert "chưa xác minh hướng má ngoài" in vi_pap
    assert "QC_UNAVAILABLE" in mip._format_clinician_vi_text("UNKNOWN (QC_UNAVAILABLE)")

    # P1-4: Exact clinically accurate translations (no overstated position claims)
    assert mip._format_clinician_vi_text("PLATFORM_SINK_TOO_SHALLOW") == "Độ chìm bệ implant chưa đạt mức tối thiểu"
    assert "trên mào xương" not in mip._format_clinician_vi_text("PLATFORM_SINK_TOO_SHALLOW")
    assert (
        mip._format_clinician_vi_text("TISSUE_LEVEL_COLLAR_SUBMERGED")
        == "Chiều cao phần cổ trụ trên mào xương chưa đủ"
    )
    assert "bị chìm dưới mào xương" not in mip._format_clinician_vi_text("TISSUE_LEVEL_COLLAR_SUBMERGED")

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
# 5. Astra R2 audit regression tests (P0-1, P1-1, P1-2, P1-3, P1-5, P2-1)
# ---------------------------------------------------------------------------
def test_r2_p0_1_and_p2_1_mrml_phi_f06_html_sanitization_and_rename_observer() -> None:
    from ImplantVNLib.ui import multi_implant_panel as mip

    # P0-1: Reject PHI, DICOM tags, paths, F06 HU claims, HTML/rich-text, and EvilStr subclasses
    bad_inputs = (
        "PatientID=PAT-9988",
        "PatientName=NGUYEN_VAN_A",
        "C:\\clinic\\secret_pat.stl",
        "/Users/clinic/pat.nii.gz",
        "HU 850",
        "Độ xám: 850",
        "<script>alert(1)</script>",
        "<b>secret_node</b>",
        "ok&lt;img&gt;",
        "line1\nline2",
    )
    for bad in bad_inputs:
        out_m = mip.format_mrml_node_label_vi(bad, slot_key="gingiva", safe_index=2)
        assert out_m == "Lưới mô hình #2", (bad, out_m)
        out_p = mip.format_mrml_node_label_vi(bad, slot_key="samples", safe_index=3)
        assert out_p == "Điểm đánh dấu #3", (bad, out_p)

    # Clean non-sensitive identifier remains allowed as plain text
    assert mip.format_mrml_node_label_vi("Moc_A1", slot_key="samples", safe_index=1) == "Moc_A1"

    # Popup delegate shares exact panel _safe_index_for_node_id via UIDRole/UserRole (even for duplicate rejected names!)
    class _BaseDel:
        def initStyleOption(self, _option: Any, _index: Any) -> None:
            pass

        def displayText(self, value: Any, _locale: Any) -> str:
            return str(value)

    class _FakeIndex:
        def __init__(self, text: str, uid: Optional[str], row: int = 0) -> None:
            self._text = text
            self._uid = uid
            self._row = row

        def row(self) -> int:
            return self._row

        def data(self, role: Any) -> Any:
            if role == 256:  # Real Slicer 5.8.1 PythonQt: Qt.UserRole returns None!
                return None
            if role == 257:  # Real Slicer 5.8.1 PythonQt: Qt.UserRole + 1 holds MRML node ID!
                return self._uid
            return self._text

    class _FakeLineEdit:
        def __init__(self) -> None:
            self.text = ""
            self.read_only = False

        def setReadOnly(self, flag: bool) -> None:
            self.read_only = bool(flag)

        def blockSignals(self, _flag: bool) -> None:
            pass

        def setText(self, val: str) -> None:
            self.text = val

    pending_timers: List[Callable[[], Any]] = []
    le = _FakeLineEdit()
    inner = NS(
        editable=False,
        setEditable=lambda f: setattr(inner, "editable", bool(f)),
        lineEdit=lambda: le,
        view=lambda: view_stub,
    )
    view_stub = NS(delegate=None, setItemDelegate=lambda d: setattr(view_stub, "delegate", d))
    box = _FakeWidget()
    box.comboBox = lambda: inner
    cur_holder: Dict[str, Any] = {"node": None}
    box.currentNode = lambda: cur_holder["node"]

    shared_mp = object.__new__(mip.MultiImplantPanel)
    shared_mp._disposed = False
    shared_mp._qt = NS(
        Qt=NS(UserRole=256, DisplayRole=0),
        QStyledItemDelegate=_BaseDel,
        QTimer=NS(singleShot=lambda _ms, fn: pending_timers.append(fn)),
    )
    shared_mp.nodes = {"gingiva": box}
    shared_mp._node_display_labels = {}
    shared_mp._node_combo_delegates = {}
    shared_mp._node_safe_indices = {}
    shared_mp._combo_node_observers = {}
    shared_mp._syncing_combo_display = False
    shared_mp._configure_mrml_combo_vi(shared_mp._qt, box, "gingiva")
    delegate = view_stub.delegate
    assert delegate is not None

    rej_a = NS(GetID=lambda: "vtkMRMLModelNode_A", GetName=lambda: "PatientID=777")
    rej_b = NS(GetID=lambda: "vtkMRMLModelNode_B", GetName=lambda: "PatientID=777")  # duplicate rejected name!
    rej_c = NS(GetID=lambda: "vtkMRMLModelNode_C", GetName=lambda: "<b>HU 900</b>")

    # Select combo nodes first -> #1, #2, #3
    combo_labels = []
    for n in (rej_a, rej_b, rej_c):
        cur_holder["node"] = n
        shared_mp._sync_mrml_combo_display_vi("gingiva", n, box)
        combo_labels.append(le.text)
    assert combo_labels == ["Lưới mô hình #1", "Lưới mô hình #2", "Lưới mô hình #3"]

    # Popup initStyleOption MUST return the EXACT same #N index for every node (including duplicate rejected name!)
    popup_labels = []
    for raw_name, uid in (
        ("PatientID=777", "vtkMRMLModelNode_A"),
        ("PatientID=777", "vtkMRMLModelNode_B"),
        ("<b>HU 900</b>", "vtkMRMLModelNode_C"),
    ):
        opt = NS(text=raw_name)
        delegate.initStyleOption(opt, _FakeIndex(raw_name, uid))
        popup_labels.append(opt.text)
    assert popup_labels == combo_labels
    for lbl in popup_labels:
        assert "PatientID" not in lbl and "HU" not in lbl and "<" not in lbl
    # Known node name stays clean Vietnamese in popup too
    opt_known = NS(text="samples")
    delegate.initStyleOption(opt_known, _FakeIndex("samples", "vtkMRMLMarkupsFiducialNode_S"))
    assert opt_known.text == "Điểm thành trong Ti-base"

    # Real Slicer 5.8.1 fallback: data(UserRole) is None, data(UserRole+1) is None,
    # box.nodeFromIndex(QModelIndex) raises ValueError, box.nodeFromIndex(int_row) succeeds!
    row_nodes = {0: NS(GetID=lambda: "vtkMRMLModelNode12")}

    def _node_from_index(arg: Any) -> Any:
        if not isinstance(arg, int) or isinstance(arg, bool):
            raise ValueError("nodeFromIndex requires int row in Slicer 5.8.1 PythonQt")
        return row_nodes.get(arg)

    row_box = NS(nodeFromIndex=_node_from_index)
    qt_ns = NS(Qt=NS(UserRole=256))
    assert mip._resolve_index_node_uid(_FakeIndex("PatientID=X", "vtkMRMLModelNode12", row=0), row_box, qt_ns) == "vtkMRMLModelNode12"
    assert mip._resolve_index_node_uid(_FakeIndex("PatientID=X", None, row=0), row_box, qt_ns) == "vtkMRMLModelNode12"

    # P2-1: Rename observer re-applies safe Vietnamese label, verifies node ID on deferred timer, removes on switch/dispose
    class _ObservableNode:
        ModifiedEvent = 42

        def __init__(self, nid: str, name: str) -> None:
            self._id = nid
            self._name = name
            self._next_tag = 1
            self._obs: Dict[int, Tuple[Any, Callable[..., Any]]] = {}

        def GetID(self) -> str:
            return self._id

        def GetName(self) -> str:
            return self._name

        def SetName(self, name: str) -> None:
            self._name = name
            for _ev, cb in list(self._obs.values()):
                cb(self, self.ModifiedEvent)

        def AddObserver(self, event: Any, cb: Callable[..., Any]) -> int:
            tag = self._next_tag
            self._next_tag += 1
            self._obs[tag] = (event, cb)
            return tag

        def RemoveObserver(self, tag: int) -> None:
            self._obs.pop(tag, None)

    class _FakeLineEdit:
        def __init__(self) -> None:
            self.text = ""
            self.read_only = False

        def setReadOnly(self, flag: bool) -> None:
            self.read_only = bool(flag)

        def blockSignals(self, _flag: bool) -> None:
            pass

        def setText(self, val: str) -> None:
            self.text = val

    pending_timers: List[Callable[[], Any]] = []
    le = _FakeLineEdit()
    inner = NS(editable=False, setEditable=lambda f: setattr(inner, "editable", bool(f)), lineEdit=lambda: le)
    box = _FakeWidget()
    box.comboBox = lambda: inner
    cur_holder: Dict[str, Any] = {"node": None}
    box.currentNode = lambda: cur_holder["node"]

    mp = object.__new__(mip.MultiImplantPanel)
    mp._disposed = False
    mp._qt = NS(QTimer=NS(singleShot=lambda _ms, fn: pending_timers.append(fn)))
    mp.nodes = {"samples": box}
    mp._node_display_labels = {}
    mp._node_combo_delegates = {}
    mp._node_safe_indices = {}
    mp._combo_node_observers = {}
    mp._syncing_combo_display = False
    mp._configure_mrml_combo_vi(mp._qt, box, "samples")

    n1 = _ObservableNode("vtkMRMLMarkupsFiducialNode_1", "samples")
    n2 = _ObservableNode("vtkMRMLMarkupsFiducialNode_2", "centers")
    cur_holder["node"] = n1
    mp._sync_mrml_combo_display_vi("samples", n1, box)
    assert le.text == "Điểm thành trong Ti-base"
    assert len(n1._obs) == 1

    # Rename n1 to PHI/HTML -> observer fires immediately and masks raw string
    n1.SetName("PatientName=SECRET_XYZ")
    assert n1.GetName() == "PatientName=SECRET_XYZ"  # MRML node untouched
    assert le.text == "Điểm đánh dấu #1"
    assert box.tooltip == "Điểm đánh dấu #1"
    assert "SECRET_XYZ" not in le.text and "SECRET_XYZ" not in box.tooltip

    # Switch to n2 -> stale timer from n1 must NOT overwrite n2's label, and n1 observer is detached
    stale_cb = pending_timers[-1]
    cur_holder["node"] = n2
    mp._sync_mrml_combo_display_vi("samples", n2, box)
    assert len(n1._obs) == 0
    assert len(n2._obs) == 1
    assert le.text == "Tâm từng đơn vị mão"
    stale_cb()
    assert le.text == "Tâm từng đơn vị mão"

    # Dispose removes n2 observer cleanly
    mp._clear_combo_node_observers()
    assert len(n2._obs) == 0


def test_r2_p1_1_open_drill_protocol_scrolls_table_into_view_and_compacts_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import chairside_panel as cp_mod
    from ImplantVNLib.ui import drill_protocol_panel as dpp
    from ImplantVNLib.ui import studio_chrome as chrome

    # 1) ChairsidePanel.open_drill_protocol walks ALL ancestor scroll areas (Full & Basic)
    #    and schedules sync + 0ms + 150ms reveals (skipping late reveal if drill_box collapsed)
    scheduled: List[Tuple[int, Callable[[], Any]]] = []
    fake_qt = NS(
        QTimer=NS(singleShot=lambda ms, fn: scheduled.append((int(ms), fn))),
        QPoint=lambda x, y: NS(x=lambda: x, y=lambda: y),
        QApplication=NS(processEvents=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    outer_lay = NS(activate=Mock())
    outer_inner = NS(layout=lambda: outer_lay)
    outer_vbar = NS(value=0, minimum=0, maximum=1200, setValue=Mock())
    outer_scroll = NS(
        visible=True,
        ensureWidgetVisible=Mock(),
        parentWidget=lambda: None,
        widget=lambda: outer_inner,
        viewport=lambda: NS(height=lambda: 320),
        verticalScrollBar=lambda: outer_vbar,
    )
    inner_lay = NS(activate=Mock())
    inner_w = NS(layout=lambda: inner_lay)
    inner_vbar = NS(value=0, minimum=0, maximum=900, setValue=Mock())
    inner_scroll = NS(
        visible=True,
        ensureWidgetVisible=Mock(),
        parentWidget=lambda: outer_scroll,
        widget=lambda: inner_w,
        viewport=lambda: NS(height=lambda: 300),
        verticalScrollBar=lambda: inner_vbar,
    )
    drill_table = NS(
        visible=True,
        parentWidget=lambda: inner_scroll,
        height=lambda: 192,
        mapTo=lambda _ancestor, _pt: NS(y=lambda: 500),
    )
    drill_kit = NS(setFocus=Mock(), parentWidget=lambda: inner_scroll)
    drill_box = NS(collapsed=True, setVisible=Mock())
    guide = NS(
        _disposed=False,
        _drill_available=lambda: True,
        drill_box=drill_box,
        drill_kit=drill_kit,
        drill_panel=NS(table=drill_table),
        _refresh_drill=lambda: None,
    )
    session = NS(
        current_step=7,
        demo_bundle=object(),
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False),
    )
    shell = NS(
        _closing=False,
        _loading=False,
        guide_export_panel=guide,
        _on_select_step=lambda _s: None,
        _set_status=lambda _t: None,
    )
    chair = object.__new__(cp_mod.ChairsidePanel)
    chair.session = session
    chair.shell = shell
    chair.advanced = NS(checked=True)
    chair.scroll = outer_scroll
    chair.refresh = lambda: None
    chair.show_message = lambda _t: None
    assert chair.open_drill_protocol() is True
    # Sync reveal already ran on BOTH ancestor scroll areas, plus 0ms and 150ms timers scheduled
    assert [ms for ms, _ in scheduled] == [0, 150]
    inner_scroll.ensureWidgetVisible.assert_called_with(drill_table, 0, 12)
    outer_scroll.ensureWidgetVisible.assert_called_with(drill_table, 0, 12)
    # 500 + 192 + 12 - 300 = 404 on inner_scroll; 500 + 192 + 12 - 320 = 384 on outer_scroll
    inner_vbar.setValue.assert_called_with(404)
    outer_vbar.setValue.assert_called_with(384)
    inner_lay.activate.assert_called()
    outer_lay.activate.assert_called()

    # Collapsing drill_box cancels late 150ms scroll safely
    inner_scroll.ensureWidgetVisible.reset_mock()
    drill_box.collapsed = True
    scheduled[-1][1]()
    inner_scroll.ensureWidgetVisible.assert_not_called()
    drill_box.collapsed = False

    # 2) StudioChrome.open_drill_protocol runs sync + 0ms + 150ms multi-ancestor _reveal_drill_table
    inner_scroll.ensureWidgetVisible.reset_mock()
    outer_scroll.ensureWidgetVisible.reset_mock()
    ctrl_scheduled: List[Tuple[int, Callable[[], Any]]] = []
    ctrl = object.__new__(chrome.StudioChrome)
    ctrl._disposed = False
    ctrl.active_app_id = "implant"
    ctrl._qt = NS(
        QTimer=NS(singleShot=lambda ms, fn: ctrl_scheduled.append((int(ms), fn))),
        QPoint=lambda x, y: NS(x=lambda: x, y=lambda: y),
        QApplication=NS(processEvents=lambda: None),
    )
    shell.open_drill_protocol = lambda: True
    shell.chairside = chair
    ctrl.shell = shell
    ctrl.sync = lambda: None
    assert ctrl.open_drill_protocol() is True
    assert [ms for ms, _ in ctrl_scheduled] == [0, 150]
    inner_scroll.ensureWidgetVisible.assert_called_with(drill_table, 0, 12)
    outer_scroll.ensureWidgetVisible.assert_called_with(drill_table, 0, 12)

    # 3) P1-3: Actual format_drill_sequence_qc_status outputs (PASS, FAIL, UNKNOWN) routed through _localize_drill_display_vi
    from ImplantVNLib.logic import drill_sequence_qc_step as dqs

    preset = dqs.load_drill_sequence_qc_preset()
    qc_pass_obj = NS(max_diameter_step_jump_mm_measured=0.5, final_diameter_mm=3.5)
    raw_pass = dqs.format_drill_sequence_qc_status(qc_pass_obj, {"overall_status": "PASS"}, preset)
    raw_fail = dqs.format_drill_sequence_qc_status(
        qc_pass_obj,
        {"overall_status": "FAIL", "blocking_reasons": ["TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET", "SLEEVE_INTERFERENCE"]},
        preset,
    )
    raw_unk = dqs.format_drill_sequence_qc_status(None, None, None)
    for raw_line in (raw_pass, raw_fail, raw_unk):
        loc = dpp._localize_drill_display_vi(raw_line)
        for forbidden in (
            "draft_ai",
            "bsr_observed",
            "ivn_estimated_no_bsr_formula",
            "TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET",
            "SLEEVE_INTERFERENCE",
            "ΔØ_max",
            "Ø_cuối",
        ):
            assert forbidden not in loc, (forbidden, loc)
        assert "ESTIMATED" in loc and "bác sĩ" in loc
    assert "độ sâu khoan vượt giới hạn chiều dài implant" in dpp._localize_drill_display_vi(raw_fail)
    assert "mũi khoan va chạm ống dẫn" in dpp._localize_drill_display_vi(raw_fail)


def test_r2_p1_2_and_p1_5_topbar_window_vietnamese_labels_and_fail_closed_qc_reset() -> None:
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
    b_lower = NS(case_key="real_lower", case_id="L1", pathway="mandible", is_clinic=False)
    b_upper = NS(case_key="real_upper", case_id="U1", pathway="maxilla", is_clinic=False)
    session = NS(demo_bundle=b_lower, is_clinic_case=lambda: False)
    win = _FakeWidget()
    shell = NS(
        session=session,
        chairside=NS(advanced=NS(checked=False, toggled=_FakeSignal())),
        add_refresh_listener=lambda _cb: None,
        remove_refresh_listener=lambda _cb: None,
    )
    ctrl = chrome.StudioChrome(win, shell, NS(setLayout=lambda _v: None), None, qt_module=fake_qt)
    try:
        state = ctrl.sync()
        # P1-2: Both topbar label & window title display clean Vietnamese clinician label (no raw real_lower)
        assert state.case_display_label == "Ca mẫu hàm dưới"
        assert ctrl.topbar.case_status_label.text == "Ca mẫu hàm dưới"
        assert win._window_title == "DIBIX Studio — Implant · Ca mẫu hàm dưới"
        assert "real_lower" not in ctrl.topbar.case_status_label.text
        assert "real_lower" not in win._window_title

        # Open drawer on real_lower, then simulate QC collection failure on switch to real_upper
        assert ctrl.toggle_qc_dashboard(True) is True
        assert ctrl.qc_drawer.widget.visible is True
        from ImplantVNLib.ui import case_qc_dashboard as qcd

        orig_collect = qcd.collect_live_case_qc_inputs
        qcd.collect_live_case_qc_inputs = Mock(side_effect=RuntimeError("boom"))
        try:
            session.demo_bundle = b_upper
            ctrl.sync()
        finally:
            qcd.collect_live_case_qc_inputs = orig_collect
        # P1-5: Previous case's drawer MUST immediately hide, uncheck, and reset to empty/unknown state
        assert ctrl._show_qc_drawer is False
        assert ctrl.qc_drawer.widget.visible is False
        assert ctrl.topbar.qc_btn.checked is False
        assert "0/7" in ctrl.topbar.qc_btn.tooltip
        assert ctrl.qc_drawer.last_state.case_label == "Chưa mở ca"
    finally:
        ctrl.dispose()


def test_r2_p1_3_prosthetic_and_bridge_token_localization(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.logic import multi_implant_step as mis
    from ImplantVNLib.ui import multi_implant_panel as mip
    from ImplantVNLib.ui import prosthetic_panel as pp

    raw_p = "ESTIMATED · preset bsr_observed · sdf/flying_edges · vtk_loop · vtk_boolean · ANATOMICAL_CI_RATIO_EXCEEDED"
    vi_p = pp._localize_prosthetic_qc_text_vi(raw_p)
    for tok in ("bsr_observed", "sdf/flying_edges", "flying_edges", "vtk_loop", "vtk_boolean", "ANATOMICAL_CI_RATIO_EXCEEDED"):
        assert tok not in vi_p, tok
    assert "ngưỡng tham khảo kỹ thuật" in vi_p
    assert "BSR" not in vi_p
    assert "tỷ lệ mão-implant giải phẫu vượt ngưỡng" in vi_p

    # Actual multi_implant_step.describe() output with real lowercase bridge:/tibase: violation codes
    monkeypatch.setattr(
        mis,
        "bridge_and_tibase_biomechanics_summary",
        lambda **_kw: {
            "overall_status": "FAIL",
            "bridge_status": "FAIL",
            "min_connector_area_mm2": 5.2,
            "min_section_modulus_mm3": 4.1,
            "min_occluso_gingival_height_mm": 2.4,
            "max_pontic_compression_mm": 0.45,
            "violations": [
                "bridge:R45-R47:connector_area_below_min",
                "bridge:R45-R47:section_modulus_below_min",
                "bridge:R45-R47:occluso_gingival_height_below_min",
                "bridge:R45-R47:pontic_compression_exceeds_limit",
                "bridge:R45-R47:pontic_ridge_lap_overhang",
                "tibase:C46:radial_wall_below_min",
            ],
        },
    )
    fake_result = NS(
        blocked=True,
        path=NS(pairs=(), deviations_deg=(), violations=()),
        clearances=(),
        bridge=NS(
            n_components=1,
            euler_characteristic=2,
            gingival_gap_mm=-0.45,
            occlusal_gap_mm=0.2,
            connectors=(),
        ),
        bridge_qc=(object(),),
        bridge_qc_error=None,
        bridge_qc_preset_source="ivn_estimated_no_bsr_formula",
    )
    raw_desc = mis.describe(fake_result)
    vi_desc = mip._format_clinician_vi_text(raw_desc)
    for tok in (
        "bridge:",
        "tibase:",
        "connector_area_below_min",
        "section_modulus_below_min",
        "occluso_gingival_height_below_min",
        "pontic_compression_exceeds_limit",
        "pontic_ridge_lap_overhang",
        "radial_wall_below_min",
        "ivn_estimated_no_bsr_formula",
        "A_min ",
        "Z_min ",
        "h_min ",
    ):
        assert tok not in vi_desc, (tok, vi_desc)
    assert "diện tích cầu nối dưới ngưỡng" in vi_desc
    assert "bề dày thành bên Ti-base dưới ngưỡng" in vi_desc
    assert "QC cầu: FAIL" in vi_desc


def test_r3_pythonqt_int_properties_scroll_drill_table_into_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In real Slicer 5.8.1 PythonQt, QWidget.height/visible/value/minimum/maximum are int/bool properties."""
    from ImplantVNLib.ui import chairside_panel as cp_mod
    from ImplantVNLib.ui import studio_chrome as chrome

    fake_qt = NS(
        QTimer=NS(singleShot=lambda _ms, _fn: None),
        QPoint=lambda x, y: NS(x=x, y=y),
        QApplication=NS(processEvents=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    # Match live Slicer 5.8.1 probe geometry: table.height=175, vp.height=628, cur_v=3386, top_y=3990 -> want_v=3549
    inner_w = NS(layout=lambda: NS(activate=Mock()))
    vbar = NS(value=3386, minimum=0, maximum=4000, setValue=Mock())
    scroll = NS(
        visible=True,
        ensureWidgetVisible=Mock(),
        parentWidget=lambda: None,
        widget=lambda: inner_w,
        viewport=lambda: NS(height=628),
        verticalScrollBar=lambda: vbar,
    )
    drill_table = NS(
        visible=True,
        parentWidget=lambda: scroll,
        height=175,
        mapTo=lambda _ancestor, _pt: NS(y=3990),
    )
    drill_box = NS(collapsed=False, setVisible=Mock())
    guide = NS(
        _disposed=False,
        _drill_available=lambda: True,
        drill_box=drill_box,
        drill_kit=NS(setFocus=Mock(), parentWidget=lambda: scroll),
        drill_panel=NS(table=drill_table),
        _refresh_drill=lambda: None,
    )
    session = NS(
        current_step=7,
        demo_bundle=object(),
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False),
    )
    shell = NS(
        _closing=False,
        _loading=False,
        guide_export_panel=guide,
        _on_select_step=lambda _s: None,
        _set_status=lambda _t: None,
    )
    chair = object.__new__(cp_mod.ChairsidePanel)
    chair.session = session
    chair.shell = shell
    chair.advanced = NS(checked=True)
    chair.scroll = scroll
    chair.refresh = lambda: None
    chair.show_message = lambda _t: None

    # 1) ChairsidePanel.open_drill_protocol scrolls vbar to 3549 (3990 + 175 + 12 - 628)
    assert chair.open_drill_protocol() is True
    vbar.setValue.assert_called_with(3549)

    # 2) StudioChrome.open_drill_protocol scrolls vbar to 3549 with the exact same PythonQt int properties
    vbar.setValue.reset_mock()
    ctrl = object.__new__(chrome.StudioChrome)
    ctrl._disposed = False
    ctrl.active_app_id = "implant"
    ctrl._qt = fake_qt
    shell.open_drill_protocol = lambda: True
    shell.chairside = chair
    ctrl.shell = shell
    ctrl.sync = lambda: None
    assert ctrl.open_drill_protocol() is True
    vbar.setValue.assert_called_with(3549)


# ---------------------------------------------------------------------------
# 6. Python 3.9 AST syntax cleanliness across all 7 edited UI files
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rel_path", _EDITED_UI_FILES)
def test_edited_ui_files_parse_py39_ast(rel_path: str) -> None:
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path, feature_version=(3, 9))
    assert isinstance(tree, ast.Module)
