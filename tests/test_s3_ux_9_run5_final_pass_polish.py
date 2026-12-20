"""Regression tests for S3-UX-9 (Doctor-QA Run #5 -> Run #6 final pass polish).

Covers all 5 tickets from live_run5_staging_c8c65dfb:
1. P1 #1: Maxillary oblique implant-aligned MPR slices enforce RAS +Z (Superior) Y-up with det=+1.
2. P1 #2: DrillProtocolPanel.dispose() & GuideExportPanel._dispose_drill() detach/hide before deleteLater.
3. P1 #3: Primary stability banner, Step 5 F06 GV readout, and Sinus Caldwell-Luc status avoid clipping
          and scroll ALL visible ancestor QScrollAreas using PythonQt int-or-callable property semantics.
4. P2 #1: No unescaped '&' mnemonics, compact compat title + tooltip, deduplicated drill nouns & accent,
          and clinician-friendly draft PDF status banner without raw real_lower/real_upper slugs.
5. P2 #2: Kiểm định tab StudioCaseQcDashboard omits inner QScrollArea & height cap while drawer keeps max_height=280.
"""
from __future__ import annotations

import ast
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_EXT = _ROOT / "slicer" / "ImplantVN"
for _p in (_ROOT, _EXT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ivn.frames import assert_rigid, lps_to_ras_points  # noqa: E402
from ImplantVNLib.logic.reslice import compute_reslice_matrices  # noqa: E402
from ImplantVNLib.logic.reslice_measure_step import implant_mpr  # noqa: E402


# ---------------------------------------------------------------------------
# PythonQt-faithful fake widget / layout / scroll helpers (int/bool properties)
# ---------------------------------------------------------------------------
class _FakeSignal:
    def __init__(self) -> None:
        self._slots: List[Callable[..., Any]] = []

    def connect(self, slot: Callable[..., Any]) -> None:
        self._slots.append(slot)

    def disconnect(self, slot: Optional[Callable[..., Any]] = None) -> None:
        if slot is None:
            self._slots.clear()
        elif slot in self._slots:
            self._slots.remove(slot)

    def emit(self, *args: Any) -> None:
        for slot in list(self._slots):
            slot(*args)


class _FakePoint:
    def __init__(self, x: int = 0, y: int = 0) -> None:
        self.x = int(x)
        self.y = int(y)


class _FakeScrollBar:
    """Mimics PythonQt properties (.value/.minimum/.maximum are plain ints)."""

    def __init__(self, minimum: int = 0, maximum: int = 4000, value: int = 0) -> None:
        self.minimum = int(minimum)
        self.maximum = int(maximum)
        self.value = int(value)
        self.history: List[int] = []

    def setValue(self, v: int) -> None:
        self.value = max(self.minimum, min(int(v), self.maximum))
        self.history.append(self.value)


class _FakeLayout:
    def __init__(self, parent: Optional[Any] = None) -> None:
        self.items: List[Any] = []
        self.activated = 0
        self.margins: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self.spacing = 0
        self._parent = parent
        if parent is not None and getattr(parent, "_layout", None) is None:
            parent._layout = self

    def setContentsMargins(self, l: int, t: int, r: int, b: int) -> None:
        self.margins = (l, t, r, b)

    def setSpacing(self, s: int) -> None:
        self.spacing = int(s)

    def setRowWrapPolicy(self, _p: Any) -> None:
        pass

    def addWidget(self, w: Any, *_a: Any) -> None:
        self.items.append(w)
        if self._parent is not None and getattr(w, "_parent", None) is None:
            w._parent = self._parent

    def addLayout(self, lay: Any, *_a: Any) -> None:
        self.items.append(lay)

    def addRow(self, *args: Any) -> None:
        for a in args:
            if a is not None and not isinstance(a, str):
                self.items.append(a)
                if self._parent is not None and getattr(a, "_parent", None) is None:
                    a._parent = self._parent

    def addStretch(self, *_a: Any) -> None:
        pass

    def removeWidget(self, w: Any) -> None:
        self.items = [it for it in self.items if it is not w]

    def count(self) -> int:
        return len(self.items)

    def itemAt(self, idx: int) -> Any:
        item = self.items[idx]
        if isinstance(item, _FakeLayout):
            return NS(widget=lambda: None)
        return NS(widget=lambda _it=item: _it)

    def activate(self) -> None:
        self.activated += 1


class _FakeWidget:
    """Mimics PythonQt properties (.height/.width/.visible/.collapsed/.objectName are non-callable)."""

    def __init__(self, parent_or_text: Any = None, *_a: Any, height: int = 40, y_in_inner: int = 0) -> None:
        self._parent = parent_or_text if isinstance(parent_or_text, _FakeWidget) else None
        self.text = parent_or_text if isinstance(parent_or_text, str) else ""
        self.objectName = ""
        self.toolTip = ""
        self.styleSheet = ""
        self.visible = True
        self.enabled = True
        self.wordWrap = False
        self.collapsed = False
        self.height = int(height)
        self.width = 340
        self.minimumHeight = 0
        self.max_height: Optional[int] = None
        self.size_policy: Optional[Tuple[Any, Any]] = None
        self.update_geom_count = 0
        self.hidden_called = 0
        self.delete_later_called = 0
        self.set_parent_calls: List[Any] = []
        self._layout: Optional[_FakeLayout] = None
        self._y_in_inner = int(y_in_inner)
        self._signals: dict[str, _FakeSignal] = {}
        self.clicked = _FakeSignal()
        self.toggled = _FakeSignal()
        self.currentChanged = _FakeSignal()
        self.currentIndexChanged = _FakeSignal()
        self.valueChanged = _FakeSignal()
        self.textChanged = _FakeSignal()
        self.currentCellChanged = _FakeSignal()
        self.destroyed = _FakeSignal()
        self.rowCount = 0

    def connect(self, sig_name: str, slot: Callable[..., Any]) -> None:
        self._signals.setdefault(sig_name, _FakeSignal()).connect(slot)

    def disconnect(self, sig_name: str, slot: Optional[Callable[..., Any]] = None) -> None:
        if sig_name in self._signals:
            self._signals[sig_name].disconnect(slot)

    def setObjectName(self, name: str) -> None:
        self.objectName = str(name)

    def setToolTip(self, tip: str) -> None:
        self.toolTip = str(tip)

    def setStyleSheet(self, ss: str) -> None:
        self.styleSheet = str(ss)

    def setText(self, text: str) -> None:
        self.text = str(text)

    def setPlainText(self, text: str) -> None:
        self.text = str(text)

    def setPlaceholderText(self, _text: str) -> None:
        pass

    def setReadOnly(self, _flag: bool) -> None:
        pass

    def setWordWrap(self, flag: bool) -> None:
        self.wordWrap = bool(flag)

    def setTextFormat(self, _fmt: Any) -> None:
        pass

    def setMinimumHeight(self, h: int) -> None:
        self.minimumHeight = int(h)

    def setMaximumHeight(self, h: int) -> None:
        self.max_height = int(h)

    def setSizePolicy(self, h_pol: Any, v_pol: Any) -> None:
        self.size_policy = (h_pol, v_pol)

    def setAutoFillBackground(self, _flag: bool) -> None:
        pass

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setVisible(self, flag: bool) -> None:
        self.visible = bool(flag)

    def hide(self) -> None:
        self.visible = False
        self.hidden_called += 1

    def setParent(self, parent: Any) -> None:
        self.set_parent_calls.append(parent)
        self._parent = parent

    def parentWidget(self) -> Any:
        return self._parent

    def layout(self) -> Optional[_FakeLayout]:
        return self._layout

    def updateGeometry(self) -> None:
        self.update_geom_count += 1

    def deleteLater(self) -> None:
        self.delete_later_called += 1

    def mapTo(self, _ancestor: Any, pt: _FakePoint) -> _FakePoint:
        return _FakePoint(0, self._y_in_inner + pt.y)

    # Stubs for QTableWidget / QScrollArea / QPlainTextEdit APIs used during construction
    def setEditTriggers(self, *_a: Any) -> None:
        pass

    def setSelectionBehavior(self, *_a: Any) -> None:
        pass

    def setSelectionMode(self, *_a: Any) -> None:
        pass

    def setSortingEnabled(self, *_a: Any) -> None:
        pass

    def setHorizontalScrollBarPolicy(self, *_a: Any) -> None:
        pass

    def setVerticalScrollBarPolicy(self, *_a: Any) -> None:
        pass

    def setHorizontalScrollMode(self, *_a: Any) -> None:
        pass

    def setTextElideMode(self, *_a: Any) -> None:
        pass

    def setLineWrapMode(self, *_a: Any) -> None:
        pass

    def setAlternatingRowColors(self, *_a: Any) -> None:
        pass

    def setFrameShape(self, *_a: Any) -> None:
        pass

    def setWidgetResizable(self, *_a: Any) -> None:
        pass

    def setColumnCount(self, _n: int) -> None:
        pass

    def setRowCount(self, n: int) -> None:
        self.rowCount = int(n)

    def setHorizontalHeaderLabels(self, _labels: Any) -> None:
        pass

    def setHorizontalHeaderItem(self, *_a: Any) -> None:
        pass

    def verticalHeader(self) -> Any:
        return NS(
            hide=lambda: None,
            setVisible=lambda _v: None,
            setDefaultSectionSize=lambda _s: None,
        )

    def horizontalHeader(self) -> Any:
        return NS(
            setStretchLastSection=lambda _v: None,
            setMinimumSectionSize=lambda _s: None,
            setSectionResizeMode=lambda _m: None,
        )


class _FakeScrollArea(_FakeWidget):
    def __init__(self, inner: Optional[_FakeWidget] = None, *, viewport_h: int = 500, max_scroll: int = 4000) -> None:
        super().__init__(height=viewport_h)
        self._inner = inner if inner is not None else _FakeWidget()
        self._viewport = _FakeWidget(height=viewport_h)
        self._vbar = _FakeScrollBar(0, max_scroll, 0)
        self.ensure_calls: List[Tuple[Any, ...]] = []
        self.widget_resizable: Optional[bool] = None

    def setWidgetResizable(self, flag: bool) -> None:
        self.widget_resizable = bool(flag)

    def widget(self) -> _FakeWidget:
        return self._inner

    def viewport(self) -> _FakeWidget:
        return self._viewport

    def verticalScrollBar(self) -> _FakeScrollBar:
        return self._vbar

    def ensureWidgetVisible(self, target: Any, *_a: Any) -> None:
        self.ensure_calls.append((target, *_a))

    def setWidget(self, w: _FakeWidget) -> None:
        self._inner = w


# ---------------------------------------------------------------------------
# Ticket 1 (P1 #1): Upright longitudinal MPR on BOTH mandible and maxilla
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("label", "axis_lps", "bl_lps"),
    [
        ("mandible_vertical", (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),
        ("mandible_tilted", (0.3, -0.2, -0.9), (1.0, 0.2, 0.0)),
        ("mandible_collinear", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)),
        ("maxilla_vertical", (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        ("maxilla_real_upper_like", (-0.25, 0.18, 0.95), (0.9, 0.3, 0.0)),
        ("maxilla_collinear", (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)),
    ],
)
@pytest.mark.parametrize("angle_deg", [0.0, 37.0, 90.0, 180.0, -123.0])
def test_p1_1_longitudinal_mpr_superior_up_both_arches(
    label: str,
    axis_lps: Tuple[float, float, float],
    bl_lps: Tuple[float, float, float],
    angle_deg: float,
) -> None:
    platform = (14.5, -9.2, 22.0)
    planes = implant_mpr(platform, axis_lps, bl_lps, angle_deg=angle_deg, depth_mm=4.5)
    base_direct = compute_reslice_matrices(platform, axis_lps, bl_lps, depth_mm=0.0)

    for source_name, mat in (
        (f"{label}_direct_BL", base_direct.Slice_BL),
        (f"{label}_direct_MD", base_direct.Slice_MD),
        (f"{label}_mpr_BL", planes.Slice_BL),
        (f"{label}_mpr_MD", planes.Slice_MD),
        (f"{label}_mpr_Axial", planes.Slice_AxialImplant),
    ):
        assert_rigid(mat, name=source_name)
        r = mat[:3, :3]
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
        assert math.isclose(float(np.linalg.det(r)), 1.0, abs_tol=1e-12)

    # Green (Slice_BL) & Yellow (Slice_MD) MUST ALWAYS point toward world Superior (+Z in RAS)
    assert planes.Slice_BL[2, 1] > 0.0, f"{label} angle={angle_deg}: Green Y-up Z<=0"
    assert planes.Slice_MD[2, 1] > 0.0, f"{label} angle={angle_deg}: Yellow Y-up Z<=0"
    assert base_direct.Slice_BL[2, 1] > 0.0
    assert base_direct.Slice_MD[2, 1] > 0.0

    # Horizontal X axis preserves anatomical u_ras / v_ras (never left/right mirrored)
    u_ras = planes.frame.T_ras[:3, 0]
    v_ras = planes.frame.T_ras[:3, 1]
    np.testing.assert_allclose(planes.Slice_BL[:3, 0], u_ras, atol=1e-12)
    np.testing.assert_allclose(planes.Slice_MD[:3, 0], v_ras, atol=1e-12)

    # Longitudinal centers remain pinned at platform while axial scrolls by depth_mm
    p_ras = lps_to_ras_points(platform)[0]
    np.testing.assert_allclose(planes.Slice_BL[:3, 3], p_ras, atol=1e-12)
    np.testing.assert_allclose(planes.Slice_MD[:3, 3], p_ras, atol=1e-12)


def test_p1_1_maxilla_and_mandible_share_identical_slice_bl_orientation() -> None:
    p = (10.0, -5.0, 15.0)
    mandible = compute_reslice_matrices(p, (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    maxilla = compute_reslice_matrices(p, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    np.testing.assert_allclose(maxilla.Slice_BL, mandible.Slice_BL, atol=1e-12)
    np.testing.assert_allclose(maxilla.Slice_BL[:3, 1], np.array([0.0, 0.0, 1.0]), atol=1e-12)
    np.testing.assert_allclose(maxilla.Slice_MD[:3, 1], np.array([0.0, 0.0, 1.0]), atol=1e-12)


# ---------------------------------------------------------------------------
# Ticket 2 (P1 #2): No zombie BLOCKED DrillProtocolPanel left in drill_box.layout()
# ---------------------------------------------------------------------------
def test_p1_2_drill_dispose_detaches_hides_and_prevents_zombie_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import drill_protocol_panel as dpp
    from ImplantVNLib.ui import guide_export_panel as gep

    fake_qt = ModuleType("qt")
    fake_qt.Qt = NS(PlainText=0, ScrollBarAsNeeded=1, ElideNone=3, AlignCenter=4)
    fake_qt.QAbstractItemView = NS(NoEditTriggers=0, SelectRows=1, SingleSelection=1, ScrollPerPixel=2)
    fake_qt.QHeaderView = NS(ResizeToContents=3)
    fake_qt.QSizePolicy = NS(Ignored=0, Fixed=1, Expanding=2, Preferred=3)
    fake_qt.QWidget = _FakeWidget
    fake_qt.QLabel = _FakeWidget
    fake_qt.QVBoxLayout = _FakeLayout
    fake_qt.QTableWidget = _FakeWidget
    fake_qt.QTableWidgetItem = _FakeWidget
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    drill_box = _FakeWidget()
    drill_layout = _FakeLayout(drill_box)
    warning_lbl = _FakeWidget("warning")
    kit_combo = _FakeWidget("kit")
    drill_layout.addWidget(warning_lbl)
    drill_layout.addWidget(kit_combo)

    # Inject a pre-existing zombie DrillProtocolPanelWidget (simulating deferred delete race)
    zombie = _FakeWidget(drill_box)
    zombie.setObjectName("DrillProtocolPanelWidget")
    drill_layout.addWidget(zombie)

    panel_obj = object.__new__(gep.GuideExportPanel)
    panel_obj._disposed = False
    panel_obj.drill_box = drill_box
    panel_obj.drill_panel = None
    panel_obj.drill_kit = NS(currentIndex=0)
    panel_obj.implant_axis = NS(currentNode=lambda: None)
    panel_obj.session = NS(
        current_step=7,
        demo_mode=True,
        demo_bundle=NS(case_key="real_upper", data_kind="REAL_SAMPLE"),
        is_real_case=lambda: True,
        current_real_pose=lambda: None,
    )
    panel_obj._drill_available = lambda: False

    monkeypatch.setattr(gep, "approval_required", lambda _s: False)

    def _visible_drill_widgets() -> List[Any]:
        return [
            w for w in drill_layout.items
            if isinstance(w, _FakeWidget) and w.objectName == "DrillProtocolPanelWidget"
        ]

    # Repeated rebuilds & collapses & case switches must never accumulate >1 drill widget
    for _ in range(4):
        drill_box.collapsed = False
        panel_obj._refresh_drill()
        widgets = _visible_drill_widgets()
        assert len(widgets) == 1
        assert widgets[0] is panel_obj.drill_panel.widget
        assert widgets[0].visible is True
        assert warning_lbl in drill_layout.items
        assert kit_combo in drill_layout.items

        drill_box.collapsed = True
        panel_obj._refresh_drill()
        assert _visible_drill_widgets() == []
        assert panel_obj.drill_panel is None

    # The pre-existing zombie must have been detached, hidden, unparented, and deleted
    assert zombie.visible is False
    assert zombie.hidden_called >= 1
    assert None in zombie.set_parent_calls
    assert zombie.delete_later_called >= 1

    # Direct DrillProtocolPanel.dispose() must remove/hide/unparent before deleteLater
    direct = dpp.DrillProtocolPanel(drill_box)
    w_direct = direct.widget
    assert w_direct is not None
    drill_layout.addWidget(w_direct)
    order: List[str] = []
    orig_rm = drill_layout.removeWidget
    orig_hide = w_direct.hide
    orig_sp = w_direct.setParent
    orig_dl = w_direct.deleteLater
    drill_layout.removeWidget = lambda x: (order.append("removeWidget"), orig_rm(x))  # type: ignore[assignment]
    w_direct.hide = lambda: (order.append("hide"), orig_hide())  # type: ignore[assignment]
    w_direct.setParent = lambda p: (order.append("setParent"), orig_sp(p))  # type: ignore[assignment]
    w_direct.deleteLater = lambda: (order.append("deleteLater"), orig_dl())  # type: ignore[assignment]
    direct.dispose()
    assert order.index("removeWidget") < order.index("deleteLater")
    assert order.index("hide") < order.index("deleteLater")
    assert order.index("setParent") < order.index("deleteLater")
    assert w_direct.visible is False
    assert None in w_direct.set_parent_calls
    assert w_direct not in drill_layout.items


# ---------------------------------------------------------------------------
# Ticket 3 (P1 #3): Clipped banners & multi-ancestor PythonQt int-property scroll
# ---------------------------------------------------------------------------
def test_p1_3a_primary_stability_banner_padding_minheight_and_scroll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import implant_edit as ie

    scheduled: List[Callable[[], Any]] = []
    fake_qt = NS(
        QPoint=_FakePoint,
        QTimer=NS(singleShot=lambda _ms, fn: scheduled.append(fn)),
        QSizePolicy=NS(Preferred=3, Minimum=4, MinimumExpanding=5),
        Qt=NS(PlainText=0),
    )
    monkeypatch.setattr(ie, "qt", fake_qt)

    # No Qt-warning QSS property 'line-height'
    for st in (*ie._VERDICT_STYLE.values(), ie._UNKNOWN_STYLE):
        assert "padding: 6px 8px" in st
        assert "line-height" not in st

    inner = _FakeWidget(height=1600)
    inner_lay = _FakeLayout(inner)
    outer_scroll = _FakeScrollArea(inner, viewport_h=400, max_scroll=1200)
    inner_scroll = _FakeScrollArea(inner, viewport_h=400, max_scroll=1200)
    inner_scroll._parent = outer_scroll
    box = _FakeWidget(inner_scroll, height=300)
    box_lay = _FakeLayout(box)
    lbl = _FakeWidget(box, height=28, y_in_inner=980)
    box_lay.addWidget(lbl)
    inner_lay.addWidget(inner_scroll)

    panel = object.__new__(ie.ImplantEditPanel)
    panel.widget = box
    panel.stability_box = box
    panel.primary_stability_label = lbl
    panel.editor = NS(current_pose=NS(platform_lps=(0, 0, 0), axis_lps=(0, 0, -1), length_mm=10.0, diameter_mm=4.0))
    panel.session = NS(real_fdi_confirmed=None, layers=NS(mode="clinician"), gate=None)
    panel.torque_edit = NS(text="40")
    panel.isq_edit = NS(text="74")
    panel.parafunction_check = NS(isChecked=lambda: False)
    panel.major_graft_check = NS(isChecked=lambda: False)
    panel._primary_stability_allowed = lambda _ed: True
    panel._live_review_graph = lambda: None

    long_pass = (
        "QC độ ổn định sơ khởi và tải lực tức thì: PASS · "
        "Lực siết 40 Ncm · ISQ 74 · ESTIMATED · cần bác sĩ xác nhận\n"
        "Nguồn: ước tính nội bộ (chưa có công thức BSR)"
    )
    monkeypatch.setattr(ie, "parse_clinician_stability_field", lambda s, kind: float(s))
    monkeypatch.setattr(
        ie,
        "evaluate_draft_primary_stability_qc",
        lambda *_a, **_kw: {"qc": {"ok": True}, "diagnostics": {"status": "PASS"}},
    )
    monkeypatch.setattr(ie, "format_primary_stability_qc_status", lambda *_a, **_kw: long_pass)

    panel._on_evaluate_primary_stability()
    assert lbl.minimumHeight >= 80
    assert lbl.update_geom_count >= 1
    assert "padding: 6px 8px" in lbl.styleSheet
    # Draft AI PASS uses muted teal-slate _DRAFT_PASS_STYLE (distinct from amber UNKNOWN and approved green)
    assert lbl.styleSheet == ie._DRAFT_PASS_STYLE
    assert lbl.styleSheet != ie._UNKNOWN_STYLE
    assert lbl.styleSheet != ie._VERDICT_STYLE[ie.PASS]
    assert inner_scroll.ensure_calls
    assert outer_scroll.ensure_calls
    # Scroll target = 980 + min_h + 16 - 400 (computed via PythonQt int .height/.y/.value/.maximum)
    want_v = min(1200, 980 + lbl.minimumHeight + 16 - 400)
    assert inner_scroll._vbar.value == want_v
    assert outer_scroll._vbar.value == want_v
    assert len(scheduled) == 1
    inner_scroll._vbar.setValue(0)
    scheduled[0]()
    assert inner_scroll._vbar.value == want_v

    # Clearing resets minimumHeight to 0 and does NOT schedule extra scroll
    scheduled.clear()
    panel._clear_primary_stability_qc()
    assert lbl.minimumHeight == 0
    assert lbl.styleSheet == ""
    assert scheduled == []


def test_p1_3b_reslice_gv_profile_minheight_and_ancestor_scroll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import reslice_measure_panel as rmp

    scheduled: List[Callable[[], Any]] = []
    fake_qt = ModuleType("qt")
    fake_qt.QPoint = _FakePoint
    fake_qt.QTimer = NS(singleShot=lambda _ms, fn: scheduled.append(fn))
    fake_qt.QTableWidgetItem = _FakeWidget
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    fake_slicer = ModuleType("slicer")
    fake_slicer.util = NS(arrayFromVolume=lambda _v: np.zeros((5, 5, 5), dtype=np.float32))
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)

    inner = _FakeWidget(height=2000)
    scroll = _FakeScrollArea(inner, viewport_h=420, max_scroll=1600)
    prof = _FakeWidget(scroll, height=110, y_in_inner=1100)
    tbl = _FakeWidget(scroll, height=150, y_in_inner=1230)
    tbl.rowCount = 3
    tbl.setItem = lambda *_a: None  # type: ignore[attr-defined]
    summary = _FakeWidget(scroll)

    panel = object.__new__(rmp.ResliceMeasurePanel)
    panel._disposed = False
    panel._profile_key = "k"
    panel._edit_block_reason = lambda: None
    panel.profile = prof
    panel.gv_profile_table = tbl
    panel.gv_profile_summary = summary
    panel.step = NS(
        pose=lambda: NS(platform_lps=(0, 0, 0), axis_lps=(0, 0, -1), length_mm=10.0, diameter_mm=4.0),
        volume_node=object(),
    )

    monkeypatch.setattr(rmp, "volume_affine_lps", lambda _v: np.eye(4))
    monkeypatch.setattr(
        rmp,
        "build_implant_frame",
        lambda *_a, **_kw: NS(T_lps=np.eye(4)),
    )
    monkeypatch.setattr(
        rmp,
        "implant_gray_profile",
        lambda *_a, **_kw: NS(
            ring_radius_mm=1.5,
            depths_mm=(0.0, 5.0, 10.0),
            axis_gv=(100.0, 200.0, 300.0),
            ring_mean_gv=(110.0, 210.0, 310.0),
        ),
    )
    monkeypatch.setattr(rmp, "sample_raw_intensity", lambda *_a, **_kw: NS(raw_intensity=(100.0, 200.0, 300.0)))
    monkeypatch.setattr(rmp, "implant_concentric_gv_profile", lambda *_a, **_kw: object())
    monkeypatch.setattr(rmp, "format_concentric_gv_summary", lambda _p: "GV chưa hiệu chuẩn")
    monkeypatch.setattr(
        rmp,
        "format_concentric_gv_rows",
        lambda _p: [
            {"depth_mm": "0", "axis_gv": "100", "mid_ring_gv": "110", "outer_ring_gv": "120", "bar_vi": "##"}
            for _ in range(3)
        ],
    )

    panel._sample_profile()
    assert prof.minimumHeight >= 110
    assert prof.update_geom_count >= 1
    assert scroll.ensure_calls
    # Combined span from prof top (1100) to tbl bottom (1380) fits in 420px viewport -> 1380 + 12 - 420 = 972
    assert scroll._vbar.value == 972
    assert len(scheduled) == 1
    scroll._vbar.setValue(0)
    scheduled[0]()
    assert scroll._vbar.value == 972

    # After dispose(), scheduled callback is a safe no-op
    panel._disposed = True
    scroll._vbar.setValue(0)
    scheduled[0]()
    assert scroll._vbar.value == 0


def test_p1_3c_sinus_lateral_window_status_scrolls_into_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import sinus_panel as sp

    scheduled: List[Callable[[], Any]] = []
    fake_qt = ModuleType("qt")
    fake_qt.QPoint = _FakePoint
    fake_qt.QTimer = NS(singleShot=lambda _ms, fn: scheduled.append(fn))
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    inner = _FakeWidget(height=1800)
    scroll = _FakeScrollArea(inner, viewport_h=450, max_scroll=1350)
    win_status = _FakeWidget(scroll, height=64, y_in_inner=1050)

    panel = object.__new__(sp.SinusPanel)
    panel._disposed = False
    panel._window_status = win_status

    sp._qt_set_wrapped_status_text(win_status, "QC cửa sổ mở xoang bên: UNKNOWN · cần bác sĩ xác nhận\n" * 2)
    assert win_status.minimumHeight >= 60
    assert win_status.update_geom_count >= 1

    panel._reveal_window_status()
    assert scroll.ensure_calls
    want_v = min(1350, 1050 + win_status.minimumHeight + 16 - 450)
    assert scroll._vbar.value == want_v
    assert len(scheduled) == 1

    # Clearing resets minimumHeight to 0
    panel._clear_lateral_window_qc(text="")
    assert win_status.minimumHeight == 0


# ---------------------------------------------------------------------------
# Ticket 4 (P2 #1): Clean Vietnamese titles, no '&' mnemonics, no dup nouns, no slug leak
# ---------------------------------------------------------------------------
def test_p2_1_vietnamese_labels_no_ampersand_mnemonics_no_dup_nouns_and_clean_pdf_banner() -> None:
    from ImplantVNLib.ui import drill_protocol_panel as dpp
    from ImplantVNLib.ui import main_shell as ms

    # Prosthetic collapsible header has no single unescaped '&'
    prosth_src = (_EXT / "ImplantVNLib" / "ui" / "prosthetic_panel.py").read_text(encoding="utf-8")
    assert '"Hình thái mão, va chạm và Mẫu in 3D · NHÁP"' in prosth_src
    assert '"Hình thái mão, giải va chạm & Mẫu in 3D · NHÁP"' not in prosth_src

    # DrillProtocolPanel titles: no single '&', compact compat title with full tooltip
    assert "&" not in dpp.CARD_SECTION_TITLE
    assert "&" not in dpp.CARD_EXPORT_BUTTON_TEXT
    assert dpp.CARD_SECTION_TITLE == "Xem trước và Xuất Phiếu khoan phẫu thuật (FDI)"
    assert dpp.COMPAT_SECTION_TITLE == "Tương thích Implant – Ống dẫn – Bộ khoan"
    assert len(dpp.COMPAT_SECTION_TITLE) <= 42
    assert dpp.COMPAT_SECTION_TOOLTIP == "Kiểm tra tương thích Implant – Ống dẫn – Bộ khoan"

    # Deduplicated drill title & correct diacritic 'Ống dẫn'
    raw_title = "ESTIMATED · Kit sim-K · Implant sim-I · Ống sim-S · Cần bác sĩ xác nhận · Chỉ dùng nghiên cứu"
    localized = dpp._localize_drill_display_vi(raw_title)
    assert "Bộ khoan mô phỏng · Implant mô phỏng · Ống dẫn mô phỏng" in localized
    assert "Kit bộ khoan" not in localized
    assert "Implant implant" not in localized
    assert "Ống ống dẫn" not in localized
    assert "Ông ống dẫn" not in localized
    for dup_in in (
        "Kit bộ khoan mô phỏng · Implant implant mô phỏng · Ông ống dẫn mô phỏng",
        "Kit sim-kit · Implant sim-I · Ống sim-S",
    ):
        cleaned = dpp._localize_drill_display_vi(dup_in)
        assert cleaned == "Bộ khoan mô phỏng · Implant mô phỏng · Ống dẫn mô phỏng"

    # Draft PDF banner never leaks raw real_lower / real_upper slugs
    lower_msg = ms.ImplantVNShellView._format_draft_pdf_status_vi(
        Path("/tmp/report_real_lower_DRAFT.pdf"),
        NS(case_key="real_lower", pathway="mandible"),
    )
    upper_msg = ms.ImplantVNShellView._format_draft_pdf_status_vi(
        Path("/tmp/report_real_upper_DRAFT.pdf"),
        NS(case_key="real_upper", pathway="maxilla"),
    )
    fallback_msg = ms.ImplantVNShellView._format_draft_pdf_status_vi(Path("/tmp/draft.pdf"), None)
    for msg in (lower_msg, upper_msg, fallback_msg):
        assert msg.startswith("Đã xuất PDF Nháp")
        assert "real_lower" not in msg
        assert "real_upper" not in msg
        assert "report_real_" not in msg
    assert "hàm dưới" in lower_msg
    assert "hàm trên" in upper_msg

    # Verify both sync & async PDF export paths call _format_draft_pdf_status_vi
    shell_src = (_EXT / "ImplantVNLib" / "ui" / "main_shell.py").read_text(encoding="utf-8")
    assert shell_src.count("_format_draft_pdf_status_vi(") >= 3
    assert 'Đã xuất PDF Nháp (Trải nghiệm): {Path(out).name}' not in shell_src


# ---------------------------------------------------------------------------
# Ticket 5 (P2 #2): Uncapped Kiểm định QC cards vs compact top drawer
# ---------------------------------------------------------------------------
def test_p2_2_qc_dashboard_uncapped_in_audit_tab_and_compact_in_drawer() -> None:
    from ImplantVNLib.ui import case_qc_dashboard as qcd

    fake_qt = NS(
        Qt=NS(ScrollBarAsNeeded=1, ScrollBarAlwaysOff=2),
        QSizePolicy=NS(Ignored=0, Fixed=1, Expanding=2, Preferred=3, Minimum=4),
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QScrollArea=_FakeScrollArea,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )

    # Sidebar Kiểm định tab: no max_height cap, no inner QScrollArea
    audit_dash = qcd.StudioCaseQcDashboard(
        qt_module=fake_qt,
        max_height=None,
        compact=True,
        use_inner_scroll=False,
    )
    assert audit_dash.cards_scroll is None
    assert audit_dash.widget.max_height is None
    assert audit_dash.widget.size_policy == (
        fake_qt.QSizePolicy.Preferred,
        fake_qt.QSizePolicy.Minimum,
    )
    assert len(audit_dash.card_rows) == 7

    # Top drawer default: preserves max_height=280 & inner scroll area
    drawer_dash = qcd.StudioCaseQcDashboard(qt_module=fake_qt, max_height=280)
    assert drawer_dash.cards_scroll is not None
    assert drawer_dash.widget.max_height == 280
    assert drawer_dash.widget.minimumHeight == 260
    assert drawer_dash.cards_scroll.minimumHeight == 180

    # Verify wiring in main_shell.py (audit tab) and studio_chrome.py (top drawer)
    shell_src = (_EXT / "ImplantVNLib" / "ui" / "main_shell.py").read_text(encoding="utf-8")
    tree = ast.parse(shell_src)
    found_audit_call = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "StudioCaseQcDashboard":
            kw = {k.arg: k.value for k in node.keywords}
            if (
                "max_height" in kw
                and isinstance(kw["max_height"], ast.Constant)
                and kw["max_height"].value is None
                and "use_inner_scroll" in kw
                and isinstance(kw["use_inner_scroll"], ast.Constant)
                and kw["use_inner_scroll"].value is False
            ):
                found_audit_call = True
    assert found_audit_call, "main_shell.py must instantiate audit-tab StudioCaseQcDashboard uncapped"

    chrome_src = (_EXT / "ImplantVNLib" / "ui" / "studio_chrome.py").read_text(encoding="utf-8")
    assert "max_height=280" in chrome_src


# ---------------------------------------------------------------------------
# Static PythonQt safety check across modified UI modules
# ---------------------------------------------------------------------------
def test_no_callable_widget_property_bug_in_modified_files() -> None:
    targets = [
        _EXT / "ImplantVNLib" / "ui" / "implant_edit.py",
        _EXT / "ImplantVNLib" / "ui" / "reslice_measure_panel.py",
        _EXT / "ImplantVNLib" / "ui" / "sinus_panel.py",
        _EXT / "ImplantVNLib" / "ui" / "drill_protocol_panel.py",
        _EXT / "ImplantVNLib" / "ui" / "guide_export_panel.py",
        _EXT / "ImplantVNLib" / "ui" / "case_qc_dashboard.py",
        _EXT / "ImplantVNLib" / "ui" / "prosthetic_panel.py",
        _EXT / "ImplantVNLib" / "ui" / "main_shell.py",
        _EXT / "ImplantVNLib" / "ui" / "multi_implant_panel.py",
        _EXT / "ImplantVNLib" / "ui" / "ai_studio_panel.py",
        _EXT / "ImplantVNLib" / "ui" / "mesh_io_panel.py",
        _EXT / "ImplantVNLib" / "logic" / "reslice.py",
    ]
    bad_props = ("height", "width", "value", "minimum", "maximum", "y", "visible", "collapsed")
    for path in targets:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "callable"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Attribute)
                and node.args[0].attr in bad_props
            ):
                pytest.fail(f"Forbidden callable(x.{node.args[0].attr}) in {path.name}:{node.lineno}")


# ---------------------------------------------------------------------------
# R2 (Doctor-QA Run #6 -> Run #7): 2 P1 + 3 P2 surgical polish tests
# ---------------------------------------------------------------------------
def test_r2_p1_1_prosthetic_draft_box_uses_vbox_and_dynamic_label_heights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import prosthetic_panel as pp

    fake_qt = NS(
        QSizePolicy=NS(Preferred=3, Minimum=4, MinimumExpanding=5),
    )
    monkeypatch.setattr(pp, "qt", fake_qt)

    panel = object.__new__(pp.ProstheticPanel)
    box = _FakeWidget()
    box_lay = _FakeLayout(box)
    lbl = _FakeWidget(box)
    panel.draft_box = box
    panel.widget = box

    long_collision = (
        "ESTIMATED · Hình bầu dục · 3 bước · dịch 0.120 mm · co M-D 0.00%. "
        "Khe minh họa gần / xa / đối khớp 0.250 / 0.240 / 0.150 mm."
    )
    panel._set_draft_label_text(lbl, long_collision)
    assert lbl.wordWrap is True
    assert lbl.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.MinimumExpanding)
    assert "padding: 4px 2px" in lbl.styleSheet
    assert lbl.minimumHeight >= 67
    assert lbl.update_geom_count >= 1
    assert box_lay.activated >= 1

    panel._set_draft_label_text(lbl, "")
    assert lbl.minimumHeight == 0

    src = (_EXT / "ImplantVNLib" / "ui" / "prosthetic_panel.py").read_text(encoding="utf-8")
    assert "draft_vbox = qt.QVBoxLayout(self.draft_box)" in src
    assert "qt.QFormLayout(self.draft_box)" not in src
    assert "draft_vbox.addWidget(note)" in src
    assert "draft_vbox.addWidget(self.collision_label)" in src
    assert "draft_vbox.addWidget(self.ci_ratio_label)" in src
    assert "draft_vbox.addWidget(self.print_label)" in src


def test_r2_p1_2_qc_dashboard_prevents_header_stretch_and_diacritics_clipping() -> None:
    from ImplantVNLib.ui import case_qc_dashboard as qcd

    fake_qt = NS(
        Qt=NS(ScrollBarAsNeeded=1, ScrollBarAlwaysOff=2),
        QSizePolicy=NS(Ignored=0, Fixed=1, Expanding=2, Preferred=3, Minimum=4, Maximum=5, MinimumExpanding=6),
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QScrollArea=_FakeScrollArea,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )
    dash = qcd.StudioCaseQcDashboard(
        qt_module=fake_qt,
        max_height=None,
        compact=True,
        use_inner_scroll=False,
    )
    assert dash.cards_scroll is None
    assert dash.widget.max_height is None
    assert dash.title_label.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.Maximum)
    assert dash.overall_badge.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.Maximum)
    assert dash.meta_label.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.Maximum)
    assert dash.disclaimer_label.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.Maximum)
    assert len(dash.card_rows) == 7
    for dk, row in dash.card_rows.items():
        dom_lbl = row["domain_label"]
        st_lbl = row["status_label"]
        frame = row["frame"]
        assert dom_lbl.minimumHeight >= 28, dk
        assert st_lbl.minimumHeight >= 28, dk
        assert "padding: 4px 2px" in dom_lbl.styleSheet, dk
        assert "padding: 4px 2px" in st_lbl.styleSheet, dk
        assert "line-height" not in dom_lbl.styleSheet, dk
        assert dom_lbl.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.MinimumExpanding), dk
        assert st_lbl.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.MinimumExpanding), dk
        assert frame.layout().margins == (10, 8, 10, 8), dk
        assert dom_lbl.update_geom_count >= 1
        assert st_lbl.update_geom_count >= 1


def test_r2_p2_1_zero_unescaped_ampersand_mnemonics_on_ui_buttons_and_headers() -> None:
    checks = {
        "implant_edit.py": ('"Đa-Implant && All-on-X"', '"Đa-Implant & All-on-X"'),
        "prosthetic_panel.py": ('"Kiểm && giải va chạm mão đơn"', '"Kiểm & giải va chạm mão đơn"'),
        "ai_studio_panel.py": ('"Phân tích sống hàm && mật độ"', '"Phân tích sống hàm & mật độ"'),
        "mesh_io_panel.py": ('"Xuất && Kiểm Roundtrip"', '"Xuất & Kiểm Roundtrip"'),
    }
    for fname, (must_have, must_not) in checks.items():
        src = (_EXT / "ImplantVNLib" / "ui" / fname).read_text(encoding="utf-8")
        assert must_have in src, fname
        assert must_not not in src, fname

    prosth_src = (_EXT / "ImplantVNLib" / "ui" / "prosthetic_panel.py").read_text(encoding="utf-8")
    assert '"Làm rỗng mẫu in && QC"' in prosth_src
    assert '"Làm rỗng mẫu in & QC"' not in prosth_src

    shell_src = (_EXT / "ImplantVNLib" / "ui" / "main_shell.py").read_text(encoding="utf-8")
    assert '_collapsible(_mn("Lớp hiển thị 3D/MPR & Trước/Sau ghép xương")' in shell_src
    assert '_collapsible(_mn("Cung hàm & Pano / CPR · NHÁP")' in shell_src
    assert '_collapsible(_mn("Nhập / Xuất & QC lưới (STL / PLY / OBJ · NHÁP)")' in shell_src


def test_r2_p2_2_multi_implant_buttons_and_bridge_box_padding() -> None:
    src = (_EXT / "ImplantVNLib" / "ui" / "multi_implant_panel.py").read_text(encoding="utf-8")
    assert "btn.setMinimumHeight(28)" in src
    assert "self.preview_button.setMinimumHeight(30)" in src
    assert "cad.setContentsMargins(8, 6, 8, 10)" in src


def test_r2_p2_3_doctor_qa_shot04_scrolls_to_gv_profile_readout() -> None:
    qa_src = (_ROOT / "scripts" / "doctor_qa_e2e.py").read_text(encoding="utf-8")
    assert 'self._scroll_widget_into_view(getattr(rmp, "profile", None) or getattr(rmp, "profile_button", None))' in qa_src
    assert 'self._scroll_widget_into_view(getattr(rmp, "profile_button", None) or getattr(rmp, "mpr_status", None))' not in qa_src


# ---------------------------------------------------------------------------
# R3 (Doctor-QA Run #7 -> Official PASS): 2 P1 + 4 P2 surgical polish tests
# ---------------------------------------------------------------------------
class _FakeFontMetrics:
    calls: List[Tuple[int, int, int, str]] = []

    def __init__(self, _font: Any) -> None:
        pass

    def boundingRect(self, _x: int, _y: int, w: int, h: int, flags: int, text: str) -> Any:  # noqa: N802
        self.__class__.calls.append((w, h, flags, text))
        chars_per_line = max(12, w // 9)
        lines = 0
        for para in str(text).splitlines() or [""]:
            lines += max(1, (len(para) + chars_per_line - 1) // chars_per_line)
        return NS(height=lambda _lh=lines * 18: _lh)


def test_r3_p1_1_ci_ratio_label_width_aware_height_and_wall_form_spacing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import prosthetic_panel as pp

    _FakeFontMetrics.calls.clear()
    fake_qt = NS(
        Qt=NS(TextWordWrap=0x1000, AlignLeft=0x0001, AlignTop=0x0020),
        QFontMetrics=_FakeFontMetrics,
        QSizePolicy=NS(Fixed=1, Preferred=3, Minimum=4, MinimumExpanding=5),
    )
    monkeypatch.setattr(pp, "qt", fake_qt)

    panel = object.__new__(pp.ProstheticPanel)
    ancestor = _FakeWidget()
    box = _FakeWidget(ancestor)
    box_lay = _FakeLayout(box)
    box_adjust_calls: List[int] = []
    box.adjustSize = lambda: box_adjust_calls.append(1)  # type: ignore[attr-defined]
    lbl = _FakeWidget(box)
    lbl.width = 0  # Unshown widget must assume 185 px inner width
    lbl.font = lambda: "fake-font"  # type: ignore[attr-defined]
    align_calls: List[int] = []
    lbl.setAlignment = lambda flags: align_calls.append(int(flags))  # type: ignore[attr-defined]
    margins_calls: List[Tuple[int, int, int, int]] = []
    lbl.setContentsMargins = lambda l, t, r, b: margins_calls.append((l, t, r, b))  # type: ignore[attr-defined]
    panel.draft_box = box
    panel.widget = box

    ci_text = (
        "QC tỷ lệ mão–implant (C-I): PASS · ESTIMATED (C-I 0.80)\n"
        "Giả định chưa đo: tiêu xương mào 0.0 mm (ngang platform), lực nhai dọc trục, "
        "chưa tính chiều cao trụ phục hình (abutment) và mô mềm."
    )
    panel._set_draft_label_text(lbl, ci_text)
    assert _FakeFontMetrics.calls
    measured_w, _h, wrap_flag, _txt = _FakeFontMetrics.calls[-1]
    assert measured_w == 205
    assert wrap_flag == 0x1000
    expected_lines = sum(
        max(1, (len(p) + max(12, measured_w // 9) - 1) // max(12, measured_w // 9))
        for p in ci_text.splitlines()
    )
    fb_lines = sum(max(1, (len(p) + 27) // 28) for p in ci_text.splitlines())
    assert lbl.minimumHeight >= max(30, expected_lines * 18 + 28, fb_lines * 21 + 26)
    assert lbl.max_height == 16777215
    assert lbl.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.MinimumExpanding)
    assert align_calls and align_calls[-1] == (0x0001 | 0x0020)
    assert margins_calls and margins_calls[-1] == (2, 4, 2, 4)
    assert "padding: 4px 2px;" in lbl.styleSheet
    # Must NOT force stale geometry via draft_box.adjustSize() inside QScrollArea
    assert box_adjust_calls == []
    assert box_lay.activated >= 1
    assert ancestor.update_geom_count >= 1

    # Shown wide widget clamps avail_w <= 215 px; narrow clamps >= 165 px
    _FakeFontMetrics.calls.clear()
    lbl.width = 420
    panel._set_draft_label_text(lbl, ci_text)
    assert _FakeFontMetrics.calls[-1][0] == 215
    _FakeFontMetrics.calls.clear()
    lbl.width = 120
    panel._set_draft_label_text(lbl, ci_text)
    assert _FakeFontMetrics.calls[-1][0] == 165

    # Native heightForWidth wins when larger than QFontMetrics & fallback estimates
    lbl.heightForWidth = lambda _w: 420  # type: ignore[attr-defined]
    panel._set_draft_label_text(lbl, ci_text)
    assert lbl.minimumHeight == 444
    delattr(lbl, "heightForWidth")

    # Headless fallback (no QFontMetrics): 28 chars/line * 21 px + 26 px
    monkeypatch.setattr(pp, "qt", NS(QSizePolicy=fake_qt.QSizePolicy))
    panel._set_draft_label_text(lbl, ci_text)
    assert lbl.minimumHeight == fb_lines * 21 + 26

    # Wall form container spacing & fixed height guard
    src = (_EXT / "ImplantVNLib" / "ui" / "prosthetic_panel.py").read_text(encoding="utf-8")
    assert "draft_vbox.addSpacing(14)" in src
    assert "self.wall_row_widget.setMinimumHeight(38)" in src
    assert "wall_form.addRow(\"Thành mẫu in (bắt buộc)\", self.wall_spin)" in src


def test_r3_p1_2_qc_dashboard_compact_cards_dynamic_vietnamese_diacritics() -> None:
    from ImplantVNLib.ui import case_qc_dashboard as qcd

    _FakeFontMetrics.calls.clear()
    fake_qt = NS(
        Qt=NS(ScrollBarAsNeeded=1, ScrollBarAlwaysOff=2, TextWordWrap=0x1000),
        QFontMetrics=_FakeFontMetrics,
        QSizePolicy=NS(Ignored=0, Fixed=1, Expanding=2, Preferred=3, Minimum=4, Maximum=5, MinimumExpanding=6),
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QScrollArea=_FakeScrollArea,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )
    dash = qcd.StudioCaseQcDashboard(
        qt_module=fake_qt,
        max_height=280,
        compact=True,
        use_inner_scroll=True,
    )
    for row in dash.card_rows.values():
        row["domain_label"].font = lambda: "fake-font"
        row["status_label"].font = lambda: "fake-font"
        row["domain_label"].width = 0
        row["status_label"].width = 0

    state = qcd.build_case_qc_dashboard_state(None)
    _FakeFontMetrics.calls.clear()
    dash.apply_state(state)
    assert dash.cards_scroll.widget_resizable is True
    assert dash.cards_container.size_policy == (
        fake_qt.QSizePolicy.Preferred,
        fake_qt.QSizePolicy.MinimumExpanding,
    )
    seen_widths = {call[0] for call in _FakeFontMetrics.calls}
    assert 240 in seen_widths and 220 in seen_widths
    for card in state.cards:
        row = dash.card_rows[card.domain_key]
        dom_lbl = row["domain_label"]
        st_lbl = row["status_label"]
        assert dom_lbl.max_height == 16777215
        assert st_lbl.max_height == 16777215
        assert dom_lbl.minimumHeight >= 32
        assert st_lbl.minimumHeight >= 32
        assert dom_lbl.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.MinimumExpanding)
        assert st_lbl.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.MinimumExpanding)
        assert row["frame"].size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.MinimumExpanding)
        assert row["frame"].layout().spacing == 6

    # Headless fallback without QFontMetrics uses conservative 22 chars/line * 22 px + 16 px
    fake_qt_no_fm = NS(
        Qt=NS(ScrollBarAsNeeded=1, ScrollBarAlwaysOff=2),
        QSizePolicy=fake_qt.QSizePolicy,
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QScrollArea=_FakeScrollArea,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )
    dash_fb = qcd.StudioCaseQcDashboard(qt_module=fake_qt_no_fm, max_height=None, compact=True, use_inner_scroll=False)
    for card in state.cards:
        st_text = f"[{qcd._STATUS_BADGE_VI[card.status]}] {card.reason_summary_vi}"
        fb_lines = sum(max(1, (len(p) + 21) // 22) for p in st_text.splitlines())
        assert dash_fb.card_rows[card.domain_key]["status_label"].minimumHeight == max(28, fb_lines * 22 + 16)


def test_r3_p2_1_studio_chrome_qss_and_lean_topbar_footer() -> None:
    from ImplantVNLib.ui import studio_chrome as sc

    qss = sc.build_studio_qss(sc.DEFAULT_BRAND)
    assert "QWidget#ImplantVNPanelRoot QComboBox {" in qss
    assert "min-height: 26px;" in qss
    assert "padding: 4px 8px;" in qss
    assert "QWidget#ImplantVNPanelRoot QCheckBox::indicator {" in qss
    assert "width: 15px;" in qss
    assert "border: 1.5px solid #64748b;" in qss
    assert "background: #0f172a;" in qss
    assert "QWidget#ImplantVNPanelRoot QCheckBox::indicator:checked {" in qss
    assert "border: 1.5px solid #38bdf8;" in qss
    assert "background: #0284c7;" in qss

    fixed_heights: List[int] = []

    class _TrackedFrame(_FakeWidget):
        def setFixedHeight(self, h: int) -> None:
            fixed_heights.append(int(h))

    class _TrackedBtn(_FakeWidget):
        def setCheckable(self, _flag: bool) -> None:
            pass

        def setChecked(self, _flag: bool) -> None:
            pass

    fake_qt = NS(
        QFrame=_TrackedFrame,
        QLabel=_FakeWidget,
        QPushButton=_TrackedBtn,
        QHBoxLayout=_FakeLayout,
    )
    sc.StudioTopBar(qt_module=fake_qt)
    sc.StudioFooter(qt_module=fake_qt)
    assert fixed_heights == [38, 22]


def test_r3_p2_2_sinus_short_fiducial_labels_and_text_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import sinus_panel as sp

    assert sp.SINUS_POINT_LABELS_VI["seed"] == "ImplantVN • Hạt giống xoang"
    assert sp.SINUS_POINT_LABELS_VI["site"] == "ImplantVN • Điểm mào xương"
    assert sp.SINUS_POINT_TEXT_SCALE == pytest.approx(1.65)

    class _FakeDisp:
        def __init__(self) -> None:
            self.text_scales: List[float] = []
            self.tp = NS(GetFontFamily=lambda: 4, SetFontFamily=lambda _v: None, SetFontFile=lambda _f: None)

        def GetTextProperty(self) -> Any:  # noqa: N802
            return self.tp

        def SetTextScale(self, v: float) -> None:  # noqa: N802
            self.text_scales.append(float(v))

        def Modified(self) -> None:  # noqa: N802
            pass

    class _FakeMarkups:
        PointAddedEvent = "PointAddedEvent"
        PointModifiedEvent = "PointModifiedEvent"
        PointRemovedEvent = "PointRemovedEvent"
        TransformModifiedEvent = "TransformModifiedEvent"

        def __init__(self, name: str, label0: str) -> None:
            self._name = name
            self._labels = [label0]
            self.fmt: Optional[str] = None
            self.disp = _FakeDisp()
            self.observers: dict[str, List[Callable[..., Any]]] = {}

        def GetName(self) -> str:  # noqa: N802
            return self._name

        def SetName(self, n: str) -> None:  # noqa: N802
            self._name = n

        def GetDisplayNode(self) -> _FakeDisp:  # noqa: N802
            return self.disp

        def SetControlPointLabelFormat(self, fmt: str) -> None:  # noqa: N802
            self.fmt = fmt

        def GetNumberOfControlPoints(self) -> int:  # noqa: N802
            return len(self._labels)

        def GetNthControlPointLabel(self, idx: int) -> str:  # noqa: N802
            return self._labels[idx]

        def SetNthControlPointLabel(self, idx: int, label: str) -> None:  # noqa: N802
            self._labels[idx] = label
            for cb in list(self.observers.get(self.PointModifiedEvent, [])):
                cb()

        def AddObserver(self, evt: str, cb: Callable[..., Any]) -> int:  # noqa: N802
            self.observers.setdefault(evt, []).append(cb)
            return len(self.observers[evt])

    monkeypatch.setattr(sp, "apply_vtk_vietnamese_font", lambda _dn, font_path=None: True)
    seed = _FakeMarkups("ImplantVN • Hạt giống xoang", "ImplantVN • Hạt giống xoang-1")
    site = _FakeMarkups("ImplantVN • Điểm mào xương", "ImplantVN • Điểm mào xương-1")
    assert sp.ensure_sinus_point_label_and_font(seed, "seed") is True
    assert seed.disp.text_scales == [1.65]
    assert seed.GetName() == "ImplantVN • Hạt giống xoang"

    assert sp.shorten_sinus_control_point_labels(seed, "seed", font_ok=True) is True
    assert sp.shorten_sinus_control_point_labels(site, "site", font_ok=True) is True
    assert seed.GetNthControlPointLabel(0) == "Xoang-1"
    assert site.GetNthControlPointLabel(0) == "Mào-1"
    assert seed.fmt == "Xoang-%d"
    assert site.fmt == "Mào-%d"
    assert seed.GetName() == "ImplantVN • Hạt giống xoang"
    assert site.GetName() == "ImplantVN • Điểm mào xương"

    # Observer shortens newly added label without triggering recursive invalidation
    site2 = _FakeMarkups("ImplantVN • Điểm mào xương", "ImplantVN • Điểm mào xương-1")
    inv_calls: List[int] = []
    panel = object.__new__(sp.SinusPanel)
    panel._observers = []
    panel._points = {"site": site2}
    panel._invalidate = lambda *_a, **_kw: inv_calls.append(1)
    panel._watch_point(site2, kind="site")
    for cb in site2.observers[site2.PointAddedEvent]:
        cb()
    assert site2.GetNthControlPointLabel(0) == "Mào-1"
    assert inv_calls == [1]


def test_r3_p2_3_papilla_bullets_dedup_and_guide_insertion_tooltip() -> None:
    from concurrent.futures import Future

    from ImplantVNLib.ui import guide_export_panel as gep
    from ImplantVNLib.ui import multi_implant_panel as mip

    raw = (
        "QC mào xương và gai nướu liên trụ: PASS · ESTIMATED · draft_ai · nguồn bsr_observed · cần bác sĩ xác nhận\n"
        "Độ chìm bệ: [0.00..0.50] mm · Khoảng cách mào liên trụ nhỏ nhất: 3.20 mm · Vách xương mặt ngoài nhỏ nhất: 2.10 mm\n"
        "Giả định và giới hạn: trụ ngang xương (bone_level) kết nối ngang mặt bệ (độ lùi chuyển bệ 0.0 mm); "
        "chưa đo răng tự nhiên kế cận."
    )
    formatted = mip._format_papilla_label_vi(raw)
    assert "trụ ngang xương (ngang xương)" not in formatted
    assert "trụ ngang xương kết nối ngang mặt bệ" in formatted
    assert formatted.startswith("QC mào xương và gai nướu liên trụ: PASS")
    assert "\n• Độ chìm bệ: [0.00..0.50] mm" in formatted
    assert "\nGiả định:\n• trụ ngang xương" in formatted
    assert "\n• chưa đo răng tự nhiên kế cận" in formatted
    assert mip._format_papilla_label_vi("QC gai nướu: PASS") == "QC gai nướu: PASS"

    # GuideExportPanel moves 5-decimal LPS vector into tooltip while keeping clean Vietnamese text
    panel = object.__new__(gep.GuideExportPanel)
    panel._insertion_timer = NS(stop=lambda: None)
    panel._clear_insertion_busy_status = lambda: None
    panel._revision = 1
    panel._export_key = lambda: ("k", 1)
    panel._sync_undercut_heatmap = lambda: None
    panel._input_changed = lambda: None
    panel._clear_undercut_heatmap = lambda: None
    panel._reset = lambda: None
    panel.insertion_status = _FakeWidget()
    fut: Future = Future()
    check = NS(
        passed=True,
        fraction=0.012,
        undercut_area_mm2=1.25,
        region_area_mm2=100.0,
        max_fraction=0.05,
        direction=(-0.02436, 0.37393, -0.92714),
    )
    fut.set_result(NS(check=check, sleeve_diagnostic=None, undercut_scalars=None))
    panel._insertion_job = (fut, 1, ("k", 1))
    panel._finish_insertion()
    assert "Hướng lắp trục máng: đã chọn (di chuột xem tọa độ trục hướng lắp)" in panel.insertion_status.text
    assert "vector LPS" not in panel.insertion_status.text
    assert "-0.02436" not in panel.insertion_status.text
    assert "LPS (đơn vị): (-0.02436, 0.37393, -0.92714)" in panel.insertion_status.toolTip


def test_r3_p2_4_shell_sync_busy_wait_cursor_refcount(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.ui import main_shell as ms

    events: List[Any] = []
    fake_qt = NS(
        Qt=NS(WaitCursor=9),
        QApplication=NS(
            setOverrideCursor=lambda c: events.append(("set_cursor", c)),
            restoreOverrideCursor=lambda: events.append(("restore_cursor", None)),
            processEvents=lambda *_a: events.append(("process_events", None)),
        ),
    )
    monkeypatch.setattr(ms, "qt", fake_qt)

    shell = object.__new__(ms.ImplantVNShellView)
    shell._loading = False
    shell._closing = False
    shell._busy_depth = 0
    shell._sync_busy_depth = 0
    shell._busy_progress = NS(setVisible=lambda flag: events.append(("busy_bar", bool(flag))))
    shell.session = NS(is_real_case=lambda: False, demo_bundle=object(), layers=NS(mode="clinician"), gate=NS(is_intake_blocked=False), current_step=7)
    shell.decision_panel = NS(clear=lambda: None, context=None)
    shell.guide_export_panel = NS(refresh=lambda: events.append(("refresh", None)))
    shell.request_refresh = lambda: events.append(("req_refresh", None))
    shell.chairside = NS(open_drill_protocol=lambda: (_ for _ in ()).throw(RuntimeError("boom")))

    shell._on_pose_change()
    assert ("busy_bar", True) in events
    assert ("set_cursor", 9) in events
    assert ("restore_cursor", None) in events
    assert ("busy_bar", False) in events
    assert ("process_events", None) not in events
    assert shell._sync_busy_depth == 0

    events.clear()
    with pytest.raises(RuntimeError, match="boom"):
        shell.open_drill_protocol()
    assert ("set_cursor", 9) in events
    assert ("restore_cursor", None) in events
    assert ("busy_bar", False) in events
    assert shell._sync_busy_depth == 0

    # Active outer _busy_depth prevents hiding _busy_progress prematurely
    events.clear()
    shell._busy_depth = 1
    shell._on_pose_change()
    assert ("restore_cursor", None) in events
    assert ("busy_bar", False) not in events


# ---------------------------------------------------------------------------
# R4 (Doctor-QA Run #8 -> Official PASS): 2 P1 + 4 P2 surgical polish tests
# ---------------------------------------------------------------------------
def test_r4_p1_2_snap_arch_site_to_bone_and_off_bone_warning() -> None:
    from dataclasses import dataclass
    from ImplantVNLib.ui import implant_edit as ie

    scripts_dir = _ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import slicer_e2e_real_chain as e2e_chain

    @dataclass(frozen=True)
    class _FakeSite:
        center_lps: np.ndarray
        up_lps: np.ndarray

    # Analytical maxillary voxel phantom [k, j, i] with anisotropic spacing (0.5, 0.5, 1.0) mm
    # and origin (10.0, -60.0, -15.0) LPS. Solid alveolar bone block spans LPS:
    # X in [18.0, 22.0], Y in [-51.0, -45.0], Z in [-6.0, 8.0].
    nk, nj, ni = 30, 30, 36
    aff = np.array([
        [0.5, 0.0, 0.0, 10.0],
        [0.0, 0.5, 0.0, -60.0],
        [0.0, 0.0, 1.0, -15.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    x_lps = 10.0 + 0.5 * ii
    y_lps = -60.0 + 0.5 * jj
    z_lps = -15.0 + 1.0 * kk
    bone = (
        (x_lps >= 18.0) & (x_lps <= 22.0)
        & (y_lps >= -51.0) & (y_lps <= -45.0)
        & (z_lps >= -6.0) & (z_lps <= 8.0)
    )

    # Extra-bony buccal site (X=24.8 -> 0/21 hits, bone slab is 2.8-6.8 mm away inside rad<=7)
    # For maxilla, up_lps=[0,0,-1] points occlusally; occlusal crest at Z=-6.0 has crest_h=13.0
    # relative to center_lps.z=7.0, so marching crest_h - t apically samples Z in [-6.0, +4.0].
    site_buccal = _FakeSite(center_lps=np.array([24.8, -48.0, 7.0]), up_lps=np.array([0.0, 0.0, -1.0]))
    snapped = e2e_chain._snap_arch_site_to_bone(site_buccal, bone, aff, crest_h=13.0)
    assert snapped is not site_buccal
    # Shift must be purely horizontal (orthogonal to up_lps)
    shift = np.asarray(snapped.center_lps) - np.asarray(site_buccal.center_lps)
    assert abs(float(shift @ site_buccal.up_lps)) < 1e-9
    assert 18.0 <= float(snapped.center_lps[0]) <= 22.0
    assert -51.0 <= float(snapped.center_lps[1]) <= -45.0
    # Re-snapping the now intra-bony site returns the exact same object untouched
    assert e2e_chain._snap_arch_site_to_bone(snapped, bone, aff, crest_h=13.0) is snapped

    # Pure-UX bone-envelope warning in ImplantEditPanel
    session_max = NS(demo_bundle=NS(pathway="maxilla", masks={"maxilla_skull": bone}, volume_affine_lps=aff))
    pose_off = NS(platform_lps=(24.8, -48.0, 7.0), axis_lps=(0.0, 0.0, -1.0), length_mm=10.0)
    pose_in = NS(platform_lps=(20.0, -48.0, 7.0), axis_lps=(0.0, 0.0, -1.0), length_mm=10.0)
    warn = ie._check_pose_bone_envelope(session_max, pose_off)
    assert warn == ie._OFF_BONE_WARNING_VI
    assert "ngoài vùng xương phân đoạn" in warn
    assert "HU" not in warn
    assert ie._check_pose_bone_envelope(session_max, pose_in) is None
    # Fail-safe when mask/affine missing or singular
    assert ie._check_pose_bone_envelope(NS(demo_bundle=NS(pathway="maxilla", masks={}, volume_affine_lps=aff)), pose_off) is None
    assert ie._check_pose_bone_envelope(NS(demo_bundle=NS(pathway="maxilla", masks={"maxilla_skull": bone}, volume_affine_lps=np.zeros((4, 4)))), pose_off) is None


def test_r4_p2_1_camera_focus_and_sinus_high_contrast_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.ui import main_shell as ms
    from ImplantVNLib.ui import sinus_panel as sp

    # Mock Slicer 3D camera + renderer
    cam_calls: List[Tuple[str, Any]] = []
    cam = NS(
        SetFocalPoint=lambda x, y, z: cam_calls.append(("focal", (x, y, z))),
        SetPosition=lambda x, y, z: cam_calls.append(("pos", (x, y, z))),
        SetViewUp=lambda x, y, z: cam_calls.append(("up", (x, y, z))),
    )
    ren = NS(
        GetActiveCamera=lambda: cam,
        ResetCameraClippingRange=lambda: cam_calls.append(("clip", True)),
    )
    view = NS(
        renderWindow=lambda: NS(GetRenderers=lambda: NS(GetFirstRenderer=lambda: ren)),
        forceRender=lambda: cam_calls.append(("render", True)),
    )
    lm = NS(threeDWidget=lambda _i: NS(threeDView=lambda: view))
    fake_slicer = ModuleType("slicer")
    fake_slicer.app = NS(layoutManager=lambda: lm)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)

    shell = object.__new__(ms.ImplantVNShellView)
    vis3d_calls: List[Tuple[str, bool]] = []
    seg_disp = NS(SetSegmentVisibility3D=lambda sid, v: vis3d_calls.append((sid, bool(v))))
    seg_node = NS(GetDisplayNode=lambda: seg_disp, GetSegmentation=lambda: None)
    # Right mandibular pose: LPS (+20, +10, -5) -> RAS (-20, -10, -5)
    shell.session = NS(demo_bundle=NS(pathway="mandible"), demo_scene=NS(segmentation_node=seg_node))
    ok = shell._focus_3d_camera_on_pose(NS(platform_lps=(20.0, 10.0, -5.0)))
    assert ok is True
    call_map = dict(cam_calls)
    focal = np.asarray(call_map["focal"])
    pos = np.asarray(call_map["pos"])
    np.testing.assert_allclose(focal, lps_to_ras_points([[20.0, 10.0, -5.0]])[0])
    assert abs(float(np.linalg.norm(pos - focal)) - 105.0) < 1e-6
    assert pos[0] < focal[0]  # implant side (negative RAS X)
    assert pos[2] > focal[2]  # mandible viewed from superior-occlusal (+Z)
    assert call_map["up"] == (0.0, 0.0, 1.0)
    assert call_map["clip"] is True and call_map["render"] is True
    assert ("ivn_upper_teeth", False) in vis3d_calls and ("ivn_maxilla", False) in vis3d_calls
    assert ("ivn_lower_teeth", True) in vis3d_calls and ("ivn_mandible", True) in vis3d_calls

    # Left maxillary pose: LPS (-22, +12, +8) -> RAS (+22, -12, +8)
    cam_calls.clear()
    vis3d_calls.clear()
    shell.session = NS(demo_bundle=NS(pathway="maxilla"), demo_scene=NS(segmentation_node=seg_node))
    assert shell._focus_3d_camera_on_pose(NS(platform_lps=(-22.0, 12.0, 8.0))) is True
    call_map = dict(cam_calls)
    focal_u = np.asarray(call_map["focal"])
    pos_u = np.asarray(call_map["pos"])
    assert abs(float(np.linalg.norm(pos_u - focal_u)) - 105.0) < 1e-6
    assert pos_u[0] > focal_u[0]  # positive RAS X side
    assert pos_u[2] < focal_u[2]  # maxilla viewed from inferior-occlusal (-Z)
    assert ("ivn_lower_teeth", False) in vis3d_calls and ("ivn_mandible", False) in vis3d_calls
    assert ("ivn_upper_teeth", True) in vis3d_calls and ("ivn_maxilla", True) in vis3d_calls
    assert shell._focus_3d_camera_on_pose(None) is False

    # High-contrast sinus fiducial text styling
    style_calls: List[Tuple[str, Any]] = []
    tp = NS(
        SetColor=lambda *rgb: style_calls.append(("color", rgb)),
        SetBold=lambda v: style_calls.append(("bold", v)),
        SetShadow=lambda v: style_calls.append(("shadow", v)),
        SetShadowOffset=lambda x, y: style_calls.append(("shadow_off", (x, y))),
        SetBackgroundColor=lambda *rgb: style_calls.append(("bg", rgb)),
        SetBackgroundOpacity=lambda v: style_calls.append(("bg_op", v)),
    )
    dn = NS(
        SetTextScale=lambda s: style_calls.append(("scale", s)),
        SetSelectedColor=lambda *rgb: style_calls.append(("sel_color", rgb)),
        GetTextProperty=lambda: tp,
        Modified=lambda: style_calls.append(("modified", True)),
    )
    node = NS(
        GetDisplayNode=lambda: dn,
        GetName=lambda: sp.SINUS_POINT_LABELS_VI["seed"],
        SetControlPointLabelFormat=lambda _f: None,
        GetNumberOfControlPoints=lambda: 1,
        GetNthControlPointLabel=lambda _i: "Xoang-1",
        SetNthControlPointLabel=lambda *_a: None,
    )
    sp.shorten_sinus_control_point_labels(node, "seed", font_ok=True)
    assert ("sel_color", (0.95, 0.98, 1.0)) in style_calls
    assert ("color", (0.95, 0.98, 1.0)) in style_calls
    assert ("bold", 1) in style_calls
    assert ("shadow", 1) in style_calls
    assert ("bg_op", 0.45) in style_calls


def test_r4_p2_2_direction_vector_hidden_in_auto_and_stability_align_top() -> None:
    from ImplantVNLib.ui import guide_export_panel as gep

    gep_src = (_EXT / "ImplantVNLib" / "ui" / "guide_export_panel.py").read_text(encoding="utf-8")
    assert "self.direction_vector_row" in gep_src
    assert 'zip(("X", "Y", "Z"), self.direction_spins)' in gep_src
    assert "spin.setDecimals(3)" in gep_src
    assert 'spin.setPrefix(name + " ")' not in gep_src
    assert "self.direction_vector_row.setVisible(False)" in gep_src

    panel = object.__new__(gep.GuideExportPanel)
    panel.session = NS(
        demo_bundle=NS(pathway="maxilla"),
        demo_mode=True,
        is_real_case=lambda: True,
        current_real_pose=lambda: None,
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False),
        current_step=7,
    )
    panel.step = NS(reset=lambda: None, last_result=None)
    panel.ios_provider = None
    panel.ios = NS(currentNode=lambda: None)
    panel.implant_axis = NS(currentNode=lambda: None)
    panel._implant_plan = lambda: None
    panel.direction = _FakeWidget()
    panel.insertion_box = _FakeWidget()
    panel.drill_box = _FakeWidget()
    panel.drill_panel = None
    panel.drill_status = None
    panel._drill_warning = None
    panel.insertion_mode = NS(currentIndex=0)
    panel.direction_spins = tuple(NS(value=0.0, setEnabled=lambda _v: None) for _ in range(3))
    panel.direction_vector_row = _FakeWidget()
    panel.preview_button = _FakeWidget()
    panel.export_button = _FakeWidget()
    panel.insertion_button = _FakeWidget()
    panel.insertion_status = _FakeWidget()
    panel.status = _FakeWidget()
    panel._preview_inputs = None
    panel._preview_future = None
    panel._revision = 0
    panel._insertion_error = None
    panel._context = None
    panel._export_key = lambda: ("b", True, None, None, "maxilla", ())
    panel._clinician_allowed = lambda: True
    panel._drill_available = lambda: False
    panel._dispose_drill = lambda: None
    panel._reset_insertion = lambda: None
    panel._clear_sleeve_fit_qc = lambda: None
    panel._clear_print_support_qc = lambda: None
    panel._clear_extended_qc = lambda: None
    panel._clear_preview = lambda: None
    panel._export_gate_tooltip_and_enabled = lambda _r: (False, "")

    panel.refresh()
    assert panel.direction_vector_row.visible is False
    panel.insertion_mode.currentIndex = 1
    panel.refresh()
    assert panel.direction_vector_row.visible is False
    panel.insertion_mode.currentIndex = 2
    panel.refresh()
    assert panel.direction_vector_row.visible is True

    ie_src = (_EXT / "ImplantVNLib" / "ui" / "implant_edit.py").read_text(encoding="utf-8")
    assert 'v_pol = getattr(sp_cls, "Minimum", None)' in ie_src
    assert 'align_top = getattr(qt_ns, "AlignTop", None)' in ie_src


def test_r4_p2_3_compact_welcome_banner_and_wider_audit_step_titles() -> None:
    from ImplantVNLib.logic.workflow_gate import STEPS
    from ImplantVNLib.ui import main_shell as ms
    from ImplantVNLib.ui import studio_chrome as sc

    fake_qt = NS(
        QFrame=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )
    banner = sc.StudioWelcomeBanner(qt_module=fake_qt)
    assert isinstance(banner.widget.layout(), _FakeLayout)
    assert banner.widget.max_height is not None and banner.widget.max_height <= 44
    assert banner.subtitle_label.visible is False
    assert banner.note_label.visible is False
    assert banner.title_label.toolTip
    assert banner.open_lower_btn.visible is True
    assert banner.open_upper_btn.visible is True
    assert banner.open_clinic_btn.visible is True

    # Audit step button budget: fits steps 1-4 fully, widens 5-9, and keeps ALL <= 42 chars
    for step in STEPS:
        st = NS(
            index=step.index,
            title_vi=step.title_vi,
            state_label_vi="Bị khóa",
            provenance_badge="draft_ai",
        )
        btn_txt, btn_tip = ms._format_audit_step_button_text(st, available=(step.index == 1))
        assert len(btn_txt) <= 42, (step.index, btn_txt, len(btn_txt))
        assert step.title_vi in btn_tip
    # Steps 1 & 2 are no longer truncated at 23 chars
    st1 = NS(index=1, title_vi=STEPS[0].title_vi, state_label_vi="Nháp", provenance_badge="draft_ai")
    txt1, _ = ms._format_audit_step_button_text(st1, available=True)
    assert "…" not in txt1


def test_r4_p2_4_sync_busy_repaints_bar_and_restores_status_honestly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import main_shell as ms

    events: List[Any] = []
    fake_qt = NS(
        Qt=NS(WaitCursor=9),
        QApplication=NS(
            setOverrideCursor=lambda c: events.append(("set_cursor", c)),
            restoreOverrideCursor=lambda: events.append(("restore_cursor", None)),
            processEvents=lambda *_a: events.append(("process_events", None)),
        ),
    )
    monkeypatch.setattr(ms, "qt", fake_qt)

    status_lbl = _FakeWidget("Sẵn sàng")
    status_lbl.repaint = lambda: events.append(("status_repaint", status_lbl.text))  # type: ignore[attr-defined]
    bar = NS(
        setVisible=lambda flag: events.append(("bar_vis", bool(flag))),
        repaint=lambda: events.append(("bar_repaint", True)),
    )
    shell = object.__new__(ms.ImplantVNShellView)
    shell._loading = False
    shell._closing = False
    shell._busy_depth = 0
    shell._sync_busy_depth = 0
    shell._busy_progress = bar
    shell._status_label = status_lbl
    shell.session = NS(
        is_real_case=lambda: False,
        demo_bundle=object(),
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False),
        current_step=7,
    )
    shell.decision_panel = NS(clear=lambda: None, context=None)
    shell.guide_export_panel = NS(refresh=lambda: events.append(("inside", status_lbl.text)))
    shell.request_refresh = lambda: None
    shell.chairside = NS(open_drill_protocol=lambda: status_lbl.setText("Trình tự sẵn sàng") or True)

    # _on_pose_change restores prior status when unchanged inside the block
    shell._on_pose_change()
    assert ("bar_vis", True) in events
    assert ("bar_repaint", True) in events
    assert ("inside", "Đang tính lại vùng an toàn sau khi chỉnh vị trí…") in events
    assert ("bar_vis", False) in events
    assert ("process_events", None) not in events
    assert status_lbl.text == "Sẵn sàng"

    # open_drill_protocol preserves a NEW status written inside the block
    events.clear()
    shell.open_drill_protocol()
    assert ("bar_repaint", True) in events
    assert status_lbl.text == "Trình tự sẵn sàng"
    assert ("bar_vis", False) in events


# ---------------------------------------------------------------------------
# R6 (Doctor-QA Run #10 closure: all 3 P1 + 3 P2 tickets)
# ---------------------------------------------------------------------------
def test_r6_p1_1_multitooth_guide_span_retry_and_hide_step6_drafts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from ImplantVNLib.ui import guide_export_panel as gep

    base_before = gep.default_arch_site_params()
    cands = gep._candidate_arch_site_params()
    assert [(c.arch_margin_mm, c.band_half_width_mm) for c in cands] == [
        (16.0, 8.5),
        (14.0, 7.0),
        (13.0, 8.0),
        (base_before.arch_margin_mm, base_before.band_half_width_mm),
    ]
    assert gep.default_arch_site_params() == base_before

    calls: List[Tuple[float, float, Path]] = []
    monkeypatch.setattr(gep.GuideExportPanel, "_teeth_and_jaw", staticmethod(lambda _b, _p: (np.zeros((10, 3)), "lower")))

    def fake_run_guide(_v, _f, *, site_params, output_dir, **_kw):
        calls.append((site_params.arch_margin_mm, site_params.band_half_width_mm, Path(output_dir)))
        if len(calls) < 4:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            raise gep.GuidePipelineError("simulated span failure")
        return NS(stl_path=None, metadata_path=None, ok=True)

    monkeypatch.setattr(gep, "run_guide_from_pose", fake_run_guide)
    plan = NS(platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, -1.0), diameter_mm=4.0, length_mm=10.0)
    res = gep.GuideExportPanel._run_from_pose(
        NS(pathway="mandible"),
        plan,
        (np.zeros((3, 3)), np.array([[0, 1, 2]])),
        tmp_path / "preview_out",
        0.5,
        0.001,
        gep.PREVIEW_SPACING_MM,
    )
    assert res.ok is True
    assert [(m, hw) for m, hw, _ in calls] == [(16.0, 8.5), (14.0, 7.0), (13.0, 8.0), (9.0, 7.0)]
    # Every retry attempt gets a distinct fresh directory
    assert len({str(p) for _, _, p in calls}) == 4
    assert gep.default_arch_site_params() == base_before

    # Non-guide exception must NOT silently fall back
    def boom_value(*_a, **_kw):
        raise ValueError("hard defect")

    monkeypatch.setattr(gep, "run_guide_from_pose", boom_value)
    with pytest.raises(ValueError, match="hard defect"):
        gep.GuideExportPanel._run_from_pose(
            NS(pathway="mandible"),
            plan,
            (np.zeros((3, 3)), np.array([[0, 1, 2]])),
            tmp_path / "preview_boom",
            0.5,
            0.001,
            gep.PREVIEW_SPACING_MM,
        )

    # Auto-hide Step 6 draft crown/print MRML nodes during guide preview and restore on _clear_preview
    class _FakeModelNode:
        def __init__(self, name: str, vis: bool = True) -> None:
            self._name = name
            self._vis = vis
            self._scene = object()

        def GetName(self) -> str:
            return self._name

        def GetDisplayVisibility(self) -> bool:
            return self._vis

        def SetDisplayVisibility(self, flag: bool) -> None:
            self._vis = bool(flag)

        def GetScene(self) -> Any:
            return self._scene

    crown_node = _FakeModelNode("ImplantVN_CrownContact_DRAFT", vis=True)
    print_node = _FakeModelNode("ImplantVN_PrintModel_DRAFT", vis=True)
    already_hidden = _FakeModelNode("ImplantVN_crown_DRAFT", vis=False)
    removed_later = _FakeModelNode("ImplantVN_print_DRAFT", vis=True)
    nodes_map = {n._name: n for n in (crown_node, print_node, already_hidden, removed_later)}
    fake_scene = NS(GetFirstNodeByName=lambda name: nodes_map.get(name), GetNodesByClass=lambda _c: None)
    monkeypatch.setitem(sys.modules, "slicer", NS(mrmlScene=fake_scene))

    panel = object.__new__(gep.GuideExportPanel)
    panel._preview_timer = NS(stop=lambda: None)
    panel._clear_sleeve_fit_qc = lambda **_kw: None
    panel._clear_print_support_qc = lambda **_kw: None
    panel._clear_extended_qc = lambda **_kw: None
    panel._preview_future = None
    panel.preview_node = None
    panel.last_preview = None
    panel._hide_step6_drafts_for_preview()
    assert crown_node._vis is False
    assert print_node._vis is False
    assert already_hidden._vis is False
    assert removed_later._vis is False
    removed_later._scene = None
    panel._clear_preview()
    assert crown_node._vis is True
    assert print_node._vis is True
    assert already_hidden._vis is False
    assert removed_later._vis is False  # removed node untouched


def test_r6_p1_2_zfighting_print_ios_undercut_lift_and_multi_bridge_ghost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.logic import guide_export_step as ges
    from ImplantVNLib.ui import multi_implant_panel as mip
    from ImplantVNLib.ui import prosthetic_panel as pp

    # 1) ProstheticPanel hides ONLY base IOS 3D surface for PrintModel & restores cleanly
    class _FakeDisp:
        def __init__(self) -> None:
            self.vis3d = True
            self.vis2d = True

        def GetVisibility3D(self) -> bool:
            return self.vis3d

        def SetVisibility3D(self, flag: bool) -> None:
            self.vis3d = bool(flag)

        def SetSaveWithScene(self, _flag: bool) -> None:
            pass

    ios_disp = _FakeDisp()
    ios_node = NS(GetDisplayNode=lambda: ios_disp, GetScene=lambda: object())
    pan = object.__new__(pp.ProstheticPanel)
    pan._ios_provider = lambda: ios_node
    pan._draft_nodes = {}
    pan._hide_ios_3d_for_print()
    assert ios_disp.vis3d is False
    assert ios_disp.vis2d is True
    pan._restore_ios_3d_for_print()
    assert ios_disp.vis3d is True

    # Safe fallback on mock node without SetVisibility3D
    pan._ios_provider = lambda: NS(GetDisplayNode=lambda: NS(), GetScene=lambda: object())
    pan._hide_ios_3d_for_print()
    assert getattr(pan, "_ios_3d_hidden_by_print", None) is None

    # 2) Undercut heatmap lifts closed unit cube strictly outward by +0.06 mm
    v = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    v_lifted = ges._offset_vertices_along_outward_normals(v, f, 0.06)
    disp_vecs = v_lifted - v
    assert np.allclose(np.linalg.norm(disp_vecs, axis=1), 0.06, atol=1e-9)
    assert np.all(np.einsum("ij,ij->i", disp_vecs, v) > 0.0)
    # Inward-wound cube still offsets outward!
    v_lifted_rev = ges._offset_vertices_along_outward_normals(v, f[:, ::-1], 0.06)
    assert np.allclose(v_lifted_rev, v_lifted, atol=1e-9)

    # 3) MultiImplantPanel ghosts opposing model node & restores on _reset_result, coral-red blocked bridge
    class _OppDisp:
        def __init__(self) -> None:
            self.opacity = 1.0
            self.color = (1.0, 1.0, 1.0)

        def GetOpacity(self) -> float:
            return self.opacity

        def SetOpacity(self, val: float) -> None:
            self.opacity = float(val)

        def GetColor(self) -> Tuple[float, float, float]:
            return self.color

        def SetColor(self, r: float, g: float, b: float) -> None:
            self.color = (float(r), float(g), float(b))

    opp_disp = _OppDisp()
    opp_node = NS(GetDisplayNode=lambda: opp_disp, GetScene=lambda: object())
    mp = object.__new__(mip.MultiImplantPanel)
    mp.nodes = {"opposing": NS(currentNode=lambda: opp_node)}
    mp._ghost_opposing_node()
    assert opp_disp.opacity == pytest.approx(0.16)
    assert opp_disp.color == pytest.approx((0.74, 0.78, 0.84))
    mp._restore_opposing_node()
    assert opp_disp.opacity == pytest.approx(1.0)
    assert opp_disp.color == pytest.approx((1.0, 1.0, 1.0))

    published_colors: List[Tuple[float, float, float]] = []
    monkeypatch.setattr(
        mip,
        "model_node_from_mesh_lps",
        lambda _v, _f, *, name, color_rgb, opacity: (
            published_colors.append(tuple(color_rgb))
            or NS(SetSaveWithScene=lambda _b: None, SetAttribute=lambda _k, _v2: None, GetScene=lambda: None)
        ),
    )
    monkeypatch.setattr(mip.multi, "describe", lambda _r: "Mô tả cầu ảo")
    mp.kit = NS(currentData="simulation")
    mp.catalog = {}
    mp.report = _FakeWidget()
    mp.status = _FakeWidget()
    mp._stop_timer_if_idle = lambda: None
    mp._sync = lambda: None
    mp.step = NS(
        collect=lambda: NS(
            blocked=True,
            bridge=NS(vertices_lps=v, faces=f, status="ESTIMATED", requires_doctor_confirmation=True),
            bridge_qc=None,
            bridge_qc_error=None,
            path=NS(compatible=True),
        )
    )
    mp._publish()
    assert published_colors[-1] == mip._BRIDGE_BLOCKED_COLOR
    assert "#7f1d1d" in mp.status.styleSheet


def test_r6_p1_3_semantic_pills_and_plain_vietnamese() -> None:
    from ImplantVNLib.ui import guide_export_panel as gep
    from ImplantVNLib.ui import implant_edit as ie
    from ImplantVNLib.ui import multi_implant_panel as mip
    from ImplantVNLib.ui import prosthetic_panel as pp
    from ImplantVNLib.ui import sinus_panel as sp

    for pass_s, fail_s, unk_s in (
        (ie._DRAFT_PASS_STYLE, ie._VERDICT_STYLE[ie.FAIL], ie._UNKNOWN_STYLE),
        (pp._DRAFT_PASS_STYLE, pp._ERR_STYLE, pp._WARN_STYLE),
        (mip._MI_DRAFT_PASS_STYLE, mip._MI_FAIL_STYLE, mip._MI_UNKNOWN_STYLE),
        (gep._GUIDE_DRAFT_PASS_STYLE, gep._GUIDE_FAIL_STYLE, gep._GUIDE_UNKNOWN_STYLE),
        (sp._SINUS_DRAFT_PASS_STYLE, sp._SINUS_FAIL_STYLE, sp._SINUS_UNKNOWN_STYLE),
    ):
        assert "#115e59" in pass_s and "#2dd4bf" in pass_s
        assert "#7f1d1d" in fail_s and "#f87171" in fail_s
        assert "#78350f" in unk_s and "#f59e0b" in unk_s

    g_txt = gep._humanize_guide_ui_text(
        "ivn_estimated_no_bsr_formula · bsr_observed · tự động BSR · cữ tham khảo BSR · (CLEAR) · UNVERIFIED"
    )
    assert "BSR" not in g_txt and "bsr_observed" not in g_txt and "UNVERIFIED" not in g_txt
    assert "An toàn" in g_txt and "Chưa kiểm chứng" in g_txt
    assert "BSR" not in ie._humanize_primary_stability_text("ivn_estimated_no_bsr_formula bsr_observed")
    assert "BSR" not in pp._localize_prosthetic_qc_text_vi("nguồn bsr_observed")
    assert "ngưỡng tham khảo kỹ thuật" in pp._localize_prosthetic_qc_text_vi("preset bsr_observed")
    assert "BSR" not in pp._localize_prosthetic_qc_text_vi("preset bsr_observed")
    assert "BSR" not in mip._format_clinician_vi_text("nguồn bsr_observed")


def test_r6_p2_1_2_3_heights_word_boundary_step3_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.ui import chairside_panel as cp
    from ImplantVNLib.ui import guide_export_panel as gep
    from ImplantVNLib.ui import main_shell as ms
    from ImplantVNLib.ui import multi_implant_panel as mip
    from ImplantVNLib.ui import prosthetic_panel as pp
    from ImplantVNLib.ui import reslice_measure_panel as rmp
    from ImplantVNLib.logic.workflow_gate import STEPS

    # P2-1 / R7 P1-1: Pill-aware wrapped label heuristic prevents overlap with wall_row_widget
    # while staying compact (< 130 px for 100 chars; old heuristic was >= 134 px).
    sample = "A" * 100
    h = pp.ProstheticPanel._measure_draft_label_height(NS(width=lambda: 340, font=lambda: None), sample)
    assert 90 <= h <= 130

    prof = _FakeWidget()
    prof.setMaximumHeight = lambda val: setattr(prof, "max_h", val)  # type: ignore[attr-defined]
    rmp_pan = object.__new__(rmp.ResliceMeasurePanel)
    rmp_pan.profile = prof
    rmp_pan._autofit_profile_height("\n".join(f"line {i}" for i in range(12)))
    assert 200 <= prof.minimumHeight <= 420
    assert prof.max_h == 420

    rep = _FakeWidget()
    rep.setMaximumHeight = lambda val: setattr(rep, "max_h", val)  # type: ignore[attr-defined]
    mip._autofit_report_height(rep, "\n".join(f"row {i}" for i in range(14)))
    assert 200 <= rep.minimumHeight <= 420
    assert rep.max_h == 420

    # P2-2: Word-boundary truncation never cuts Vietnamese syllables mid-word
    for step in STEPS:
        st = NS(index=step.index, title_vi=step.title_vi, state_label_vi="Bị khóa", provenance_badge="draft_ai")
        btn_txt, _tip = ms._format_audit_step_button_text(st, available=(step.index == 1))
        assert len(btn_txt) <= 42
        if "…" in btn_txt:
            prefix = btn_txt.split(". ", 1)[1].split("…", 1)[0].replace("&&", "&")
            assert step.title_vi.startswith(prefix)
            assert step.title_vi[len(prefix)] == " " or prefix.endswith(" ")

    # Step 3 hides unregistered raw IOS node and restores cleanly when leaving Step 3
    class _IOSNode:
        def __init__(self, parent: Any = None) -> None:
            self._parent = parent
            self._scene = object()
            self.disp = NS(
                vis=True,
                GetVisibility3D=lambda: self.disp.vis,
                SetVisibility3D=lambda flag: setattr(self.disp, "vis", bool(flag)),
            )

        def GetParentTransformNode(self) -> Any:
            return self._parent

        def GetDisplayNode(self) -> Any:
            return self.disp

        def GetScene(self) -> Any:
            return self._scene

    raw_ios = _IOSNode(parent=None)
    shell = object.__new__(ms.ImplantVNShellView)
    shell.reg_panel = NS(_model=raw_ios)
    shell.session = NS(demo_scene=NS(mesh_nodes=[raw_ios]))
    shell._hide_unregistered_ios_for_step3()
    assert raw_ios.disp.vis is False
    shell._restore_unregistered_ios_from_step3()
    assert raw_ios.disp.vis is True

    # P2-3: GuideExportPanel caches CBCT teeth cloud across repeat _cached_teeth_and_jaw calls
    g = object.__new__(gep.GuideExportPanel)
    extract_calls = [0]
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    bundle = NS(pathway="mandible", masks={"lower_teeth": mask}, volume_affine_lps=np.eye(4), seg_meta={"mask_sha256": "abc123"})

    def fake_tej(_b, _p):
        extract_calls[0] += 1
        return (np.zeros((5, 3)), "lower")

    monkeypatch.setattr(g, "_teeth_and_jaw", fake_tej)
    assert g._cached_teeth_and_jaw(bundle, NS(catalog_ref=None))[1] == "lower"
    assert g._cached_teeth_and_jaw(bundle, NS(catalog_ref=None))[1] == "lower"
    assert extract_calls[0] == 1

    # ChairsidePanel.open_drill_protocol wraps body in shell._begin_sync_busy / _end_sync_busy
    busy_events: List[str] = []
    chair = object.__new__(cp.ChairsidePanel)
    chair.session = None
    chair.shell = NS(
        _loading=False,
        _closing=False,
        _begin_sync_busy=lambda _m=None: busy_events.append("begin"),
        _end_sync_busy=lambda: busy_events.append("end"),
        _set_status=lambda _m: None,
    )
    chair.show_message = lambda _m: None
    assert chair.open_drill_protocol() is False
    assert busy_events == ["begin", "end"]
