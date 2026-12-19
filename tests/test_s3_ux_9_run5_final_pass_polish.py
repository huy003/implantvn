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
    # Draft AI PASS keeps amber _UNKNOWN_STYLE (never falsely turns approved green)
    assert lbl.styleSheet == ie._UNKNOWN_STYLE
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
    assert lbl.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.Minimum)
    assert "padding: 3px 2px" in lbl.styleSheet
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
        QSizePolicy=NS(Ignored=0, Fixed=1, Expanding=2, Preferred=3, Minimum=4, Maximum=5),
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
        assert dom_lbl.minimumHeight >= 24, dk
        assert st_lbl.minimumHeight >= 24, dk
        assert "padding: 3px 4px" in dom_lbl.styleSheet, dk
        assert "padding: 3px 4px" in st_lbl.styleSheet, dk
        assert "line-height" not in dom_lbl.styleSheet, dk
        assert dom_lbl.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.Minimum), dk
        assert st_lbl.size_policy == (fake_qt.QSizePolicy.Preferred, fake_qt.QSizePolicy.Minimum), dk
        assert frame.layout().margins == (8, 6, 8, 6), dk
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
