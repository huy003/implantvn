"""Stage 2 S2-1 tests: Multi-Implant & All-on-X Chairside UI Wiring + Demo Step 7 Fix.

Covers:
1. Demo-mode + L8 seed Step 7 P0 deadlock fix (preview_only=True, zero ReviewGraph mutation,
   open_multi() -> True, zero 'ReviewGraph' substring in visible UI error text).
2. Live Vision QA P1 2D MPR slice-intersection projection on primary & secondary implants.
3. MultiImplantPanel persistence across step switches 7 -> 6 -> 7 (5x) with hide-not-dispose,
   restore_multi_implant_drafts with observer suppression, and RemoveObserver == AddObserver on dispose().
4. Site cap MAX_MULTI_SITES == 8 lockstep (2-unit bridge, 4-site All-on-4, 6-site All-on-6,
   8-site All-on-8, 9th site rejected, 2-site Locator) on real_lower & real_upper with default
   auto insertion axis and zero Slicer Markups node.
5. bsr_observed _LIMITS prefill (ESTIMATED, editable) and empty _LIMITS -> UNKNOWN (never 0).
6. Wave 25/26 All-on-X worker isolation (zero MRML/ReviewGraph), generation-counter stale drop,
   allonx_qc_bundles passing case_qc_dashboard._audit_input_tree, Rule 5 honesty, zero PHI/F06,
   and Python 3.9 AST hygiene.
"""
from __future__ import annotations

import ast
from concurrent.futures import CancelledError, Future
from copy import deepcopy
import logging
import math
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import Mock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_MOD = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_SLICER_MOD)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import frames, planner  # noqa: E402
from ivn.multi_implant import check_common_insertion_path  # noqa: E402
from ivn.phi_f06_guard import has_explicit_phi_text  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402

from ImplantVNLib.logic import multi_implant_step as multi  # noqa: E402
from ImplantVNLib.logic.implant_edit import (  # noqa: E402
    EditPose,
    PlacementEditError,
    PlacementEditor,
    estimated_view_pose,
)
from ImplantVNLib.logic.real_sample import attach_segmentation, load_real_bundle, real_bundle_dir  # noqa: E402
from ImplantVNLib.logic.real_segmentation import load_segmentation  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import case_qc_dashboard  # noqa: E402
from ImplantVNLib.ui import implant_edit as edit_ui  # noqa: E402
from ImplantVNLib.ui import multi_implant_panel as multi_ui  # noqa: E402
from ImplantVNLib.ui.implant_edit import ImplantEditPanel  # noqa: E402
from ImplantVNLib.ui.multi_implant_panel import (  # noqa: E402
    ALLONX_QC_KEYS,
    MODE_ALLONX_BAR_MUA,
    MODE_FIXED_BRIDGE,
    MODE_OVERDENTURE_LOCATOR,
    PROSTHETIC_MODES,
    MultiImplantPanel,
)


# ---------------------------------------------------------------------------
# Lightweight Qt / CTK / Slicer test harness with exact observer accounting
# ---------------------------------------------------------------------------


class _Signal:
    def __init__(self) -> None:
        self._slots: List[Any] = []

    def connect(self, fn: Any) -> None:
        self._slots.append(fn)

    def emit(self, *args: Any) -> None:
        for fn in list(self._slots):
            fn(*args)


class _Widget:
    def __init__(self, *_a: Any, **_kw: Any) -> None:
        self.enabled = True
        self.visible = True
        self.deleted = False
        self._blocked = False
        self._layout = None

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setVisible(self, flag: bool) -> None:
        self.visible = bool(flag)

    def show(self) -> None:
        self.visible = True

    def hide(self) -> None:
        self.visible = False

    def deleteLater(self) -> None:
        self.deleted = True

    def blockSignals(self, flag: bool) -> None:
        self._blocked = bool(flag)

    def setMaximumWidth(self, _w: int) -> None:
        pass

    def setMaximumHeight(self, _h: int) -> None:
        pass

    def setMinimumHeight(self, _h: int) -> None:
        pass


class _Layout:
    def __init__(self, _parent: Any = None) -> None:
        self.widgets: List[Any] = []

    def addWidget(self, w: Any, *_a: Any) -> None:
        self.widgets.append(w)

    def removeWidget(self, w: Any) -> None:
        if w in self.widgets:
            self.widgets.remove(w)

    def addLayout(self, _lay: Any, *_a: Any) -> None:
        pass

    def addRow(self, _label: Any, w: Any) -> None:
        self.widgets.append(w)

    def setContentsMargins(self, *_a: Any) -> None:
        pass

    def setColumnStretch(self, *_a: Any) -> None:
        pass


class _Label(_Widget):
    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.text = str(text)
        self.style = ""

    def setText(self, text: str) -> None:
        self.text = str(text)

    def clear(self) -> None:
        self.text = ""

    def setWordWrap(self, _v: bool) -> None:
        pass

    def setTextFormat(self, _fmt: Any) -> None:
        pass

    def setStyleSheet(self, css: str) -> None:
        self.style = str(css)


class _LineEdit(_Widget):
    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.text = str(text)
        self.placeholder = ""
        self.textChanged = _Signal()

    def setText(self, text: str) -> None:
        self.text = str(text)

    def clear(self) -> None:
        self.text = ""
        if not self._blocked:
            self.textChanged.emit(self.text)

    def setPlaceholderText(self, text: str) -> None:
        self.placeholder = str(text)


class _PlainTextEdit(_Widget):
    def __init__(self) -> None:
        super().__init__()
        self.plainText = ""

    def setReadOnly(self, _v: bool) -> None:
        pass

    def setPlainText(self, text: str) -> None:
        self.plainText = str(text)

    def toPlainText(self) -> str:
        return self.plainText

    def clear(self) -> None:
        self.plainText = ""


class _Button(_Widget):
    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.text = str(text)
        self.clicked = _Signal()

    def setText(self, text: str) -> None:
        self.text = str(text)

    def clear(self) -> None:
        self.text = ""


class _CheckBox(_Widget):
    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.text = str(text)
        self.checked = False
        self.toggled = _Signal()

    def setChecked(self, flag: bool) -> None:
        flag = bool(flag)
        if self.checked != flag:
            self.checked = flag
            if not self._blocked:
                self.toggled.emit(flag)

    def isChecked(self) -> bool:
        return self.checked


class _ComboBox(_Widget):
    AdjustToMinimumContentsLengthWithIcon = 1

    def __init__(self) -> None:
        super().__init__()
        self._items: List[Tuple[str, Any]] = []
        self._idx = -1
        self.currentIndexChanged = _Signal()

    def setSizeAdjustPolicy(self, _p: Any) -> None:
        pass

    def setMinimumContentsLength(self, _n: int) -> None:
        pass

    def addItem(self, label: str, data: Any = None) -> None:
        self._items.append((str(label), data))
        if self._idx < 0:
            self._idx = 0

    def clear(self) -> None:
        self._items.clear()
        self._idx = -1

    def findData(self, data: Any) -> int:
        for i, (_lbl, val) in enumerate(self._items):
            if val == data:
                return i
        return -1

    @property
    def currentIndex(self) -> int:
        return self._idx

    @property
    def currentData(self) -> Any:
        if 0 <= self._idx < len(self._items):
            return self._items[self._idx][1]
        return None

    def setCurrentIndex(self, idx: int) -> None:
        self._idx = int(idx)
        if not self._blocked:
            self.currentIndexChanged.emit(self._idx)

    def select_data(self, data: Any) -> None:
        idx = self.findData(data)
        assert idx >= 0, f"Combo item {data!r} not found in {self._items}"
        self.setCurrentIndex(idx)


class _SpinBox(_Widget):
    def __init__(self) -> None:
        super().__init__()
        self.value = 0.0
        self.valueChanged = _Signal()

    def setRange(self, _lo: float, _hi: float) -> None:
        pass

    def setDecimals(self, _d: int) -> None:
        pass

    def setSingleStep(self, _s: float) -> None:
        pass

    def setSuffix(self, _s: str) -> None:
        pass

    def setKeyboardTracking(self, _v: bool) -> None:
        pass

    def setValue(self, val: float) -> None:
        self.value = float(val)
        if not self._blocked:
            self.valueChanged.emit(self.value)


class _ListItem:
    def __init__(self, text: str) -> None:
        self.text = str(text)

    def setText(self, text: str) -> None:
        self.text = str(text)

    def clear(self) -> None:
        self.text = ""


class _ListWidget(_Widget):
    def __init__(self) -> None:
        super().__init__()
        self._items: List[_ListItem] = []
        self._row = -1
        self.currentRowChanged = _Signal()

    @property
    def currentRow(self) -> int:
        return self._row

    def setCurrentRow(self, row: int) -> None:
        self._row = int(row)
        if not self._blocked:
            self.currentRowChanged.emit(self._row)

    def addItem(self, text: str) -> None:
        self._items.append(_ListItem(text))

    def item(self, idx: int) -> _ListItem:
        return self._items[idx]

    def takeItem(self, row: int) -> _ListItem:
        removed = self._items.pop(row)
        if self._row >= len(self._items):
            self._row = len(self._items) - 1
        return removed

    def clear(self) -> None:
        self._items.clear()
        self._row = -1

    def count(self) -> int:
        return len(self._items)


class _CollapsibleButton(_Widget):
    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.text = str(text)
        self._collapsed = True
        self.toggled = _Signal()

    @property
    def collapsed(self) -> bool:
        return self._collapsed

    @collapsed.setter
    def collapsed(self, val: bool) -> None:
        val = bool(val)
        if self._collapsed != val:
            self._collapsed = val
            if not self._blocked:
                self.toggled.emit(not val)


class _Timer:
    def __init__(self, _parent: Any = None) -> None:
        self.timeout = _Signal()
        self.running = False

    def setInterval(self, _ms: int) -> None:
        pass

    def setSingleShot(self, _v: bool) -> None:
        pass

    def start(self, *_a: Any) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False


class _NodeComboBox(_Widget):
    def __init__(self) -> None:
        super().__init__()
        self._node = None
        self.nodeTypes: List[str] = []
        self.selectNodeUponCreation = False
        self.addEnabled = False
        self.removeEnabled = False
        self.noneEnabled = True
        self._cb = None

    def setMRMLScene(self, _scene: Any) -> None:
        pass

    def setCurrentNode(self, node: Any) -> None:
        self._node = node
        if self._cb is not None:
            self._cb(node)

    def currentNode(self) -> Any:
        return self._node

    def connect(self, _sig: str, cb: Any) -> None:
        self._cb = cb


class _ObserverCounter:
    def __init__(self) -> None:
        self.added = 0
        self.removed = 0
        self._next_tag = 1
        self._live: Dict[int, str] = {}

    def add(self, event: Any) -> int:
        tag = self._next_tag
        self._next_tag += 1
        self.added += 1
        self._live[tag] = str(event)
        return tag

    def remove(self, tag: int) -> None:
        if tag in self._live:
            del self._live[tag]
            self.removed += 1


class _FakeDisplayNode:
    def __init__(self, counter: _ObserverCounter) -> None:
        self._counter = counter
        self.color = (1.0, 1.0, 1.0)
        self.visible = True
        self.visibility_2d = False
        self.slice_intersection_visibility = False
        self.slice_intersection_thickness = 1
        self.editor_visibility = False

    def SetColor(self, r: float, g: float, b: float) -> None:
        self.color = (r, g, b)

    def SetVisibility(self, v: bool) -> None:
        self.visible = bool(v)

    def SetVisibility2D(self, v: bool) -> None:
        self.visibility_2d = bool(v)

    def SetSliceIntersectionVisibility(self, v: bool) -> None:
        self.slice_intersection_visibility = bool(v)

    def SetSliceIntersectionThickness(self, t: int) -> None:
        self.slice_intersection_thickness = int(t)

    def SetEditorVisibility(self, v: bool) -> None:
        self.editor_visibility = bool(v)

    def GetEditorVisibility(self) -> bool:
        return self.editor_visibility

    def AddObserver(self, event: Any, _cb: Any, *_a: Any) -> int:
        return self._counter.add(event)

    def RemoveObserver(self, tag: int) -> None:
        self._counter.remove(tag)


class _FakeModelNode:
    def __init__(self, counter: _ObserverCounter, name: str = "model") -> None:
        self._counter = counter
        self.name = name
        self._disp = _FakeDisplayNode(counter)
        self._attrs: Dict[str, str] = {}
        self._scene = object()

    def SetName(self, name: str) -> None:
        self.name = str(name)

    def GetDisplayNode(self) -> _FakeDisplayNode:
        return self._disp

    def SetAttribute(self, k: str, v: str) -> None:
        self._attrs[str(k)] = str(v)

    def SetSaveWithScene(self, _v: bool) -> None:
        pass

    def GetScene(self) -> Any:
        return self._scene

    def AddObserver(self, event: Any, _cb: Any, *_a: Any) -> int:
        return self._counter.add(event)

    def RemoveObserver(self, tag: int) -> None:
        self._counter.remove(tag)


class _TrackedImplantScene:
    """Fake SlicerImplantScene that tracks AddObserver/RemoveObserver and MPR visibility."""

    def __init__(self, counter: _ObserverCounter, model: Any, axis: Any, pose: EditPose) -> None:
        self._counter = counter
        self.base_pose = pose
        self.model_node = _FakeModelNode(counter, "Implant")
        self.axis_node = _FakeModelNode(counter, "Axis")
        self.transform_node = _FakeModelNode(counter, "Transform")
        self.handles_shown = False
        self.model_visible = True
        self.disposed = False
        self._tags: List[Tuple[Any, int]] = []

    def attach(self, _editor: Any) -> None:
        for ev in ("TransformModifiedEvent", "StartInteractionEvent", "EndInteractionEvent"):
            tag = self.transform_node.AddObserver(ev, lambda *_a: None)
            self._tags.append((self.transform_node, tag))

    def set_handles_visible(self, visible: bool) -> None:
        self.handles_shown = bool(visible)
        self.transform_node.GetDisplayNode().SetEditorVisibility(visible)

    def set_model_visible(self, visible: bool) -> None:
        self.model_visible = bool(visible)
        self.model_node.GetDisplayNode().SetVisibility(visible)

    def show_pose(self, pose: EditPose, *, rebuild: bool) -> None:
        if rebuild:
            self.base_pose = pose

    def dispose(self) -> None:
        if self.disposed:
            return
        self.disposed = True
        for node, tag in self._tags:
            node.RemoveObserver(tag)
        self._tags.clear()


def _install_fake_qt_slicer(monkeypatch: pytest.MonkeyPatch, counter: _ObserverCounter) -> None:
    fake_qt = NS(
        QGroupBox=_Widget,
        QWidget=_Widget,
        QVBoxLayout=_Layout,
        QHBoxLayout=_Layout,
        QGridLayout=_Layout,
        QFormLayout=_Layout,
        QLabel=_Label,
        QLineEdit=_LineEdit,
        QPlainTextEdit=_PlainTextEdit,
        QPushButton=_Button,
        QCheckBox=_CheckBox,
        QComboBox=_ComboBox,
        QDoubleSpinBox=_SpinBox,
        QListWidget=_ListWidget,
        QTimer=_Timer,
        Qt=NS(PlainText=0),
    )
    fake_ctk = NS(ctkCollapsibleButton=_CollapsibleButton)
    fake_slicer = NS(mrmlScene=object(), qMRMLNodeComboBox=_NodeComboBox)
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    monkeypatch.setitem(sys.modules, "ctk", fake_ctk)
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    monkeypatch.setattr(edit_ui, "qt", fake_qt)
    monkeypatch.setattr(edit_ui, "_HAS_QT", True)
    monkeypatch.setattr(edit_ui.ImplantEditPanel, "_has_slicer", staticmethod(lambda: True))
    monkeypatch.setattr(
        edit_ui,
        "SlicerImplantScene",
        lambda model, axis, pose: _TrackedImplantScene(counter, model, axis, pose),
    )
    monkeypatch.setattr(
        multi_ui,
        "SlicerImplantScene",
        lambda model, axis, pose: _TrackedImplantScene(counter, model, axis, pose),
    )


def _synthetic_real_session(pathway: str = "mandible") -> ShellSession:
    vol = np.zeros((17, 17, 17), dtype=np.float32)
    affine = np.eye(4, dtype=float)
    affine[:3, 3] = (-8.0, -8.0, -8.0)
    bone_key = "mandible" if pathway == "mandible" else "maxilla_skull"
    masks = {bone_key: np.ones_like(vol, dtype=bool)}
    bundle = NS(
        is_real=True,
        case_id="SYNTHETIC-S2-1",
        case_key="real_lower" if pathway == "mandible" else "real_upper",
        site_fdi=46 if pathway == "mandible" else 16,
        pathway=pathway,
        volume_data=vol,
        volume_affine_lps=affine,
        masks=masks,
    )
    session = ShellSession(workflow_mode="demo")
    session.multi_implant_drafts = ()  # S2-X1: S2-3 owns initializing on ShellSession
    session.load_demo_bundle(bundle, NS(volume_node=object()))
    session.select_step(7)
    return session


def _real_bundle_or_skip(case_key: str) -> Any:
    bdir = real_bundle_dir(case_key)
    if bdir is None or not bdir.is_dir():
        pytest.skip(f"Local demo bundle {case_key!r} not available")
    bundle = load_real_bundle(bdir)
    if not getattr(bundle, "masks", None):
        bundle = attach_segmentation(bundle, load_segmentation(bdir))
    return bundle


def _make_arch_poses(bundle: Any, fdis: Tuple[int, ...]) -> Tuple[Tuple[int, EditPose], ...]:
    """Build valid CBCT_LPS poses inside the real bundle FOV along an arch arc."""
    base = estimated_view_pose(bundle)
    cx, cy, cz = base.platform_lps
    axis = base.axis_lps
    n = len(fdis)
    out = []
    for idx, fdi in enumerate(fdis):
        t = (idx - (n - 1) / 2.0) / max(1.0, (n - 1) / 2.0)
        x = cx + t * 24.0
        y = cy - (1.0 - t * t) * 12.0
        out.append((fdi, EditPose((x, y, cz), axis, 4.0, 10.0, "sim-I")))
    return tuple(out)


# ---------------------------------------------------------------------------
# 1. Demo Mode + L8 Seed P0 Deadlock Fix + ReviewGraph Error Sanitization
# ---------------------------------------------------------------------------


def test_demo_mode_with_l8_seed_stays_preview_only_and_opens_multi_without_mutating_review_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter = _ObserverCounter()
    _install_fake_qt_slicer(monkeypatch, counter)
    session = _synthetic_real_session("mandible")
    seed_pose = EditPose((1.0, 2.0, 3.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    # Confirm Mốc L8 on Step 5 while in default Demo mode
    session.select_step(5)
    session.set_real_implant_seed(
        seed_pose.platform_lps, seed_pose.axis_lps, seed_pose.diameter_mm, seed_pose.length_mm, "BS. Demo"
    )
    assert session.demo_mode is True
    assert session.real_seed is not None

    graph = session.gate.graph
    snap_before = ({k: (a.state, a.version) for k, a in graph.a.items()}, list(graph.log))

    # Return to Step 7: editor MUST stay preview_only=True with ZERO ReviewGraph mutation
    session.select_step(7)
    panel = ImplantEditPanel(
        session,
        lambda: "BS. Demo",
        lambda: None,
        on_commit=lambda _: pytest.fail("Demo preview must NEVER commit to ReviewGraph"),
    )
    panel.refresh()
    assert panel.editor is not None
    assert panel.editor.preview_only is True
    assert panel.editor.edit_blocker() is None
    assert session.plan_edit is None

    # Dragging updates draft_implant_pose without PlacementEditError or ReviewGraph mutation
    panel.editor.set_platform((2.5, 2.0, 3.0))
    panel.editor.flush()
    assert session.draft_implant_pose is not None
    assert session.draft_implant_pose.platform_lps == pytest.approx((2.5, 2.0, 3.0))
    snap_after = ({k: (a.state, a.version) for k, a in graph.a.items()}, list(graph.log))
    assert snap_after == snap_before

    # open_multi() returns True and exposes active MultiImplantPanel
    assert panel.open_multi() is True
    assert panel.multi_panel is not None
    assert panel.multi_panel.active() is True
    assert "ReviewGraph" not in panel.info_label.text

    # Sanitization: raw ReviewGraph PlacementEditError NEVER leaks into clinician label
    panel._guard(
        lambda: (_ for _ in ()).throw(
            PlacementEditError("Chế độ Trải nghiệm (demo) không được thay đổi ReviewGraph khi chỉnh implant")
        )
    )
    assert "ReviewGraph" not in panel.info_label.text
    assert "reviewgraph" not in panel.info_label.text.lower()
    panel.editor.last_error = "Chế độ Trải nghiệm (demo) không được thay đổi ReviewGraph khi chỉnh implant"
    panel.refresh()
    assert "ReviewGraph" not in panel.info_label.text
    assert "Chế độ Trải nghiệm chỉ cho phép xem thử vị trí nháp" in panel.info_label.text

    # Gated checks for open_multi(): off-step, intake-blocked, and consultation mode all return False
    session.select_step(6)
    assert panel.open_multi() is False
    session.select_step(7)
    session.layers.set_mode("patient_consultation")
    assert panel.open_multi() is False

    panel.dispose()
    assert counter.removed == counter.added


# ---------------------------------------------------------------------------
# 2. Live Vision QA P1: 2D MPR Implant Projection
# ---------------------------------------------------------------------------


def test_2d_mpr_slice_intersection_visibility_enabled_on_primary_and_secondary_implants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter = _ObserverCounter()
    _install_fake_qt_slicer(monkeypatch, counter)
    session = _synthetic_real_session("mandible")
    panel = ImplantEditPanel(session, lambda: "BS. Demo", lambda: None)
    panel.refresh()
    assert panel.editor is not None and panel.editor.scene is not None
    disp = panel.editor.scene.model_node.GetDisplayNode()
    # P3-1: Prefer non-deprecated SetVisibility2D over SetSliceIntersectionVisibility
    assert disp.visibility_2d is True
    assert disp.slice_intersection_visibility is False
    assert disp.slice_intersection_thickness == 2

    assert panel.open_multi() is True
    mp = panel.multi_panel
    mp.kit.select_data("simulation")
    mp.fdi.select_data(46)
    mp._guard(mp._add)
    sec_disp = mp.editors[46].scene.model_node.GetDisplayNode()
    assert sec_disp.visibility_2d is True
    assert sec_disp.slice_intersection_visibility is False
    assert sec_disp.slice_intersection_thickness == 2

    mp.show_drafts(False)
    assert sec_disp.visibility_2d is False
    mp.show_drafts(True)
    assert sec_disp.visibility_2d is True

    # Fallback when display node exposes only SetSliceIntersectionVisibility
    class _LegacyDisp:
        def __init__(self) -> None:
            self.flag = False
            self.thick = 1

        def SetSliceIntersectionVisibility(self, v: bool) -> None:
            self.flag = bool(v)

        def SetSliceIntersectionThickness(self, t: int) -> None:
            self.thick = int(t)

    legacy = _LegacyDisp()
    edit_ui.set_mpr_projection_visible(NS(model_node=NS(GetDisplayNode=lambda: legacy)), True)
    assert legacy.flag is True and legacy.thick == 2

    panel.dispose()
    assert counter.removed == counter.added


# ---------------------------------------------------------------------------
# 3. Step-Switch 7 -> 6 -> 7 (5x) Persistence + Observer Parity + Restore
# ---------------------------------------------------------------------------


def test_step_switch_7_to_6_to_7_five_times_retains_sites_and_clean_dispose_observer_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter = _ObserverCounter()
    _install_fake_qt_slicer(monkeypatch, counter)
    session = _synthetic_real_session("mandible")
    panel = ImplantEditPanel(session, lambda: "BS. Demo", lambda: None)
    panel.refresh()
    assert panel.open_multi() is True
    mp = panel.multi_panel
    mp.kit.select_data("simulation")

    placed_fdis = (46, 44, 34, 36)
    for idx, fdi in enumerate(placed_fdis):
        mp.fdi.select_data(fdi)
        mp._guard(mp._add)
        mp.editors[fdi].set_platform((float(-15 + idx * 10), -2.0, 0.0))
        mp.editors[fdi].flush()

    assert len(mp.editors) == 4
    assert len(session.multi_implant_drafts) == 4
    expected_poses = {fdi: mp.editors[fdi].current_pose for fdi in placed_fdis}

    # Switch 7 -> 6 -> 7 five times!
    for _ in range(5):
        session.select_step(6)
        panel.refresh()
        assert panel.multi_panel is mp
        assert mp._disposed is False
        assert mp._visible is False
        assert panel.multi_box.enabled is False
        for fdi in placed_fdis:
            assert mp.editors[fdi].scene.model_visible is False
            assert mp.editors[fdi].scene.handles_shown is False

        session.select_step(7)
        panel.refresh()
        assert panel.multi_panel is mp
        assert mp._visible is True
        assert panel.multi_box.enabled is True
        assert tuple(mp.editors.keys()) == placed_fdis
        for fdi in placed_fdis:
            assert mp.editors[fdi].current_pose == expected_poses[fdi]
            assert mp.editors[fdi].scene.model_visible is True

    # Test restore_multi_implant_drafts with observer suppression
    saved_rows = session.multi_implant_drafts
    inv_calls = 0
    orig_inv = mp.invalidate

    def _spy_inv(*a: Any, **kw: Any) -> None:
        nonlocal inv_calls
        inv_calls += 1
        orig_inv(*a, **kw)

    monkeypatch.setattr(mp, "invalidate", _spy_inv)
    panel.restore_multi_implant_drafts(saved_rows[:2])
    assert inv_calls == 0  # suppressed during restore!
    assert tuple(mp.editors.keys()) == (46, 44)
    assert len(session.multi_implant_drafts) == 2

    # Idempotent dispose -> RemoveObserver count == AddObserver count
    panel.dispose()
    panel.dispose()
    assert panel.multi_panel is None
    assert panel.multi_box.collapsed is True
    assert counter.added > 0
    assert counter.removed == counter.added


# ---------------------------------------------------------------------------
# 4. Real Cases (real_lower & real_upper): Cap=8, Auto Axis, Modes #206/#207/#203/#208
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_bundles_bridge_allon4_allon6_allon8_locator_with_auto_axis_no_markups(
    case_key: str,
) -> None:
    bundle = _real_bundle_or_skip(case_key)
    lower = bundle.pathway == "mandible"
    cat = multi.simulation_catalog()
    preset = multi.load_multi_limits_bsr_preset()
    assert preset["preset_source"] == "bsr_observed"
    assert preset["evidence_tier"] == "ESTIMATED"
    assert preset["requires_doctor_confirmation"] is True
    values = dict(preset["values"])
    ctx = NS(pathway=bundle.pathway, volume=NS(data=bundle.volume_data, affine=bundle.volume_affine_lps), masks={})
    # Use real Volume via EditContext.from_bundle(preview_only=True)
    from ImplantVNLib.logic.implant_edit import EditContext

    edit_ctx = EditContext.from_bundle(bundle, preview_only=True)
    session = ShellSession(workflow_mode="demo")
    session.multi_implant_drafts = ()
    session.load_demo_bundle(bundle, None)

    assert multi.MAX_MULTI_SITES == 8
    assert multi_ui.MAX_MULTI_SITES == 8

    # Exact 3 modes per Opus §D trim (provisional_pickup omitted from UI combo)
    assert [m for m, _ in PROSTHETIC_MODES] == [
        MODE_FIXED_BRIDGE,
        MODE_ALLONX_BAR_MUA,
        MODE_OVERDENTURE_LOCATOR,
    ]

    fdi_sets = {
        "bridge2": (46, 44) if lower else (16, 14),
        "allon4": (46, 44, 34, 36) if lower else (16, 14, 24, 26),
        "allon6": (46, 44, 42, 32, 34, 36) if lower else (16, 14, 12, 22, 24, 26),
        "allon8": (47, 46, 44, 42, 32, 34, 36, 37) if lower else (17, 16, 14, 12, 22, 24, 26, 27),
        "locator2": (43, 33) if lower else (13, 23),
    }

    for tag, fdis in fdi_sets.items():
        sites = _make_arch_poses(bundle, fdis)
        poses = tuple(p for _, p in sites)
        # Auto insertion axis (ZERO Markups node!)
        frame = multi.auto_insertion_frame(poses)
        frames.assert_rigid(frame)
        rows = tuple(multi.Draft(fdi, pose, "sim-kit", "sim-S") for fdi, pose in sites)
        req = multi.AssessmentRequest.for_session(session, bundle, edit_ctx, rows, cat, frame, values)
        res = req.evaluate(Event())
        n = len(fdis)
        assert len(res.path.pairs) == n * (n - 1) // 2
        assert len(res.clearances) == n

        # Run Wave 25/26 worker for the corresponding prosthetic mode
        if tag == "bridge2":
            mode, cant = MODE_FIXED_BRIDGE, (0.0, 0.0)
            expected_keys = {"passive_fit"}
        elif tag == "locator2":
            mode, cant = MODE_OVERDENTURE_LOCATOR, (0.0, 0.0)
            expected_keys = {"passive_fit", "overdenture_locator"}
        else:
            mode, cant = MODE_ALLONX_BAR_MUA, (5.0, 5.0)
            expected_keys = {"passive_fit", "mua_drawpath", "bar_framework"}

        raw_out = multi_ui._run_allonx_worker(sites, mode, cant, Event())
        assert isinstance(raw_out, dict)
        assert set(raw_out.keys()) == expected_keys
        for k, raw_bundle in raw_out.items():
            assert "error" not in raw_bundle, f"{case_key}/{tag}/{k} failed: {raw_bundle}"
            clean = multi_ui._sanitize_allonx_diag(k, raw_bundle)
            case_qc_dashboard._audit_input_tree(clean, field_name=k)
            assert clean["status"] == raw_bundle["status"]
            assert clean["status"] in ("PASS", "FAIL", "UNKNOWN")
            # Rule 5 honesty: unmeasured MUA collar/angles MUST NOT forge PASS
            if k == "mua_drawpath":
                assert clean["status"] != "PASS"

    # 9th site MUST be rejected by multi.span!
    nine_fdis = (47, 46, 45, 44, 42, 32, 34, 36, 37) if lower else (17, 16, 15, 14, 12, 22, 24, 26, 27)
    with pytest.raises(ValueError, match="2–8"):
        multi.span(bundle.pathway, nine_fdis)


def test_panel_caps_at_8_sites_and_rejects_9th(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = _ObserverCounter()
    _install_fake_qt_slicer(monkeypatch, counter)
    session = _synthetic_real_session("mandible")
    panel = ImplantEditPanel(session, lambda: "BS. Demo", lambda: None)
    panel.refresh()
    assert panel.open_multi() is True
    mp = panel.multi_panel
    mp.kit.select_data("simulation")

    eight = (47, 46, 44, 42, 32, 34, 36, 37)
    for fdi in eight:
        mp.fdi.select_data(fdi)
        mp._guard(mp._add)
    assert len(mp.editors) == 8
    assert mp.add_button.enabled is False

    mp.fdi.select_data(38)
    with pytest.raises(ValueError, match="tối đa 8 trụ"):
        mp._add()

    panel.dispose()
    assert counter.removed == counter.added


# ---------------------------------------------------------------------------
# 5. Empty _LIMITS Stays UNKNOWN (Never 0) + Generation Counter + PHI Audit
# ---------------------------------------------------------------------------


def test_empty_limits_stays_unknown_never_zero_and_worker_generation_counter_drops_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter = _ObserverCounter()
    _install_fake_qt_slicer(monkeypatch, counter)
    session = _synthetic_real_session("mandible")
    panel = ImplantEditPanel(session, lambda: "BS. Demo", lambda: None)
    panel.refresh()
    assert panel.open_multi() is True
    mp = panel.multi_panel
    assert mp.limits_preset_source == "bsr_observed"
    # Pre-filled from bsr_observed preset on init
    assert mp.fields["surface"].text == "2.0"
    assert mp.fields["sleeve"].text == "0.2"

    # Empty / None limits parse to None (NEVER 0.0!)
    labels = {k: lbl for k, lbl, _ in multi_ui._LIMITS}
    parsed, missing = multi.parse_multi_limit_fields({"surface": "", "bone": None, "angle": "15"}, labels)
    assert parsed["surface"] is None
    assert parsed["bone"] is None
    assert "surface" in missing and "bone" in missing
    assert parsed["surface"] != 0.0 and parsed["bone"] != 0.0

    # Spy on _ALLONX_EXECUTOR.submit to control completion and assert zero ReviewGraph/MRML args
    submitted: List[Tuple[Future, Tuple[Any, ...]]] = []

    def _spy_submit(fn: Any, *args: Any, **kwargs: Any) -> Future:
        for a in list(args) + list(kwargs.values()):
            assert type(a) is not ReviewGraph
            assert not isinstance(a, (_FakeModelNode, _TrackedImplantScene, _Widget))
        f: Future = Future()
        submitted.append((f, args))
        return f

    monkeypatch.setattr(multi_ui._ALLONX_EXECUTOR, "submit", _spy_submit)
    monkeypatch.setattr(multi_ui._PAPILLA_EXECUTOR, "submit", lambda *a, **kw: Future())

    mp.kit.select_data("simulation")
    mp.prosthetic_mode.select_data(MODE_ALLONX_BAR_MUA)
    assert mp.cantilever_container.visible is True
    mp.cantilever_left_spin.setValue(4.0)
    mp.cantilever_right_spin.setValue(4.0)

    for idx, fdi in enumerate((46, 44, 34, 36)):
        mp.fdi.select_data(fdi)
        mp._guard(mp._add)
        mp.editors[fdi].set_platform((float(-18 + idx * 12), -3.0 * (idx in (1, 2)), 0.0))
        mp.editors[fdi].flush()

    # Clear one limit field -> primary stays UNKNOWN (never coerced to 0!), step.future stays None!
    mp.fields["canal"].setText("")
    mp._guard(lambda: mp._run(False))
    assert mp.last_limits_status == "UNKNOWN"
    assert mp.step.future is None
    assert "UNKNOWN" in mp.status.text
    assert "không tự gán 0" in mp.status.text
    assert len(submitted) == 1

    # Simulate in-flight worker finishing AFTER drag bumped generation -> stale result MUST be dropped!
    stale_future, stale_args = submitted[0]
    stale_future.set_running_or_notify_cancel()
    real_res = multi_ui._run_allonx_worker(stale_args[0], stale_args[1], stale_args[2], Event())
    assert isinstance(real_res, dict) and "passive_fit" in real_res
    submitted_gen = mp._allonx_submitted_gen
    gen_before_drag = mp._allonx_generation
    mp._moved(46)
    assert mp._allonx_generation > gen_before_drag
    stale_future.set_result(real_res)
    # Even if a timer callback re-delivers the stale future with its old generation tag, it is dropped!
    mp._allonx_future = stale_future
    mp._allonx_submitted_gen = submitted_gen
    mp._publish_allonx()
    assert all(v is None for v in mp.allonx_qc_bundles.values())
    assert mp.allonx_label.text == ""

    # Run again cleanly -> UI thread writes sanitized allonx_qc_bundles passing _audit_input_tree & zero PHI
    mp._guard(lambda: mp._run(False))
    assert len(submitted) == 2
    fresh_future, fresh_args = submitted[1]
    fresh_res = multi_ui._run_allonx_worker(fresh_args[0], fresh_args[1], fresh_args[2], Event())
    fresh_future.set_result(fresh_res)
    mp._publish_allonx()

    assert set(mp.allonx_qc_bundles.keys()) == set(ALLONX_QC_KEYS)
    assert mp.allonx_qc_bundles["provisional_pickup"] is None
    for k in ("passive_fit", "mua_drawpath", "bar_framework"):
        entry = mp.allonx_qc_bundles[k]
        assert isinstance(entry, dict)
        case_qc_dashboard._audit_input_tree(entry, field_name=k)
        assert entry["status"] in ("PASS", "FAIL", "UNKNOWN")

    # Clinician badge label: clean Vietnamese, zero raw internal tokens, zero PHI
    assert mp.allonx_label.text != ""
    assert "ESTIMATED" in mp.allonx_label.text
    assert has_explicit_phi_text(mp.allonx_label.text) is False
    assert has_explicit_phi_text(mp.report.toPlainText()) is False
    for raw_tok in ("ReviewGraph", "ivn_estimated_no_bsr_formula", "draft_ai", "bsr_observed"):
        assert raw_tok not in mp.allonx_label.text

    # Disposed drop test: an in-flight future resolving after dispose() is ignored cleanly
    mp._guard(lambda: mp._run(False))
    disp_future, _ = submitted[2]
    disp_future.set_running_or_notify_cancel()
    disp_gen = mp._allonx_submitted_gen
    panel.dispose()
    disp_future.set_result(fresh_res)
    mp._allonx_future = disp_future
    mp._allonx_submitted_gen = disp_gen
    mp._publish_allonx()
    assert all(v is None for v in mp.allonx_qc_bundles.values())
    assert mp.allonx_label.text == ""
    assert counter.removed == counter.added


# ---------------------------------------------------------------------------
# 6. P1-1 Cross-Case Leak Prevention + P2-1 Narrow Rebind + P2-2/P2-3 Preset
#    + P2-4 Analytic Geometry & Extended Parity + P3-4 Edge Cases
# ---------------------------------------------------------------------------


def _make_synthetic_bundle(case_id: str, pathway: str = "mandible") -> Any:
    vol = np.zeros((17, 17, 17), dtype=np.float32)
    affine = np.eye(4, dtype=float)
    affine[:3, 3] = (-8.0, -8.0, -8.0)
    bone_key = "mandible" if pathway == "mandible" else "maxilla_skull"
    return NS(
        is_real=True,
        case_id=case_id,
        case_key="real_lower" if pathway == "mandible" else "real_upper",
        site_fdi=46 if pathway == "mandible" else 16,
        pathway=pathway,
        volume_data=vol,
        volume_affine_lps=affine,
        masks={bone_key: np.ones_like(vol, dtype=bool)},
    )


def test_p1_1_no_cross_case_draft_leak_on_real_shell_session_case_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case A secondary sites MUST NEVER leak into Case B on real ShellSession.load_demo_bundle()."""
    counter = _ObserverCounter()
    _install_fake_qt_slicer(monkeypatch, counter)

    session = ShellSession(workflow_mode="demo")
    bundle_a = _make_synthetic_bundle("CASE-A", "mandible")
    bundle_b = _make_synthetic_bundle("CASE-B", "mandible")
    session.load_demo_bundle(bundle_a, NS(volume_node=object()))
    session.select_step(7)

    panel = ImplantEditPanel(session, lambda: "BS. Demo", lambda: None)
    panel.refresh()
    assert panel.open_multi() is True
    mp_a = panel.multi_panel
    mp_a.kit.select_data("simulation")
    for fdi in (46, 44, 34):
        mp_a.fdi.select_data(fdi)
        mp_a._guard(mp_a._add)
    assert tuple(mp_a.editors.keys()) == (46, 44, 34)
    assert len(session.multi_implant_drafts) == 3

    # Swap to Case B on the unmodified real ShellSession (before S2-3 merges shell_logic clearing!)
    session.load_demo_bundle(bundle_b, NS(volume_node=object()))
    session.select_step(7)
    panel.refresh()
    assert panel.multi_panel is None
    assert session.multi_implant_drafts == ()

    assert panel.open_multi() is True
    mp_b = panel.multi_panel
    assert mp_b is not mp_a
    assert tuple(mp_b.editors.keys()) == ()
    assert session.multi_implant_drafts == ()

    # Defense in depth: even if a brand-new ImplantEditPanel opens on Case C while stale drafts
    # bound to Case B are still on session, Case C MUST start with 0 sites!
    mp_b.kit.select_data("simulation")
    mp_b.fdi.select_data(46)
    mp_b._guard(mp_b._add)
    assert len(session.multi_implant_drafts) == 1
    stale_drafts_from_b = session.multi_implant_drafts

    bundle_c = _make_synthetic_bundle("CASE-C", "mandible")
    session.load_demo_bundle(bundle_c, NS(volume_node=object()))
    session.select_step(7)
    # Force stale attribute as if old panel never ran refresh before being replaced
    session.multi_implant_drafts = stale_drafts_from_b
    panel_c = ImplantEditPanel(session, lambda: "BS. Demo", lambda: None)
    panel_c.refresh()
    assert panel_c.open_multi() is True
    assert tuple(panel_c.multi_panel.editors.keys()) == ()
    assert session.multi_implant_drafts == ()

    # Restoring rows explicitly bound to Case C works and rejects raw tuple poses with ValueError (P3-4)
    with pytest.raises(ValueError, match="EditPose"):
        panel_c.restore_multi_implant_drafts([(46, (1.0, 2.0, 3.0), "sim-kit", "sim-S")])
    pose_c = EditPose((2.0, -1.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0, "sim-I")
    panel_c.restore_multi_implant_drafts([(45, pose_c, "sim-kit", "sim-S")])
    assert tuple(panel_c.multi_panel.editors.keys()) == (45,)

    panel.dispose()
    panel_c.dispose()
    assert counter.removed == counter.added


def test_p2_1_rebind_restricted_to_demo_step_return_and_disposes_on_reseed_or_audit_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L8 re-seed in Demo mode and Audit plan_edit rebuild MUST dispose multi_panel (no rebind)."""
    counter = _ObserverCounter()
    _install_fake_qt_slicer(monkeypatch, counter)

    session = _synthetic_real_session("mandible")
    panel = ImplantEditPanel(session, lambda: "BS. Demo", lambda: None)
    panel.refresh()
    assert panel.open_multi() is True
    mp = panel.multi_panel
    mp.kit.select_data("simulation")
    mp.fdi.select_data(46)
    mp._guard(mp._add)
    assert len(mp.editors) == 1

    # 1) L8 re-seed in Demo mode changes real_seed -> MUST dispose multi_panel cleanly
    session.set_real_implant_seed((1.0, 1.0, 1.0), (0.0, 0.0, -1.0), 4.0, 10.0, "BS. Demo")
    panel.refresh()
    assert mp._disposed is True
    assert panel.multi_panel is None
    assert panel.multi_box.collapsed is True

    # 2) Audit mode plan_edit rebuild -> MUST dispose multi_panel cleanly (no rebind)
    session.set_workflow_mode("audit")
    session.real_missing = lambda _step: []
    for step_idx in range(1, 7):
        session.gate.approve_step(step_idx, "BS. Audit")
    session.select_step(7)
    panel_audit = ImplantEditPanel(session, lambda: "BS. Audit", lambda: None)
    panel_audit.refresh()
    assert panel_audit.editor is not None and panel_audit.editor.preview_only is False
    assert panel_audit.open_multi() is True
    mp_audit = panel_audit.multi_panel
    monkeypatch.setattr(multi, "local_catalog", multi.simulation_catalog)
    mp_audit.kit.select_data("local")
    mp_audit.fdi.select_data(46)
    mp_audit._guard(mp_audit._add)
    assert len(mp_audit.editors) == 1

    # Drop plan_edit to force an Audit editor rebuild -> multi_panel MUST be disposed
    session.drop_plan_edit()
    panel_audit.refresh()
    assert mp_audit._disposed is True
    assert panel_audit.multi_panel is None

    # Dead method same_case_context removed (P3-4)
    assert not hasattr(MultiImplantPanel, "same_case_context")

    panel.dispose()
    panel_audit.dispose()
    assert counter.removed == counter.added


def test_p2_2_and_p2_3_preset_per_field_sources_and_honest_ivn_default_fallback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    preset = multi.load_multi_limits_bsr_preset()
    assert preset["preset_source"] == "bsr_observed"
    assert preset["evidence_tier"] == "ESTIMATED"
    assert preset["requires_doctor_confirmation"] is True
    vs = preset["value_sources"]
    assert vs["sleeve"] == "bsr_observed"
    assert vs["budget"] == "bsr_observed"
    for ivn_key in ("surface", "angle", "correction", "canal", "sinus", "bone"):
        assert vs[ivn_key] == "ivn_bench_v2_21"
    assert "guide.tube_gap_g_mm" in preset["source_mapping"]["sleeve"]
    assert "guide.offset_mm" in preset["source_mapping"]["budget"]

    # Missing / corrupt preset logs warning and falls back honestly to ivn_default (zero bare pass)
    corrupt = tmp_path / "corrupt_bsr.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        fb = multi.load_multi_limits_bsr_preset(preset_path=corrupt)
    assert fb["preset_source"] == "ivn_default"
    assert fb["value_sources"]["sleeve"] == "ivn_default"
    assert fb["value_sources"]["budget"] == "ivn_default"
    assert any("JSONDecodeError" in rec.getMessage() for rec in caplog.records)
    assert "corrupt_bsr.json" not in " ".join(rec.getMessage() for rec in caplog.records)


def test_p2_4_analytic_auto_insertion_frame() -> None:
    # Symmetric ±10 deg tilted axes around (0, 0, -1): exact mean z == (0, 0, -1)
    a10 = math.radians(10.0)
    p1 = EditPose((-10.0, 2.0, 4.0), (math.sin(a10), 0.0, -math.cos(a10)), 4.0, 10.0)
    p2 = EditPose((10.0, 6.0, 4.0), (-math.sin(a10), 0.0, -math.cos(a10)), 4.0, 10.0)
    f = multi.auto_insertion_frame([p1, p2])
    frames.assert_rigid(f)
    np.testing.assert_allclose(f[:3, 2], [0.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(f[:3, 3], [0.0, 4.0, 4.0], atol=1e-12)
    span_unit = np.array([20.0, 4.0, 0.0]) / math.hypot(20.0, 4.0)
    np.testing.assert_allclose(f[:3, 0], span_unit, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(f[:3, :3]), 1.0, atol=1e-12)

    # Opposing axes cancel to zero -> fail closed
    opp1 = EditPose((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    opp2 = EditPose((10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, 10.0)
    with pytest.raises(PlacementEditError):
        multi.auto_insertion_frame([opp1, opp2])

    # Fewer than 2 poses -> ValueError
    with pytest.raises(ValueError):
        multi.auto_insertion_frame([p1])

    # Span vector parallel to z -> still rigid right-handed frame
    v1 = EditPose((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    v2 = EditPose((0.0, 0.0, -8.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    fv = multi.auto_insertion_frame([v1, v2])
    frames.assert_rigid(fv)
    np.testing.assert_allclose(fv[:3, 2], [0.0, 0.0, -1.0], atol=1e-12)


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
@pytest.mark.parametrize("count", [2, 3, 4, 6])
def test_p2_4_check_common_path_extended_parity_with_unmodified_core(
    case_key: str,
    count: int,
) -> None:
    bundle = _real_bundle_or_skip(case_key)
    lower = bundle.pathway == "mandible"
    pool = (46, 44, 42, 32, 34, 36) if lower else (16, 14, 12, 22, 24, 26)
    fdis = pool[:count]
    sites = _make_arch_poses(bundle, fdis)
    cat = multi.simulation_catalog()
    preset = multi.load_multi_limits_bsr_preset()["values"]
    limits = planner.MultiImplantLimits(
        "parity", preset["surface"], preset["angle"], preset["sleeve"],
        preset["canal"], preset["sinus"], preset["bone"], preset["budget"],
    )
    rows = tuple(multi.Draft(fdi, pose, "sim-kit", "sim-S") for fdi, pose in sites)
    frame = multi.auto_insertion_frame([r.pose for r in rows])
    checked, review, kit = multi.checked_sites(rows, cat, preset["correction"])

    ref = check_common_insertion_path(
        checked,
        catalog_review=review,
        kit=kit,
        insertion_pose_lps=frame,
        min_surface_distance_mm=limits.min_surface_distance_mm,
        max_axis_angle_deg=limits.max_axis_angle_deg,
        min_sleeve_gap_mm=limits.min_sleeve_gap_mm,
    )
    ext = multi._check_common_path_extended(rows, cat, preset["correction"], frame, limits, Event())

    assert ext.jaw == ref.jaw
    np.testing.assert_allclose(ext.insertion_axis_lps, ref.insertion_axis_lps, atol=1e-12)
    np.testing.assert_allclose(ext.deviations_deg, ref.deviations_deg, atol=1e-9)
    assert ext.drill_depths == ref.drill_depths
    assert ext.compatible == ref.compatible
    assert set(ext.violations) == set(ref.violations)
    assert ext.pairs == ref.pairs


def test_p2_4_check_common_path_extended_n8_collision_n9_reject_and_cancel() -> None:
    cat = multi.simulation_catalog()
    preset = multi.load_multi_limits_bsr_preset()["values"]
    limits = planner.MultiImplantLimits(
        "collision", preset["surface"], preset["angle"], preset["sleeve"],
        preset["canal"], preset["sinus"], preset["bone"], preset["budget"],
    )
    fdis8 = (47, 46, 44, 42, 32, 34, 36, 37)
    # Place first 2 implants only 1.0 mm apart (guaranteed collision for D=4.0 mm)
    xs = (-30.0, -29.0, -15.0, -5.0, 5.0, 15.0, 25.0, 35.0)
    rows8 = tuple(
        multi.Draft(fdi, EditPose((x, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0, "sim-I"), "sim-kit", "sim-S")
        for fdi, x in zip(fdis8, xs)
    )
    frame = multi.auto_insertion_frame([r.pose for r in rows8])
    res8 = multi._check_common_path_extended(rows8, cat, preset["correction"], frame, limits, Event())
    assert len(res8.pairs) == 28
    assert res8.compatible is False
    assert any("R47/R46" in v for v in res8.violations)

    # n=9 rejected
    row9 = multi.Draft(38, EditPose((45.0, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0, "sim-I"), "sim-kit", "sim-S")
    with pytest.raises(ValueError, match="2–8"):
        multi._check_common_path_extended(rows8 + (row9,), cat, preset["correction"], frame, limits, Event())

    # Pre-cancelled event honours CancelledError immediately
    cancelled = Event()
    cancelled.set()
    with pytest.raises(CancelledError):
        multi._check_common_path_extended(rows8, cat, preset["correction"], frame, limits, cancelled)


# ---------------------------------------------------------------------------
# 7. Python 3.9 AST Hygiene & Zero Bare except: pass
# ---------------------------------------------------------------------------


def test_python39_ast_clean_on_all_s2_1_files() -> None:
    targets = (
        _SLICER_MOD / "ImplantVNLib" / "logic" / "multi_implant_step.py",
        _SLICER_MOD / "ImplantVNLib" / "ui" / "implant_edit.py",
        _SLICER_MOD / "ImplantVNLib" / "ui" / "multi_implant_panel.py",
        Path(__file__).resolve(),
    )
    for path in targets:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), (
                    f"Bare except: pass found at {path.name}:{node.lineno}"
                )
