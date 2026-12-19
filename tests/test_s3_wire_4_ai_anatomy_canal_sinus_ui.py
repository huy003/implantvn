"""Tests for S3-WIRE-4: AI anatomy extractors & bone graft/reduction sim UI wiring.

Covers:
- CanalPanel: 'AI tự trích xuất ống thần kinh IAN & vòng lặp trước (Nháp)' wired to
  ivn.ai_anatomy_extractors, uncalibrated confidence & warning preservation, explicit
  clinician review/confirm/apply (never auto-approves CS-2, blocks AI actor / read-only /
  missing mask), rollback on MRML write fault, subsampling preserving endpoints & loop apex.
- SinusPanel: 'AI đo sàn xoang & chiều cao xương RBH (Nháp)' +
  'Mô phỏng ghép xương xoang / hạ mào xương' wired to ivn.ai_anatomy_extractors +
  ivn.bone_graft_reduction_sim (standard / crestal / lateral badges, mucosa gap,
  graft dome mL/mm^3 & vial & perforation risk, socket jumping-gap, bone reduction plane
  with/without hazards, stale clinician mask fail-closed).
- PythonQt property-vs-method safety, 374px wrap-safe controls, Py3.9 AST clean,
  zero bare except, zero '* -1', zero PHI/F06 false positives, and strict module-scoped
  sys.modules cleanup so test_v2_222_doctor_qa_e2e.py is never contaminated.
"""
from __future__ import annotations

import ast
import importlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest

from ivn.ai_anatomy_extractors import (
    IANCanalResult,
    IANExtractionReport,
    PROTOCOL_CRESTAL_SINUS_LIFT,
    PROTOCOL_LATERAL_WINDOW_SINUS_LIFT,
    PROTOCOL_STANDARD_IMPLANT,
)
from ivn.geom.grid import LabelMap
from ivn.review import Artifact, ReviewGraph

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (str(_REPO_ROOT), str(_EXT_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_CANAL_PANEL_PATH = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "canal_panel.py"
_SINUS_PANEL_PATH = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "sinus_panel.py"
_EXACT_CANAL_AI_BTN = "AI tự trích xuất ống thần kinh IAN & vòng lặp trước (Nháp)"
_EXACT_SINUS_RBH_BTN = "AI đo sàn xoang & chiều cao xương RBH (Nháp)"
_EXACT_GRAFT_SIM_BTN = "Mô phỏng ghép xương xoang / hạ mào xương"

_CLEANUP_PREFIXES = ("qt", "slicer", "ctk", "ImplantVNLib")


def _should_track_module(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in _CLEANUP_PREFIXES)


@pytest.fixture(scope="module", autouse=True)
def _module_sys_modules_cleanup():
    """Snapshot and restore qt/slicer/ctk/ImplantVNLib modules and parent attrs."""
    import types

    snapshot = {k: v for k, v in sys.modules.items() if _should_track_module(k)}
    parent_attrs = {
        k: set(vars(v).keys())
        for k, v in snapshot.items()
        if hasattr(v, "__dict__")
    }
    yield
    removed_modules: Dict[str, Any] = {}
    for key in list(sys.modules):
        if _should_track_module(key):
            if key in snapshot:
                sys.modules[key] = snapshot[key]
            else:
                removed_modules[key] = sys.modules.pop(key, None)
    for key, val in snapshot.items():
        if key not in sys.modules:
            sys.modules[key] = val
    for parent_name, orig_names in parent_attrs.items():
        parent_mod = snapshot.get(parent_name)
        if parent_mod is None or not hasattr(parent_mod, "__dict__"):
            continue
        for attr_name, attr_val in list(vars(parent_mod).items()):
            if attr_name in orig_names:
                continue
            full_name = f"{parent_name}.{attr_name}"
            if isinstance(attr_val, types.ModuleType) or (
                full_name in removed_modules and attr_val is removed_modules[full_name]
            ):
                delattr(parent_mod, attr_name)


@pytest.fixture
def _ui_modules(monkeypatch: pytest.MonkeyPatch):
    """Load canal_panel, sinus_panel, and workflow_gate with guaranteed per-test cleanup."""
    from ImplantVNLib.logic import sinus_step, workflow_gate
    from ImplantVNLib.ui import canal_panel, sinus_panel

    saved_before = {k: v for k, v in sys.modules.items() if _should_track_module(k)}
    yield NS(
        canal_panel=canal_panel,
        sinus_panel=sinus_panel,
        sinus_step=sinus_step,
        workflow_gate=workflow_gate,
    )
    for key in list(sys.modules):
        if _should_track_module(key) and key not in saved_before:
            sys.modules.pop(key, None)


# ---------------------------------------------------------------------------
# Minimal fake Qt & Slicer widgets (property-style AND method-style variants)
# ---------------------------------------------------------------------------


class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: List[Callable[..., Any]] = []

    def connect(self, cb: Callable[..., Any]) -> None:
        self._cbs.append(cb)

    def emit(self, *args: Any) -> None:
        for cb in list(self._cbs):
            cb(*args)


class _FakeCollapsibleButton:
    def __init__(self, text: str = "") -> None:
        self.text = str(text)
        self.collapsed = False
        self.enabled = True
        self.visible = True
        self.toggled = _FakeSignal()
        self.destroyed = _FakeSignal()

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)

    def setVisible(self, flag: bool) -> None:  # noqa: N802
        self.visible = bool(flag)


class _FakeLayout:
    WrapAllRows = "WrapAllRows"

    def __init__(self, _parent: Any = None) -> None:
        self.widgets: List[Any] = []
        self.rows: List[Any] = []
        self.layouts: List[Any] = []
        self.row_wrap_policy: Any = None

    def addWidget(self, w: Any) -> None:  # noqa: N802
        self.widgets.append(w)

    def addRow(self, *args: Any) -> None:  # noqa: N802
        self.rows.append(args)

    def addLayout(self, lay: Any) -> None:  # noqa: N802
        self.layouts.append(lay)

    def setContentsMargins(self, *_args: Any) -> None:  # noqa: N802
        pass

    def setRowWrapPolicy(self, policy: Any) -> None:  # noqa: N802
        self.row_wrap_policy = policy


class _FakeGroupBox:
    def __init__(self, title: str = "") -> None:
        self.title = title
        self.enabled = True
        self.visible = True
        self.destroyed = _FakeSignal()

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)

    def setVisible(self, flag: bool) -> None:  # noqa: N802
        self.visible = bool(flag)


class _FakeLabel:
    def __init__(self, text: str = "") -> None:
        self.text = str(text)
        self.word_wrap = False
        self.text_format = None

    def setText(self, text: str) -> None:  # noqa: N802
        self.text = str(text)

    def setWordWrap(self, flag: bool) -> None:  # noqa: N802
        self.word_wrap = bool(flag)

    def setTextFormat(self, fmt: Any) -> None:  # noqa: N802
        self.text_format = fmt


class _FakeButton:
    def __init__(self, label: str = "") -> None:
        self.text = label
        self.label = label
        self.tooltip = ""
        self.min_width: Optional[int] = None
        self.size_policy: Optional[Tuple[Any, Any]] = None
        self.enabled = True
        self.checkable = False
        self.checked = False
        self._blocked = False
        self.clicked = _FakeSignal()
        self.toggled = _FakeSignal()

    def setText(self, text: str) -> None:  # noqa: N802
        self.text = str(text)
        self.label = str(text)

    def setToolTip(self, tip: str) -> None:  # noqa: N802
        self.tooltip = str(tip)

    def setMinimumWidth(self, width: int) -> None:  # noqa: N802
        self.min_width = int(width)

    def setSizePolicy(self, h: Any, v: Any) -> None:  # noqa: N802
        self.size_policy = (h, v)

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)

    def setCheckable(self, flag: bool) -> None:  # noqa: N802
        self.checkable = bool(flag)

    def blockSignals(self, flag: bool) -> None:  # noqa: N802
        self._blocked = bool(flag)

    def setChecked(self, flag: bool) -> None:  # noqa: N802
        self.checked = bool(flag)
        if not self._blocked:
            self.toggled.emit(self.checked)


class _FakeCheckBox:
    def __init__(self, text: str = "", *, method_style: bool = False) -> None:
        self.text = text
        self.tooltip = ""
        self.min_width: Optional[int] = None
        self.size_policy: Optional[Tuple[Any, Any]] = None
        self._checked = False
        self._blocked = False
        self._method_style = method_style
        self.enabled = True
        self.toggled = _FakeSignal()

    def setToolTip(self, tip: str) -> None:  # noqa: N802
        self.tooltip = str(tip)

    def setMinimumWidth(self, width: int) -> None:  # noqa: N802
        self.min_width = int(width)

    def setSizePolicy(self, h: Any, v: Any) -> None:  # noqa: N802
        self.size_policy = (h, v)

    if True:
        @property
        def checked(self) -> Any:
            if self._method_style:
                return lambda: self._checked
            return self._checked

    def isChecked(self) -> bool:  # noqa: N802
        return self._checked

    def blockSignals(self, flag: bool) -> None:  # noqa: N802
        self._blocked = bool(flag)

    def setChecked(self, flag: bool) -> None:  # noqa: N802
        self._checked = bool(flag)
        if not self._blocked:
            self.toggled.emit(self._checked)

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)


class _FakeLineEdit:
    def __init__(self, initial: str = "", *, method_style: bool = False) -> None:
        self._text = str(initial)
        self._method_style = method_style
        self.textChanged = _FakeSignal()
        self.enabled = True

    @property
    def text(self) -> Any:
        if self._method_style:
            return lambda: self._text
        return self._text

    def setText(self, val: str) -> None:  # noqa: N802
        self._text = str(val)
        self.textChanged.emit(self._text)

    def clear(self) -> None:
        self.setText("")

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)


class _FakeComboBox:
    AdjustToMinimumContentsLengthWithIcon = "AdjustToMinimumContentsLengthWithIcon"

    def __init__(self, *, method_style: bool = False) -> None:
        self.items: List[str] = []
        self._idx = -1
        self._blocked = False
        self._method_style = method_style
        self.enabled = True
        self.tooltip = ""
        self.min_width: Optional[int] = None
        self.size_policy: Optional[Tuple[Any, Any]] = None
        self.size_adjust_policy: Any = None
        self.currentIndexChanged = _FakeSignal()

    @property
    def currentIndex(self) -> Any:  # noqa: N802
        if self._method_style:
            return lambda: self._idx
        return self._idx

    def setToolTip(self, tip: str) -> None:  # noqa: N802
        self.tooltip = str(tip)

    def setMinimumWidth(self, width: int) -> None:  # noqa: N802
        self.min_width = int(width)

    def setSizePolicy(self, h: Any, v: Any) -> None:  # noqa: N802
        self.size_policy = (h, v)

    def setSizeAdjustPolicy(self, policy: Any) -> None:  # noqa: N802
        self.size_adjust_policy = policy

    def addItems(self, items: List[str]) -> None:  # noqa: N802
        self.items.extend(items)
        if self._idx < 0 and self.items:
            self._idx = 0

    def addItem(self, item: str) -> None:  # noqa: N802
        self.items.append(str(item))
        if self._idx < 0:
            self._idx = 0

    def clear(self) -> None:
        self.items.clear()
        self._idx = -1

    def blockSignals(self, flag: bool) -> None:  # noqa: N802
        self._blocked = bool(flag)

    def setCurrentIndex(self, idx: int) -> None:  # noqa: N802
        self._idx = int(idx)
        if not self._blocked:
            self.currentIndexChanged.emit(self._idx)

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)


class _FakeListWidget:
    def __init__(self, *, method_style: bool = False) -> None:
        self.items: List[str] = []
        self._row = -1
        self._method_style = method_style
        self.currentRowChanged = _FakeSignal()
        self.enabled = True

    @property
    def currentRow(self) -> Any:  # noqa: N802
        if self._method_style:
            return lambda: self._row
        return self._row

    @currentRow.setter
    def currentRow(self, val: int) -> None:  # noqa: N802
        self._row = int(val)

    @property
    def count(self) -> Any:
        if self._method_style:
            return lambda: len(self.items)
        return len(self.items)

    def setMaximumHeight(self, _h: int) -> None:  # noqa: N802
        pass

    def blockSignals(self, _flag: bool) -> None:  # noqa: N802
        pass

    def clear(self) -> None:
        self.items.clear()
        self._row = -1

    def addItem(self, text: str) -> None:  # noqa: N802
        self.items.append(str(text))

    def setCurrentRow(self, row: int) -> None:  # noqa: N802
        self._row = int(row)


class _FakeSpinBox:
    def __init__(self, *, method_style: bool = False) -> None:
        self._val = 0.0
        self._max = 1000.001
        self._method_style = method_style
        self.enabled = True
        self.valueChanged = _FakeSignal()

    @property
    def value(self) -> Any:
        if self._method_style:
            return lambda: self._val
        return self._val

    @property
    def maximum(self) -> Any:
        if self._method_style:
            return lambda: self._max
        return self._max

    def setDecimals(self, _n: int) -> None:  # noqa: N802
        pass

    def setRange(self, _lo: float, hi: float) -> None:  # noqa: N802
        self._max = float(hi)

    def setSuffix(self, _s: str) -> None:  # noqa: N802
        pass

    def setSingleStep(self, _s: float) -> None:  # noqa: N802
        pass

    def setKeyboardTracking(self, _flag: bool) -> None:  # noqa: N802
        pass

    def blockSignals(self, _flag: bool) -> None:  # noqa: N802
        pass

    def setValue(self, val: float) -> None:  # noqa: N802
        self._val = float(val)

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)


class _FakePlaceWidget:
    def __init__(self, *, method_style: bool = False) -> None:
        self._active = False
        self._method_style = method_style
        self.activeMarkupsPlaceModeChanged = _FakeSignal()

    @property
    def currentNodeActive(self) -> Any:  # noqa: N802
        if self._method_style:
            return lambda: self._active
        return self._active

    def setMRMLScene(self, _scene: Any) -> None:  # noqa: N802
        pass

    def setButtonsVisible(self, _flag: bool) -> None:  # noqa: N802
        pass

    def setParent(self, _parent: Any) -> None:  # noqa: N802
        pass

    def hide(self) -> None:
        pass

    def setCurrentNodeActive(self, flag: bool) -> None:  # noqa: N802
        self._active = bool(flag)

    def setCurrentNode(self, _node: Any) -> None:  # noqa: N802
        pass

    def setPlaceModePersistency(self, _flag: bool) -> None:  # noqa: N802
        pass

    def setPlaceModeEnabled(self, _flag: bool) -> None:  # noqa: N802
        pass


class _FakeMarkups:
    def __init__(self, *, fail_on_add: int | None = None) -> None:
        self.points: List[Tuple[List[float], str]] = []
        self.attrs: Dict[str, str] = {}
        self.fail_on_add = fail_on_add

    def RemoveAllControlPoints(self) -> None:  # noqa: N802
        self.points.clear()

    def AddControlPointWorld(self, pos: List[float], label: str) -> int:  # noqa: N802
        if self.fail_on_add is not None and len(self.points) == self.fail_on_add:
            self.fail_on_add = None
            raise RuntimeError("MRML AddControlPointWorld fault")
        self.points.append(([float(c) for c in pos], str(label)))
        return len(self.points) - 1

    def GetNumberOfControlPoints(self) -> int:  # noqa: N802
        return len(self.points)

    def GetNthControlPointPositionWorld(self, idx: int, out: List[float]) -> bool:  # noqa: N802
        if not (0 <= idx < len(self.points)):
            return False
        out[0], out[1], out[2] = self.points[idx][0]
        return True

    def GetNthControlPointLabel(self, idx: int) -> str:  # noqa: N802
        return self.points[idx][1]

    def SetAttribute(self, key: str, val: str) -> None:  # noqa: N802
        self.attrs[key] = str(val)

    def GetAttribute(self, key: str) -> Optional[str]:  # noqa: N802
        return self.attrs.get(key)

    def RemoveAttribute(self, key: str) -> None:  # noqa: N802
        self.attrs.pop(key, None)


class _FakeCanalScene:
    def __init__(
        self,
        volume_node: Any,
        affine_lps: np.ndarray,
        radius_mm: float,
        on_change: Callable[..., None],
    ) -> None:
        self.volume_node = volume_node
        self.affine_lps = affine_lps
        self.markups = _FakeMarkups()
        self.model = NS(
            attrs={},
            SetAttribute=lambda k, v: self.model.attrs.__setitem__(k, str(v)),
            GetAttribute=lambda k: self.model.attrs.get(k),
            RemoveAttribute=lambda k: self.model.attrs.pop(k, None),
        )
        self.draft: Any = None
        self.error: Optional[str] = None
        self._on_change = on_change
        self.disposed = False

    def point_indices(self) -> List[int]:
        return list(range(len(self.markups.points)))

    def point_lps(self, index: int) -> np.ndarray:
        from ivn import frames

        return frames.ras_to_lps_points(np.asarray(self.markups.points[index][0], dtype=float))[0]

    def set_visible(self, _visible: bool, *, editable: bool = False) -> None:
        self._editable = editable

    def update(self, radius_mm: float) -> bool:
        from ivn import frames
        from ivn.canal import CanalPath

        if len(self.markups.points) < 2:
            self.draft = None
            self.error = "Cần ít nhất hai điểm điều khiển theo thứ tự dọc ống."
            return True
        ras = np.asarray([p[0] for p in self.markups.points], dtype=np.float64)
        lps = frames.ras_to_lps_points(ras)
        path = CanalPath(lps, float(radius_mm), source="manual", provenance={"frame": "CBCT_LPS"})
        self.draft = NS(
            path=path,
            implant_gap_mm=lambda _imp: None,
        )
        self.error = None
        return True

    def dispose(self) -> None:
        self.disposed = True


class _FakeScene:
    StartCloseEvent = "StartCloseEvent"

    def __init__(self) -> None:
        self._next = 1
        self._obs: Dict[int, Tuple[str, Callable[..., Any]]] = {}

    def AddObserver(self, ev: str, cb: Callable[..., Any]) -> int:  # noqa: N802
        tag = self._next
        self._next += 1
        self._obs[tag] = (ev, cb)
        return tag

    def RemoveObserver(self, tag: int) -> None:  # noqa: N802
        self._obs.pop(tag, None)

    def fire_close(self) -> None:
        for ev, cb in list(self._obs.values()):
            if ev == self.StartCloseEvent:
                cb(self, ev)


class _FakeVolumeNode:
    ImageDataModifiedEvent = "ImageDataModifiedEvent"
    TransformModifiedEvent = "TransformModifiedEvent"

    def __init__(self, scene: Any, extent: Tuple[int, int, int, int, int, int] = (0, 79, 0, 79, 0, 79)) -> None:
        self._scene = scene
        self._extent = extent
        self._next = 1
        self._obs: Dict[int, Tuple[str, Callable[..., Any]]] = {}

    def GetScene(self) -> Any:  # noqa: N802
        return self._scene

    def GetImageData(self) -> Any:  # noqa: N802
        return NS(GetExtent=lambda: self._extent)

    def AddObserver(self, ev: str, cb: Callable[..., Any]) -> int:  # noqa: N802
        tag = self._next
        self._next += 1
        self._obs[tag] = (ev, cb)
        return tag

    def RemoveObserver(self, tag: int) -> None:  # noqa: N802
        self._obs.pop(tag, None)


class _FakePointNode:
    PointAddedEvent = "PointAddedEvent"
    PointModifiedEvent = "PointModifiedEvent"
    PointRemovedEvent = "PointRemovedEvent"
    TransformModifiedEvent = "TransformModifiedEvent"

    def __init__(self, name: str, scene: Any, node_id: str) -> None:
        self.name = name
        self._scene = scene
        self._id = node_id
        self.lps: Optional[Tuple[float, float, float]] = None
        self._next = 1
        self._obs: Dict[int, Tuple[str, Callable[..., Any]]] = {}

    def GetID(self) -> str:  # noqa: N802
        return self._id

    def GetScene(self) -> Any:  # noqa: N802
        return self._scene

    def SetDisplayVisibility(self, _flag: bool) -> None:  # noqa: N802
        pass

    def AddObserver(self, ev: str, cb: Callable[..., Any]) -> int:  # noqa: N802
        tag = self._next
        self._next += 1
        self._obs[tag] = (ev, cb)
        return tag

    def RemoveObserver(self, tag: int) -> None:  # noqa: N802
        self._obs.pop(tag, None)

    def RemoveAllControlPoints(self) -> None:  # noqa: N802
        self.lps = None


def _install_qt_slicer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    method_style: bool = False,
    minimal_sinus_qt: bool = False,
    with_ctk: bool = False,
) -> _FakeScene:
    scene = _FakeScene()
    qt_attrs: Dict[str, Any] = {
        "Qt": NS(PlainText="PlainText"),
        "QGroupBox": _FakeGroupBox,
        "QFormLayout": _FakeLayout,
        "QHBoxLayout": _FakeLayout,
        "QWidget": lambda: NS(),
        "QLabel": _FakeLabel,
        "QPushButton": _FakeButton,
        "QLineEdit": lambda init="": _FakeLineEdit(init, method_style=method_style),
        "QComboBox": lambda: _FakeComboBox(method_style=method_style),
    }
    if not minimal_sinus_qt:
        qt_attrs.update(
            {
                "QVBoxLayout": _FakeLayout,
                "QListWidget": lambda: _FakeListWidget(method_style=method_style),
                "QDoubleSpinBox": lambda: _FakeSpinBox(method_style=method_style),
                "QCheckBox": lambda text="": _FakeCheckBox(text, method_style=method_style),
                "QTimer": NS(singleShot=lambda _delay, cb: cb()),
                "QSizePolicy": NS(Ignored="Ignored", Fixed="Fixed"),
            }
        )
    slicer_mod = NS(
        mrmlScene=scene,
        qSlicerMarkupsPlaceWidget=lambda: _FakePlaceWidget(method_style=method_style),
        app=NS(
            applicationLogic=lambda: NS(
                GetSelectionNode=lambda: NS(GetActivePlaceNodeID=lambda: None),
                GetInteractionNode=lambda: NS(SwitchToViewTransformMode=lambda: None),
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "qt", NS(**qt_attrs))
    monkeypatch.setitem(sys.modules, "slicer", slicer_mod)
    monkeypatch.setitem(
        sys.modules,
        "ctk",
        NS(ctkCollapsibleButton=_FakeCollapsibleButton) if with_ctk else None,
    )
    return scene


def _make_affine(
    spacing: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    aff = np.eye(4, dtype=np.float64)
    aff[0, 0], aff[1, 1], aff[2, 2] = spacing
    aff[:3, 3] = origin
    return aff


def _stamp_tube(
    mask: np.ndarray,
    aff: np.ndarray,
    pts_lps: np.ndarray,
    radius_mm: float,
) -> None:
    nk, nj, ni = mask.shape
    kk, jj, ii = np.meshgrid(
        np.arange(nk, dtype=np.float64),
        np.arange(nj, dtype=np.float64),
        np.arange(ni, dtype=np.float64),
        indexing="ij",
    )
    world = np.stack((ii, jj, kk), axis=-1) @ aff[:3, :3].T + aff[:3, 3]
    r2 = float(radius_mm) ** 2
    for idx in range(pts_lps.shape[0] - 1):
        a, b = pts_lps[idx], pts_lps[idx + 1]
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        t = np.clip(np.sum((world - a) * ab, axis=-1) / ab2, 0.0, 1.0)
        closest = a + t[..., None] * ab
        dist2 = np.sum((world - closest) ** 2, axis=-1)
        mask |= dist2 <= r2


def _make_canal_bundle(
    *,
    with_loop: bool = True,
    with_speck: bool = True,
    radius_mm: float = 1.6,
    include_canal: bool = True,
) -> Tuple[NS, np.ndarray]:
    aff = _make_affine((0.5, 0.5, 0.5), (0.0, 0.0, 0.0))
    shape = (50, 70, 80)  # z: 0..24.5, y: 0..34.5, x: 0..39.5
    masks: Dict[str, Any] = {}
    mandible = np.zeros(shape, dtype=bool)
    mandible[6:40, 10:60, 8:72] = True
    masks["mandible"] = mandible

    if include_canal:
        canal = np.zeros(shape, dtype=bool)
        # Right canal (x=10 -> < midline 20): posterior y=28 -> anterior y=10 -> optional loop y=6 -> exit y=10
        if with_loop:
            right_pts = np.array(
                [[10.0, 28.0, 10.0], [10.0, 14.0, 10.0], [10.0, 7.0, 10.0], [7.0, 7.0, 10.0], [6.0, 10.5, 11.0]]
            )
        else:
            right_pts = np.array([[10.0, 28.0, 10.0], [10.0, 12.0, 10.0]])
        _stamp_tube(canal, aff, right_pts, radius_mm)
        # Left canal (x=30 -> > midline 20): straight
        left_pts = np.array([[30.0, 28.0, 10.0], [30.0, 12.0, 10.0]])
        _stamp_tube(canal, aff, left_pts, radius_mm)
        if with_speck:
            canal[20:22, 50:52, 40:42] = True  # 8 voxels < min_voxels=20
        masks["mandibular_canal"] = canal

    bundle = NS(
        pathway="mandible",
        masks=masks,
        volume_affine_lps=aff,
        selected_implant=None,
    )
    return bundle, aff


def _make_gate_and_session(
    workflow_gate: Any,
    bundle: NS,
    scene: _FakeScene,
    *,
    mode: str = "clinician",
    intake_blocked: bool = False,
    step: int = 3,
) -> NS:
    graph = ReviewGraph()
    graph.add(Artifact(id="anatomy_canal", kind="anatomy_canal"))
    gate = NS(
        graph=graph,
        is_intake_blocked=intake_blocked,
        record_placement_edit=lambda art_id, actor, note="": graph.new_version(
            art_id, by=actor, state="edited_by_clinician"
        ),
        mark_ai_regenerated=lambda art_id: graph.new_version(art_id, by="ai", state="draft_ai"),
    )
    vol = _FakeVolumeNode(scene)
    session = NS(
        demo_bundle=bundle,
        demo_scene=NS(volume_node=vol),
        gate=gate,
        layers=NS(mode=mode),
        current_step=step,
        step_available=lambda idx: idx == 3,
        is_real_case=lambda: True,
        current_real_pose=lambda: None,
        plan_edit=None,
        real_inputs={},
    )
    return session


# ---------------------------------------------------------------------------
# 1. CanalPanel AI IAN & Anterior Loop Wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method_style", [False, True])
def test_canal_panel_ai_extract_review_and_apply_never_auto_approves(
    _ui_modules: NS,
    monkeypatch: pytest.MonkeyPatch,
    method_style: bool,
) -> None:
    cp_mod = _ui_modules.canal_panel
    scene = _install_qt_slicer(monkeypatch, method_style=method_style)
    monkeypatch.setattr(cp_mod, "SlicerCanalScene", _FakeCanalScene)
    monkeypatch.setattr(cp_mod, "sync_clinician_canal", lambda _s: None, raising=False)
    import ImplantVNLib.logic.implant_edit as imp_edit

    monkeypatch.setattr(imp_edit, "sync_clinician_canal", lambda _s: None)

    bundle, _aff = _make_canal_bundle(with_loop=True, with_speck=True, radius_mm=1.6)
    session = _make_gate_and_session(None, bundle, scene)
    actor = {"id": "DR-TEST-01"}
    panel = cp_mod.CanalPanel(session, lambda: actor["id"])

    # Exact Vietnamese label + 374px wrap-safe attributes
    assert panel._ai_extract_button.text == _EXACT_CANAL_AI_BTN
    assert panel._ai_status.word_wrap is True
    assert panel._ai_status.text_format == "PlainText"
    assert panel._ai_extract_button.min_width == 0
    assert panel._ai_extract_button.size_policy == ("Ignored", "Fixed")
    assert panel._ai_apply_button.enabled is False

    # Extract AI draft -> populates report, never mutates ReviewGraph or scene
    report = panel.extract_ai_canal()
    assert isinstance(report, IANExtractionReport)
    assert report.draft_ai is True
    assert report.clinician_approval_required is True
    assert report.rejected_components == 1
    assert session.gate.graph.a["anatomy_canal"].state == "draft_ai"
    assert panel._scene is None
    assert panel._ai_apply_button.enabled is False

    status = panel._ai_status.text
    assert "draft_ai / ESTIMATED" in status
    assert "CHƯA duyệt CS-2" in status
    assert "Độ tin cậy AI: CHƯA HIỆU CHUẨN" in status
    assert "Đường kính:" in status
    assert "Vòng lặp trước: CÓ" in status
    assert "Quai trước lỗ cằm" in status
    assert "0.46 mm" in status

    # Apply without explicit confirmation checkbox -> blocked
    assert panel.apply_ai_canal_draft() is False
    assert panel._scene is None
    assert session.gate.graph.a["anatomy_canal"].state == "draft_ai"

    # Check confirm -> switching side resets confirm & disables Apply again
    panel._ai_confirm_check.setChecked(True)
    assert panel._ai_apply_button.enabled is True
    panel._ai_side_combo.setCurrentIndex(1)
    assert panel._ai_confirm_check.isChecked() is False
    assert panel._ai_apply_button.enabled is False

    # Empty-warning side (straight left canal, radius 1.6 >= 1.25 mm) MUST NOT mask warnings
    left_status = panel._ai_status.text
    assert "UNKNOWN lâm sàng" in left_status
    assert "Cảnh báo:" in left_status

    # Confirm and explicitly apply -> sets edited_by_clinician (NEVER approved!)
    panel._ai_confirm_check.setChecked(True)
    assert panel._ai_apply_button.enabled is True
    assert panel.apply_ai_canal_draft() is True
    assert panel._scene is not None
    assert len(panel._scene.markups.points) >= 2
    assert panel._scene.markups.attrs.get("ImplantVN.ai_draft_applied") == "true"
    assert session.gate.graph.a["anatomy_canal"].state == "edited_by_clinician"
    assert session.gate.graph.a["anatomy_canal"].state != "approved"
    assert panel._ai_confirm_check.isChecked() is False
    assert panel._ai_apply_button.enabled is False

    # Dispose / case switch clears draft state
    panel.dispose()
    assert panel.last_ai_canal_report is None
    assert panel._ai_canal_choices == ()


def test_canal_panel_ai_blocks_ai_actor_consultation_missing_mask_and_rollback(
    _ui_modules: NS,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cp_mod = _ui_modules.canal_panel
    scene = _install_qt_slicer(monkeypatch)
    monkeypatch.setattr(cp_mod, "SlicerCanalScene", _FakeCanalScene)
    import ImplantVNLib.logic.implant_edit as imp_edit

    monkeypatch.setattr(imp_edit, "sync_clinician_canal", lambda _s: None)

    # 1) AI actor blocked
    bundle, _aff = _make_canal_bundle(with_loop=False, with_speck=False)
    session = _make_gate_and_session(None, bundle, scene)
    actor = {"id": "ai_assistant"}
    panel = cp_mod.CanalPanel(session, lambda: actor["id"])
    assert panel._ai_extract_button.enabled is False
    assert panel.extract_ai_canal() is None
    assert "BLOCKED" in panel._ai_status.text
    assert session.gate.graph.a["anatomy_canal"].state == "draft_ai"

    # 2) Consultation mode blocked
    actor["id"] = "DR-02"
    session.layers.mode = "patient_consultation"
    panel.refresh()
    assert panel._ai_extract_button.enabled is False
    assert panel.extract_ai_canal() is None

    # 3) Missing mandibular_canal mask fails closed
    session.layers.mode = "clinician"
    no_canal_bundle, _ = _make_canal_bundle(include_canal=False)
    session.demo_bundle = no_canal_bundle
    panel.refresh()
    assert panel.extract_ai_canal() is None
    assert "UNKNOWN" in panel._ai_status.text

    # 4) Rollback prior control points on MRML write fault
    session.demo_bundle = bundle
    panel.refresh()
    rep = panel.extract_ai_canal()
    assert rep is not None
    panel._scene = _FakeCanalScene(session.demo_scene.volume_node, bundle.volume_affine_lps, 1.25, lambda *_: None)
    panel._scene.markups.points = [([1.0, 2.0, 3.0], "ORIG 1"), ([4.0, 5.0, 6.0], "ORIG 2")]
    panel._scene.markups.fail_on_add = 1
    panel._ai_confirm_check.setChecked(True)
    assert panel.apply_ai_canal_draft() is False
    assert "BLOCKED" in panel._ai_status.text
    assert panel._scene.markups.points == [([1.0, 2.0, 3.0], "ORIG 1"), ([4.0, 5.0, 6.0], "ORIG 2")]

    # 5) Subsampling preserves endpoint 0, anterior-loop apex, and terminal endpoint
    pts = tuple((float(i), 0.0, 0.0) for i in range(100))
    apex = (73.0, 0.0, 0.0)
    fake_canal = IANCanalResult(
        side="right",
        component_id=1,
        voxel_count=500,
        centerline_lps=pts,
        radii_mm=tuple(1.5 for _ in pts),
        arc_length_mm=tuple(float(i) for i in range(100)),
        total_length_mm=99.0,
        posterior_foramen_lps=pts[0],
        mental_foramen_lps=pts[-1],
        mental_foramen_exit_tangent_lps=(1.0, 0.0, 0.0),
        anterior_loop_apex_lps=apex,
        anterior_loop_length_mm=3.0,
        anterior_loop_present=True,
    )
    sampled, was_sub = cp_mod._subsample_centerline_for_ui(fake_canal, max_points=20)
    assert was_sub is True
    assert len(sampled) == 20
    assert sampled[0] == pts[0]
    assert sampled[-1] == pts[-1]
    assert apex in sampled

    # 6) Truly empty-warning bilateral canal bundle still shows UNKNOWN clinical warning
    straight_bundle, _ = _make_canal_bundle(with_loop=False, with_speck=False, radius_mm=1.8)
    session.demo_bundle = straight_bundle
    panel.refresh()
    straight_rep = panel.extract_ai_canal()
    assert straight_rep is not None
    assert straight_rep.warnings == ()
    assert "Không có cảnh báo hình học tự động — UNKNOWN lâm sàng" in panel._ai_status.text

    # 7) Bare object.__new__(CanalPanel) defaults
    bare = object.__new__(cp_mod.CanalPanel)
    assert bare.last_ai_canal_report is None
    assert bare.ai_canal_error is None
    assert bare._ai_canal_choices == ()


# ---------------------------------------------------------------------------
# 2. SinusPanel AI Sinus Floor/RBH & Bone Graft/Reduction Sim Wiring
# ---------------------------------------------------------------------------


def _make_maxilla_sinus_bundle(
    *,
    rbh_mm: float,
    mucosa_gap_mm: float = 0.0,
    with_socket: bool = False,
    pathway: str = "maxilla",
    spacing: float = 0.5,
) -> Tuple[NS, NS, np.ndarray, Tuple[float, float, float]]:
    aff = _make_affine((spacing, spacing, spacing), (0.0, 0.0, 0.0))
    shape = (80, 40, 40)  # z: 0..39.5 mm
    bone = np.zeros(shape, dtype=bool)
    sinus = np.zeros(shape, dtype=bool)
    # Crest at z = 4.0 mm (k=8), bony sinus floor at z = 4.0 + rbh_mm
    k_crest = int(round(4.0 / spacing))
    k_floor = int(round((4.0 + rbh_mm) / spacing))
    k_lumen = int(round((4.0 + rbh_mm + mucosa_gap_mm) / spacing))
    bone[k_crest:k_floor, 10:30, 10:30] = True
    sinus[k_lumen : min(shape[0] - 4, k_lumen + 36), 8:32, 8:32] = True
    masks: Dict[str, Any] = {
        "maxilla_skull": bone,
        "maxillary_sinus": sinus,
    }
    site_xy = (20 * spacing, 20 * spacing)
    if with_socket:
        # Cylindrical extraction socket of radius 4.0 mm, height 10.0 mm around platform
        kk, jj, ii = np.meshgrid(
            np.arange(shape[0], dtype=np.float64),
            np.arange(shape[1], dtype=np.float64),
            np.arange(shape[2], dtype=np.float64),
            indexing="ij",
        )
        x = ii * spacing
        y = jj * spacing
        z = kk * spacing
        r2 = (x - site_xy[0]) ** 2 + (y - site_xy[1]) ** 2
        socket = (z >= 4.0) & (z <= 14.0) & (r2 <= 4.0 ** 2)
        masks["extraction_socket"] = socket

    implant = NS(
        platform_lps=(site_xy[0], site_xy[1], 4.0),
        axis_lps=(0.0, 0.0, 1.0),  # superiorly into maxilla/sinus
        diameter_mm=3.5,
        length_mm=rbh_mm + mucosa_gap_mm + 4.0,
    )
    bundle = NS(
        pathway=pathway,
        masks=masks,
        volume_affine_lps=aff,
        selected_implant=implant,
    )
    return bundle, implant, aff, (site_xy[0], site_xy[1], 4.0)


@pytest.mark.parametrize(
    "rbh_mm,expected_hint,expected_badge",
    [
        (10.0, PROTOCOL_STANDARD_IMPLANT, "[CHUẨN · Standard ≥8 mm]"),
        (6.0, PROTOCOL_CRESTAL_SINUS_LIFT, "[NÂNG QUA MÀO · Crestal 4–8 mm]"),
        (2.5, PROTOCOL_LATERAL_WINDOW_SINUS_LIFT, "[CỬA SỔ BÊN · Lateral <4 mm]"),
    ],
)
@pytest.mark.parametrize("minimal_qt", [False, True])
def test_sinus_panel_ai_rbh_protocol_badges_and_mucosa_gap(
    _ui_modules: NS,
    monkeypatch: pytest.MonkeyPatch,
    rbh_mm: float,
    expected_hint: str,
    expected_badge: str,
    minimal_qt: bool,
) -> None:
    sp_mod = _ui_modules.sinus_panel
    scene = _install_qt_slicer(monkeypatch, minimal_sinus_qt=minimal_qt)
    vol = _FakeVolumeNode(scene)
    bundle, implant, _aff, _site = _make_maxilla_sinus_bundle(rbh_mm=rbh_mm, mucosa_gap_mm=2.0)

    session = NS(
        demo_bundle=bundle,
        demo_scene=NS(volume_node=vol),
        gate=NS(graph=ReviewGraph(), is_intake_blocked=False),
        layers=NS(mode="clinician"),
        current_step=3,
        step_available=lambda idx: idx == 3,
        is_real_case=lambda: True,
        current_real_pose=lambda: implant,
        plan_edit=None,
        real_inputs={},
    )
    layout = _FakeLayout()
    panel = sp_mod.register_sinus_step(session, layout)

    assert panel._ai_sinus_rbh_button.text == _EXACT_SINUS_RBH_BTN
    assert panel._ai_graft_sim_button.text == _EXACT_GRAFT_SIM_BTN
    assert panel._ai_sinus_rbh_status.word_wrap is True
    assert panel._ai_graft_sim_status.word_wrap is True
    if not minimal_qt:
        assert panel._ai_sinus_rbh_button.size_policy == ("Ignored", "Fixed")
        assert panel._ai_graft_sim_button.size_policy == ("Ignored", "Fixed")

    profile = panel.run_ai_sinus_rbh()
    assert profile is not None
    assert profile.draft_ai is True
    assert profile.clinician_approval_required is True
    assert len(profile.stations) == 1
    st = profile.stations[0]
    assert st.protocol_hint == expected_hint
    assert abs(float(st.rbh_mm) - rbh_mm) <= 0.6
    assert abs(float(st.mucosa_gap_mm) - 2.0) <= 0.6

    txt = panel._ai_sinus_rbh_status.text
    assert "draft_ai / ESTIMATED" in txt
    assert expected_badge in txt
    assert f"{float(st.rbh_mm):.2f} mm" in txt
    assert "khe niêm mạc" in txt
    if expected_hint == PROTOCOL_LATERAL_WINDOW_SINUS_LIFT:
        assert "Caldwell-Luc" in txt


def test_sinus_panel_graft_dome_jumping_gap_and_bone_reduction_sim(
    _ui_modules: NS,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sp_mod = _ui_modules.sinus_panel
    scene = _install_qt_slicer(monkeypatch, method_style=True)
    vol = _FakeVolumeNode(scene)
    bundle, implant, aff, site = _make_maxilla_sinus_bundle(rbh_mm=6.0, with_socket=True, spacing=0.5)
    # Extend implant apex 11 mm into sinus cavity so hemisphere/ellipsoid of H=11 mm flags perforation risk.
    implant.length_mm = 17.0  # apex at z = 4 + 17 = 21 mm; sinus spans z=10..28 mm

    session = NS(
        demo_bundle=bundle,
        demo_scene=NS(volume_node=vol),
        gate=NS(graph=ReviewGraph(), is_intake_blocked=False),
        layers=NS(mode="clinician"),
        current_step=3,
        step_available=lambda idx: idx == 3,
        is_real_case=lambda: True,
        current_real_pose=lambda: implant,
        plan_edit=None,
        real_inputs={},
    )
    panel = sp_mod.register_sinus_step(session, _FakeLayout())
    bone_orig = bundle.masks["maxilla_skull"].copy()
    sinus_orig = bundle.masks["maxillary_sinus"].copy()

    # Run bone reduction sim BEFORE AI RBH -> hazard points absent -> status MUST be UNKNOWN!
    panel._ai_reduction_depth.setText("0")
    panel._ai_graft_elevation.setText("11")
    panel._ai_graft_radius.setText("5")
    panel._ai_graft_profile.setCurrentIndex(0)  # ellipsoid
    out_no_hz = panel.run_bone_graft_reduction_sim()
    assert out_no_hz["bone_reduction"] is not None
    assert out_no_hz["bone_reduction"].status == "UNKNOWN"
    assert "HAZARD_POINTS_NOT_PROVIDED" in out_no_hz["bone_reduction"].flags
    assert out_no_hz["sinus_graft_dome"] is not None
    assert out_no_hz["sinus_graft_dome"].perforation_risk is True
    assert out_no_hz["socket_jumping_gap"] is not None
    assert out_no_hz["socket_jumping_gap"].graft_recommendation == "GRAFT_RECOMMENDED"
    expected_dome_cc = (2.0 / 3.0) * math.pi * 5.0 * 5.0 * 11.0 / 1000.0
    assert abs(out_no_hz["sinus_graft_dome"].graft_volume_cc - expected_dome_cc) / expected_dome_cc < 0.05

    txt_no_hz = panel._ai_graft_sim_status.text
    assert "mL" in txt_no_hz and "mm³" in txt_no_hz
    assert "NGUY CƠ THỦNG MÀNG" in txt_no_hz
    assert "GRAFT_RECOMMENDED" in txt_no_hz
    assert "HAZARD_POINTS_NOT_PROVIDED" in txt_no_hz

    # Now run AI RBH -> editing graft fields keeps AI RBH profile intact, and re-running sim uses floor hazards!
    profile = panel.run_ai_sinus_rbh()
    assert profile is not None
    panel._ai_graft_elevation.setText("6")
    assert panel.last_ai_sinus_rbh_profile is profile
    assert panel.last_bone_reduction_sim is None

    panel._ai_reduction_depth.setText("2")
    panel._ai_prosthetic_space.setText("15")
    out_hz = panel.run_bone_graft_reduction_sim()
    red = out_hz["bone_reduction"]
    assert red is not None
    # Platform z=4.0, apical n=-k -> cut plane shifts up 2 mm to z=6.0; sinus floor z=10.0 -> residual ~4 mm < 8 mm -> FAIL!
    assert red.status == "FAIL"
    assert "INSUFFICIENT_RESIDUAL_BONE" in red.flags
    assert red.resected_bone_volume_mm3 > 0.0
    assert red.min_height_to_hazard_mm is not None and 3.0 <= red.min_height_to_hazard_mm <= 5.0

    # Non-destructive guarantee
    assert np.array_equal(bundle.masks["maxilla_skull"], bone_orig)
    assert np.array_equal(bundle.masks["maxillary_sinus"], sinus_orig)

    # Scene close & dispose wipe all draft outputs
    scene.fire_close()
    assert panel.last_ai_sinus_rbh_profile is None
    assert panel.last_sinus_graft_dome is None
    assert panel.last_socket_jumping_gap is None
    assert panel.last_bone_reduction_sim is None


def test_sinus_panel_fail_closed_stale_mask_mandible_missing_socket_and_auditor(
    _ui_modules: NS,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sp_mod = _ui_modules.sinus_panel
    scene = _install_qt_slicer(monkeypatch)
    vol = _FakeVolumeNode(scene)
    bundle, implant, aff, _site = _make_maxilla_sinus_bundle(rbh_mm=7.0, with_socket=False)

    session = NS(
        demo_bundle=bundle,
        demo_scene=NS(volume_node=vol),
        gate=NS(graph=ReviewGraph(), is_intake_blocked=False),
        layers=NS(mode="clinician"),
        current_step=3,
        step_available=lambda idx: idx == 3,
        is_real_case=lambda: True,
        current_real_pose=lambda: implant,
        plan_edit=None,
        real_inputs={},
    )
    panel = sp_mod.register_sinus_step(session, _FakeLayout())

    # 1) Stale clinician sinus mask MUST fail closed (never fall back to _get_sinus_mask!)
    panel._sinus_stale = ("Ảnh CBCT đã thay đổi sau khi phân đoạn xoang.", vol)
    assert panel.run_ai_sinus_rbh() is None
    assert "BLOCKED" in panel._ai_sinus_rbh_status.text
    panel._sinus_stale = None

    # 2) Mandible pathway fails closed for sinus RBH
    bundle.pathway = "mandible"
    assert panel.run_ai_sinus_rbh() is None
    assert "UNKNOWN" in panel._ai_sinus_rbh_status.text
    bundle.pathway = "maxilla"

    # 3) Missing socket mask explicitly reports UNKNOWN jumping-gap
    panel._ai_reduction_depth.setText("0")
    out = panel.run_bone_graft_reduction_sim()
    assert out["socket_jumping_gap"] is None
    assert "Jumping-gap ổ nhổ: UNKNOWN" in panel._ai_graft_sim_status.text

    # 4) _mask_bool_copy rejects float / negative integer masks
    with pytest.raises(ValueError):
        sp_mod._mask_bool_copy(NS(data=np.ones((2, 2, 2), dtype=np.float32), affine=aff), "bad_float")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sp_mod._mask_bool_copy(NS(data=np.full((2, 2, 2), -1, dtype=np.int16), affine=aff), "bad_neg")  # type: ignore[arg-type]

    # 5) PhiF06UiAuditor scans rendered UI strings with zero violations
    import doctor_qa_e2e as dqa

    profile = panel.run_ai_sinus_rbh()
    assert profile is not None
    auditor = dqa.PhiF06UiAuditor()
    assert auditor.available is True
    auditor.scan_bucket(
        [
            ("CanalPanel.ai_extract_button", _EXACT_CANAL_AI_BTN),
            ("SinusPanel.ai_rbh_button", _EXACT_SINUS_RBH_BTN),
            ("SinusPanel.ai_graft_button", _EXACT_GRAFT_SIM_BTN),
            ("SinusPanel.ai_rbh_status", panel._ai_sinus_rbh_status.text),
            ("SinusPanel.ai_graft_status", panel._ai_graft_sim_status.text),
        ]
    )
    summary = auditor.summary()
    assert summary["passed"] is True, summary
    assert summary["phi_violations_count"] == 0
    assert summary["f06_violations_count"] == 0

    # 6) Bare object.__new__(SinusPanel) class-level defaults
    bare = object.__new__(sp_mod.SinusPanel)
    assert bare.last_ai_sinus_rbh_profile is None
    assert bare.last_sinus_graft_dome is None
    assert bare.last_socket_jumping_gap is None
    assert bare.last_bone_reduction_sim is None
    assert bare._get_sinus_mask is None
    assert bare._get_socket_mask is None


def test_s3_wire_4_py39_ast_zero_bare_except_and_no_coord_flip() -> None:
    for path in (_CANAL_PANEL_PATH, _SINUS_PANEL_PATH, Path(__file__)):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        bare = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler) and n.type is None]
        assert bare == [], f"bare except in {path}: {bare}"
        if path != Path(__file__):
            assert "* -1" not in src and "*-1" not in src, f"forbidden '* -1' in {path}"


def test_canal_panel_collapsible_reset_failed_draft_rollback_and_sanitization(
    _ui_modules: NS,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cp_mod = _ui_modules.canal_panel
    scene = _install_qt_slicer(monkeypatch, method_style=True, with_ctk=True)
    monkeypatch.setattr(cp_mod, "SlicerCanalScene", _FakeCanalScene)
    import ImplantVNLib.logic.implant_edit as imp_edit

    monkeypatch.setattr(imp_edit, "sync_clinician_canal", lambda _s: None)

    bundle, aff = _make_canal_bundle(with_loop=True, with_speck=False, radius_mm=1.6)
    session = _make_gate_and_session(None, bundle, scene)
    panel = cp_mod.CanalPanel(session, lambda: "DR-ADV-01")

    # 1) Default-collapsed ctkCollapsibleButton & 374px wrap-safe combo/checkbox
    assert isinstance(panel._ai_box, _FakeCollapsibleButton)
    assert panel._ai_box.collapsed is True
    assert panel._ai_side_combo.min_width == 0
    assert panel._ai_side_combo.size_policy == ("Ignored", "Fixed")
    assert panel._ai_side_combo.size_adjust_policy == "AdjustToMinimumContentsLengthWithIcon"
    assert panel._ai_confirm_check.min_width == 0
    assert panel._ai_confirm_check.size_policy == ("Ignored", "Fixed")

    # Expand -> extract -> confirm -> unselected combo index (-1) MUST fail closed
    panel._ai_box.collapsed = False
    rep = panel.extract_ai_canal()
    assert rep is not None
    assert "bán kính trung vị" in panel._ai_status.text
    assert "bán kính TB" not in panel._ai_status.text
    panel._ai_side_combo.setCurrentIndex(-1)
    assert panel._selected_ai_canal() is None
    panel._ai_confirm_check.setChecked(True)
    assert panel.apply_ai_canal_draft() is False

    # 2) If SlicerCanalScene.update() returns draft=None + error without raising,
    #    apply_ai_canal_draft() MUST fail closed, roll back points + attributes + list,
    #    and NEVER claim edited_by_clinician!
    panel._ai_side_combo.setCurrentIndex(0)
    panel._scene = _FakeCanalScene(session.demo_scene.volume_node, bundle.volume_affine_lps, 1.5, lambda *_: None)
    orig_pts = [([1.0, 2.0, 3.0], "ORIG 1"), ([4.0, 5.0, 6.0], "ORIG 2")]
    panel._scene.markups.points = list(orig_pts)
    assert panel._scene.update(1.5) is True
    orig_draft = panel._scene.draft
    assert orig_draft is not None
    panel._points.clear()
    panel._points.addItem("1 · ORIG 1")
    panel._points.addItem("2 · ORIG 2")

    real_update = panel._scene.update
    call_counter = {"n": 0}

    def _fail_first_update(rad: float) -> bool:
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            panel._scene.draft = None
            panel._scene.error = "Lỗi đường cong /Users/alice/patient/cbct.nii.gz PatientName=NGUYEN^VAN^A 450 HU"
            return True
        return real_update(rad)

    panel._scene.update = _fail_first_update
    panel._ai_confirm_check.setChecked(True)
    assert panel.apply_ai_canal_draft() is False
    assert "BLOCKED" in panel._ai_status.text
    assert "ĐÃ ÁP DỤNG" not in panel._ai_status.text
    assert "/Users/alice" not in panel._ai_status.text
    assert "NGUYEN^VAN^A" not in panel._ai_status.text
    assert "450 HU" not in panel._ai_status.text
    assert panel._scene.markups.points == orig_pts
    assert "ImplantVN.ai_draft_applied" not in panel._scene.markups.attrs
    assert "ImplantVN.draft_ai" not in panel._scene.markups.attrs
    assert "ImplantVN.ai_draft_applied" not in panel._scene.model.attrs
    assert panel._scene.draft is not None
    assert panel._points.items == ["1 · ORIG 1", "2 · ORIG 2"]
    assert session.gate.graph.a["anatomy_canal"].state == "draft_ai"

    # 3) _unpack_bundle_mask rejects boolean and complex affines
    assert cp_mod._unpack_bundle_mask(
        NS(data=np.ones((2, 2, 2), dtype=bool), affine_ijk_to_lps=np.eye(4, dtype=bool)),
        bundle,
    ) is None
    assert cp_mod._unpack_bundle_mask(
        np.ones((2, 2, 2), dtype=bool),
        NS(volume_affine_lps=np.eye(4, dtype=np.complex128)),
    ) is None

    # 4) Case switch re-collapses ctkCollapsibleButton and clears AI draft
    bundle2, _ = _make_canal_bundle(with_loop=False, with_speck=False)
    session.demo_bundle = bundle2
    panel.refresh()
    assert panel._ai_box.collapsed is True
    assert panel.last_ai_canal_report is None

    # 5) Empty radii in status formatting never crashes
    empty_rad_canal = IANCanalResult(
        side="left",
        component_id=1,
        voxel_count=20,
        centerline_lps=((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)),
        radii_mm=(),
        arc_length_mm=(0.0, 5.0),
        total_length_mm=5.0,
        posterior_foramen_lps=(1.0, 2.0, 3.0),
        mental_foramen_lps=(4.0, 5.0, 6.0),
        mental_foramen_exit_tangent_lps=(1.0, 0.0, 0.0),
        anterior_loop_apex_lps=None,
        anterior_loop_length_mm=0.0,
        anterior_loop_present=False,
    )
    empty_rep = IANExtractionReport(
        canals=(empty_rad_canal,),
        left_canal=empty_rad_canal,
        right_canal=None,
        rejected_components=0,
        rejected_voxels=0,
        voxel_spacing_mm=(0.5, 0.5, 0.5),
        step_mm=0.5,
        anterior_loop_threshold_mm=1.0,
        min_voxels=20,
    )
    assert "Đường kính: UNKNOWN" in panel._format_ai_canal_status(empty_rep, empty_rad_canal)
    assert aff.shape == (4, 4)


def test_sinus_panel_collapsible_full_floor_hazards_stale_and_bad_implant_inputs(
    _ui_modules: NS,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sp_mod = _ui_modules.sinus_panel
    scene = _install_qt_slicer(monkeypatch, with_ctk=True)
    vol = _FakeVolumeNode(scene)

    # Construct a maxilla where the sinus right above the implant station (x=10) sits HIGH (z=20 mm),
    # while the contralateral sinus (x=30) dips LOW (z=10 mm). Full-arch bone reduction at z=6 mm
    # MUST fail against the lower z=10 mm floor instead of falsely passing against z=20 mm!
    spacing = 0.5
    aff = _make_affine((spacing, spacing, spacing), (0.0, 0.0, 0.0))
    shape = (80, 40, 80)  # z: 0..39.5, y: 0..19.5, x: 0..39.5
    bone = np.zeros(shape, dtype=bool)
    sinus = np.zeros(shape, dtype=bool)
    bone[8:40, 10:30, 8:72] = True  # crest z=4.0 mm
    sinus[40:64, 10:30, 10:30] = True  # right side (x=5..15) floor high at z=20.0 mm
    sinus[20:64, 10:30, 50:70] = True  # left side (x=25..35) floor low at z=10.0 mm
    # Extraction socket at right implant site
    kk, jj, ii = np.meshgrid(
        np.arange(shape[0], dtype=np.float64),
        np.arange(shape[1], dtype=np.float64),
        np.arange(shape[2], dtype=np.float64),
        indexing="ij",
    )
    socket = (kk * spacing >= 4.0) & (kk * spacing <= 14.0) & (
        (ii * spacing - 10.0) ** 2 + (jj * spacing - 10.0) ** 2 <= 4.0 ** 2
    )
    implant = NS(
        platform_lps=(10.0, 10.0, 4.0),
        axis_lps=(0.0, 0.0, 1.0),
        diameter_mm=3.5,
        length_mm=10.0,
    )
    bundle = NS(
        pathway="both",
        masks={"maxilla_skull": bone, "maxillary_sinus": sinus, "extraction_socket": socket},
        volume_affine_lps=aff,
        selected_implant=implant,
    )
    session = NS(
        demo_bundle=bundle,
        demo_scene=NS(volume_node=vol),
        gate=NS(graph=ReviewGraph(), is_intake_blocked=False),
        layers=NS(mode="clinician"),
        current_step=3,
        step_available=lambda idx: idx == 3,
        is_real_case=lambda: True,
        current_real_pose=lambda: implant,
        plan_edit=None,
        real_inputs={},
    )
    panel = sp_mod.register_sinus_step(session, _FakeLayout())

    # 1) Default-collapsed ctkCollapsibleButton with escaped mnemonic & wrap-safe combo
    assert isinstance(panel._ai_sinus_box, _FakeCollapsibleButton)
    assert isinstance(panel._ai_graft_box, _FakeCollapsibleButton)
    assert panel._ai_sinus_box.text == "AI sàn xoang && RBH (Nháp)"
    assert panel._ai_sinus_box.collapsed is True
    assert panel._ai_graft_box.collapsed is True
    assert panel._ai_graft_profile.min_width == 0
    assert panel._ai_graft_profile.size_policy == ("Ignored", "Fixed")

    panel._ai_sinus_box.collapsed = False
    panel._ai_graft_box.collapsed = False
    profile = panel.run_ai_sinus_rbh()
    assert profile is not None
    # Right station sees ~16 mm RBH (standard), NOT the lower left dip (z=10 mm)!
    assert profile.stations[0].rbh_mm is not None and profile.stations[0].rbh_mm >= 14.0

    # Bone reduction plane at z=6.0 mm MUST FAIL against the contralateral floor at z=10.0 mm
    # AND warn that pathway="both" has not checked IAN canal
    # AND disclose cylindrical apex_diam assumption when left blank.
    panel._ai_reduction_depth.setText("2")
    out = panel.run_bone_graft_reduction_sim()
    red = out["bone_reduction"]
    assert red is not None
    assert red.status == "FAIL"
    assert red.min_height_to_hazard_mm is not None and red.min_height_to_hazard_mm <= 5.0
    assert "INSUFFICIENT_RESIDUAL_BONE" in red.flags
    assert "CHƯA kiểm tra ống thần kinh IAN" in panel._ai_graft_sim_status.text
    assert "giả định trụ đều" in panel._ai_graft_sim_status.text

    # 2) Direct stale clinician sinus mask blocks bone reduction step 3 too
    panel._sinus_stale = ("Ảnh CBCT đã thay đổi.", vol)
    out_stale = panel.run_bone_graft_reduction_sim()
    assert out_stale["bone_reduction"] is None
    assert any("Hạ mào xương BLOCKED" in e for e in out_stale["errors"])
    panel._sinus_stale = None

    # 3) Invalid dome profile combo index (-1) fails closed instead of defaulting to ellipsoid
    panel._ai_graft_elevation.setText("5")
    panel._ai_graft_radius.setText("4")
    panel._ai_graft_profile.setCurrentIndex(-1)
    out_bad_prof = panel.run_bone_graft_reduction_sim()
    assert out_bad_prof["sinus_graft_dome"] is None
    assert any("Vòm ghép xoang BLOCKED" in e for e in out_bad_prof["errors"])
    panel._ai_graft_profile.setCurrentIndex(0)

    # 4) Malformed complex / None implant fields fail closed cleanly (no TypeError crash)
    bad_implant = NS(
        platform_lps=(10.0 + 1j, 10.0, 4.0),
        axis_lps=(0.0, 0.0, 1.0),
        diameter_mm=None,
        length_mm=1.0 + 2j,
    )
    session.current_real_pose = lambda: bad_implant
    out_bad_imp = panel.run_bone_graft_reduction_sim()
    assert out_bad_imp["sinus_graft_dome"] is None
    assert out_bad_imp["socket_jumping_gap"] is None
    assert out_bad_imp["bone_reduction"] is None
    assert len(out_bad_imp["errors"]) == 3

    # 5) _mask_from_bundle rejects boolean/complex affines
    assert sp_mod._mask_from_bundle(
        NS(masks={"maxillary_sinus": np.ones((2, 2, 2), dtype=bool)}, volume_affine_lps=np.eye(4, dtype=bool)),
        ("maxillary_sinus",),
    ) is None
    assert sp_mod._mask_from_bundle(
        NS(masks={"maxillary_sinus": NS(data=np.ones((2, 2, 2), dtype=bool), affine_ijk_to_lps=np.eye(4, dtype=np.complex128))}, volume_affine_lps=aff),
        ("maxillary_sinus",),
    ) is None

    # 6) Volume switch re-collapses all collapsible sections
    session.current_real_pose = lambda: implant
    panel._ai_sinus_box.collapsed = False
    panel._ai_graft_box.collapsed = False
    vol2 = _FakeVolumeNode(scene)
    session.demo_scene = NS(volume_node=vol2)
    panel.refresh()
    assert panel._ai_sinus_box.collapsed is True
    assert panel._ai_graft_box.collapsed is True
    assert panel.last_ai_sinus_rbh_profile is None

    # 7) dispose() re-collapses too
    panel._ai_sinus_box.collapsed = False
    panel._ai_graft_box.collapsed = False
    panel.dispose()
    assert panel._ai_sinus_box.collapsed is True
    assert panel._ai_graft_box.collapsed is True


def _make_spanning_canal_mask(shape: Tuple[int, int, int]) -> np.ndarray:
    """Build one 6-connected staircase tube spanning the full 3D bounding box."""
    nk, nj, ni = shape
    mask = np.zeros(shape, dtype=bool)
    mask[:, 0:2, 0:2] = True
    mask[nk - 2 : nk, :, 0:2] = True
    mask[nk - 2 : nk, nj - 2 : nj, :] = True
    return mask


def test_canal_panel_ai_extract_max_bbox_voxels_cap_and_fail_closed(
    _ui_modules: NS,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    cp_mod = _ui_modules.canal_panel
    wg_mod = _ui_modules.workflow_gate
    assert cp_mod._CANAL_AI_MAX_BBOX_VOXELS == 16_000_000

    scene = _install_qt_slicer(monkeypatch, with_ctk=True)
    monkeypatch.setattr(cp_mod, "SlicerCanalScene", _FakeCanalScene)
    import ImplantVNLib.logic.implant_edit as imp_edit

    monkeypatch.setattr(imp_edit, "sync_clinician_canal", lambda _s: None)
    aff = _make_affine((0.5, 0.5, 0.5), (0.0, 0.0, 0.0))

    # (a) Synthetic >4M-voxel bbox (~6.22M, above extractor default 4M and real_lower's ~5.97M)
    #     succeeds via CanalPanel.extract_ai_canal() and returns a draft canal (never approves CS-2).
    canal_6m = _make_spanning_canal_mask((100, 200, 300))
    bundle_6m = NS(
        pathway="mandible",
        masks={"mandibular_canal": canal_6m},
        volume_affine_lps=aff,
        selected_implant=None,
    )
    session = _make_gate_and_session(wg_mod, bundle_6m, scene)
    panel = cp_mod.CanalPanel(session, lambda: "DR-TEST-01")
    panel._ai_box.collapsed = False

    rep_6m = panel.extract_ai_canal()
    assert rep_6m is not None
    assert panel.ai_canal_error is None
    assert len(rep_6m.canals) == 1
    assert "BẢN NHÁP AI" in panel._ai_status.text
    assert session.gate.graph.a["anatomy_canal"].state != "approved"

    # (b) Oversized >16M-voxel bbox (~17.15M) still fails closed with BLOCKED.
    canal_17m = _make_spanning_canal_mask((180, 300, 310))
    bundle_17m = NS(
        pathway="mandible",
        masks={"mandibular_canal": canal_17m},
        volume_affine_lps=aff,
        selected_implant=None,
    )
    session.demo_bundle = bundle_17m
    rep_17m = panel.extract_ai_canal()
    assert rep_17m is None
    assert panel.last_ai_canal_report is None
    assert panel.ai_canal_error is not None
    assert "BLOCKED" in panel._ai_status.text
    assert "max_bbox_voxels=16000000" in panel._ai_status.text

    # (c) When IMPLANTVN_DEMO_BUNDLE_DIR is set, verify the real_lower bundle directly through CanalPanel.
    bundle_root = (os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR") or "").strip()
    if bundle_root:
        real_lower_dir = Path(bundle_root) / "real_lower"
        if real_lower_dir.is_dir():
            from ImplantVNLib.logic.real_sample import attach_segmentation, load_real_bundle
            from ImplantVNLib.logic.real_segmentation import load_segmentation

            real_bundle = attach_segmentation(
                load_real_bundle(real_lower_dir),
                load_segmentation(real_lower_dir),
            )
            session.demo_bundle = real_bundle
            rep_real = panel.extract_ai_canal()
            assert rep_real is not None, panel._ai_status.text
            assert panel.ai_canal_error is None
            assert len(rep_real.canals) == 2
            assert "BẢN NHÁP AI" in panel._ai_status.text
            assert session.gate.graph.a["anatomy_canal"].state != "approved"
