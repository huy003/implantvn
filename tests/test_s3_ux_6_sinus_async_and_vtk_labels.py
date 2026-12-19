"""Tests for S3-UX-6: async SinusPanel execution and VTK Vietnamese landmark labels."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (str(_REPO_ROOT), str(_EXT_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_SINUS_PANEL_PATH = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "sinus_panel.py"
_SESSION_ADAPTER_PATH = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "session_adapter.py"
_DOCTOR_QA_PATH = _REPO_ROOT / "scripts" / "doctor_qa_e2e.py"
_CLEANUP_PREFIXES = ("qt", "slicer", "ctk", "vtk", "ImplantVNLib")


def _should_track(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in _CLEANUP_PREFIXES)


@pytest.fixture(scope="module", autouse=True)
def _restore_sys_modules():
    """Snapshot and restore mocked Slicer/Qt/VTK/ImplantVNLib modules and parent attrs."""
    snapshot = {k: v for k, v in sys.modules.items() if _should_track(k)}
    parent_attrs = {
        k: set(vars(v).keys())
        for k, v in snapshot.items()
        if hasattr(v, "__dict__")
    }
    yield
    for key in list(sys.modules):
        if _should_track(key):
            if key in snapshot:
                sys.modules[key] = snapshot[key]
            else:
                removed = sys.modules.pop(key, None)
                if "." in key:
                    parent_name, child_name = key.rsplit(".", 1)
                    parent_mod = snapshot.get(parent_name)
                    if (
                        parent_mod is not None
                        and child_name not in parent_attrs.get(parent_name, set())
                        and getattr(parent_mod, child_name, None) is removed
                    ):
                        delattr(parent_mod, child_name)
    for key, val in snapshot.items():
        if key not in sys.modules:
            sys.modules[key] = val


class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: List[Callable[..., Any]] = []

    def connect(self, cb: Callable[..., Any]) -> None:
        self._cbs.append(cb)

    def emit(self, *args: Any) -> None:
        for cb in list(self._cbs):
            cb(*args)


class _FakeTimer:
    def __init__(self, _parent: Any = None) -> None:
        self.interval_ms = 0
        self.active = False
        self.timeout = _FakeSignal()

    def setInterval(self, ms: int) -> None:  # noqa: N802
        self.interval_ms = int(ms)

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False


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


class _FakeLineEdit:
    def __init__(self, text: str = "") -> None:
        self.text = str(text)
        self.textChanged = _FakeSignal()
        self.enabled = True

    def setText(self, text: str) -> None:  # noqa: N802
        self.text = str(text)
        self.textChanged.emit(self.text)

    def clear(self) -> None:
        self.setText("")

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)


class _FakeButton:
    def __init__(self, text: str = "") -> None:
        self.text = str(text)
        self.enabled = True
        self.visible = True
        self.clicked = _FakeSignal()

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)

    def setVisible(self, flag: bool) -> None:  # noqa: N802
        self.visible = bool(flag)

    def click(self) -> None:
        self.clicked.emit(False)


class _FakeComboBox:
    def __init__(self) -> None:
        self.items: List[str] = []
        self.currentIndex = 0
        self.currentIndexChanged = _FakeSignal()

    def addItems(self, items: List[str]) -> None:  # noqa: N802
        self.items.extend(items)

    def setCurrentIndex(self, idx: int) -> None:  # noqa: N802
        self.currentIndex = int(idx)
        self.currentIndexChanged.emit(self.currentIndex)


class _FakeGroupBox:
    def __init__(self, title: str = "") -> None:
        self.title = title
        self.enabled = True

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)


class _FakeCollapsible:
    def __init__(self) -> None:
        self.text = ""
        self.collapsed = True
        self.enabled = True
        self.toggled = _FakeSignal()

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)


class _FakeLayout:
    def __init__(self, _parent: Any = None) -> None:
        self.rows: List[Any] = []
        self.widgets: List[Any] = []

    def addRow(self, *args: Any) -> None:  # noqa: N802
        self.rows.append(args)

    def addWidget(self, w: Any) -> None:  # noqa: N802
        self.widgets.append(w)

    def setContentsMargins(self, *_args: Any) -> None:  # noqa: N802
        pass


class _FakeScene:
    StartCloseEvent = "StartCloseEvent"

    def __init__(self) -> None:
        self._next_tag = 1
        self._observers: dict[int, Tuple[str, Callable[..., Any]]] = {}

    def AddObserver(self, event: str, cb: Callable[..., Any]) -> int:  # noqa: N802
        tag = self._next_tag
        self._next_tag += 1
        self._observers[tag] = (event, cb)
        return tag

    def RemoveObserver(self, tag: int) -> None:  # noqa: N802
        self._observers.pop(tag, None)

    def fire_close(self) -> None:
        for ev, cb in list(self._observers.values()):
            if ev == self.StartCloseEvent:
                cb(self, ev)


class _FakeTextProperty:
    def __init__(self) -> None:
        self.family: Any = 0
        self.font_file: Optional[str] = None
        self.font_size = 12
        self.color = (1.0, 1.0, 1.0)

    def SetFontFamily(self, family: Any) -> None:  # noqa: N802
        self.family = family

    def GetFontFamily(self) -> Any:  # noqa: N802
        return self.family

    def SetFontFile(self, path: str) -> None:  # noqa: N802
        self.font_file = path

    def SetFontSize(self, size: int) -> None:  # noqa: N802
        self.font_size = int(size)

    def SetColor(self, r: float, g: float, b: float) -> None:  # noqa: N802
        self.color = (r, g, b)


class _FakeDisplayNode:
    def __init__(self) -> None:
        self.text_property = _FakeTextProperty()
        self.modified_count = 0

    def GetTextProperty(self) -> _FakeTextProperty:  # noqa: N802
        return self.text_property

    def Modified(self) -> None:  # noqa: N802
        self.modified_count += 1


class _FakePointNode:
    PointAddedEvent = "PointAddedEvent"
    PointModifiedEvent = "PointModifiedEvent"
    PointRemovedEvent = "PointRemovedEvent"
    TransformModifiedEvent = "TransformModifiedEvent"

    def __init__(self, name: str, scene: Any, node_id: str, lps: Optional[Tuple[float, float, float]] = None) -> None:
        self._name = name
        self._scene = scene
        self._id = node_id
        self.lps = lps
        self.display_node = _FakeDisplayNode()
        self.labels: List[str] = []
        self.visible = True
        self._next_tag = 1
        self._observers: dict[int, Tuple[str, Callable[..., Any]]] = {}

    def GetID(self) -> str:  # noqa: N802
        return self._id

    def GetScene(self) -> Any:  # noqa: N802
        return self._scene

    def GetName(self) -> str:  # noqa: N802
        return self._name

    def SetName(self, name: str) -> None:  # noqa: N802
        self._name = name

    def GetDisplayNode(self) -> _FakeDisplayNode:  # noqa: N802
        return self.display_node

    def CreateDefaultDisplayNodes(self) -> None:  # noqa: N802
        if self.display_node is None:
            self.display_node = _FakeDisplayNode()

    def SetDisplayVisibility(self, flag: bool) -> None:  # noqa: N802
        self.visible = bool(flag)

    def AddObserver(self, event: str, cb: Callable[..., Any]) -> int:  # noqa: N802
        tag = self._next_tag
        self._next_tag += 1
        self._observers[tag] = (event, cb)
        return tag

    def RemoveObserver(self, tag: int) -> None:  # noqa: N802
        self._observers.pop(tag, None)

    def RemoveAllControlPoints(self) -> None:  # noqa: N802
        self.lps = None
        self.labels.clear()

    def AddControlPoint(self, _vec: Any) -> None:  # noqa: N802
        self.labels.append(f"{self._name}-{len(self.labels) + 1}")

    def GetNumberOfControlPoints(self) -> int:  # noqa: N802
        return len(self.labels)

    def GetNthControlPointLabel(self, idx: int) -> str:  # noqa: N802
        return self.labels[idx]

    def SetNthControlPointLabel(self, idx: int, label: str) -> None:  # noqa: N802
        self.labels[idx] = label

    def fire(self, event: str) -> None:
        for ev, cb in list(self._observers.values()):
            if ev == event:
                cb(self, event)


class _FakeVolumeNode:
    ImageDataModifiedEvent = "ImageDataModifiedEvent"
    TransformModifiedEvent = "TransformModifiedEvent"

    def __init__(self, scene: Any) -> None:
        self._scene = scene
        self._observers: dict[int, Tuple[str, Callable[..., Any]]] = {}
        self._next_tag = 1

    def GetScene(self) -> Any:  # noqa: N802
        return self._scene

    def AddObserver(self, event: str, cb: Callable[..., Any]) -> int:  # noqa: N802
        tag = self._next_tag
        self._next_tag += 1
        self._observers[tag] = (event, cb)
        return tag

    def RemoveObserver(self, tag: int) -> None:  # noqa: N802
        self._observers.pop(tag, None)


def _install_fake_env(monkeypatch: pytest.MonkeyPatch, *, with_qtimer: bool = True) -> Tuple[_FakeScene, List[str]]:
    scene = _FakeScene()
    events: List[str] = []
    qt_attrs: dict[str, Any] = {
        "Qt": NS(PlainText="PlainText"),
        "QGroupBox": _FakeGroupBox,
        "QFormLayout": _FakeLayout,
        "QHBoxLayout": _FakeLayout,
        "QWidget": lambda: NS(),
        "QLabel": _FakeLabel,
        "QPushButton": _FakeButton,
        "QLineEdit": _FakeLineEdit,
        "QComboBox": _FakeComboBox,
    }
    if with_qtimer:
        qt_attrs["QTimer"] = _FakeTimer
    qt_mod = NS(**qt_attrs)
    ctk_mod = NS(ctkCollapsibleButton=_FakeCollapsible)
    app_logic = NS(
        GetSelectionNode=lambda: NS(GetActivePlaceNodeID=lambda: None),
        GetInteractionNode=lambda: NS(
            Place="PLACE",
            SetPlaceModePersistence=lambda _v: None,
            SetCurrentInteractionMode=lambda _m: None,
            SwitchToViewTransformMode=lambda: None,
        ),
    )
    slicer_mod = NS(
        mrmlScene=scene,
        app=NS(
            applicationLogic=lambda: app_logic,
            processEvents=lambda: events.append("processEvents"),
        ),
        modules=NS(markups=NS(logic=lambda: NS(SetActiveListID=lambda _n: None))),
    )
    monkeypatch.setitem(sys.modules, "qt", qt_mod)
    monkeypatch.setitem(sys.modules, "ctk", ctk_mod)
    monkeypatch.setitem(sys.modules, "slicer", slicer_mod)
    return scene, events


def _install_fake_vtk(monkeypatch: pytest.MonkeyPatch, *, glyph_max_alpha: float) -> None:
    class _FakeScalars:
        def GetNumberOfTuples(self) -> int:  # noqa: N802
            return 16

        def GetNumberOfComponents(self) -> int:  # noqa: N802
            return 2

        def GetRange(self, _comp: int) -> Tuple[float, float]:  # noqa: N802
            return (0.0, glyph_max_alpha)

    class _FakePointData:
        def GetScalars(self) -> _FakeScalars:  # noqa: N802
            return _FakeScalars()

    class _FakeImageData:
        def GetPointData(self) -> _FakePointData:  # noqa: N802
            return _FakePointData()

    class _FakeFreeTypeTools:
        @staticmethod
        def GetInstance() -> Any:  # noqa: N802
            return _FakeFreeTypeTools()

        def RenderString(self, _tp: Any, _text: str, _dpi: int, _img: Any, dims: List[int]) -> bool:  # noqa: N802
            dims[0] = 12 if glyph_max_alpha > 0.0 else 2
            dims[1] = 24
            return True

    vtk_mod = NS(
        VTK_ARIAL=0,
        VTK_FONT_FILE=4,
        vtkTextProperty=_FakeTextProperty,
        vtkImageData=_FakeImageData,
        vtkFreeTypeTools=_FakeFreeTypeTools,
        vtkVector3d=lambda x, y, z: (x, y, z),
    )
    monkeypatch.setitem(sys.modules, "vtk", vtk_mod)


def _make_fake_sinus_result() -> Any:
    seg = NS(air_mask=np.ones((3, 3, 3), dtype=bool), affine=np.eye(4))
    lift = NS(graft_mask=object())
    graft = NS(graft_mask=object())
    return NS(
        segmentation=seg,
        lift=lift,
        lift_graft=graft,
        display_lines=lambda: ["draft_ai / ESTIMATED • Cần bác sĩ xác nhận.", "RBH = UNKNOWN"],
    )


def _make_panel(
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_qtimer: bool = True,
    implant: Any = None,
):
    from ImplantVNLib.logic import sinus_step
    from ImplantVNLib.ui import sinus_panel

    scene, events = _install_fake_env(monkeypatch, with_qtimer=with_qtimer)
    vol = _FakeVolumeNode(scene)
    active = {"flag": True}
    notifications: List[int] = []
    panel = sinus_panel.SinusPanel(lambda: vol, lambda: implant, is_active=lambda: active["flag"])
    panel._on_sinus_change = lambda: notifications.append(1)

    seed_node = _FakePointNode("ImplantVN • Hạt giống xoang", scene, "seed-1", lps=(1.0, 2.0, 3.0))
    site_node = _FakePointNode("ImplantVN • Điểm mào xương", scene, "site-1", lps=(1.0, 2.0, 0.0))
    panel._points["seed"] = seed_node
    panel._points["site"] = site_node
    panel._watch_point(seed_node)
    panel._watch_point(site_node)

    monkeypatch.setattr(sinus_step, "point_node_to_lps", lambda node: None if node is None else getattr(node, "lps", None))
    monkeypatch.setattr(sinus_step, "volume_from_mrml", lambda _v: NS(kind="fake_volume"))
    monkeypatch.setattr(sinus_step, "remove_draft_node", lambda _n: None)
    return sinus_panel, sinus_step, panel, scene, vol, active, notifications, events


# ---------------------------------------------------------------------------
# 1. Async SinusPanel execution, cancellation, stale guards, and sync fallback
# ---------------------------------------------------------------------------


def test_sinus_run_async_nonblocking_progress_and_main_thread_mrml(monkeypatch: pytest.MonkeyPatch) -> None:
    import doctor_qa_e2e

    sinus_panel, sinus_step, panel, _scene, _vol, _active, notifications, events = _make_panel(monkeypatch, with_qtimer=True)
    main_tid = threading.get_ident()
    worker_tids: List[int] = []
    preview_tids: List[int] = []
    gate = threading.Event()
    started = threading.Event()
    fake_res = _make_fake_sinus_result()

    def _slow_run(*_args: Any, **_kwargs: Any) -> Any:
        worker_tids.append(threading.get_ident())
        started.set()
        gate.wait(timeout=5.0)
        return fake_res

    def _preview(res: Any) -> Any:
        preview_tids.append(threading.get_ident())
        assert res is fake_res
        return NS(kind="sinus_preview")

    monkeypatch.setattr(sinus_step, "run_sinus_step", _slow_run)
    monkeypatch.setattr(sinus_step, "create_sinus_preview", _preview)

    try:
        t0 = time.perf_counter()
        panel._run.click()
        sync_ms = (time.perf_counter() - t0) * 1000.0

        assert sync_ms < 100.0
        assert panel.sinus_busy is True
        assert panel._status.text.startswith("Đang tính xoang hàm…")
        assert any(h in panel._status.text for h in doctor_qa_e2e._PROGRESS_HINTS)
        assert panel._run.enabled is False
        assert panel._sinus_cancel_button.visible is True
        assert panel._sinus_cancel_button.enabled is True
        assert panel._sinus_timer.active is True

        # Calling refresh() while busy must preserve disabled Run and progress text.
        panel.refresh()
        assert panel._run.enabled is False
        assert panel._status.text.startswith("Đang tính xoang hàm…")
        assert started.wait(timeout=2.0)

        gate.set()
        got = panel.wait_sinus(timeout_s=5.0)

        assert got is fake_res
        assert panel.result is fake_res
        assert panel.sinus_busy is False
        assert panel._run.enabled is True
        assert panel._sinus_cancel_button.visible is False
        assert panel._sinus_timer.active is False
        assert worker_tids and worker_tids[0] != main_tid
        assert preview_tids == [main_tid]
        assert "processEvents" in events
        assert panel.clinician_sinus_mask() is not None
        assert "Đo từ mào xương tới hạt giống" in panel._status.text
        assert notifications
    finally:
        gate.set()
        panel.dispose()
    assert panel._sinus_executor is None


def test_sinus_run_async_simulate_creates_lift_and_graft_previews(monkeypatch: pytest.MonkeyPatch) -> None:
    implant = NS(platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, 1.0), diameter_mm=4.0, length_mm=10.0)
    _sinus_panel, sinus_step, panel, _scene, _vol, _active, _notifications, _events = _make_panel(
        monkeypatch, with_qtimer=True, implant=implant
    )
    panel._points.pop("site")
    panel._approach.setCurrentIndex(2)
    panel._lift_height.setText("4")
    panel._lift_radius.setText("5")
    panel._membrane.setText("1")
    fake_res = _make_fake_sinus_result()
    created: List[str] = []
    main_tid = threading.get_ident()

    monkeypatch.setattr(sinus_step, "run_sinus_step", lambda *_a, **_kw: fake_res)
    monkeypatch.setattr(sinus_step, "create_sinus_preview", lambda _r: created.append("sinus") or object())
    monkeypatch.setattr(
        sinus_step,
        "create_graft_preview",
        lambda _m, membrane=False: (
            assert_main_thread(main_tid) or created.append("lift" if membrane else "graft") or object()
        ),
    )

    try:
        panel.run(simulate=True)
        got = panel.wait_sinus(timeout_s=5.0)
        assert got is fake_res
        assert created == ["sinus", "lift", "graft"]
    finally:
        panel.dispose()


def assert_main_thread(expected_tid: int) -> bool:
    assert threading.get_ident() == expected_tid
    return False


def test_sinus_cancel_and_stale_guards_discard_background_results(monkeypatch: pytest.MonkeyPatch) -> None:
    implant_box = {"val": NS(platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, 1.0), diameter_mm=4.0, length_mm=10.0)}
    _sinus_panel, sinus_step, panel, _scene, _vol, active, _notifications, _events = _make_panel(
        monkeypatch, with_qtimer=True, implant=implant_box["val"]
    )
    panel._get_implant = lambda: implant_box["val"]
    gate = threading.Event()
    started = threading.Event()
    preview_calls: List[int] = []
    fake_res = _make_fake_sinus_result()

    def _slow(*_a: Any, **_kw: Any) -> Any:
        started.set()
        gate.wait(timeout=5.0)
        return fake_res

    monkeypatch.setattr(sinus_step, "run_sinus_step", _slow)
    monkeypatch.setattr(sinus_step, "create_sinus_preview", lambda _r: preview_calls.append(1) or object())

    try:
        # (a) Explicit cancel discards completion.
        panel.run()
        assert started.wait(timeout=2.0)
        panel.cancel_sinus()
        assert panel.sinus_busy is False
        assert panel._run.enabled is True
        assert "Đã hủy" in panel._status.text
        gate.set()
        time.sleep(0.05)
        panel._poll_sinus()
        assert panel.result is None
        assert preview_calls == []

        # (b) Moving seed while busy invalidates job and discards stale result.
        gate.clear()
        started.clear()
        panel.run()
        assert started.wait(timeout=2.0)
        panel._points["seed"].lps = (9.0, 9.0, 9.0)
        panel._points["seed"].fire(_FakePointNode.PointModifiedEvent)
        gate.set()
        time.sleep(0.05)
        panel._poll_sinus()
        assert panel.result is None
        assert preview_calls == []

        # (c) Leaving Step 3 while busy discards stale result even without observer firing.
        gate.clear()
        started.clear()
        panel.run()
        assert started.wait(timeout=2.0)
        active["flag"] = False
        gate.set()
        panel.wait_sinus(timeout_s=5.0)
        assert panel.result is None
        assert preview_calls == []

        # (d) Live implant pose change without refresh() discards stale background result.
        active["flag"] = True
        panel.refresh()
        gate.clear()
        started.clear()
        panel.run()
        assert started.wait(timeout=2.0)
        implant_box["val"] = NS(platform_lps=(5.0, 0.0, 0.0), axis_lps=(0.0, 0.0, 1.0), diameter_mm=4.0, length_mm=10.0)
        gate.set()
        panel.wait_sinus(timeout_s=5.0)
        assert panel.result is None
        assert preview_calls == []
    finally:
        gate.set()
        panel.dispose()


def test_sinus_bare_instance_wait_and_lift_spec_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    sinus_panel, sinus_step, panel, _scene, _vol, _active, _notifications, _events = _make_panel(
        monkeypatch, with_qtimer=True
    )
    bare = object.__new__(sinus_panel.SinusPanel)
    assert bare.sinus_busy is False
    assert bare.wait_sinus(timeout_s=0.1) is None

    plat = np.array([0.0, 0.0, 0.0], dtype=float)
    axis = np.array([0.0, 0.0, 1.0], dtype=float)
    implant = NS(platform_lps=plat, axis_lps=axis, diameter_mm=4.0, length_mm=10.0)
    panel._get_implant = lambda: implant
    panel._points.pop("site")
    panel._approach.setCurrentIndex(2)
    panel._lift_height.setText("4")
    panel._lift_radius.setText("5")
    panel._membrane.setText("1")
    seen: List[Any] = []
    gate = threading.Event()
    started = threading.Event()

    def _capture(*_a: Any, **kwargs: Any) -> Any:
        started.set()
        gate.wait(timeout=5.0)
        seen.append(kwargs["lift_spec"].spec.site_lps.copy())
        return _make_fake_sinus_result()

    monkeypatch.setattr(sinus_step, "run_sinus_step", _capture)
    monkeypatch.setattr(sinus_step, "create_sinus_preview", lambda _r: object())
    monkeypatch.setattr(sinus_step, "create_graft_preview", lambda _m, membrane=False: object())
    try:
        panel.run(simulate=True)
        assert started.wait(timeout=2.0)
        plat[0] = 42.0
        gate.set()
        panel.wait_sinus(timeout_s=5.0)
        assert seen and float(seen[0][0]) == 0.0
    finally:
        gate.set()
        panel.dispose()


@pytest.mark.parametrize("exc_cls", [ValueError, ZeroDivisionError])
def test_sinus_worker_error_marks_cache_stale_and_recovers_ui(monkeypatch: pytest.MonkeyPatch, exc_cls: Any) -> None:
    from ivn.geom.grid import LabelMap

    _sinus_panel, sinus_step, panel, _scene, vol, _active, _notifications, _events = _make_panel(
        monkeypatch, with_qtimer=True
    )
    panel._accepted_sinus = (LabelMap(np.ones((2, 2, 2), dtype=bool), np.eye(4)), (1.0, 2.0, 3.0), vol)

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise exc_cls("worker_boom")

    monkeypatch.setattr(sinus_step, "run_sinus_step", _boom)
    try:
        panel.run()
        got = panel.wait_sinus(timeout_s=5.0)
        assert got is None
        assert panel.sinus_busy is False
        assert panel._run.enabled is True
        assert "BLOCKED" in panel._status.text
        with pytest.raises(Exception):
            panel.clinician_sinus_mask()
    finally:
        panel.dispose()


def test_sinus_sync_fallback_without_qtimer_and_validation_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    _sinus_panel, sinus_step, panel, _scene, _vol, _active, _notifications, _events = _make_panel(
        monkeypatch, with_qtimer=False
    )
    fake_res = _make_fake_sinus_result()
    monkeypatch.setattr(sinus_step, "run_sinus_step", lambda *_a, **_kw: fake_res)
    monkeypatch.setattr(sinus_step, "create_sinus_preview", lambda _r: NS(kind="sync_preview"))

    panel.run()
    assert panel.sinus_busy is False
    assert panel._sinus_executor is None
    assert panel.result is fake_res
    assert panel.clinician_sinus_mask() is not None

    # Invalid ROI fails closed synchronously without submitting any job.
    panel._roi[0].setText("bad")
    panel.run()
    assert panel.sinus_busy is False
    assert "BLOCKED" in panel._status.text


def test_doctor_qa_wiring_and_progress_indicator_detects_sinus_status() -> None:
    import doctor_qa_e2e

    runner = object.__new__(doctor_qa_e2e._InSlicerDoctorQARunner)
    sinus = NS(_status=_FakeLabel("Đang tính xoang hàm… (đang phân đoạn ROI và đo RBH)"))
    shell = NS(_status_label=_FakeLabel(""), chairside=None, sinus_panel=sinus)
    runner.cw = NS(shell=shell)
    assert runner._has_progress_indicator() is True

    sinus._status.setText("RBH = UNKNOWN (không đủ dữ liệu xác nhận RBH)")
    assert runner._has_progress_indicator() is False

    # Confirm persona_a.{key}.sinus_run passes wait_fn=getattr(sinus, "wait_sinus", None).
    src = _DOCTOR_QA_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_DOCTOR_QA_PATH), feature_version=(3, 9))
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "_run_timed":
            if node.args and "sinus_run" in ast.unparse(node.args[0]):
                wait_kw = {kw.arg: ast.unparse(kw.value) for kw in node.keywords}
                assert wait_kw.get("wait_fn") == "getattr(sinus, 'wait_sinus', None)"
                found = True
    assert found is True


def test_snapshot_implant_preserves_bool_and_copies_arrays() -> None:
    from ImplantVNLib.ui import sinus_panel

    arr = np.array([1.0, 2.0, 3.0], dtype=float)
    snap = sinus_panel._snapshot_implant(NS(platform_lps=arr, axis_lps=(0.0, 0.0, 1.0), diameter_mm=True, length_mm=10.0))
    arr[0] = 99.0
    assert snap is not None
    assert snap.platform_lps[0] == 1.0
    assert snap.diameter_mm is True


# ---------------------------------------------------------------------------
# 2. VTK Vietnamese font configuration and ASCII fallback
# ---------------------------------------------------------------------------


def test_vtk_vietnamese_font_applied_and_ascii_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from ImplantVNLib.logic import sinus_step
    from ImplantVNLib.ui import sinus_panel

    scene, _events = _install_fake_env(monkeypatch, with_qtimer=False)
    fake_font = tmp_path / "FakeViet.ttf"
    fake_font.write_bytes(b"fake-ttf-bytes")
    sinus_panel._FONT_VERIFY_CACHE.clear()

    monkeypatch.setattr(
        sinus_step,
        "create_point_node",
        lambda name: _FakePointNode(name, scene, "pt-1"),
    )

    # (a) Verified font -> VTK_FONT_FILE set, full NFC Vietnamese label retained.
    _install_fake_vtk(monkeypatch, glyph_max_alpha=255.0)
    monkeypatch.setattr(sinus_panel, "_candidate_vietnamese_font_paths", lambda: [fake_font])
    node_vi = sinus_panel.create_sinus_point_node("site")
    tp = node_vi.GetDisplayNode().GetTextProperty()
    assert tp.family == 4
    assert tp.font_file == str(fake_font)
    assert node_vi.GetDisplayNode().modified_count == 1
    assert node_vi.GetName() == "ImplantVN • Điểm mào xương"

    # (b) Font lacking Vietnamese glyphs -> returns False & falls back to ungarbled ASCII Vietnamese.
    sinus_panel._FONT_VERIFY_CACHE.clear()
    _install_fake_vtk(monkeypatch, glyph_max_alpha=0.0)
    node_ascii = sinus_panel.create_sinus_point_node("seed")
    assert node_ascii.GetName() == "ImplantVN - Hat giong xoang"
    assert node_ascii.GetDisplayNode().text_property.font_file is None

    # Rename pre-existing control point labels (including NFD) and reset stale VTK_FONT_FILE on fallback.
    import unicodedata

    node_vi.AddControlPoint((0.0, 0.0, 0.0))
    node_vi.SetNthControlPointLabel(0, unicodedata.normalize("NFD", "ImplantVN • Điểm mào xương-1"))
    assert sinus_panel.ensure_sinus_point_label_and_font(node_vi, "site") is False
    assert node_vi.GetName() == "ImplantVN - Diem mao xuong"
    assert node_vi.GetNthControlPointLabel(0) == "ImplantVN - Diem mao xuong-1"
    assert node_vi.GetDisplayNode().text_property.family == 0
    assert node_vi.GetDisplayNode().text_property.font_file == ""


def test_vtk_font_fallback_when_vtk_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.logic import sinus_step
    from ImplantVNLib.ui import sinus_panel

    scene, _events = _install_fake_env(monkeypatch, with_qtimer=False)
    monkeypatch.setitem(sys.modules, "vtk", None)
    monkeypatch.setattr(sinus_step, "create_point_node", lambda name: _FakePointNode(name, scene, "pt-1"))

    assert sinus_panel.find_vtk_vietnamese_font() is None
    node = sinus_panel.create_sinus_point_node("window_center")
    assert node.GetName() == "ImplantVN - Tam cua so xoang ben"


def test_candidate_font_paths_are_cross_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.ui import sinus_panel

    monkeypatch.setattr(sys, "platform", "darwin")
    mac_paths = [p.as_posix() for p in sinus_panel._candidate_vietnamese_font_paths()]
    assert any("Arial" in p for p in mac_paths)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("WINDIR", str(Path("D:/CustomWin")))
    win_paths = [p.name.lower() for p in sinus_panel._candidate_vietnamese_font_paths()]
    assert {"arial.ttf", "segoeui.ttf", "tahoma.ttf"}.issubset(set(win_paths))
    assert all("CustomWin" in p.as_posix() for p in sinus_panel._candidate_vietnamese_font_paths())

    monkeypatch.setattr(sys, "platform", "linux")
    linux_paths = [p.as_posix() for p in sinus_panel._candidate_vietnamese_font_paths()]
    assert any("DejaVuSans.ttf" in p for p in linux_paths)


def test_session_adapter_restore_sinus_applies_font_and_label(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from ImplantVNLib.logic import sinus_step
    from ImplantVNLib.ui import session_adapter, sinus_panel

    scene, _events = _install_fake_env(monkeypatch, with_qtimer=False)
    _install_fake_vtk(monkeypatch, glyph_max_alpha=255.0)
    fake_font = tmp_path / "FakeVietRestore.ttf"
    fake_font.write_bytes(b"fake-ttf")
    sinus_panel._FONT_VERIFY_CACHE.clear()
    monkeypatch.setattr(sinus_panel, "_candidate_vietnamese_font_paths", lambda: [fake_font])
    monkeypatch.setattr(sinus_step, "create_point_node", lambda name: _FakePointNode(name, scene, "restored-1"))

    panel = NS(_points={}, refresh=lambda: None)
    adapter = object.__new__(session_adapter.ShellSessionAdapter)
    adapter._sinus = panel
    adapter.session = NS(gate=NS(graph=NS(a={"anatomy_sinus": object()})))
    adapter._sinus_inputs = lambda: (("seed", None), ("site", None))

    cad = NS(sinus_points_lps=(("seed", (1.0, 2.0, 3.0)), ("site", (4.0, 5.0, 6.0))))
    adapter._restore_sinus(cad)

    assert set(panel._points.keys()) == {"seed", "site"}
    assert panel._points["seed"].GetName() == "ImplantVN • Hạt giống xoang"
    assert panel._points["site"].GetName() == "ImplantVN • Điểm mào xương"
    assert panel._points["seed"].GetDisplayNode().GetTextProperty().font_file == str(fake_font)
    assert panel._points["site"].GetDisplayNode().GetTextProperty().font_file == str(fake_font)

    # Re-restore onto pre-existing nodes when font lacks Vietnamese glyphs -> ASCII fallback!
    sinus_panel._FONT_VERIFY_CACHE.clear()
    _install_fake_vtk(monkeypatch, glyph_max_alpha=0.0)
    adapter._restore_sinus(cad)
    assert panel._points["seed"].GetName() == "ImplantVN - Hat giong xoang"
    assert panel._points["site"].GetName() == "ImplantVN - Diem mao xuong"
    assert panel._points["seed"].GetNthControlPointLabel(0) == "ImplantVN - Hat giong xoang-1"
    assert panel._points["site"].GetNthControlPointLabel(0) == "ImplantVN - Diem mao xuong-1"


# ---------------------------------------------------------------------------
# 3. Py3.9 AST & bare-except hygiene on all touched files
# ---------------------------------------------------------------------------


def test_py39_ast_and_no_bare_except_on_touched_files() -> None:
    for path in (_SINUS_PANEL_PATH, _SESSION_ADAPTER_PATH, _DOCTOR_QA_PATH, Path(__file__)):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except found in {path}:{node.lineno}"
