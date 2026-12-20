"""Offline unit & AST verification tests for S3-UX-14-DOCTOR-POLISH (LOCK 1..8)."""
from __future__ import annotations

import ast
from concurrent.futures import Future
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_EXT = _ROOT / "slicer" / "ImplantVN"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_EXT) not in sys.path:
    sys.path.insert(0, str(_EXT))

_TOUCHED_FILES: Tuple[str, ...] = (
    "slicer/ImplantVN/ImplantVNLib/ui/scroll_reveal.py",
    "slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py",
    "slicer/ImplantVN/ImplantVNLib/ui/case_qc_dashboard.py",
    "slicer/ImplantVN/ImplantVNLib/ui/prosthetic_panel.py",
    "slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py",
    "slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py",
    "slicer/ImplantVN/ImplantVNLib/ui/drill_protocol_panel.py",
    "slicer/ImplantVN/ImplantVNLib/ui/studio_chrome.py",
    "slicer/ImplantVN/ImplantVNLib/logic/lateral_sinus_window_step.py",
    "scripts/doctor_qa_e2e.py",
    "tests/test_v2_200_wire_lateral_sinus_window_qc.py",
    "tests/test_s3_ux_14_doctor_polish.py",
)


def _load_doctor_qa_e2e() -> Any:
    mod_name = "_test_s3_ux_14_doctor_qa_e2e"
    spec = importlib.util.spec_from_file_location(mod_name, _ROOT / "scripts" / "doctor_qa_e2e.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeLayout:
    def __init__(self) -> None:
        self.activations = 0

    def activate(self) -> None:
        self.activations += 1


class _FakeWidget:
    def __init__(self, *, visible: bool = True, parent: Any = None) -> None:
        self._visible = visible
        self._parent = parent
        self._layout = _FakeLayout()
        self.geom_updates = 0
        self.text = ""
        self.toolTip = ""
        self.stylesheet = ""
        self.repaints = 0
        self.history: List[str] = []

    def isVisible(self) -> bool:  # noqa: N802
        return self._visible

    def parentWidget(self) -> Any:  # noqa: N802
        return self._parent

    def layout(self) -> Any:
        return self._layout

    def updateGeometry(self) -> None:  # noqa: N802
        self.geom_updates += 1

    def setText(self, text: str) -> None:  # noqa: N802
        self.text = str(text)
        self.history.append(self.text)

    def setToolTip(self, tip: str) -> None:  # noqa: N802
        self.toolTip = str(tip)

    def setStyleSheet(self, css: str) -> None:  # noqa: N802
        self.stylesheet = str(css)

    def repaint(self) -> None:
        self.repaints += 1


class _FakeScrollArea:
    def __init__(self, *, two_arg_error: bool = False) -> None:
        self.two_arg_error = two_arg_error
        self.calls: List[Tuple[Any, ...]] = []
        self._content = _FakeWidget()

    def parentWidget(self) -> Any:  # noqa: N802
        return None

    def widget(self) -> Any:
        return self._content

    def ensureWidgetVisible(self, *args: Any) -> None:  # noqa: N802
        if self.two_arg_error and len(args) > 1:
            raise TypeError("only 1 arg supported")
        self.calls.append(args)


# ---------------------------------------------------------------------------
# LOCK 1: scroll_reveal leaf module + panel success-branch hooks
# ---------------------------------------------------------------------------
def test_lock1_scroll_reveal_guards_mock_hidden_and_real_qscrollarea(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import scroll_reveal as sr

    assert sr.reveal_widget_in_scroll(None) is False
    assert sr.reveal_widget_in_scroll(MagicMock()) is False

    # Child whose parentWidget() is a MagicMock stops immediately without looping.
    orphan = _FakeWidget(visible=True, parent=MagicMock())
    assert sr.reveal_widget_in_scroll(orphan) is False

    # Hidden widget and false guard never touch scroll area.
    scroller = _FakeScrollArea()
    hidden = _FakeWidget(visible=False, parent=scroller)
    assert sr.reveal_widget_in_scroll(hidden) is False
    assert scroller.calls == []

    vis = _FakeWidget(visible=True, parent=scroller)
    assert sr.reveal_widget_in_scroll(vis, guard=lambda: False) is False
    assert scroller.calls == []

    # Duck-typed scroller reveals once (no singleShot) and activates layout geometry.
    timers: List[Any] = []
    fake_qt = NS(
        QScrollArea=type("FakeQtScroll", (_FakeScrollArea,), {}),
        QTimer=NS(singleShot=lambda ms, cb: timers.append((ms, cb))),
    )
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    assert sr.reveal_widget_in_scroll(vis, xmargin=0, ymargin=24) is True
    assert scroller.calls == [(vis, 0, 24)]
    assert vis.geom_updates == 1
    assert vis.layout().activations == 1
    assert scroller.widget().geom_updates == 1
    assert scroller.widget().layout().activations == 1
    assert timers == []

    # TypeError fallback uses 1-arg ensureWidgetVisible.
    scroller_1arg = _FakeScrollArea(two_arg_error=True)
    child_1arg = _FakeWidget(visible=True, parent=scroller_1arg)
    assert sr.reveal_widget_in_scroll(child_1arg) is True
    assert scroller_1arg.calls == [(child_1arg,)]

    # Real QScrollArea triggers QTimer.singleShot(0, ...) for deferred reveal pass.
    real_scroll = fake_qt.QScrollArea()
    real_child = _FakeWidget(visible=True, parent=real_scroll)
    active = [True]
    assert sr.reveal_widget_in_scroll(real_child, guard=lambda: active[0]) is True
    assert len(real_scroll.calls) == 1
    assert len(timers) == 1 and timers[0][0] == 0
    timers[0][1]()
    assert len(real_scroll.calls) == 2

    # Deferred reveal respects flipped guard.
    assert sr.reveal_widget_in_scroll(real_child, guard=lambda: active[0]) is True
    active[0] = False
    timers[1][1]()
    assert len(real_scroll.calls) == 3

    # Verify scroll_reveal stays a leaf module without ImplantVNLib imports.
    tree = ast.parse((_ROOT / _TOUCHED_FILES[0]).read_text(encoding="utf-8"), feature_version=(3, 9))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all("ImplantVNLib" not in alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "ImplantVNLib" not in node.module


def test_lock1_panel_hooks_call_scroll_reveal_only_on_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import guide_export_panel as gep
    from ImplantVNLib.ui import multi_implant_panel as mip
    from ImplantVNLib.ui import prosthetic_panel as pp

    calls: List[Tuple[str, Any, Optional[bool]]] = []

    def _rec(panel_name: str):
        def _fn(target: Any, *, guard: Any = None, **_kw: Any) -> bool:
            calls.append((panel_name, target, bool(guard()) if callable(guard) else None))
            return True

        return _fn

    # --- ProstheticPanel ---
    monkeypatch.setattr(pp, "reveal_widget_in_scroll", _rec("pro"))
    pro = object.__new__(pp.ProstheticPanel)
    pro.session = NS(current_step=6, gate=NS(graph=None))
    pro._inputs = ("k",)
    pro._input_key = lambda: ("k",)
    pro._drop_print = lambda: None
    pro._publish_draft = lambda *_a, **_kw: None
    pro._draft_nodes = {}
    pro._show = lambda *_a, **_kw: None
    pro._set_draft_label_text = lambda lbl, txt, **_kw: lbl.setText(txt)
    pro.print_label = _FakeWidget()
    pro.ci_ratio_label = _FakeWidget()
    pro.collision_label = _FakeWidget()
    pro.custom_abutment_qc_label = _FakeWidget()
    pro._print_timer = NS(stop=lambda: None)
    pro._tibase_timer = NS(stop=lambda: None)
    pro.tibase_btn = NS(enabled=True)

    # _finish_print success -> reveals print_label (guard True on step 6)
    fut_ok: Future = Future()
    fut_ok.set_result(
        NS(
            vertices_lps=np.zeros((3, 3)),
            faces=np.array([[0, 1, 2]]),
            readiness_qc=NS(overall_status="PASS", failed_checks=()),
            readiness_preset_source="bsr_observed",
            requires_doctor_confirmation=True,
            topology=NS(euler_characteristic=2, n_components=1, surface_area=10.0, signed_volume=5.0),
            self_intersections=0,
            wall_mm=1.5,
            min_wall_mm=1.5,
            drain_radius_mm=1.0,
            removed_scan_faces=0,
        )
    )
    pro._print_future = fut_ok
    pro._finish_print()
    assert calls[-1] == ("pro", pro.print_label, True)

    # _finish_print error -> does NOT reveal
    calls.clear()
    fut_err: Future = Future()
    fut_err.set_exception(RuntimeError("boom"))
    pro._print_future = fut_err
    pro._finish_print()
    assert calls == []

    # _publish_collision async vs sync
    pro._collision_gen = 1
    pro._collision_job_key = lambda: ("ck",)
    job = {"gen": 1, "live_rg": None, "job_key": ("ck",), "shape_text": "S"}
    payload = {
        "result": NS(
            crown_vertices=np.zeros((3, 3)),
            crown_faces=np.array([[0, 1, 2]]),
            qc_reports={"collision": {"modes": [1], "translation_mm": 0.1, "shrink_fraction": 0.01}},
            mesial_contact=NS(min_signed_distance_mm=0.05),
            distal_contact=NS(min_signed_distance_mm=0.05),
            occlusal_contact=NS(min_signed_distance_mm=0.1),
        ),
        "ci_bundle": None,
        "ci_error": "QC_UNAVAILABLE",
    }
    pro._publish_collision(job, payload, is_async=False)
    assert calls == []
    pro._publish_collision(job, payload, is_async=True)
    assert calls[-1] == ("pro", pro.ci_ratio_label, True)

    # _poll_tibase success vs exception
    calls.clear()
    pro._tibase_gen = 1
    pro.presenter = NS()
    pro._tibase_job_key = lambda: ("tk",)
    pro._restore_tibase_busy_label = lambda: None
    pro._publish_tibase = lambda *_a, **_kw: None
    pro._shell_refresh = None
    tf_err: Future = Future()
    tf_err.set_exception(ValueError("bad"))
    pro._tibase_future = tf_err
    pro._tibase_job = {"gen": 1, "presenter": pro.presenter, "live_rg": None, "job_key": ("tk",)}
    pro._poll_tibase()
    assert calls == []

    tf_ok: Future = Future()
    tf_ok.set_result({"ok": True})
    pro._tibase_future = tf_ok
    pro._tibase_job = {"gen": 1, "presenter": pro.presenter, "live_rg": None, "job_key": ("tk",)}
    pro._poll_tibase()
    assert calls[-1] == ("pro", pro.custom_abutment_qc_label, True)

    # --- MultiImplantPanel ---
    calls.clear()
    monkeypatch.setattr(mip, "reveal_widget_in_scroll", _rec("multi"))
    mp = object.__new__(mip.MultiImplantPanel)
    mp._disposed = False
    mp.active = lambda: True
    mp._stop_timer_if_idle = lambda: None
    mp._clear_busy_label_only = lambda *_a, **_kw: None
    mp._restore_allonx_busy_label = lambda: None
    mp._restore_papilla_busy_label = lambda: None
    mp._apply_allonx_to_report = lambda: None
    mp._apply_papilla_to_report_and_preview = lambda: None
    mp._set_papilla_assumptions = lambda _t: None
    mp._set_report_text = lambda _t: None
    mp._sync = lambda: None
    mp.allonx_label = _FakeWidget()
    mp.papilla_label = _FakeWidget()
    mp.status = _FakeWidget()
    mp.step = NS(result=None, collect=lambda: None)
    mp.kit = NS(currentData="simulation")
    mp.catalog = None
    mp.timer = NS(stop=lambda: None)

    # _publish_allonx error & empty -> no reveal; success -> reveal
    mp._allonx_generation = 2
    mp._allonx_submitted_gen = 2
    af_err: Future = Future()
    af_err.set_exception(RuntimeError("fail"))
    mp._allonx_future = af_err
    mp._publish_allonx()
    assert calls == []

    mp._allonx_submitted_gen = 2
    af_empty: Future = Future()
    af_empty.set_result({})
    mp._allonx_future = af_empty
    mp._publish_allonx()
    assert calls == []

    mp._allonx_submitted_gen = 2
    af_ok: Future = Future()
    af_ok.set_result({"mua_drawpath": None})
    mp._allonx_future = af_ok
    monkeypatch.setattr(mip, "_sanitize_allonx_diag", lambda _k, _v: None)
    mp._publish_allonx()
    assert calls[-1] == ("multi", mp.allonx_label, True)

    # _publish_papilla exception -> no reveal; success -> reveal
    calls.clear()
    pf_err: Future = Future()
    pf_err.set_exception(RuntimeError("boom"))
    mp._papilla_future = pf_err
    mp._publish_papilla()
    assert calls == []

    monkeypatch.setattr(mip.papilla_step, "attach_papilla_platform_qc_diagnostics", lambda b, **_kw: b)
    monkeypatch.setattr(mip.papilla_step, "format_papilla_platform_qc_status", lambda _b, **_kw: "PASS · ok")
    pf_ok: Future = Future()
    pf_ok.set_result({"ok": True})
    mp._papilla_future = pf_ok
    mp._publish_papilla()
    assert calls[-1] == ("multi", mp.papilla_label, True)

    # _publish success -> reveal status; None result -> no reveal
    calls.clear()
    mp._publish()
    assert calls == []
    monkeypatch.setattr(mip.multi, "describe", lambda _r: "ok")
    mp.step = NS(collect=lambda: NS(bridge=None, bridge_qc=None, bridge_qc_error=None, blocked=False))
    mp._publish()
    assert calls[-1] == ("multi", mp.status, True)

    # AST guard: multi_implant_panel never calls reveal_widget_in_scroll inside finally
    mp_tree = ast.parse((_ROOT / _TOUCHED_FILES[4]).read_text(encoding="utf-8"), feature_version=(3, 9))
    for node in ast.walk(mp_tree):
        if isinstance(node, ast.Try):
            for fstmt in node.finalbody:
                for sub in ast.walk(fstmt):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                        assert sub.func.id != "reveal_widget_in_scroll"

    # --- GuideExportPanel ---
    calls.clear()
    monkeypatch.setattr(gep, "reveal_widget_in_scroll", _rec("guide"))
    panel = object.__new__(gep.GuideExportPanel)
    panel._disposed = False
    panel._insertion_timer = NS(stop=lambda: None)
    panel._clear_insertion_busy_status = lambda: None
    panel._revision = 1
    panel._export_key = lambda: ("gk", 1)
    panel._sync_undercut_heatmap = lambda: None
    panel._input_changed = lambda: None
    panel._clear_undercut_heatmap = lambda: None
    panel._reset = lambda: None
    panel.insertion_status = _FakeWidget()
    panel.sleeve_fit_qc_status = _FakeWidget()
    panel.status = _FakeWidget()

    # Stale insertion job -> no reveal
    ins_stale: Future = Future()
    ins_stale.set_result(None)
    panel._insertion_job = (ins_stale, 999, ("gk", 1))
    panel._finish_insertion()
    assert calls == []

    # Valid undercut BLOCKED insertion -> reveals insertion_status
    ins_blk: Future = Future()
    ins_blk.set_result(
        NS(
            check=NS(passed=False, fraction=0.2, undercut_area_mm2=20.0, region_area_mm2=100.0, max_fraction=0.05, direction=(0.0, 0.0, -1.0)),
            sleeve_diagnostic=None,
            undercut_scalars=None,
        )
    )
    panel._insertion_job = (ins_blk, 1, ("gk", 1))
    panel._finish_insertion()
    assert calls[-1] == ("guide", panel.insertion_status, True)
    assert "Vùng lẹm cần block-out" in panel.insertion_status.text

    # _finish_preview stale vs success
    calls.clear()
    panel.refresh = lambda: None
    panel.on_change = None
    panel._preview_timer = NS(stop=lambda: None)
    panel._bump_preview_stage_gen = lambda: None
    panel._preview_stage_shown = ""
    panel._preview_inputs = ("old",)
    panel._preview_key = lambda: ("new",)
    panel.session = NS(layers=NS(mode="clinician"))
    panel._clear_preview = lambda: None
    prev_stale: Future = Future()
    prev_stale.set_result(None)
    panel._preview_future = prev_stale
    panel._finish_preview()
    assert calls == []

    panel._preview_inputs = ("same",)
    panel._preview_key = lambda: ("same",)
    prev_ok: Future = Future()
    prev_ok.set_result(
        NS(guide=NS(body=NS(vertices=np.zeros((3, 3)), faces=np.array([[0, 1, 2]]))), metadata=None)
    )
    panel._preview_future = prev_ok
    panel._processing_flags = lambda: ()
    panel._hide_step6_drafts_for_preview = lambda: None
    panel._apply_sleeve_fit_qc_outcome = lambda *_a, **_kw: None
    panel._clear_print_support_qc = lambda **_kw: None
    panel._apply_extended_qc_outcomes = lambda *_a, **_kw: None
    panel._unpack_extended_worker_results = lambda r: (r, None, None, {})
    import ImplantVNLib.logic.prosthetic_step as pstep

    monkeypatch.setattr(
        pstep,
        "publish_mesh",
        lambda *_a, **_kw: NS(SetAttribute=lambda *_x: None, SetSaveWithScene=lambda *_x: None),
    )
    monkeypatch.setattr(gep, "approval_required", lambda _s: False)
    monkeypatch.setattr(gep, "is_clinic_case", lambda _s: False)
    panel._finish_preview()
    assert calls[-1] == ("guide", panel.sleeve_fit_qc_status, True)

    # _on_check_sleeve_offset calls reveal_widget_in_scroll AFTER busy_cb(False, None) on BLOCKED too
    seq_events: List[str] = []
    monkeypatch.setattr(
        gep,
        "reveal_widget_in_scroll",
        lambda target, **_kw: (seq_events.append(f"reveal:{target is panel.sleeve_check_status}"), True)[1],
    )
    panel._insertion_job = None
    panel._preview_future = None
    panel._clinician_allowed = lambda: True
    panel._registered_mesh = lambda: (np.zeros((3, 3)), np.array([[0, 1, 2]]))
    panel._implant_plan = lambda: NS()
    panel._manual_offset_override = lambda: None
    panel.last_insertion = None
    panel.sleeve_check_status = _FakeWidget()
    panel.on_busy_changed = lambda active, _msg: seq_events.append(f"busy:{active}")
    monkeypatch.setattr(gep, "inspect_pose_sleeve_offset", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("blk")))
    assert panel._on_check_sleeve_offset() is None
    assert seq_events == ["busy:True", "busy:False", "reveal:True"]


# ---------------------------------------------------------------------------
# LOCK 2: Scroll horizontal margin == 0 & E2E scroll target
# ---------------------------------------------------------------------------
def test_lock2_scroll_horizontal_margins_zero_and_e2e_scroll_target() -> None:
    chair_src = (_ROOT / "slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py").read_text(encoding="utf-8")
    dash_src = (_ROOT / "slicer/ImplantVN/ImplantVNLib/ui/case_qc_dashboard.py").read_text(encoding="utf-8")
    assert "inner.setContentsMargins(0, 8, 0, 18)" in chair_src
    assert "cards_layout.setContentsMargins(0, 4, 0, 10)" in dash_src

    e2e_src = (_ROOT / "scripts/doctor_qa_e2e.py").read_text(encoding="utf-8")
    assert 'getattr(pro, "print_label", None) if not self.args.fast else None' in e2e_src


# ---------------------------------------------------------------------------
# LOCK 3: Caldwell-Luc single source string (0 '/')
# ---------------------------------------------------------------------------
def test_lock3_lateral_sinus_missing_floor_hint_has_no_slash() -> None:
    from ImplantVNLib.logic import lateral_sinus_window_step as lsw

    msg = lsw._STATIC_ERROR_STATUS_MAP["MISSING_CERTIFIED_FLOOR"]
    assert "chưa có sàn xoang đã chứng nhận" in msg
    assert (
        "(chọn đường tiếp cận 'Cửa sổ bên' rồi bấm 'Đo lại RBH và xem vòm nâng' ở mục Mô phỏng nâng màng xoang)"
        in msg
    )
    assert "draft_ai" in msg
    assert "/" not in msg


# ---------------------------------------------------------------------------
# LOCK 4: StudioChrome.set_layout Conventional 3D camera reframe
# ---------------------------------------------------------------------------
def test_lock4_studio_chrome_conventional_reframe_analytic_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import studio_chrome as sc

    class _FakeCam:
        def __init__(self) -> None:
            self.focal: Any = None
            self.pos: Any = None
            self.view_up: Any = None
            self.par_scale: Any = None

        def GetViewAngle(self) -> float:  # noqa: N802
            return 30.0

        def GetParallelProjection(self) -> int:  # noqa: N802
            return 0

        def SetParallelScale(self, s: float) -> None:  # noqa: N802
            self.par_scale = float(s)

        def SetFocalPoint(self, x: float, y: float, z: float) -> None:  # noqa: N802
            self.focal = (float(x), float(y), float(z))

        def SetPosition(self, x: float, y: float, z: float) -> None:  # noqa: N802
            self.pos = (float(x), float(y), float(z))

        def SetViewUp(self, x: float, y: float, z: float) -> None:  # noqa: N802
            self.view_up = (float(x), float(y), float(z))

    class _FakeRen:
        def __init__(self, cam: _FakeCam, size: Tuple[int, int] = (900, 600)) -> None:
            self.cam = cam
            self.size = size
            self.clip_resets = 0

        def GetActiveCamera(self) -> _FakeCam:  # noqa: N802
            return self.cam

        def GetSize(self) -> Tuple[int, int]:  # noqa: N802
            return self.size

        def ResetCameraClippingRange(self) -> None:  # noqa: N802
            self.clip_resets += 1

    class _FakeNode:
        def __init__(self, bounds: List[float], vis: int = 1) -> None:
            self._bounds = list(bounds)
            self._vis = vis

        def GetDisplayVisibility(self) -> int:  # noqa: N802
            return self._vis

        def GetRASBounds(self, out: List[float]) -> None:  # noqa: N802
            for i in range(6):
                out[i] = self._bounds[i]

    cam = _FakeCam()
    ren = _FakeRen(cam, size=(900, 600))
    renders = [0]
    view = NS(
        renderWindow=lambda: NS(GetRenderers=lambda: NS(GetFirstRenderer=lambda: ren)),
        forceRender=lambda: renders.__setitem__(0, renders[0] + 1),
    )
    timers: List[Any] = []
    monkeypatch.setattr(sc, "qt", NS(QTimer=NS(singleShot=lambda ms, cb: timers.append((ms, cb)))))
    monkeypatch.setattr(sc, "apply_slicer_layout", lambda _lm, _key, _sl: True)

    preview_node = _FakeNode([-10.0, 10.0, -5.0, 15.0, 0.0, 10.0], vis=1)
    hidden_hm = _FakeNode([-200.0, 200.0, -200.0, 200.0, -200.0, 200.0], vis=0)
    # LPS pose: (5, -10, 2) -> RAS: (-5, 10, 2); apex LPS: (5, -10, -8) -> RAS: (-5, 10, -8)
    pose = NS(platform_lps=(5.0, -10.0, 2.0), apex_lps=(5.0, -10.0, -8.0))
    chrome = object.__new__(sc.StudioChrome)
    chrome._disposed = False
    chrome.active_layout_key = "FourUp"
    chrome.slicer = NS()
    chrome.sync = lambda: None
    chrome.layout_manager = NS(threeDWidget=lambda _i: NS(threeDView=lambda: view))
    chrome.shell = NS(
        guide_export_panel=NS(preview_node=preview_node, undercut_heatmap_node=hidden_hm),
        session=NS(current_real_pose=lambda: pose),
    )

    # applied=False -> no timer scheduled
    monkeypatch.setattr(sc, "apply_slicer_layout", lambda _lm, _key, _sl: False)
    assert chrome.set_layout("Conventional") is False
    assert timers == []

    # Hidden preview node -> no timer scheduled
    monkeypatch.setattr(sc, "apply_slicer_layout", lambda _lm, _key, _sl: True)
    preview_node._vis = 0
    assert chrome.set_layout("Conventional") is True
    assert timers == []

    # Same layout -> no timer scheduled
    preview_node._vis = 1
    assert chrome.set_layout("Conventional") is True
    assert timers == []

    # Real transition FourUp -> Conventional with visible preview -> deferred singleShot(0)
    chrome.active_layout_key = "FourUp"
    assert chrome.set_layout("Conventional") is True
    assert len(timers) == 1 and timers[0][0] == 0
    assert cam.focal is None  # strictly deferred

    # Fire timer: verify merged bounds exclude hidden heatmap and include expanded RAS pose box
    # Pose RAS box: x in [-21, 11], y in [-6, 26], z in [-20, 14]; preview in [-10,10],[-5,15],[0,10]
    # Merged: x in [-21, 11] (c=-5, d=32), y in [-6, 26] (c=10, d=32), z in [-20, 14] (c=-3, d=34)
    timers[0][1]()
    assert cam.focal == pytest.approx((-5.0, 10.0, -3.0))
    assert cam.view_up == (0.0, 0.0, 1.0)
    assert ren.clip_resets == 1
    assert renders[0] == 1
    dist = math.dist(cam.pos, cam.focal)
    assert dist > 60.0 and math.isfinite(dist)

    # Disposed guard inside deferred callback skips reframe
    chrome.active_layout_key = "FourUp"
    assert chrome.set_layout("Conventional") is True
    assert len(timers) == 2
    chrome._disposed = True
    timers[1][1]()
    assert renders[0] == 1

    # Silent fallback if layout_manager lacks threeDWidget
    chrome._disposed = False
    chrome.layout_manager = NS()
    assert chrome._reframe_3d_for_guide_preview() is False

    # Confirm trimmed bans are absent in new reframe code
    sc_src = (_ROOT / "slicer/ImplantVN/ImplantVNLib/ui/studio_chrome.py").read_text(encoding="utf-8")
    reframe_slice = sc_src.split("def _reframe_3d_for_guide_preview", 1)[1].split("def set_advanced_mode", 1)[0]
    for forbidden in ("resetFocalPoint", "setFocalPoint", "processEvents", "np.subtract", "SetBoxVisible"):
        assert forbidden not in reframe_slice


# ---------------------------------------------------------------------------
# LOCK 5: _on_check_sleeve_offset cursor/epoch + E2E _has_progress_indicator
# ---------------------------------------------------------------------------
def test_lock5_sleeve_offset_busy_cursor_epoch_and_e2e_hints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import guide_export_panel as gep

    cursor_events: List[str] = []
    fake_qt = NS(
        Qt=NS(WaitCursor="WAIT"),
        QApplication=NS(
            setOverrideCursor=lambda c: cursor_events.append(f"set:{c}"),
            restoreOverrideCursor=lambda: cursor_events.append("restore"),
        ),
    )
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    panel = object.__new__(gep.GuideExportPanel)
    panel._disposed = False
    panel._insertion_job = None
    panel._preview_future = None
    panel._clinician_allowed = lambda: True
    panel.refresh = lambda: None
    panel._registered_mesh = lambda: (np.zeros((3, 3)), np.array([[0, 1, 2]]))
    panel._implant_plan = lambda: NS()
    panel._manual_offset_override = lambda: None
    panel.last_insertion = None
    panel.on_busy_changed = None
    panel._sync_busy_indicator_epoch = 0
    panel.sleeve_check_status = _FakeWidget()
    monkeypatch.setattr(gep, "inspect_pose_sleeve_offset", lambda *_a, **_kw: NS(clearance_status="PASS"))
    monkeypatch.setattr(gep, "format_sleeve_diagnostic", lambda _d: "PASS · ok")

    assert panel._on_check_sleeve_offset() is not None
    assert cursor_events == ["set:WAIT", "restore"]
    assert panel._sync_busy_indicator_epoch == 1

    # Always restores override cursor on exception too
    cursor_events.clear()
    monkeypatch.setattr(gep, "inspect_pose_sleeve_offset", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("err")))
    assert panel._on_check_sleeve_offset() is None
    assert cursor_events == ["set:WAIT", "restore"]
    assert panel._sync_busy_indicator_epoch == 2

    # When NO indicator succeeds (repaint fails, busy_cb None, setOverrideCursor fails), epoch stays unchanged
    def _bad_repaint() -> None:
        raise RuntimeError("no paint")

    def _bad_cursor(_c: Any) -> None:
        raise RuntimeError("no cursor")

    panel.sleeve_check_status.repaint = _bad_repaint
    fake_qt.QApplication.setOverrideCursor = _bad_cursor
    panel._sync_busy_indicator_epoch = 5
    panel._on_check_sleeve_offset()
    assert panel._sync_busy_indicator_epoch == 5

    # E2E: "Đang kiểm tra" NOT in _PROGRESS_HINTS; epoch bump marks progress_indicator_visible=True
    e2e = _load_doctor_qa_e2e()
    assert "Đang kiểm tra" not in e2e._PROGRESS_HINTS
    recorded: List[Dict[str, Any]] = []
    runner = object.__new__(e2e._InSlicerDoctorQARunner)
    runner.cw = NS(
        shell=NS(
            guide_export_panel=NS(sleeve_check_status=_FakeWidget(), _sync_busy_indicator_epoch=0),
            _last_max_main_thread_tick_ms=0.0,
        )
    )
    runner._active_persona = "persona_a"
    runner._active_case = "real_lower"
    runner._scan_error_log_delta = lambda: None
    runner.freeze = NS(record=lambda **kw: recorded.append(kw))

    # Label text alone does NOT match _PROGRESS_HINTS
    runner.cw.shell.guide_export_panel.sleeve_check_status.setText("Đang kiểm tra sleeve offset…")
    assert runner._has_progress_indicator() is False

    # But advancing _sync_busy_indicator_epoch sets progress_indicator_visible=True
    def _bump_epoch() -> None:
        runner.cw.shell.guide_export_panel._sync_busy_indicator_epoch += 1

    runner._run_timed("persona_a.real_lower.sleeve_check", _bump_epoch)
    assert recorded[-1]["progress_indicator_visible"] is True


# ---------------------------------------------------------------------------
# LOCK 6: Shared DRILL_ROLE_LABELS_VI (all 9 catalog roles) + tooltip
# ---------------------------------------------------------------------------
def test_lock6_shared_drill_role_labels_all_9_and_tooltip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ivn.catalog import _ALLOWED_DRILL_ROLES
    from ImplantVNLib.ui import drill_protocol_panel as dpp
    from ImplantVNLib.ui import guide_export_panel as gep

    assert set(dpp.DRILL_ROLE_LABELS_VI.keys()) == set(_ALLOWED_DRILL_ROLES)
    assert len(dpp.DRILL_ROLE_LABELS_VI) == 9
    assert dpp.DRILL_ROLE_LABELS_VI["initial"] == "Mồi"

    class _Item:
        def __init__(self, text: str) -> None:
            self.text = text
            self.tooltip = ""

        def setToolTip(self, tip: str) -> None:  # noqa: N802
            self.tooltip = tip

    class _Table:
        def __init__(self) -> None:
            self.cells: Dict[Tuple[int, int], _Item] = {}
            self.headers: List[str] = []

        def setColumnCount(self, _n: int) -> None:  # noqa: N802
            pass

        def setHorizontalHeaderLabels(self, labels: List[str]) -> None:  # noqa: N802
            self.headers = list(labels)

        def setHorizontalHeaderItem(self, _c: int, _item: Any) -> None:  # noqa: N802
            pass

        def setRowCount(self, _n: int) -> None:  # noqa: N802
            pass

        def setItem(self, r: int, c: int, item: _Item) -> None:  # noqa: N802
            self.cells[(r, c)] = item

        def setCurrentCell(self, _r: int, _c: int) -> None:  # noqa: N802
            pass

    monkeypatch.setitem(sys.modules, "qt", NS(QTableWidgetItem=_Item))
    roles_plus_unknown = sorted(_ALLOWED_DRILL_ROLES) + ["custom_unknown_role"]
    # Intentionally put "Loại" at index 3 (NOT index 2) to prove header-name lookup!
    fake_table_data = {
        "title": "T",
        "source": "S",
        "headers": ["Bước", "Ø (mm)", "Mã mũi", "Loại"],
        "rows": [[str(i + 1), "2.0", f"D{i}", r] for i, r in enumerate(roles_plus_unknown)],
    }

    # Test DrillProtocolPanel.refresh
    dp = object.__new__(dpp.DrillProtocolPanel)
    dp.table = _Table()
    dp.status = _FakeWidget()
    dp.widget = None
    dp._clear_all = lambda *_a, **_kw: None
    monkeypatch.setattr(dpp, "build_drilling_sequence", lambda *_a, **_kw: NS())
    monkeypatch.setattr(dpp, "build_drill_protocol_table", lambda _s: fake_table_data)
    monkeypatch.setattr(dpp, "evaluate_drilling_sequence_with_preset", lambda *_a, **_kw: (None, None, None))
    monkeypatch.setattr(dpp, "format_drill_sequence_qc_status", lambda *_a, **_kw: "QC trình tự khoan: UNKNOWN")
    dp.refresh(None, None, None, None, opening_direction_lps=(0.0, 0.0, 1.0))

    for idx, role in enumerate(roles_plus_unknown):
        item = dp.table.cells[(idx, 3)]
        if role in dpp.DRILL_ROLE_LABELS_VI:
            assert item.text == dpp.DRILL_ROLE_LABELS_VI[role]
            assert item.tooltip == role
        else:
            assert item.text == role
            assert item.tooltip == ""

    # Test GuideExportPanel._render_vendor_drill_readonly
    import ivn.report_data as rdata
    import ImplantVNLib.logic.drill_sequence_qc_step as dqc

    monkeypatch.setattr(rdata, "build_drill_protocol_table", lambda _s: fake_table_data)
    monkeypatch.setattr(dqc, "evaluate_drilling_sequence_with_preset", lambda *_a, **_kw: (None, None, None))
    monkeypatch.setattr(dqc, "format_drill_sequence_qc_status", lambda *_a, **_kw: "QC trình tự khoan: UNKNOWN")
    vp = NS(table=_Table(), status=_FakeWidget(), clear=lambda: None)
    gep.GuideExportPanel._render_vendor_drill_readonly(vp, NS())
    for idx, role in enumerate(roles_plus_unknown):
        item = vp.table.cells[(idx, 3)]
        if role in dpp.DRILL_ROLE_LABELS_VI:
            assert item.text == dpp.DRILL_ROLE_LABELS_VI[role]
            assert item.tooltip == role
        else:
            assert item.text == role
            assert item.tooltip == ""


# ---------------------------------------------------------------------------
# LOCK 7: Custom-Rim E2E helper (mocked PASS, undercut BLOCKED, out-of-crop, clear)
# ---------------------------------------------------------------------------
def _make_annular_ios_mesh() -> Tuple[np.ndarray, np.ndarray]:
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    # 8 flat occlusal triangles centered at r=6.5 mm around (0, 0, 0), normals +Z
    for i in range(8):
        a = (2.0 * math.pi * i) / 8.0
        cx, cy = 6.5 * math.cos(a), 6.5 * math.sin(a)
        base = len(verts)
        verts.extend([[cx - 0.3, cy - 0.3, 0.0], [cx + 0.3, cy - 0.3, 0.0], [cx, cy + 0.4, 0.0]])
        faces.append([base, base + 1, base + 2])
    # Distractors: too close (r=2), too far (r=11), and vertical wall (normal perpendicular to Z)
    base = len(verts)
    verts.extend([[2.0, 0.0, 0.0], [2.4, 0.0, 0.0], [2.2, 0.4, 0.0]])
    faces.append([base, base + 1, base + 2])
    base = len(verts)
    verts.extend([[11.0, 0.0, 0.0], [11.4, 0.0, 0.0], [11.2, 0.4, 0.0]])
    faces.append([base, base + 1, base + 2])
    base = len(verts)
    verts.extend([[6.5, 0.0, 0.0], [6.5, 0.5, 0.0], [6.5, 0.0, 1.0]])
    faces.append([base, base + 1, base + 2])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_lock7_custom_rim_e2e_mocked_pass_blocked_out_of_crop_and_clear() -> None:
    from ivn.frames import lps_to_ras_points
    from ImplantVNLib.ui import guide_export_panel as gep

    e2e = _load_doctor_qa_e2e()
    verts, faces = _make_annular_ios_mesh()
    pose = NS(platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, -1.0))
    pts = e2e._select_custom_rim_centroids_lps(verts, faces, pose)
    assert len(pts) >= 4
    angles = [math.atan2(p[1], p[0]) for p in pts]
    assert angles == sorted(angles)
    assert all(5.0 <= math.hypot(p[0], p[1]) <= 8.0 for p in pts)

    # Confirm Nit #5: clinical substring survives _format_step7_blocked_status wrapping
    wrapped_undercut = gep._format_step7_blocked_status(
        "ESTIMATED · Vùng lẹm cần block-out 12.000% (12.00/100.00 mm²), giới hạn 5.000%."
    )
    assert "Vùng lẹm cần block-out" in wrapped_undercut

    def _run_case(insertion_text: str, *, clear_removes_node: bool = True, clear_leaves_pts: int = 0) -> Tuple[Any, List[str]]:
        events: List[str] = []
        state: Dict[str, Any] = {"present": True, "rim_node": None}

        class _FakeRimNode:
            def __init__(self) -> None:
                self.points: List[Tuple[float, float, float]] = []

            def AddControlPointWorld(self, pt: Any) -> int:  # noqa: N802
                events.append("add_pt")
                if hasattr(pt, "GetX"):
                    self.points.append((float(pt.GetX()), float(pt.GetY()), float(pt.GetZ())))
                else:
                    self.points.append((float(pt[0]), float(pt[1]), float(pt[2])))
                return len(self.points) - 1

            def GetNumberOfControlPoints(self) -> int:  # noqa: N802
                return len(self.points)

        def _draw() -> None:
            events.append("draw")
            state["rim_node"] = _FakeRimNode()

        def _clear() -> None:
            events.append("clear")
            if clear_removes_node:
                state["present"] = False
            elif state["rim_node"] is not None:
                state["rim_node"].points = state["rim_node"].points[:clear_leaves_pts]
            state["rim_node"] = None

        guide = NS(
            _registered_mesh=lambda: (verts, faces),
            draw_rim_button=NS(click=_draw),
            clear_rim_button=NS(click=_clear),
            _place=NS(setPlaceModeEnabled=lambda flag: events.append(f"place:{flag}")),
            rim=NS(currentNode=lambda: state["rim_node"]),
            _insertion_job=None,
            insertion_status=_FakeWidget(),
            insertion_button=NS(click=lambda: (events.append("insert"), guide.insertion_status.setText(insertion_text))),
        )
        runner = object.__new__(e2e._InSlicerDoctorQARunner)
        runner.args = NS(step_timeout=10, fast=False)
        runner.slicer = NS(mrmlScene=NS(IsNodePresent=lambda _n: state["present"]))
        runner.qc_panels = {}
        runner.auditor = NS(sanitize_text=lambda s: str(s))
        runner._active_persona = "persona_a"
        runner._active_case = "real_lower"
        runner._run_timed = lambda _id, fn, wait_fn=None: (fn(), wait_fn() if wait_fn else None)[0]
        runner._scan_error_log_delta = lambda: None
        old_pump = e2e._pump
        old_wait = e2e._wait_until
        e2e._pump = lambda *_a, **_kw: None
        e2e._wait_until = lambda _sl, pred, *_a, **_kw: pred()
        try:
            res = runner._run_custom_rim_e2e(guide, pose, "real_lower")
            return res, events
        finally:
            e2e._pump = old_pump
            e2e._wait_until = old_wait

    # PASS case
    ok, ev = _run_case("ESTIMATED · Vùng lẹm cần block-out 1.000% · Cần bác sĩ xác nhận.")
    assert ok is True
    assert ev[0] == "draw"
    assert ev[1] == "place:False"
    assert ev.index("place:False") < ev.index("add_pt")
    assert ev[-1] == "clear"
    # Verify LPS->RAS conversion matches ivn.frames
    assert len(lps_to_ras_points(pts)) == len(pts)

    # Undercut BLOCKED case (PASS per LOCK 7 + Nit #5)
    ok_blk, _ev_blk = _run_case(wrapped_undercut)
    assert ok_blk is True

    # Out-of-crop BLOCKED -> FAIL
    with pytest.raises(AssertionError, match="out of IOS crop"):
        _run_case("BLOCKED · đường viền vượt ra ngoài vùng lưới IOS")

    # Unrelated BLOCKED -> FAIL
    with pytest.raises(AssertionError, match="unexpected BLOCKED"):
        _run_case("BLOCKED · ESTIMATED · lỗi khác không mong muốn")

    # Clear failure (remaining points) -> FAIL
    with pytest.raises(AssertionError, match="clear_rim_button"):
        _run_case("ESTIMATED · ok", clear_removes_node=False, clear_leaves_pts=2)


# ---------------------------------------------------------------------------
# LOCK 8: Forbidden guide_export_panel functions untouched vs main
# ---------------------------------------------------------------------------
def test_lock8_forbidden_guide_export_panel_zones_untouched() -> None:
    proc = subprocess.run(
        ["git", "show", "main:slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py"],
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**dict(__import__("os").environ), "GIT_CONFIG_GLOBAL": "/dev/null"},
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip("git main baseline unavailable")
    base_tree = ast.parse(proc.stdout, feature_version=(3, 9))
    cur_tree = ast.parse(
        (_ROOT / "slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py").read_text(encoding="utf-8"),
        feature_version=(3, 9),
    )
    forbidden_funcs = (
        "_is_owned_rim_node",
        "_custom_rim_ready",
        "_insertion_mode_allowed",
        "_draw_rim",
        "_clear_rim",
        "clear_scene",
    )

    def _func_dumps(tree: ast.AST) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in forbidden_funcs:
                out[node.name] = ast.dump(node)
        return out

    base_funcs = _func_dumps(base_tree)
    cur_funcs = _func_dumps(cur_tree)
    for fn in forbidden_funcs:
        assert fn in base_funcs and fn in cur_funcs
        assert cur_funcs[fn] == base_funcs[fn], f"LOCK 8 violation: {fn} was modified"

    # Also verify clear_rim_button enable block AST inside refresh() is unchanged
    def _clear_rim_enable_dump(tree: ast.AST) -> str:
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                dump = ast.dump(node)
                if "clear_rim_button" in dump and "setEnabled" in dump:
                    return dump
        raise AssertionError("clear_rim_button enable block not found")

    assert _clear_rim_enable_dump(cur_tree) == _clear_rim_enable_dump(base_tree)


# ---------------------------------------------------------------------------
# Python 3.9 AST & hygiene check across all 12 touched files
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rel_path", _TOUCHED_FILES)
def test_all_12_files_parse_python39_ast_and_no_bare_except(rel_path: str) -> None:
    path = _ROOT / rel_path
    assert path.is_file(), rel_path
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path, feature_version=(3, 9))
    assert any(
        isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    ), f"Missing from __future__ import annotations in {rel_path}"
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"Bare except in {rel_path}:{node.lineno}"
