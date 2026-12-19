"""S3-PERF-1 tests: Step 6 async _fast_worker, R1-1..R1-6 guards, and _ValidatedMesh dedup."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import prosthetic_step as ps  # noqa: E402
from ImplantVNLib.ui import prosthetic_panel as panel_mod  # noqa: E402
from ivn import crown as crown_mod  # noqa: E402
from ivn import crown_eval as crown_eval_mod  # noqa: E402
from ivn.crown import (  # noqa: E402
    CollisionSettings,
    CrownError,
    VirtualCrownSpec,
    _ValidatedMesh,
    _make_validated_mesh,
    analyze_crown_contacts,
    generate_virtual_crown,
    resolve_collisions_bsr,
)
from ivn.crown_eval import (  # noqa: E402
    CrownEvalConfig,
    CrownEvalError,
    ThicknessProfile,
    _audit_wall_thickness_validated,
    audit_wall_thickness,
)
from ivn.ios_close import boundary_loops  # noqa: E402
from ivn.mesh_io import write_mesh  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from tests.crown_tibase_meshes import uv_sphere, z_cylinder  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeCombo:
    def __init__(self, node=None, data=None, text="Hình vuông"):
        self._node = node
        self.currentData = data
        self.currentText = text

    def currentNode(self):  # noqa: N802
        return self._node

    def setCurrentNode(self, node):  # noqa: N802
        self._node = node


class _FakeCheck:
    def __init__(self, checked: bool):
        self._checked = checked

    def isChecked(self):  # noqa: N802
        return self._checked


class _FakeLabel:
    def __init__(self):
        self.text = ""
        self.style = ""

    def setText(self, text):  # noqa: N802
        self.text = str(text)

    def setStyleSheet(self, style):  # noqa: N802
        self.style = str(style)

    def clear(self):
        self.text = ""


class _FakeText:
    def __init__(self):
        self.text = ""

    def setPlainText(self, text):  # noqa: N802
        self.text = str(text)


class _FakeBtn:
    def __init__(self):
        self.enabled = True

    def setEnabled(self, enabled: bool):  # noqa: N802
        self.enabled = bool(enabled)


class _FakePoly:
    def __init__(self, mtime: int = 1):
        self.mtime = mtime

    def GetMTime(self):  # noqa: N802
        return self.mtime


class _FakeNode:
    def __init__(self, node_id: str, *, scene=None, mtime: int = 1, poly_mtime: int = 1, key: int = 1):
        self.node_id = node_id
        self.scene = scene
        self.mtime = mtime
        self.poly = _FakePoly(poly_mtime)
        self.key = key
        self.attrs: dict = {}
        self.saved = True
        self.observers: list = []

    def GetID(self):  # noqa: N802
        return self.node_id

    def GetScene(self):  # noqa: N802
        return self.scene

    def GetParentTransformNode(self):  # noqa: N802
        return object()

    def GetPolyData(self):  # noqa: N802
        return self.poly

    def GetMTime(self):  # noqa: N802
        return self.mtime

    def SetAttribute(self, k, v):  # noqa: N802
        self.attrs[k] = v

    def SetSaveWithScene(self, flag):  # noqa: N802
        self.saved = bool(flag)

    def GetDisplayNode(self):  # noqa: N802
        return None

    TransformModifiedEvent = 1
    MeshModifiedEvent = 2

    def AddObserver(self, event, cb):  # noqa: N802
        self.observers.append((event, cb))
        return len(self.observers)

    def RemoveObserver(self, _tag):  # noqa: N802
        return None


def _rg_digest(rg: ReviewGraph) -> str:
    payload = {"a": {k: (v.id, v.kind, v.version, v.state) for k, v in rg.a.items()}, "log": rg.log}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=repr).encode("utf-8")).hexdigest()


def _make_pose(platform=(0.0, 0.0, 0.0), axis=(0.0, 0.0, -1.0), diameter=4.0, length=10.0):
    return SimpleNamespace(
        platform_lps=tuple(platform),
        axis_lps=tuple(axis),
        diameter_mm=float(diameter),
        length_mm=float(length),
        replaced=lambda **kw: _make_pose(
            platform=kw.get("platform_lps", platform),
            axis=kw.get("axis_lps", axis),
            diameter=kw.get("diameter_mm", diameter),
            length=kw.get("length_mm", length),
        ),
    )


def _make_async_panel(monkeypatch, *, demo_mode=False, real_case=True, with_rg=True):
    rg = ReviewGraph()
    rg.add(Artifact(id="step6-s3-perf-1", kind="implant_plan", version=1, state="draft_ai"))
    scene = Mock()
    pose = _make_pose()
    ios_node = _FakeNode("ios-1", scene=scene, key=1)
    crown_node = _FakeNode("crown-1", scene=scene)
    tibase_node = _FakeNode("tibase-1", scene=scene)
    axis_node = _FakeNode("axis-1", scene=scene)

    pose_holder = {"pose": pose}
    session = SimpleNamespace(
        demo_bundle=SimpleNamespace(pathway="mandible"),
        demo_mode=demo_mode,
        current_step=6,
        current_real_pose=lambda: pose_holder["pose"],
        real_fdi_confirmed=46,
        is_real_case=lambda: real_case,
        gate=SimpleNamespace(graph=rg) if with_rg else None,
    )
    monkeypatch.setattr(panel_mod, "registered_ios_key", lambda m: getattr(m, "key", None) if m is not None else None)
    refresh_calls = []
    pan = panel_mod.ProstheticPanel(
        session,
        lambda: "SYNTHETIC-REVIEWER-1",
        lambda: refresh_calls.append(1),
        lambda: ios_node,
    )
    cv, cf = uv_sphere(5.0, [0.0, 0.0, 2.0], 16, 32)
    tv, tf = z_cylinder(2.0, 0.0, 4.0)
    ios_v, ios_f = uv_sphere(3.0, [0.0, 0.0, 0.0], 8, 16)
    meshes = {
        "crown-1": (cv, cf),
        "crown-2": (cv.copy(), cf.copy()),
        "tibase-1": (tv, tf),
        "tibase-2": (tv.copy(), tf.copy()),
        "ios-1": (ios_v, ios_f),
    }

    pan.combos = {
        "Mesh trụ mài (model)": _FakeCombo(None),
        "Điểm margin (markups, theo thứ tự quanh vòng)": _FakeCombo(None),
        "Trục (đường 2 điểm: gốc → hướng +)": _FakeCombo(axis_node),
        "Mão ngoài (model kín)": _FakeCombo(crown_node),
        "Ti-base (model kín)": _FakeCombo(tibase_node),
    }
    pan.cement_spin = SimpleNamespace(value=0.05)
    pan.min_thk_spin = SimpleNamespace(value=0.5)
    pan.channel_check = _FakeCheck(True)
    pan.channel_d_spin = SimpleNamespace(value=2.0)
    pan.emergence_check = _FakeCheck(False)
    pan.reach_combo = _FakeCombo(data="tibase_top")
    pan.backend_combo = _FakeCombo(data="sdf")
    pan.shape_combo = _FakeCombo(data="square", text="Hình vuông")
    pan.md_spin = SimpleNamespace(value=10.0)
    pan.bl_spin = SimpleNamespace(value=9.0)
    pan.height_spin = SimpleNamespace(value=8.0)
    pan.gap_spin = SimpleNamespace(value=-0.02)
    pan.proximal_spin = SimpleNamespace(value=0.25)
    pan.tibase_btn = _FakeBtn()
    pan.collision_btn = _FakeBtn()
    pan.status_label = _FakeLabel()
    pan.custom_abutment_qc_label = _FakeLabel()
    pan.collision_label = _FakeLabel()
    pan.ci_ratio_label = _FakeLabel()
    pan.report_text = _FakeText()

    monkeypatch.setattr(panel_mod, "extract_mesh_from_model_node", lambda n: meshes[n.GetID()])
    monkeypatch.setattr(
        panel_mod,
        "extract_points_from_markups",
        lambda n, min_points=1: np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]], dtype=np.float64),
    )
    from ImplantVNLib.logic import guide_export_step

    monkeypatch.setattr(guide_export_step, "mesh_from_model_node", lambda n: meshes[n.GetID()])

    published: list = []

    def _fake_publish(v, f, *, name, color_rgb, opacity=1.0):
        node = _FakeNode(f"pub-{len(published)}", scene=scene)
        published.append((name, np.array(v, copy=True), np.array(f, copy=True), node))
        return node

    def _fake_publish_draft(key, v, f, color):
        node = _FakeNode(f"draft-{key}-{len(published)}", scene=scene)
        pan._draft_nodes[key] = node
        published.append((f"ImplantVN_{key}_DRAFT", np.array(v, copy=True), np.array(f, copy=True), node))

    monkeypatch.setattr(panel_mod, "publish_mesh", _fake_publish)
    monkeypatch.setattr(pan, "_publish_draft", _fake_publish_draft)
    return SimpleNamespace(
        pan=pan,
        session=session,
        rg=rg,
        scene=scene,
        pose_holder=pose_holder,
        ios_node=ios_node,
        crown_node=crown_node,
        tibase_node=tibase_node,
        axis_node=axis_node,
        meshes=meshes,
        published=published,
        refresh_calls=refresh_calls,
    )


def _fake_tibase_res():
    v, f = z_cylinder(2.0, 0.0, 4.0)
    return SimpleNamespace(
        vertices_lps=v,
        faces=f,
        volume_mm3=42.0,
        backend="sdf",
        iso_method="flying_edges",
        timings_s={"total": 0.1},
        warnings=(),
        unresolved_l2=(),
        closed=True,
    )


def _fake_collision_res():
    v, f = uv_sphere(4.0, [0.0, 0.0, -4.0], 8, 16)
    contact = SimpleNamespace(min_signed_distance_mm=0.01, penetrating=False)
    return SimpleNamespace(
        crown_vertices=v,
        crown_faces=f,
        mesial_contact=contact,
        distal_contact=contact,
        occlusal_contact=contact,
        qc_reports={"collision": {"modes": (0,), "translation_mm": 0.02, "shrink_fraction": 0.0}},
    )


# ---------------------------------------------------------------------------
# 1. Class defaults & pure compute_crown_tibase (R1-1)
# ---------------------------------------------------------------------------


def test_bare_instance_defaults_and_pure_compute_crown_tibase():
    bare = object.__new__(panel_mod.ProstheticPanel)
    assert bare._fast_worker is None
    assert bare._tibase_future is None
    assert bare._collision_future is None
    assert bare._tibase_timer is None
    assert bare._collision_timer is None
    assert bare._tibase_gen == 0
    assert bare._collision_gen == 0
    assert bare.tibase_busy is False
    assert bare.collision_busy is False

    cv, cf = uv_sphere(5.0, [0.0, 0.0, 2.0], 16, 32)
    tv, tf = z_cylinder(2.0, 0.0, 4.0)
    r_pure, msgs_pure = ps.compute_crown_tibase(
        cv,
        cf,
        tv,
        tf,
        axis_lps=np.array([0.0, 0.0, 1.0]),
        axis_origin_lps=np.array([0.0, 0.0, 0.0]),
        cement_spacer_mm=0.05,
        screw_channel_enabled=True,
        screw_channel_diameter_mm=2.5,
        min_thickness_mm=0.5,
        chimney_reach="tibase_top",
    )
    pres = ps.ProstheticStepPresenter()
    pres.set_axis([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
    r_pres = pres.build_crown_tibase(
        cv,
        cf,
        tv,
        tf,
        cement_spacer_mm=0.05,
        screw_channel_enabled=True,
        screw_channel_diameter_mm=2.5,
        min_thickness_mm=0.5,
        chimney_reach="tibase_top",
    )
    np.testing.assert_array_equal(r_pure.vertices_lps, r_pres.vertices_lps)
    np.testing.assert_array_equal(r_pure.faces, r_pres.faces)
    assert r_pure.volume_mm3 == r_pres.volume_mm3
    assert pres.state.crown_tibase is r_pres
    assert len(msgs_pure) == len(pres.state.messages)

    with pytest.raises(ps.ProstheticStepError, match="trục"):
        ps.compute_crown_tibase(
            cv, cf, tv, tf, axis_lps=None, axis_origin_lps=None,
            cement_spacer_mm=0.05, screw_channel_enabled=False,
        )
    assert pres.state.crown_tibase is r_pres


# ---------------------------------------------------------------------------
# 2. Async execution, <50ms sync submit, separate executor, busy indicator
# ---------------------------------------------------------------------------


def test_async_tibase_and_collision_off_main_thread_separate_worker_and_rg_immutable(monkeypatch):
    ctx = _make_async_panel(monkeypatch)
    pan = ctx.pan
    before_rg = _rg_digest(ctx.rg)
    main_tid = threading.get_ident()
    seen_threads: dict = {}
    release = threading.Event()
    started = threading.Event()
    process_events_calls = []

    fake_slicer = SimpleNamespace(app=SimpleNamespace(processEvents=lambda: process_events_calls.append(1)))
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)

    # Occupy self._worker (85s print executor) to prove _fast_worker is independent!
    print_blocker = threading.Event()
    pan._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ivn-print-block")
    pan._worker.submit(print_blocker.wait, 5.0)

    def _fake_compute_tb(cv, _cf, tv, _tf, **kw):
        assert "presenter" not in kw and "live_rg" not in kw
        assert cv is not ctx.meshes["crown-1"][0] and tv is not ctx.meshes["tibase-1"][0]
        assert cv.flags.writeable and tv.flags.writeable
        seen_threads["tibase"] = (threading.get_ident(), threading.current_thread().name)
        started.set()
        release.wait(2.0)
        return _fake_tibase_res(), ["ok"]

    def _fake_tb_qc(**kw):
        assert kw.get("review_graph") is None
        return {
            "qc": SimpleNamespace(case_id="tb"),
            "diagnostics": {"status": "PASS", "case_tag": "SYNTHETIC", "review_graph_attached": False},
            "preset_source": "bsr_observed",
        }

    def _fake_tb_diag(_qcs, *, case_tag, review_graph):
        assert review_graph is ctx.rg
        return {"status": "PASS", "case_tag": case_tag, "review_graph_attached": True, "review_graph_mutated": False}

    monkeypatch.setattr(panel_mod, "compute_crown_tibase", _fake_compute_tb)
    monkeypatch.setattr(panel_mod, "evaluate_draft_custom_abutment_qc", _fake_tb_qc)
    monkeypatch.setattr(panel_mod, "custom_abutment_diagnostics", _fake_tb_diag)
    monkeypatch.setattr(panel_mod, "format_custom_abutment_qc_status", lambda b, error_code=None: "PASS" if b else str(error_code))

    t0 = time.perf_counter()
    pan._start_tibase()
    sync_ms = (time.perf_counter() - t0) * 1000.0
    assert sync_ms < 50.0, f"_start_tibase blocked {sync_ms:.2f} ms"
    assert pan.tibase_busy is True
    assert pan.tibase_btn.enabled is False
    assert "Đang tính..." in pan.status_label.text
    assert started.wait(2.0)
    assert seen_threads["tibase"][0] != main_tid
    assert seen_threads["tibase"][1].startswith("ivn-prosthetic-fast")
    release.set()
    res_tb = pan.wait_tibase(timeout_s=5.0)
    assert res_tb is not None
    assert pan.tibase_busy is False
    assert pan.tibase_btn.enabled is True
    assert process_events_calls
    assert pan.last_custom_abutment_diagnostics["review_graph_attached"] is True
    assert pan.last_custom_abutment_diagnostics["review_graph_mutated"] is False
    assert pan.presenter.state.crown_tibase is res_tb
    assert ctx.published[-1][0] == "ImplantVN_CrownOnTiBase_DRAFT"

    # Now test _start_collision on _fast_worker while self._worker is still blocked!
    c_started = threading.Event()
    c_release = threading.Event()

    def _fake_solve(pose, ios_v, **_kw):
        seen_threads["collision"] = (threading.get_ident(), threading.current_thread().name)
        c_started.set()
        c_release.wait(2.0)
        return _fake_collision_res()

    def _fake_ci_qc(*_a, **kw):
        assert kw.get("review_graph") is None
        return {
            "qc": SimpleNamespace(case_id="ci"),
            "diagnostics": {"status": "PASS", "case_tag": "SYNTHETIC", "review_graph_attached": False},
            "preset_source": "ivn_estimated_no_bsr_formula",
        }

    def _fake_ci_diag(_qc, *, case_tag, review_graph):
        assert review_graph is ctx.rg
        return {"status": "PASS", "case_tag": case_tag, "review_graph_attached": True, "review_graph_mutated": False}

    monkeypatch.setattr(panel_mod, "solve_draft_crown", _fake_solve)
    monkeypatch.setattr(panel_mod, "evaluate_draft_crown_implant_ratio_qc", _fake_ci_qc)
    monkeypatch.setattr(panel_mod, "crown_implant_ratio_diagnostics", _fake_ci_diag)
    monkeypatch.setattr(panel_mod, "format_crown_implant_ratio_qc_status", lambda b, error_code=None: "PASS" if b else str(error_code))

    t1 = time.perf_counter()
    pan._start_collision()
    sync_c_ms = (time.perf_counter() - t1) * 1000.0
    assert sync_c_ms < 50.0, f"_start_collision blocked {sync_c_ms:.2f} ms"
    assert pan.collision_busy is True
    assert pan.collision_btn.enabled is False
    assert "Đang tính..." in pan.status_label.text
    assert c_started.wait(2.0)
    assert seen_threads["collision"][0] != main_tid
    assert seen_threads["collision"][1].startswith("ivn-prosthetic-fast")
    c_release.set()
    res_col = pan.wait_collision(timeout_s=5.0)
    assert res_col is not None
    assert pan.collision_busy is False
    assert pan.collision_btn.enabled is True
    assert pan.last_ci_ratio_diagnostics["review_graph_attached"] is True
    assert pan.last_ci_ratio_diagnostics["review_graph_mutated"] is False
    assert ctx.published[-1][0] == "ImplantVN_CrownContact_DRAFT"
    assert _rg_digest(ctx.rg) == before_rg
    assert all(a.state != "approved" for a in ctx.rg.a.values())

    print_blocker.set()
    pan.dispose()


# ---------------------------------------------------------------------------
# 3. Cancel, stale gen, manual node swap (R1-3), exception mapping, 198-7, dispose
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stale_kind", ["cancel", "step_switch", "refresh_ios", "swap_tibase_node", "poly_mtime", "widget_val", "replace_rg"])
def test_tibase_stale_and_cancel_drop_with_zero_mrml_writes_and_preserve_existing_node(monkeypatch, stale_kind):
    ctx = _make_async_panel(monkeypatch, demo_mode=False)
    pan = ctx.pan
    existing_node = _FakeNode("manual-tibase-keep", scene=ctx.scene)
    pan._tibase_node = existing_node
    pan.last_custom_abutment_qc = "OLD_QC"
    before_rg = _rg_digest(ctx.rg)
    started = threading.Event()
    release = threading.Event()

    def _slow_compute(*_a, **_kw):
        started.set()
        release.wait(2.0)
        return _fake_tibase_res(), ["new"]

    monkeypatch.setattr(panel_mod, "compute_crown_tibase", _slow_compute)
    monkeypatch.setattr(panel_mod, "evaluate_draft_custom_abutment_qc", lambda **_k: (_ for _ in ()).throw(RuntimeError("no")))

    pan._start_tibase()
    assert started.wait(2.0)
    old_fut = pan._tibase_future

    if stale_kind == "cancel":
        pan.cancel_tibase()
        assert pan.tibase_busy is False
        assert pan.tibase_btn.enabled is True
    elif stale_kind == "step_switch":
        ctx.session.current_step = 7
        pan.refresh()
    elif stale_kind == "refresh_ios":
        ctx.ios_node.key += 1
        pan.refresh()
    elif stale_kind == "swap_tibase_node":
        pan.combos["Ti-base (model kín)"].setCurrentNode(_FakeNode("tibase-2", scene=ctx.scene))
    elif stale_kind == "poly_mtime":
        ctx.tibase_node.poly.mtime += 1
    elif stale_kind == "widget_val":
        pan.cement_spin.value = 0.12
    elif stale_kind == "replace_rg":
        new_rg = ReviewGraph()
        new_rg.add(Artifact(id="other", kind="implant_plan", version=1, state="draft_ai"))
        ctx.session.gate.graph = new_rg

    release.set()
    # Wait for background callable to actually finish, then poll!
    deadline = time.monotonic() + 2.0
    while not old_fut.done() and time.monotonic() < deadline:
        time.sleep(0.01)
    pan._poll_tibase()

    assert ctx.published == []
    assert pan._tibase_node is existing_node
    ctx.scene.RemoveNode.assert_not_called()
    assert pan.presenter.state.crown_tibase is None
    assert _rg_digest(ctx.rg) == before_rg
    if stale_kind in ("swap_tibase_node", "poly_mtime", "widget_val", "replace_rg"):
        assert "Đầu vào đã thay đổi" in pan.status_label.text
        assert pan.last_custom_abutment_qc == "OLD_QC"


@pytest.mark.parametrize("stale_kind", ["cancel", "step_switch", "widget_val", "replace_rg"])
def test_collision_stale_and_cancel_drop_keep_existing_crown_node(monkeypatch, stale_kind):
    ctx = _make_async_panel(monkeypatch, demo_mode=False)
    pan = ctx.pan
    existing_crown = _FakeNode("crown-keep", scene=ctx.scene)
    pan._draft_nodes["CrownContact"] = existing_crown
    pan.last_collision = "OLD_COL"
    before_rg = _rg_digest(ctx.rg)
    started = threading.Event()
    release = threading.Event()

    def _slow_solve(*_a, **_k):
        started.set()
        release.wait(2.0)
        return _fake_collision_res()

    monkeypatch.setattr(panel_mod, "solve_draft_crown", _slow_solve)
    pan._start_collision()
    assert started.wait(2.0)
    old_fut = pan._collision_future

    if stale_kind == "cancel":
        pan.cancel_collision()
    elif stale_kind == "step_switch":
        ctx.session.current_step = 7
        pan.refresh()
    elif stale_kind == "widget_val":
        pan.md_spin.value = 11.5
    elif stale_kind == "replace_rg":
        ctx.session.gate.graph = ReviewGraph()

    release.set()
    deadline = time.monotonic() + 2.0
    while not old_fut.done() and time.monotonic() < deadline:
        time.sleep(0.01)
    pan._poll_collision()

    assert ctx.published == []
    assert _rg_digest(ctx.rg) == before_rg
    if stale_kind in ("cancel", "widget_val", "replace_rg"):
        assert pan._draft_nodes["CrownContact"] is existing_crown
        assert pan.last_collision == "OLD_COL"
    if stale_kind in ("widget_val", "replace_rg"):
        assert "Đầu vào đã thay đổi" in pan.status_label.text


@pytest.mark.parametrize("exc_cls,prefix", [
    (ps.ProstheticStepError, "Lỗi (fail closed):"),
    (RuntimeError, "Lỗi không mong đợi (kết quả bị từ chối):"),
])
def test_worker_exception_mapping_and_dispose_recreates_fast_worker(monkeypatch, exc_cls, prefix):
    ctx = _make_async_panel(monkeypatch)
    pan = ctx.pan
    existing_tb = _FakeNode("tb-keep", scene=ctx.scene)
    existing_col = _FakeNode("col-keep", scene=ctx.scene)
    pan._tibase_node = existing_tb
    pan._draft_nodes["CrownContact"] = existing_col
    pan.last_custom_abutment_qc = "OLD_TB_QC"
    pan.last_collision = "OLD_COL"
    before_rg = _rg_digest(ctx.rg)

    def _boom_tb(*_a, **_kw):
        raise exc_cls("synthetic failure")

    def _boom_col(*_a, **_k):
        raise exc_cls("synthetic col failure")

    monkeypatch.setattr(panel_mod, "compute_crown_tibase", _boom_tb)
    monkeypatch.setattr(panel_mod, "solve_draft_crown", _boom_col)

    pan._start_tibase()
    pan.wait_tibase(timeout_s=5.0)
    assert prefix in pan.status_label.text
    assert pan._tibase_node is existing_tb
    assert pan.last_custom_abutment_qc == "OLD_TB_QC"
    assert pan.tibase_btn.enabled is True

    pan._start_collision()
    pan.wait_collision(timeout_s=5.0)
    assert prefix in pan.status_label.text
    assert pan._draft_nodes["CrownContact"] is existing_col
    assert pan.last_collision == "OLD_COL"
    assert pan.collision_btn.enabled is True
    assert ctx.published == []
    assert _rg_digest(ctx.rg) == before_rg

    # Dispose with a running future shuts down _fast_worker and allows lazy recreate
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(panel_mod, "compute_crown_tibase", lambda *_a, **_k: (started.set(), release.wait(2.0), (_fake_tibase_res(), ["ok"]))[2])
    monkeypatch.setattr(panel_mod, "evaluate_draft_custom_abutment_qc", lambda **_k: (_ for _ in ()).throw(RuntimeError("x")))
    pan._start_tibase()
    assert started.wait(2.0)
    first_worker = pan._fast_worker
    pan.dispose()
    assert pan._fast_worker is None
    assert pan.tibase_busy is False
    release.set()
    first_worker.shutdown(wait=True)

    # Re-run lazily creates a new _fast_worker
    monkeypatch.setattr(panel_mod, "compute_crown_tibase", lambda *_a, **_k: (_fake_tibase_res(), ["ok"]))
    pan._start_tibase()
    assert pan._fast_worker is not None and pan._fast_worker is not first_worker
    assert pan.wait_tibase(timeout_s=5.0) is not None
    pan.dispose()


# ---------------------------------------------------------------------------
# 4. Sync bit-identity & R1-5 narrowed _ValidatedMesh dedup
# ---------------------------------------------------------------------------


def test_validated_mesh_dedup_exact_parity_and_rejection_of_public_bypass(tmp_path: Path, monkeypatch):
    from ivn import mesh_selfint

    origin = np.array([0.0, 0.0, 0.0])
    axis = np.array([0.0, 0.0, -1.0])
    center = origin - axis * 4.0  # (0, 0, 4.0): basal at z=0, occlusal at z=8
    spec = VirtualCrownSpec(46, tuple(center), tuple(axis), 9.0, 10.0, 8.0)
    crown_v, crown_f = generate_virtual_crown(spec)
    opp_v, opp_f = generate_virtual_crown(
        VirtualCrownSpec(46, tuple(center - 7.98 * axis), tuple(-axis), 9.0, 10.0, 8.0)
    )
    mes_v, mes_f = generate_virtual_crown(
        VirtualCrownSpec(46, tuple(center + np.array([0.0, 10.25, 0.0])), tuple(axis), 9.0, 10.0, 8.0)
    )
    dis_v, dis_f = generate_virtual_crown(
        VirtualCrownSpec(46, tuple(center - np.array([0.0, 10.25, 0.0])), tuple(axis), 9.0, 10.0, 8.0)
    )

    tok = _make_validated_mesh(crown_v, crown_f, role="crown")
    assert tok.accel.vertices.flags.writeable is False
    assert tok.accel.faces.flags.writeable is False

    # Public entry points reject _ValidatedMesh / wrong internal accel types.
    cfg = CrownEvalConfig(
        occlusal_band_mm=(0.0, 0.0), proximal_band_mm=(0.0, 0.0),
        occlusal_region_max_gap_mm=0.0, cluster_radius_mm=0.5, cluster_min_samples=1,
        max_penetration_mm=0.0, max_margin_gap_mm=0.0, min_wall_mm=0.5,
        surface_sample_count=len(crown_v),
    )
    basal = np.isclose((crown_v - origin) @ axis, 0.0, atol=1e-10)
    cap = crown_f[basal[crown_f].all(axis=1)]
    (ring,) = boundary_loops(cap, len(crown_v))
    profile = ThicknessProfile(crown_v[ring], -axis, 0.5, 0.5, 0.5, 0.5)
    settings = CollisionSettings(
        direction_lps=-axis,
        mesiodistal_lps=np.array([0.0, -1.0, 0.0]),
        config=cfg,
        profile=profile,
        inner_wall_lps=center + (crown_v - center) / 2.0,
    )
    with pytest.raises(CrownError):
        resolve_collisions_bsr(tok, [(mes_v, mes_f)], opposing_mesh=(opp_v, opp_f), settings=settings)
    with pytest.raises(CrownError):
        resolve_collisions_bsr((crown_v, crown_f), [tok], opposing_mesh=(opp_v, opp_f), settings=settings)
    with pytest.raises(CrownError):
        resolve_collisions_bsr((crown_v, crown_f), [(mes_v, mes_f)], opposing_mesh=tok, settings=settings)
    with pytest.raises(CrownEvalError):
        _audit_wall_thickness_validated(settings.inner_wall_lps, (crown_v, crown_f), config=cfg, profile=profile)  # type: ignore[arg-type]

    # Bitwise parity: analyze_crown_contacts (uses _ValidatedMesh) == public resolve_collisions_bsr!
    paths = {}
    for role, mesh in (("crown", (crown_v, crown_f)), ("opposing", (opp_v, opp_f)),
                       ("mesial", (mes_v, mes_f)), ("distal", (dis_v, dis_f))):
        p = tmp_path / f"{role}.ply"
        write_mesh(p, *mesh)
        paths[role] = p

    direct = resolve_collisions_bsr(
        (crown_v, crown_f), [(mes_v, mes_f), (dis_v, dis_f)], opposing_mesh=(opp_v, opp_f), settings=settings
    )
    res_an = analyze_crown_contacts(
        paths["crown"], paths["opposing"], mesial_mesh_path=paths["mesial"], distal_mesh_path=paths["distal"],
        spec=spec, contact_tolerance_mm=0.0, min_size_mm=4.0, max_size_mm=60.0, collision_settings=settings,
    )
    np.testing.assert_array_equal(res_an.crown_vertices, direct.vertices_lps)
    np.testing.assert_array_equal(res_an.crown_faces, direct.faces)
    assert res_an.qc_reports["collision"]["modes"] == direct.modes
    assert res_an.qc_reports["collision"]["translation_mm"] == direct.translation_mm

    # Verify R1-5 call count: analyze_crown_contacts (4 role loads + 1 final deformed wall + 1 brush SI = 6,
    # NOT 10 = 4 loads + 4 resolve + 2 wall + 1 brush SI)!
    orig_si = mesh_selfint.self_intersections
    calls = []

    def _spy_si(*a, **kw):
        calls.append(1)
        return orig_si(*a, **kw)

    monkeypatch.setattr(mesh_selfint, "self_intersections", _spy_si)
    analyze_crown_contacts(
        paths["crown"], paths["opposing"], mesial_mesh_path=paths["mesial"], distal_mesh_path=paths["distal"],
        spec=spec, contact_tolerance_mm=0.0, min_size_mm=4.0, max_size_mm=60.0, collision_settings=settings,
    )
    # 4 role validations + 1 final deformed audit_wall_thickness + 1 _brush_intersection_count = 6
    assert len(calls) == 6

    # Confirm solve_draft_crown still runs :587 (morphology_mesh) and :660 (final check) — total 12 calls!
    calls.clear()
    pose = SimpleNamespace(platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, -1.0))
    ps.solve_draft_crown(
        pose, np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0]]),
        site_fdi=46, shape="square", md_mm=10.0, bl_mm=9.0, height_mm=8.0,
        min_wall_mm=0.5, opposing_gap_mm=-0.02, proximal_gap_mm=0.25,
    )
    # 1 (gen crown) + 1 (:587) + 3 (proxies) + 4 (load roles) + 1 (final deformed wall) + 1 (brush) + 1 (:660) = 12
    assert len(calls) == 12

    # Confirm public audit_wall_thickness still validates deformed/bad meshes!
    with pytest.raises(CrownEvalError):
        audit_wall_thickness(settings.inner_wall_lps, (crown_v, crown_f[:, ::-1]), config=cfg, profile=profile)


def test_sync_on_tibase_and_on_collision_remain_synchronous_and_identical(monkeypatch):
    ctx = _make_async_panel(monkeypatch)
    pan = ctx.pan
    before_rg = _rg_digest(ctx.rg)
    sync_tb_thread = []
    sync_col_thread = []
    main_tid = threading.get_ident()

    orig_build = pan.presenter.build_crown_tibase

    def _spy_build(*a, **k):
        sync_tb_thread.append(threading.get_ident())
        return orig_build(*a, **k)

    monkeypatch.setattr(pan.presenter, "build_crown_tibase", _spy_build)
    monkeypatch.setattr(panel_mod, "evaluate_draft_custom_abutment_qc", lambda **_k: {
        "qc": SimpleNamespace(case_id="tb"),
        "diagnostics": {"status": "PASS", "case_tag": "SYNTHETIC", "review_graph_attached": True, "review_graph_mutated": False},
        "preset_source": "bsr_observed",
    })
    monkeypatch.setattr(panel_mod, "format_custom_abutment_qc_status", lambda b, error_code=None: "PASS")

    pan._on_tibase()
    assert sync_tb_thread == [main_tid]
    assert pan.presenter.state.crown_tibase is not None
    assert pan.last_custom_abutment_diagnostics["review_graph_attached"] is True

    monkeypatch.setattr(panel_mod, "solve_draft_crown", lambda *a, **k: (sync_col_thread.append(threading.get_ident()), _fake_collision_res())[1])
    monkeypatch.setattr(panel_mod, "evaluate_draft_crown_implant_ratio_qc", lambda *a, **k: {
        "qc": SimpleNamespace(case_id="ci"),
        "diagnostics": {"status": "PASS", "case_tag": "SYNTHETIC", "review_graph_attached": True, "review_graph_mutated": False},
        "preset_source": "ivn_estimated_no_bsr_formula",
    })
    monkeypatch.setattr(panel_mod, "format_crown_implant_ratio_qc_status", lambda b, error_code=None: "PASS")

    pan._on_collision()
    assert sync_col_thread == [main_tid]
    assert pan.last_collision is not None
    assert _rg_digest(ctx.rg) == before_rg


# ---------------------------------------------------------------------------
# 5. Python 3.9 AST, zero bare except: pass, and caller wiring checks
# ---------------------------------------------------------------------------


def test_py39_ast_zero_bare_except_pass_and_caller_wiring():
    files = (
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "prosthetic_panel.py",
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "prosthetic_step.py",
        _REPO_ROOT / "ivn" / "crown.py",
        _REPO_ROOT / "ivn" / "crown_eval.py",
        _REPO_ROOT / "scripts" / "slicer_e2e_real_chain.py",
        _REPO_ROOT / "scripts" / "slicer_prosthetic_print_check.py",
        _REPO_ROOT / "scripts" / "doctor_qa_e2e.py",
        Path(__file__),
    )
    for path in files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                is_pass_only = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                if not is_pass_only:
                    continue
                is_bare = node.type is None or (
                    isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
                )
                assert not is_bare, f"Bare except: pass at {path}:{node.lineno}"
                # Pre-existing typed `except <SpecificError>: pass` in crown.py / doctor_qa_e2e.py is outside our diff.
                if path.name not in ("crown.py", "doctor_qa_e2e.py"):
                    raise AssertionError(f"except: pass at {path}:{node.lineno}")

    panel_src = files[0].read_text(encoding="utf-8")
    assert "self._start_tibase" in panel_src
    assert "self._start_collision" in panel_src
    assert "self._run(self._on_tibase)" not in panel_src
    assert "self._run(self._on_collision)" not in panel_src
    assert "ivn-prosthetic-fast" in panel_src

    e2e_src = files[4].read_text(encoding="utf-8")
    assert 'if hasattr(pro, "wait_tibase"):' in e2e_src
    assert "pro.wait_tibase()" in e2e_src

    print_chk_src = files[5].read_text(encoding="utf-8")
    assert print_chk_src.count('if hasattr(panel, "wait_collision"):') == 4
    assert print_chk_src.count("panel.wait_collision()") == 4

    dqa_src = files[6].read_text(encoding="utf-8")
    assert 'wait_fn=getattr(pro, "wait_tibase", None)' in dqa_src
    assert 'wait_fn=getattr(pro, "wait_collision", None)' in dqa_src
    assert '(getattr(shell, "prosthetic_panel", None), "status_label")' in dqa_src
    assert '(getattr(shell, "prosthetic_panel", None), "custom_abutment_qc_label")' in dqa_src
    assert '(getattr(shell, "prosthetic_panel", None), "collision_label")' in dqa_src
