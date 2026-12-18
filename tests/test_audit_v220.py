"""Independent geometric & fail-closed cross-audit probes for V2-20."""
from __future__ import annotations

import math
import struct
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_EXT = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (_SLICER_EXT, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ImplantVNLib.logic.guide_window_step import (  # noqa: E402
    GuideWindowStep,
    GuideWindowStepError,
    InspectionDraft,
    WindowDraft,
    synthetic_demo_context,
)
from ImplantVNLib.ui.guide_window_panel import GuideWindowPanel  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.frames import assert_rigid  # noqa: E402
from ivn.guide import LipSpec, SleeveSpec, place_sleeve  # noqa: E402
from ivn.guide_body import (  # noqa: E402
    FootprintSpec,
    GuideBodyError,
    WindowSpec,
    build_guide_body,
    default_opening_radius,
    write_guide_body_stl,
)
from ivn.guide_pipeline import GuidePipelineError, GuidePipelineSettings  # noqa: E402
from ivn.guide_window import (  # noqa: E402
    GuideWindowError,
    ToothLandmarks,
    auto_window_specs,
    build_guide_with_windows,
    check_window_clearance,
    measure_window_stl,
    window_matrix,
)
from ivn.mesh_io import STL_RESEARCH_LABEL, load_mesh  # noqa: E402
from ivn.mesh_ops import _brush_intersection_count, mesh_topology_report  # noqa: E402
from ivn.review import ReviewGraph  # noqa: E402
from tests.test_guide_body import _build, _fp, _sleeve, _tooth  # noqa: E402


def _rodrigues(axis: tuple[float, float, float], angle_deg: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _se3(R: np.ndarray, t: tuple[float, float, float]) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3, 3] = np.asarray(t, dtype=np.float64)
    assert_rigid(M, name="se3_pose")
    return M


def _oracle_stl_checks(path: Path, window: WindowSpec, tol: float) -> dict:
    """Independent binary STL reader + float32 topology + geometric opening oracle."""
    raw = path.read_bytes()
    assert raw[:80].startswith(STL_RESEARCH_LABEL.encode("ascii"))
    n_tri = struct.unpack("<I", raw[80:84])[0]
    assert len(raw) == 84 + 50 * n_tri

    v, f = load_mesh(path, strict=True)
    assert f.shape[0] == n_tri

    # Verify raw binary STL vertices are stored in float32 and match loaded vertices.
    rec_dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    recs = np.frombuffer(raw[84:], dtype=rec_dt)
    assert recs["v"].dtype == np.float32
    f32_eps = float(np.finfo(np.float32).eps * max(1.0, float(np.linalg.norm(v, axis=1).max())))

    rep = mesh_topology_report(v, f)
    assert rep.is_closed_manifold
    assert rep.n_components == 1
    assert rep.n_boundary_edges == 0
    assert rep.n_nonmanifold_edges == 0
    assert rep.n_zero_area_faces == 0
    assert rep.signed_volume is not None and rep.signed_volume > 0.0
    assert rep.euler_characteristic == -2
    assert _brush_intersection_count(v, f) == 0

    # Independent opening measurement in window.local frame.
    q = window.local(v)
    hx, hy, hz = window.half_mm
    # No vertex strictly inside the window box beyond tolerance.
    signed_box = np.maximum.reduce([np.abs(q[:, 0]) - hx, np.abs(q[:, 1]) - hy, np.abs(q[:, 2]) - hz])
    assert signed_box.min() >= -(tol + f32_eps)

    # Independent edge-plane intersection along local X (at q_y = 0) and local Y (at q_x = 0).
    tri = q[f]
    near = (tri[:, :, :2].min(axis=1) <= np.array([hx, hy]) + tol + f32_eps).all(axis=1)
    near &= (tri[:, :, :2].max(axis=1) >= -np.array([hx, hy]) - tol - f32_eps).all(axis=1)
    tri = tri[near]
    a = tri.reshape(-1, 3)
    b = np.roll(tri, 1, axis=1).reshape(-1, 3)

    def clear_span(axis: int) -> float:
        other = 1 - axis
        cross = ((a[:, other] <= 0.0) & (b[:, other] >= 0.0) | (a[:, other] >= 0.0) & (b[:, other] <= 0.0)) & (
            a[:, other] != b[:, other]
        )
        s0, d0 = a[cross], b[cross] - a[cross]
        pts = s0 + (-s0[:, other] / d0[:, other])[:, None] * d0
        pos = pts[pts[:, axis] > 0.0, axis].min()
        neg = pts[pts[:, axis] < 0.0, axis].max()
        return float(pos - neg)

    return {
        "width_mm": clear_span(0),
        "height_mm": clear_span(1),
        "f32_eps": f32_eps,
        "euler": rep.euler_characteristic,
    }


@pytest.mark.parametrize(
    "pose_axis, pose_deg, shift, win_axis, win_deg, use_open",
    [
        ((0.0, 0.0, 1.0), 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, False),
        ((0.0, 0.0, 1.0), 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 23.0, False),
        ((0.0, 0.0, 1.0), 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 90.0, False),
        ((0.0, 0.0, 1.0), 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -41.0, False),
        ((0.0, 0.0, 1.0), 0.0, (0.0, 0.0, 0.0), (1.0, 2.0, 0.0), 6.0, True),
        ((-2.0, 1.5, 1.0), -58.0, (-21.7, 13.4, -5.1), (1.0, -1.0, 0.5), 5.0, True),
        ((1.0, -2.0, 2.0), 29.0, (18.5, -11.2, 7.4), (0.0, 0.0, 1.0), 23.0, True),
    ],
)
def test_so3_multi_pose_analytic_lid_and_float32_stl_oracle(
    tmp_path, pose_axis, pose_deg, shift, win_axis, win_deg, use_open
):
    """Multi-pose SO(3) + translation: float64 LPS & float32 STL topology, 0 SI, oracle match."""
    R_pose = _rodrigues(pose_axis, pose_deg)
    T_pose = _se3(R_pose, shift)
    R_win = _rodrigues(win_axis, win_deg)
    if win_axis != (0.0, 0.0, 1.0):
        R_win = R_win @ _rodrigues((0.0, 0.0, 1.0), 23.0)

    v0, f0 = _tooth()
    v_rot = v0 @ R_pose.T + np.asarray(shift, dtype=np.float64)

    base_fp = _fp()
    fp = FootprintSpec(
        base_fp.polygon_uv_mm,
        tuple(R_pose @ np.asarray(base_fp.origin_lps, dtype=np.float64) + np.asarray(shift, dtype=np.float64)),
        tuple(R_pose @ np.asarray(base_fp.insertion_axis_lps, dtype=np.float64)),
        base_fp.w_min_mm,
        base_fp.w_max_mm,
        u_axis_lps=tuple(R_pose @ np.array([1.0, 0.0, 0.0])),
    )

    sp0 = _sleeve()
    p_rot = R_pose @ np.asarray(sp0.bottom_center_lps, dtype=np.float64) + np.asarray(shift, dtype=np.float64)
    a_rot = R_pose @ np.asarray(sp0.axis_lps, dtype=np.float64)
    sp = place_sleeve(ImplantPlan("standard", 4.0, 10.0, tuple(p_rot), tuple(a_rot), "none"), sp0.sleeve)

    W0 = np.eye(4, dtype=np.float64)
    W0[:3, :3] = R_win
    W0[:3, 3] = np.array([0.0, 0.0, -1.4])
    win = WindowSpec(T_pose @ W0, (4.0, 3.0, 10.0))
    assert_rigid(win.matrix_lps)

    open_r = default_opening_radius(2.0, 0.3) if use_open else None
    res = build_guide_with_windows(
        v_rot,
        f0,
        footprint=fp,
        sleeves=[sp],
        seats=None,
        windows=[win],
        thickness_mm=2.0,
        offset_mm=0.4,
        spacing_mm=0.3,
        bore_gap_mm=0.4,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
        opening_radius_mm=open_r,
    )
    body = res.body

    # 1. float64 LPS topology & self-intersection checks.
    rep64 = mesh_topology_report(body.vertices, body.faces)
    assert rep64.is_closed_manifold and rep64.n_components == 1
    assert rep64.n_boundary_edges == 0 and rep64.n_nonmanifold_edges == 0
    assert rep64.euler_characteristic == -2 and rep64.signed_volume > 0.0
    assert _brush_intersection_count(body.vertices, body.faces) == 0

    # 2. Write binary STL (float32) & verify with BOTH independent oracle and measure_window_stl.
    stl_path = tmp_path / "guide.stl"
    write_guide_body_stl(stl_path, body)
    tol = body.checks["tolerance_mm"]
    oracle = _oracle_stl_checks(stl_path, win, tol)
    md = measure_window_stl(stl_path, body, [win], [sp], minimum_clearance_mm=1.0, minimum_wall_mm=1.0)

    assert md["euler_characteristic"] == oracle["euler"] == -2
    assert md["closed_manifold"] and md["n_components"] == 1
    assert md["n_boundary_edges"] == 0 and md["self_intersections"] == 0

    m, = md["window_measurements"]
    assert m["through"] and m["source"] == "STL"
    assert oracle["width_mm"] == pytest.approx(4.0, abs=2.0 * tol + oracle["f32_eps"])
    assert oracle["height_mm"] == pytest.approx(3.0, abs=2.0 * tol + oracle["f32_eps"])
    assert m["width_mm"] == pytest.approx(oracle["width_mm"], abs=1e-5)
    assert m["height_mm"] == pytest.approx(oracle["height_mm"], abs=1e-5)


def test_clearance_boundary_0_01mm_lip_and_reinforcement():
    """Fail-closed at +-0.01 mm boundary accounting for sleeve lip, housing inflation, and 2*tol."""
    # Sleeve outer=8.0 (r=4.0), lip diameter=10.0 (r=5.0), inflation=0.33, tol=0.25 -> offset=5.83.
    sp = place_sleeve(
        ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none"),
        SleeveSpec(3.0, 8.0, 6.0, 0.0, lip=LipSpec(diameter_mm=10.0, height_mm=1.0)),
    )
    inflation = 0.33
    tol = 0.25
    effective_r = 5.0 + inflation + 2.0 * tol  # 5.83 mm

    def win_at_rho(rho: float) -> WindowSpec:
        # Box width X = 2.0 (half X = 1.0), centered at x = rho + 1.0 so closest face is at x = rho.
        return WindowSpec(window_matrix((rho + 1.0, 0.0, 3.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), (2.0, 2.0, 4.0))

    # Minimum required = 1.0 mm -> critical rho = 6.83 mm.
    with pytest.raises(GuideWindowError, match="sleeve"):
        check_window_clearance(win_at_rho(effective_r + 1.0 - 0.01), (sp,), 1.0, inflation_mm=[inflation], tolerance_mm=tol)
    gap_pass = check_window_clearance(
        win_at_rho(effective_r + 1.0 + 0.01), (sp,), 1.0, inflation_mm=[inflation], tolerance_mm=tol
    )
    assert gap_pass == pytest.approx(1.01, abs=1e-9)

    # Zero required clearance -> touching / -0.01 mm overlap fails, +0.01 mm clears.
    with pytest.raises(GuideWindowError, match="sleeve"):
        check_window_clearance(win_at_rho(effective_r - 0.01), (sp,), 0.0, inflation_mm=[inflation], tolerance_mm=tol)
    assert check_window_clearance(
        win_at_rho(effective_r + 0.01), (sp,), 0.0, inflation_mm=[inflation], tolerance_mm=tol
    ) == pytest.approx(0.01, abs=1e-9)

    # build_guide_with_windows also blocks -0.01 mm lip overlap (tol=0, inflation=0 -> r_lip=5.0).
    v, f = _tooth()
    with pytest.raises(GuideWindowError, match="sleeve"):
        build_guide_with_windows(
            v, f, footprint=_fp(), sleeves=[sp], seats=None, windows=[win_at_rho(5.0 - 0.01)],
            thickness_mm=2.0, offset_mm=0.4, spacing_mm=0.3, bore_gap_mm=0.4, undercut="none",
            axis_unit_tol=1e-6, max_grid_bound_fraction=1.0,
        )


def test_thin_wall_2_59_below_2_60_fail_closed_no_junk_stl(tmp_path):
    """Wall 2.59 mm < 2.60 mm must fail-closed on STL read-back and leave zero junk STL files."""
    win = WindowSpec(window_matrix((0.0, 0.0, -1.4), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), (3.0, 3.0, 10.0))
    body = _build(windows=[win], thickness_mm=2.59, spacing_mm=0.3)
    stl_path = tmp_path / "thin.stl"
    write_guide_body_stl(stl_path, body)

    with pytest.raises(GuideWindowError, match="mỏng"):
        measure_window_stl(stl_path, body, [win], [_sleeve()], minimum_clearance_mm=1.0, minimum_wall_mm=2.60)

    # Simulate InspectionDraft.export rejecting thin wall and leaving target dir untouched.
    out_dir = tmp_path / "export_out"
    sp = _sleeve()
    fake_prepared = SimpleNamespace(
        guide=SimpleNamespace(body=body, windows=(win,)),
        metadata={"review_status": "draft"},
        recheck=lambda: {"jaw_orientation": {"status": "CONSISTENT"}},
    )
    draft = InspectionDraft(fake_prepared, (sp,), clearance=1.0, wall=2.60, fdis=(45,))
    with pytest.raises(GuideWindowError, match="mỏng"):
        draft.export(out_dir)
    assert not out_dir.exists()
    assert not any(p.name != "thin.stl" for p in tmp_path.iterdir())


def test_edge_notch_euler_0_blocked(tmp_path):
    """Window cutting through outer margin creates a watertight notch (Euler=0, not -2) -> blocked."""
    notch = WindowSpec(window_matrix((0.0, 6.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), (4.0, 6.0, 16.0))
    # V2-121 P2-2: direct build_guide_body now fails closed on exterior rim notches (genus 1 != 2).
    with pytest.raises(GuideBodyError):
        _build(windows=[notch], spacing_mm=0.3)
    # Downstream STL inspection still blocks any Euler=0 mesh passed directly with an inspection window.
    body = _build(windows=(), spacing_mm=0.3)
    rep = mesh_topology_report(body.vertices, body.faces)
    assert rep.is_closed_manifold and rep.n_components == 1 and rep.euler_characteristic == 0
    stl_path = tmp_path / "notch.stl"
    write_guide_body_stl(stl_path, body)
    body_1w = replace(body, params={**body.params, "n_windows": 1}, checks={**body.checks, "n_windows": 1})
    with pytest.raises(GuideWindowError, match="Euler=0"):
        measure_window_stl(stl_path, body_1w, [notch], [_sleeve()], minimum_clearance_mm=1.0, minimum_wall_mm=1.0)


def test_missing_implant_fdi_and_start_index_warning():
    """Missing/invalid implant_fdi fails closed; legacy start_index emits DeprecationWarning."""
    teeth = (
        ToothLandmarks(46, (-3.0, 0.0, 0.0), (3.0, 0.0, 0.0)),
        ToothLandmarks(45, (4.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
    )
    with pytest.raises(GuideWindowError):
        auto_window_specs(teeth, guide_thickness_mm=2.0, endo_thickness_mm=0.5, every_x_tooth=1, up_axis_lps=(0, 0, 1))
    with pytest.raises(GuideWindowError):
        auto_window_specs(
            teeth, guide_thickness_mm=2.0, endo_thickness_mm=0.5, every_x_tooth=1,
            up_axis_lps=(0, 0, 1), implant_fdi=[],
        )
    for bad_fdi in ((16,), (19,), (51,), (0,)):
        with pytest.raises(GuideWindowError):
            auto_window_specs(
                teeth, guide_thickness_mm=2.0, endo_thickness_mm=0.5, every_x_tooth=1,
                up_axis_lps=(0, 0, 1), implant_fdi=bad_fdi,
            )
    with pytest.warns(DeprecationWarning, match="implant_fdi"):
        auto_window_specs(
            teeth, guide_thickness_mm=2.0, endo_thickness_mm=0.5, every_x_tooth=1,
            up_axis_lps=(0, 0, 1), start_index=0,
        )

    # GuideWindowStep.prepare_inspection enforces jaw-matched implant_fdi and valid reference FDI.
    v, f = _tooth()
    plan = ImplantPlan("standard", 4.0, 10.0, (12.0, 0.0, 4.0), (0.0, 0.0, 1.0), "none")
    settings_lower = GuidePipelineSettings("lower", 0.5, 0.05, 0.25, 1e-6, 1.0)
    win_ok = WindowDraft(1, (0.0, 0.0, -1.4), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (2.0, 2.0, 6.0), "manual", "user", fdi=45)
    win_no_fdi = replace(win_ok, fdi=None)
    win_wrong_jaw = replace(win_ok, fdi=15)
    win_same_fdi = replace(win_ok, fdi=46)
    opts = SimpleNamespace(postprocess=lambda _s, _p: {})

    with pytest.raises(GuideWindowStepError, match="FDI"):
        GuideWindowStep.prepare_inspection((v, f), plan, v, settings_lower, opts, [win_ok], 16, 1.0, 2.60)
    for bad_win in (win_no_fdi, win_wrong_jaw, win_same_fdi):
        with pytest.raises(GuideWindowStepError):
            GuideWindowStep.prepare_inspection((v, f), plan, v, settings_lower, opts, [bad_win], 46, 1.0, 2.60)


def test_flipped_jaw_and_inverted_faces_fail_closed_no_junk_stl(tmp_path):
    """Flipped jaw orientation or inverted triangle winding fails closed without writing junk STL."""
    v, f = _tooth()
    f_inv = f[:, [0, 2, 1]]
    win = WindowSpec(window_matrix((0.0, 0.0, -1.4), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), (3.0, 3.0, 10.0))

    # 1. Inverted mesh faces rejected in build_guide_with_windows and measure_window_stl.
    with pytest.raises(GuideBodyError):
        build_guide_with_windows(
            v, f_inv, footprint=_fp(), sleeves=[_sleeve()], seats=None, windows=[win],
            thickness_mm=2.0, offset_mm=0.4, spacing_mm=0.3, bore_gap_mm=0.4, undercut="none",
            axis_unit_tol=1e-6, max_grid_bound_fraction=1.0,
        )
    body = _build(windows=[win], spacing_mm=0.3)
    bad_stl = tmp_path / "inverted.stl"
    write_guide_body_stl(bad_stl, replace(body, faces=body.faces[:, [0, 2, 1]]))
    with pytest.raises(GuideWindowError, match="Euler"):
        measure_window_stl(bad_stl, body, [win], [_sleeve()], minimum_clearance_mm=1.0, minimum_wall_mm=1.0)

    # 2. Flipped jaw in prepare_inspection fails closed before staging any files.
    plan_lower = ImplantPlan("standard", 4.0, 10.0, (12.0, 0.0, 4.0), (0.0, 0.0, 1.0), "none")
    settings_upper = GuidePipelineSettings("upper", 0.5, 0.05, 0.25, 1e-6, 1.0)
    win_upper = WindowDraft(1, (0.0, 0.0, -1.4), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (2.0, 2.0, 6.0), "manual", "user", fdi=15)
    opts = SimpleNamespace(postprocess=lambda _s, _p: {})
    with pytest.raises(GuideWindowStepError):
        GuideWindowStep.prepare_inspection((v, f), plan_lower, v, settings_upper, opts, [win_upper], 16, 1.0, 2.60)

    # 3. Export atomic cleanup when recheck detects jaw mismatch.
    export_root = tmp_path / "clean_export"
    export_root.mkdir()
    target = export_root / "guide-windows-test"
    def fail_recheck():
        raise GuidePipelineError("Hướng implant hoặc mô hình không khớp hàm upper")
    draft = InspectionDraft(
        SimpleNamespace(guide=SimpleNamespace(body=body, windows=(win,)), metadata={}, recheck=fail_recheck),
        (_sleeve(),), clearance=1.0, wall=2.60, fdis=(15,),
    )
    with pytest.raises(GuidePipelineError, match="không khớp hàm"):
        draft.export(target)
    assert not target.exists()
    assert list(export_root.iterdir()) == []


def test_panel_and_step_invalidate_on_window_or_pose_change_and_never_approve_review_graph(tmp_path):
    """Changing window params or implant pose invalidates stale results; ReviewGraph stays unapproved."""
    # Fake MRML scene & node to verify preview_node removal on invalidation.
    class FakeScene:
        def __init__(self):
            self.nodes = []

        def RemoveNode(self, node):
            if node in self.nodes:
                self.nodes.remove(node)
            node._scene = None

    class FakeNode:
        def __init__(self, scene):
            self._scene = scene
            scene.nodes.append(self)

        def GetScene(self):
            return self._scene

    scene = FakeScene()
    step = GuideWindowStep()
    ctx = synthetic_demo_context()
    d = step.add_window((0.0, 0.0, -1.4), x_axis_lps=(1.0, 0.0, 0.0), up_axis_lps=(0.0, 0.0, 1.0), size_mm=(4.0, 8.0, 4.0))
    res = step.build(ctx)
    node1 = FakeNode(scene)
    step.preview_node = node1
    step.last_export = {"min_wall_stl_mm": 2.65}
    rev0 = step.revision
    assert step.last_result is res and step.review_status == "draft"

    # Mutating window size invalidates cached build, export, and MRML preview node.
    step.set_size(d.window_id, (3.0, 8.0, 4.0))
    assert step.revision == rev0 + 1
    assert step.last_result is None and step.last_export is None
    assert step.preview_node is None and node1 not in scene.nodes

    # ReviewGraph remains untouched and mark_approved is permanently blocked.
    graph = ReviewGraph()
    with pytest.raises(GuideWindowStepError):
        step.mark_approved("clinician-1")
    assert all(a.state != "approved" for a in graph.a.values())

    # GuideWindowPanel rejects stale _draft when window params OR pose/clearance/wall change.
    pose_state = {"val": ("pose_v1", 0.0)}
    session = SimpleNamespace(
        demo_bundle=SimpleNamespace(pathway="mandible"),
        layers=SimpleNamespace(mode="clinician"),
        gate=SimpleNamespace(is_intake_blocked=False, graph=graph),
        is_real_case=lambda: True,
        current_real_pose=lambda: pose_state["val"],
        real_fdi_confirmed=46,
    )
    # V2-166 (468cebb2): panels refuse AI/unidentified actors before editing windows; bind a synthetic clinician.
    guide = SimpleNamespace(session=session, _export_key=lambda: (pose_state["val"], 46),
                            actor_provider=lambda: "clinician-1")

    class SpinStub:
        def __init__(self, value):
            self.value = value

        def setValue(self, v):
            self.value = v

    class BtnStub:
        def __init__(self):
            self.enabled = True

        def setEnabled(self, flag):
            self.enabled = flag

    panel = GuideWindowPanel(step=step, guide_provider=lambda: guide)
    panel.widget = object()
    panel.implant_combo = SimpleNamespace(currentData=46)
    panel.clearance_spin = SpinStub(1.0)
    panel.wall_spin = SpinStub(2.60)
    panel.arch_margin_spin = SpinStub(16.0)
    panel.size_spins = [SpinStub(2.0), SpinStub(2.0), SpinStub(12.0)]
    panel.export_btn = BtnStub()
    panel.build_btn = BtnStub()
    panel._timer = SimpleNamespace(start=lambda: None, stop=lambda: None)
    panel.output_dir_provider = lambda: str(tmp_path)

    def seed_preview():
        node = FakeNode(scene)
        step.preview_node = node
        step.last_result = res
        panel._draft = SimpleNamespace(write=lambda _p: {})
        panel._preview_key = panel._key(guide)
        panel.export_btn.setEnabled(True)
        return node

    # Case 1: window parameter changed after preview -> export fails closed & clears draft/preview.
    n_win = seed_preview()
    panel.size_spins[0].setValue(2.5)
    msg = panel.on_apply_size()
    assert "Đã đổi" in msg
    assert step.preview_node is None and n_win not in scene.nodes
    msg_exp = panel.on_export()
    assert "Cần xem trước" in msg_exp
    assert panel._draft is None and panel._preview_key is None and not panel.export_btn.enabled

    # Case 2: implant pose changed after preview -> export fails closed & clears draft/preview.
    n_pose = seed_preview()
    pose_state["val"] = ("pose_v2", 1.5)
    msg_pose = panel.on_export()
    assert "Cần xem trước" in msg_pose
    assert panel._draft is None and panel._preview_key is None
    assert step.preview_node is None and n_pose not in scene.nodes and not panel.export_btn.enabled

    # Case 3: clearance/wall/arch_margin spinbox changed while job in flight -> _poll rejects & clears.
    n_spin = seed_preview()
    panel._draft = None
    panel._job = SimpleNamespace(done=lambda: True, result=lambda: SimpleNamespace(prepared=SimpleNamespace(guide=res)))
    panel.clearance_spin.setValue(1.5)
    panel._poll()
    assert panel._draft is None and panel._preview_key is None
    assert step.preview_node is None and n_spin not in scene.nodes
    assert all(a.state != "approved" for a in graph.a.values())
