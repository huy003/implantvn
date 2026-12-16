"""WP V2-73 tests: deterministic 3x3x2 VNS gap seed search & F06-compliant 3-layer GV profile.

100% synthetic analytical & adversarial tests in CBCT_LPS (mm):
- 3x3x2 deterministic local gap seed search (off-ridge recovery, SE(3) invariance at ||t||=1000 mm,
  gap-corridor clamping, fail-closed NO_MEASURABLE_SEED, immediate cancellation, L8/ReviewGraph untouched)
- EditPose.same_as V2-61 invariants preserved (graft_type & implant_kind)
- 11-depth x 3-concentric-layer uncalibrated GV profile (trilinear exactness on linear & radial fields
  under SE(3) with ||t||=1000 mm to < 1e-9, fail-closed on NaN/Inf/OOB/reflected frames)
- Strict F06 counterexample check: 0 forbidden strings (HU/Hounsfield/Misch/D1..D4) in every
  bone_quality and ResliceMeasurePanel output, explicit "GV chưa hiệu chuẩn", no !important QSS,
  clean observer disposal, ReviewGraph immutable.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
import math
from pathlib import Path
import re
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.bone_quality import (
    CONCENTRIC_GV_LAYER_LABELS_VI,
    CONCENTRIC_GV_LAYER_RATIOS,
    GRAY_VALUE_LABEL,
    UNCALIBRATED_GV_UNIT,
    BoneQualityError,
    ConcentricGvProfile,
    implant_concentric_gv_profile,
    reject_quantitative_density,
    trilinear_sample_gv,
)
from ivn.frames import FrameError
from ivn.plan_default import build_bsr_vns_config, build_refine_config, load_planning_presets
from ivn.plan_refine import RefineError
from ivn.vns_refine import (
    GAP_SEED_GRID_SHAPE,
    default_gap_seed_offsets,
    preview_pose_vns,
    search_local_gap_seed,
)

_REPO = Path(__file__).resolve().parents[1]
_EXT = str(_REPO / "slicer" / "ImplantVN")
if _EXT not in sys.path:
    sys.path.insert(0, _EXT)

from ImplantVNLib.logic import implant_edit as edit, reg_step  # noqa: E402
from ImplantVNLib.logic.reslice_measure_step import register_reslice_measure_step  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import reslice_measure_panel as ui_reslice  # noqa: E402
from ImplantVNLib.ui.implant_edit import ImplantEditPanel  # noqa: E402


_F06_FORBIDDEN_RE = re.compile(
    r"(?<![A-Za-z])(?:hu|hounsfield|misch)(?![A-Za-z])|(?<![A-Za-z0-9])d[\s_-]?[1-4](?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _assert_no_f06_forbidden(text: str, *, context: str = "") -> None:
    match = _F06_FORBIDDEN_RE.search(text)
    assert match is None, f"F06 violation ({match.group(0)!r}) in {context}: {text!r}"


def _rigid_transform_1000mm(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=seed).as_matrix()
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    trans = direction * 1000.0
    assert math.isclose(float(np.linalg.norm(trans)), 1000.0, rel_tol=0.0, abs_tol=1e-9)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    return rot, trans, mat


def _presets_mandible():
    presets = load_planning_presets()
    return build_refine_config(presets, "mandible"), build_bsr_vns_config(presets)


# ---------------------------------------------------------------------------
# 1. Deterministic 3x3x2 VNS Local Gap Seed Search
# ---------------------------------------------------------------------------


def _analytic_ridge_measure(origin0: np.ndarray, basis0: tuple[np.ndarray, np.ndarray, np.ndarray],
                            rot: np.ndarray, trans: np.ndarray,
                            *, bone_center_local: tuple[float, float, float] = (1.5, -2.0, -1.0),
                            half_extents: tuple[float, float, float] = (1.8, 1.4, 2.2)):
    """Analytic bone ridge box in local (axial, bl, md) coordinates transformed rigidly by (rot, trans)."""
    b0, m0, a0 = basis0
    B_world = np.column_stack((rot @ a0, rot @ b0, rot @ m0))  # columns: (axis, bl, md) in world
    p0_world = rot @ origin0 + trans
    c_loc = np.asarray(bone_center_local, dtype=np.float64)
    h_loc = np.asarray(half_extents, dtype=np.float64)

    def measure(platform, direction):
        p = np.asarray(platform, dtype=np.float64)
        d = np.asarray(direction, dtype=np.float64)
        loc = B_world.T @ (p - p0_world)  # (da, db, dm)
        # Require platform inside bone ridge box; small tilt allowed.
        delta = np.abs(loc - c_loc)
        if np.any(delta > h_loc):
            return {}
        # Smooth analytical wall margin maximized at c_loc and aligned axis.
        wall = float(min(h_loc[1] - delta[1], h_loc[2] - delta[2]) - 0.1 * delta[0])
        axis_align = float(np.dot(d, B_world[:, 0]))
        wall -= 2.0 * max(0.0, 1.0 - axis_align)
        canal_clear = float(4.5 - 0.25 * loc[0])
        return {
            "min_bone_wall_mm": wall,
            "min_ridge_width_mm": wall * 2.0 + 3.0,
            "collision_canal": False,
            "clearance_canal_mm": canal_clear,
        }

    return measure


def test_vns_gap_seed_3x3x2_recovers_off_ridge_origin():
    cfg, vns_cfg = _presets_mandible()
    origin = np.array([10.0, -20.0, 30.0])
    basis = (np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]))
    measure = _analytic_ridge_measure(origin, basis, np.eye(3), np.zeros(3))

    # Origin itself sits off the ridge margin -> unmeasurable.
    assert measure(origin, basis[2]) == {}

    res = preview_pose_vns(origin, basis, measure, cfg, vns_cfg)
    assert res["status"] == "ESTIMATED"
    assert res["label"] == "ESTIMATED"
    assert res["review_status"] == "draft_ai"
    assert res["requires_doctor_confirmation"] is True
    assert res["safety"] == "UNKNOWN"
    assert res["density_penalty_applied"] is False
    assert res["seed_search"]["grid_shape"] == GAP_SEED_GRID_SHAPE == (3, 3, 2)
    assert res["seed_search"]["used"] is True
    assert res["seed_search"]["found"] is True
    assert res["seed_search"]["evaluations"] == 17  # 18 grid points minus origin already probed
    assert res["seed_search"]["valid_candidates"] >= 1
    assert res["suggestion"] is not None
    assert set(res["suggestion"].keys()) == {"platform_lps", "axis_lps"}
    sugg_metrics = measure(res["suggestion"]["platform_lps"], res["suggestion"]["axis_lps"])
    assert sugg_metrics["min_bone_wall_mm"] > 0.0
    assert sugg_metrics["collision_canal"] is False


@pytest.mark.parametrize("seed", [11, 29, 73])
def test_vns_gap_seed_is_deterministic_and_se3_invariant_1000mm(seed: int):
    cfg, vns_cfg = _presets_mandible()
    origin0 = np.array([4.5, -7.25, 12.0])
    basis0 = (np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]))
    # Symmetric bone slab along md so ties occur and must break deterministically under SE(3).
    m0 = _analytic_ridge_measure(
        origin0, basis0, np.eye(3), np.zeros(3),
        bone_center_local=(1.5, -2.0, 0.0), half_extents=(1.6, 1.2, 2.5),
    )
    ref_seed = search_local_gap_seed(origin0, basis0, m0, cfg, vns_cfg)
    ref_vns = preview_pose_vns(origin0, basis0, m0, cfg, vns_cfg)
    assert ref_seed["found"] and ref_vns["status"] == "ESTIMATED"

    rot, trans, _ = _rigid_transform_1000mm(seed)
    origin_t = rot @ origin0 + trans
    basis_t = tuple(rot @ v for v in basis0)
    mt = _analytic_ridge_measure(
        origin0, basis0, rot, trans,
        bone_center_local=(1.5, -2.0, 0.0), half_extents=(1.6, 1.2, 2.5),
    )
    got_seed = search_local_gap_seed(origin_t, basis_t, mt, cfg, vns_cfg)
    got_vns = preview_pose_vns(origin_t, basis_t, mt, cfg, vns_cfg)

    assert got_seed["found"] is True
    assert got_seed["offset_local_mm"] == ref_seed["offset_local_mm"]
    assert got_seed["evaluations"] == ref_seed["evaluations"]
    np.testing.assert_allclose(got_seed["platform_lps"], rot @ ref_seed["platform_lps"] + trans, atol=1e-9, rtol=0.0)

    assert got_vns["status"] == ref_vns["status"] == "ESTIMATED"
    assert got_vns["evaluations"] == ref_vns["evaluations"]
    assert got_vns["seed_search"]["offset_local_mm"] == ref_vns["seed_search"]["offset_local_mm"]
    np.testing.assert_allclose(
        got_vns["suggestion"]["platform_lps"],
        rot @ np.asarray(ref_vns["suggestion"]["platform_lps"]) + trans,
        atol=1e-9, rtol=0.0,
    )
    np.testing.assert_allclose(
        got_vns["suggestion"]["axis_lps"],
        rot @ np.asarray(ref_vns["suggestion"]["axis_lps"]),
        atol=1e-9, rtol=0.0,
    )


def test_vns_gap_seed_fails_closed_no_bone_and_respects_gap_corridor():
    cfg, vns_cfg = _presets_mandible()
    origin = np.array([0.0, 0.0, 0.0])
    basis = (np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]))

    # 1. No bone anywhere -> strict fail-closed NO_MEASURABLE_SEED after all 18 (3x3x2) probes.
    res_empty = preview_pose_vns(origin, basis, lambda *_: {}, cfg, vns_cfg)
    assert res_empty["status"] == "NO_MEASURABLE_SEED"
    assert res_empty["suggestion"] is None
    assert res_empty["safety"] == "UNKNOWN"
    assert res_empty["evaluations"] == 18
    assert res_empty["seed_search"]["used"] is True
    assert res_empty["seed_search"]["found"] is False
    assert res_empty["seed_search"]["valid_candidates"] == 0

    # 2. Bone only exists outside the valid tooth-gap corridor md in [-0.6, +0.6] -> MUST fail closed.
    probed_dm: list[float] = []

    def outside_gap_measure(platform, _direction):
        dm = float(np.dot(platform, basis[1]))
        probed_dm.append(dm)
        if dm <= -1.2:
            return {"min_bone_wall_mm": 1.5, "collision_canal": False, "clearance_canal_mm": 4.0}
        return {}

    res_clamped = preview_pose_vns(origin, basis, outside_gap_measure, cfg, vns_cfg, md_bounds_mm=(-0.6, 0.6))
    assert res_clamped["status"] == "NO_MEASURABLE_SEED"
    assert res_clamped["suggestion"] is None
    assert all(-0.6 - 1e-9 <= dm <= 0.6 + 1e-9 for dm in probed_dm)

    # 3. Invalid offsets / bounds / reflected basis fail closed before measurement.
    with pytest.raises(FrameError):
        search_local_gap_seed(origin, np.diag([1.0, 1.0, -1.0]), lambda *_: pytest.fail("must not call"), cfg, vns_cfg)
    with pytest.raises(RefineError):
        default_gap_seed_offsets(cfg, vns_cfg, md_bounds_mm=(1.0, -1.0))
    with pytest.raises(RefineError):
        search_local_gap_seed(origin, basis, lambda *_: {}, cfg, vns_cfg, seed_search_offsets=((np.nan,), (0.0,), (0.0,)))


def test_autoplan_gap_seed_on_synthetic_real_bundle_cancel_and_immutability(monkeypatch):
    # Synthetic mandible volume (spacing 0.5 mm) where bone ridge is shifted by db=-2.0 mm, da=+1.0 mm
    # from the initial crestal pose, with adjacent teeth defining a gap corridor in md in [-2.2, +2.2].
    shape = (48, 48, 48)
    spacing = 0.5
    affine = np.diag([spacing, spacing, spacing, 1.0])
    vol_data = np.zeros(shape, dtype=np.int16)
    k, j, i = np.indices(shape)
    x = i * spacing
    y = j * spacing
    z = k * spacing
    # Bone column centered around x=10.0, y=12.0, z in [1.0, 14.0] (platform at x=12.0, y=12.0, z=14.0 -> off ridge!)
    bone = (x >= 7.0) & (x <= 13.0) & (y >= 8.0) & (y <= 16.0) & (z >= 1.0) & (z <= 13.2)
    canal = (x >= 9.0) & (x <= 11.0) & (y >= 8.0) & (y <= 16.0) & (z >= 0.5) & (z <= 1.5)
    vol_data[bone] = 600

    # Adjacent teeth points along +y and -y beyond +/-2.5 mm from origin (12, 12, 14)
    # Center of teeth mean at x=6.0 so radial +bl points toward +x!
    ty_neg = np.column_stack([np.full(20, 6.0), np.linspace(5.0, 9.2, 20), np.full(20, 14.5)])
    ty_pos = np.column_stack([np.full(20, 6.0), np.linspace(14.8, 19.0, 20), np.full(20, 14.5)])
    teeth_pts = np.vstack([ty_neg, ty_pos])
    monkeypatch.setattr(reg_step, "teeth_target_from_bundle", lambda *_: (teeth_pts, None, {}))

    bundle = SimpleNamespace(
        case_key="real_lower",
        is_real=True,
        case_id="SYNTH-V273-GAP",
        site_fdi=None,
        pathway="mandible",
        volume_data=vol_data,
        volume_affine_lps=affine,
        masks={"mandible": bone, "mandibular_canal": canal},
    )
    session = ShellSession(workflow_mode="demo")
    session.load_demo_bundle(bundle)
    session.select_step(7)
    panel = ImplantEditPanel(session, lambda: "", lambda: None)
    editor = panel._ensure_editor()
    # Initial pose sits at crestal edge z=14.0 (above bone top 13.2) and x=12.0 (near buccal edge)
    pose0 = edit.EditPose((12.0, 12.0, 14.0), (0.0, 0.0, -1.0), 3.5, 9.0)
    editor.restore_pose(pose0)

    graph = session.gate.graph
    snap_before = ({key: (a.state, a.version) for key, a in graph.a.items()}, len(graph.log))

    # 1. Immediate cancellation during 3x3x2 seed search raises CancelledError cleanly.
    cancelled = Event()
    cancelled.set()
    job = edit.prepare_autoplan(session, editor, cancelled=cancelled)
    with pytest.raises(CancelledError):
        job()
    assert session.real_seed is None
    assert editor.current_pose == pose0
    assert ({key: (a.state, a.version) for key, a in graph.a.items()}, len(graph.log)) == snap_before

    # 2. Uncancelled run recovers a valid seed via 3x3x2 search and refines with VNS without mutating L8/ReviewGraph.
    res = edit.preview_autoplan(session, editor)
    assert res["status"] == "ESTIMATED"
    assert res["label"] == "ESTIMATED"
    assert res["review_status"] == "draft_ai"
    assert res["safety"] == "UNKNOWN"
    assert res["seed_search"]["used"] is True
    assert res["seed_search"]["found"] is True
    assert res["suggestion"] is not None
    # Suggestion stayed strictly inside the mesiodistal gap corridor around y=12.0.
    assert abs(res["suggestion"]["platform_lps"][1] - 12.0) <= 2.7
    assert editor.current_pose == pose0
    assert session.real_seed is None
    assert session.plan_edit is None
    assert not editor.ledger
    assert ({key: (a.state, a.version) for key, a in graph.a.items()}, len(graph.log)) == snap_before


def test_edit_pose_same_as_v261_invariants_preserved():
    base = edit.EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref="REF-4010", graft_type="none")
    assert base.same_as(base.replaced()) is True
    assert base.same_as(base.replaced(graft_type="gbr")) is False
    assert base.same_as(base.replaced(graft_type="sinus_lift")) is False
    tagged_std = SimpleNamespace(**vars(base), implant_kind="standard")
    tagged_narrow = SimpleNamespace(**vars(base), implant_kind="narrow")
    assert base.same_as(tagged_std) is True
    assert edit.EditPose.same_as(tagged_std, tagged_std) is True
    assert edit.EditPose.same_as(tagged_std, tagged_narrow) is False


# ---------------------------------------------------------------------------
# 2. 11-Depth x 3-Concentric-Layer Uncalibrated GV Profile (F06)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [3, 17, 42])
def test_concentric_gv_profile_linear_field_analytic_under_se3_1000mm(seed: int):
    # Oblique anisotropic voxel grid transformed by arbitrary SE(3) with ||t|| = 1000 mm.
    shape = (45, 41, 39)
    spacing = (0.35, 0.45, 0.55)
    rot_grid = Rotation.random(random_state=seed + 100).as_matrix()
    affine0 = np.eye(4, dtype=np.float64)
    affine0[:3, :3] = rot_grid * np.asarray(spacing)
    affine0[:3, 3] = -affine0[:3, :3] @ ((np.asarray(shape[::-1], dtype=np.float64) - 1.0) / 2.0)

    rot_se3, trans_se3, T_se3 = _rigid_transform_1000mm(seed)
    affine_t = T_se3 @ affine0

    # Linear field f(p) = g0 + w . p in transformed world coordinates.
    w = np.array([1.75, -2.3, 0.95], dtype=np.float64)
    g0 = 240.0
    k, j, i = np.indices(shape)
    ijk = np.stack([i, j, k], axis=-1).reshape(-1, 3).astype(np.float64)
    pts_world = ijk @ affine_t[:3, :3].T + affine_t[:3, 3]
    vol_data = (g0 + pts_world @ w).reshape(shape)

    frame0 = np.eye(4, dtype=np.float64)
    frame0[:3, :3] = Rotation.random(random_state=seed + 200).as_matrix()
    frame0[:3, 3] = -4.0 * frame0[:3, 2]
    frame_t = T_se3 @ frame0

    length_mm, diameter_mm = 8.0, 4.0
    prof = implant_concentric_gv_profile(vol_data, affine_t, frame_t, length_mm, diameter_mm)
    assert isinstance(prof, ConcentricGvProfile)
    assert len(prof.depths_mm) == 11
    assert len(prof.axis_gv) == len(prof.mid_ring_gv) == len(prof.outer_ring_gv) == 11
    assert prof.depths_mm == pytest.approx(np.linspace(0.0, length_mm, 11), abs=1e-12)
    assert prof.mid_radius_mm == pytest.approx(0.6 * (diameter_mm / 2.0), abs=1e-12)
    assert prof.outer_radius_mm == pytest.approx(1.0 * (diameter_mm / 2.0), abs=1e-12)
    assert prof.layer_ratios == CONCENTRIC_GV_LAYER_RATIOS == (0.0, 0.6, 1.0)
    assert prof.calibrated is False
    assert prof.requires_doctor_confirmation is True

    origin_t = frame_t[:3, 3]
    axis_t = frame_t[:3, 2]
    expected = [float(g0 + (origin_t + d * axis_t) @ w) for d in prof.depths_mm]
    # Opposite points on each concentric ring cancel the linear radial gradient exactly.
    np.testing.assert_allclose(prof.axis_gv, expected, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(prof.mid_ring_gv, expected, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(prof.outer_ring_gv, expected, atol=1e-9, rtol=0.0)


@pytest.mark.parametrize("seed", [5, 19, 61])
def test_concentric_gv_profile_radial_field_analytic_and_se3_1000mm(seed: int):
    # 1. Analytical radial + axial field aligned with grid axes and rigidly transformed by ||t|| = 1000 mm.
    shape = (41, 41, 41)  # odd -> origin (20, 20, 20) is exact voxel center
    h = 0.5
    affine0 = np.diag([h, h, h, 1.0])
    affine0[:3, 3] = np.array([-10.0, -10.0, -2.0])  # x, y in [-10, 10], z in [-2, 18]
    k, j, i = np.indices(shape)
    x = i * h - 10.0
    y = j * h - 10.0
    z = k * h - 2.0
    # Piecewise-linear radial function along +/-x, +/-y axes (exact under trilinear interpolation!)
    radial_lin = 120.0 + 18.0 * z + 250.0 * (np.abs(x) + np.abs(y))

    frame0 = np.eye(4, dtype=np.float64)  # u=x, v=y, axis=z, origin=(0,0,0)
    length_mm, diameter_mm = 10.0, 5.0  # R = 2.5 -> 0.6*R = 1.5, 1.0*R = 2.5
    _, _, T_se3 = _rigid_transform_1000mm(seed)
    prof = implant_concentric_gv_profile(radial_lin, T_se3 @ affine0, T_se3 @ frame0, length_mm, diameter_mm)

    depths = np.linspace(0.0, length_mm, 11)
    r_mid = 0.6 * (diameter_mm / 2.0)
    r_outer = 1.0 * (diameter_mm / 2.0)
    np.testing.assert_allclose(prof.axis_gv, 120.0 + 18.0 * depths, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(prof.mid_ring_gv, 120.0 + 18.0 * depths + 250.0 * r_mid, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(prof.outer_ring_gv, 120.0 + 18.0 * depths + 250.0 * r_outer, atol=1e-9, rtol=0.0)

    # 2. Concentric 3-shell radial field + quadratic radial field: exact SE(3) invariance at ||t|| = 1000 mm.
    r_xy = np.hypot(x, y)
    shells = np.where(r_xy < 0.75, 100.0, np.where(r_xy < 2.0, 450.0, 1100.0))
    prof_shells_0 = implant_concentric_gv_profile(shells, affine0, frame0, length_mm, diameter_mm)
    prof_shells_t = implant_concentric_gv_profile(shells, T_se3 @ affine0, T_se3 @ frame0, length_mm, diameter_mm)
    np.testing.assert_allclose(prof_shells_t.axis_gv, 100.0, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(prof_shells_t.mid_ring_gv, 450.0, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(prof_shells_t.outer_ring_gv, 1100.0, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(prof_shells_t.axis_gv, prof_shells_0.axis_gv, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(prof_shells_t.mid_ring_gv, prof_shells_0.mid_ring_gv, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(prof_shells_t.outer_ring_gv, prof_shells_0.outer_ring_gv, atol=1e-9, rtol=0.0)

    quad = 300.0 + 35.0 * (x * x + y * y) - 9.0 * z
    q0 = implant_concentric_gv_profile(quad, affine0, frame0, length_mm, diameter_mm, ring_samples=8)
    qt = implant_concentric_gv_profile(quad, T_se3 @ affine0, T_se3 @ frame0, length_mm, diameter_mm, ring_samples=8)
    np.testing.assert_allclose(qt.axis_gv, q0.axis_gv, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(qt.mid_ring_gv, q0.mid_ring_gv, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(qt.outer_ring_gv, q0.outer_ring_gv, atol=1e-9, rtol=0.0)


def test_concentric_gv_profile_fails_closed_on_nan_inf_oob_and_bad_inputs():
    data = np.full((25, 25, 25), 500.0, dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    frame = np.eye(4, dtype=np.float64)
    frame[:3, 3] = (12.0, 12.0, 2.0)

    # Sanity check: valid inside FOV.
    ok = implant_concentric_gv_profile(data, affine, frame, 10.0, 4.0)
    assert ok.axis_gv[0] == pytest.approx(500.0)

    # 1. Outer shell (r = 1.0 * R = 2.0 mm) hits NaN while axis & mid ring (1.2 mm) stay finite -> fail closed!
    bad_nan = data.copy()
    bad_nan[7, 12, 14] = np.nan  # i=14 is +2.0 mm along u from i=12 at depth z=5 (k=7)
    with pytest.raises(BoneQualityError):
        implant_concentric_gv_profile(bad_nan, affine, frame, 10.0, 4.0)

    # 2. +Inf on mid ring -> fail closed!
    bad_inf = data.copy()
    bad_inf[4, 12, 13] = np.inf
    with pytest.raises(BoneQualityError):
        implant_concentric_gv_profile(bad_inf, affine, frame, 10.0, 4.0)

    # 3. Only outer shell (r = 2.0 mm) leaves FOV (i=1.5 -> i - 2.0 = -0.5 < 0), while axis & mid ring are in FOV!
    edge_frame = frame.copy()
    edge_frame[:3, 3] = (1.5, 12.0, 2.0)
    with pytest.raises(BoneQualityError):
        implant_concentric_gv_profile(data, affine, edge_frame, 10.0, 4.0)

    # 4. Reflected affine / reflected implant pose / bad dimensions / bad dtypes -> fail closed!
    with pytest.raises(FrameError):
        implant_concentric_gv_profile(data, np.diag([-1.0, 1.0, 1.0, 1.0]), frame, 10.0, 4.0)
    with pytest.raises(FrameError):
        implant_concentric_gv_profile(data, affine, np.diag([1.0, -1.0, 1.0, 1.0]), 10.0, 4.0)
    with pytest.raises(BoneQualityError):
        implant_concentric_gv_profile(data.astype(bool), affine, frame, 10.0, 4.0)
    for bad_l, bad_d in ((0.0, 4.0), (-2.0, 4.0), (True, 4.0), (10.0, np.nan), (10.0, np.inf)):
        with pytest.raises(BoneQualityError):
            implant_concentric_gv_profile(data, affine, frame, bad_l, bad_d)
    with pytest.raises(BoneQualityError):
        implant_concentric_gv_profile(data, affine, frame, 10.0, 4.0, n_depths=1)
    with pytest.raises(BoneQualityError):
        implant_concentric_gv_profile(data, affine, frame, 10.0, 4.0, ring_samples=2)
    with pytest.raises(BoneQualityError):
        trilinear_sample_gv(data, affine, np.array([[np.nan, 12.0, 2.0]]))


# ---------------------------------------------------------------------------
# 3. F06 Counterexample Proof & Step 5 ResliceMeasurePanel UI Lifecycle
# ---------------------------------------------------------------------------


def test_f06_zero_forbidden_strings_in_bone_quality_and_panel_outputs():
    data = np.full((25, 25, 25), 620.0, dtype=np.float64)
    k = np.indices((25, 25, 25))[0]
    data += k * 25.0
    frame = np.eye(4, dtype=np.float64)
    frame[:3, 3] = (12.0, 12.0, 2.0)

    prof = implant_concentric_gv_profile(data, np.eye(4), frame, 10.0, 4.0)
    payload = prof.to_dict()
    # Must pass the existing strict F06 quantitative-density gate without error!
    reject_quantitative_density(payload)

    texts = [
        GRAY_VALUE_LABEL,
        UNCALIBRATED_GV_UNIT,
        *CONCENTRIC_GV_LAYER_LABELS_VI,
        *ui_reslice.GV_PROFILE_TABLE_HEADERS_VI,
        ui_reslice._EMPTY_CONCENTRIC_SUMMARY_VI,
        ui_reslice.format_concentric_gv_summary(prof),
    ]
    rows = ui_reslice.format_concentric_gv_rows(prof)
    assert len(rows) == 11
    assert rows[-1]["depth_mm"].endswith("(chóp)")
    for row in rows:
        texts.extend(row.values())
    for key, val in payload.items():
        texts.append(str(key))
        if isinstance(val, str):
            texts.append(val)
        elif isinstance(val, list):
            texts.extend(str(item) for item in val)

    for text in texts:
        _assert_no_f06_forbidden(text, context="V2-73 F06 output")
    assert "GV chưa hiệu chuẩn" in UNCALIBRATED_GV_UNIT
    assert "uncalibrated GV" in UNCALIBRATED_GV_UNIT
    assert "GV chưa hiệu chuẩn" in ui_reslice.format_concentric_gv_summary(prof)

    # No !important in QSS anywhere in reslice_measure_panel.py
    panel_src = (_REPO / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "reslice_measure_panel.py").read_text(
        encoding="utf-8"
    )
    assert "!important" not in panel_src


class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: list = []

    def connect(self, cb) -> None:
        self._cbs.append(cb)


class _FakeWidget:
    def __init__(self, *args, **kwargs) -> None:
        self.text = str(args[0]) if args and isinstance(args[0], str) else ""
        self.plain_text = ""
        self.checked = False
        self.value = 0.0
        self.currentData = None
        self.toggled = _FakeSignal()
        self.valueChanged = _FakeSignal()
        self.clicked = _FakeSignal()
        self._items: list = []

    def setWordWrap(self, _v: bool) -> None:
        pass

    def setTextFormat(self, _f) -> None:
        pass

    def setText(self, text: str) -> None:
        self.text = str(text)

    def setPlainText(self, text: str) -> None:
        self.plain_text = str(text)

    def toPlainText(self) -> str:
        return self.plain_text

    def setReadOnly(self, _v: bool) -> None:
        pass

    def setPlaceholderText(self, _t: str) -> None:
        pass

    def setMaximumHeight(self, _h: int) -> None:
        pass

    def setMinimumHeight(self, _h: int) -> None:
        pass

    def setRange(self, *_a) -> None:
        pass

    def setSuffix(self, _s: str) -> None:
        pass

    def setKeyboardTracking(self, _v: bool) -> None:
        pass

    def setChecked(self, v: bool) -> None:
        self.checked = bool(v)

    def setValue(self, v: float) -> None:
        self.value = float(v)

    def clear(self) -> None:
        self.text = ""
        self.plain_text = ""

    def addItem(self, label: str, data=None) -> None:
        self._items.append((label, data))

    def setCurrentIndex(self, idx: int) -> None:
        if 0 <= idx < len(self._items):
            self.currentData = self._items[idx][1]


class _FakeTableItem:
    def __init__(self, text: str) -> None:
        self.text = str(text)


class _FakeTable(_FakeWidget):
    def __init__(self, rows: int, cols: int) -> None:
        super().__init__()
        self.row_count = rows
        self.col_count = cols
        self.headers: list[str] = []
        self.cells: dict[tuple[int, int], _FakeTableItem] = {}

    def setHorizontalHeaderLabels(self, labels) -> None:
        self.headers = list(labels)

    def setEditTriggers(self, _t) -> None:
        pass

    def setSelectionMode(self, _m) -> None:
        pass

    def setAlternatingRowColors(self, _v: bool) -> None:
        pass

    def verticalHeader(self):
        return SimpleNamespace(setVisible=lambda _v: None)

    def setRowCount(self, n: int) -> None:
        self.row_count = int(n)
        if n == 0:
            self.cells.clear()

    def setItem(self, r: int, c: int, item: _FakeTableItem) -> None:
        self.cells[(r, c)] = item


class _FakeQt:
    class Qt:
        PlainText = 0

    class QAbstractItemView:
        NoEditTriggers = 0
        NoSelection = 0

    class QFormLayout:
        def __init__(self, *_a) -> None:
            pass

        def addRow(self, *_a) -> None:
            pass

    QGroupBox = _FakeWidget
    QCheckBox = _FakeWidget
    QDoubleSpinBox = _FakeWidget
    QLabel = _FakeWidget
    QPushButton = _FakeWidget
    QPlainTextEdit = _FakeWidget
    QComboBox = _FakeWidget
    QTableWidget = _FakeTable
    QTableWidgetItem = _FakeTableItem


def test_reslice_measure_panel_3layer_ui_lifecycle_missing_data_and_review_graph(monkeypatch):
    monkeypatch.setitem(sys.modules, "qt", _FakeQt)

    vol_data = np.full((25, 25, 25), 400.0, dtype=np.float64)
    k = np.indices((25, 25, 25))[0]
    vol_data += 30.0 * k
    vol_node = object()

    session = ShellSession(workflow_mode="demo")
    bundle = SimpleNamespace(is_real=True, pathway="mandible")
    session.demo_bundle = bundle
    session.demo_scene = SimpleNamespace(volume_node=vol_node)
    pose = edit.EditPose((12.0, 12.0, 2.0), (0.0, 0.0, 1.0), 4.0, 10.0)
    current = {"pose": pose}

    step = register_reslice_measure_step(session, pose_provider=lambda: current["pose"])
    panel = ui_reslice.ResliceMeasurePanel(step, lambda: "BS-TEST")

    observers: dict[int, object] = {}
    next_tag = [1]

    def add_obs(_ev, cb, *_args):
        tag = next_tag[0]
        next_tag[0] += 1
        observers[tag] = cb
        return tag

    tf_node = SimpleNamespace(
        TransformModifiedEvent="tf_mod",
        AddObserver=add_obs,
        RemoveObserver=lambda tag: observers.pop(tag, None),
    )
    panel._preview_editor = lambda: SimpleNamespace(scene=SimpleNamespace(transform_node=tf_node))
    panel.refresh()
    assert len(observers) == 1

    # Mock slicer arrayFromVolume & volume_affine_lps
    fake_slicer = SimpleNamespace(
        util=SimpleNamespace(arrayFromVolume=lambda _v: vol_data),
        app=SimpleNamespace(applicationLogic=lambda: SimpleNamespace(
            GetSelectionNode=lambda: SimpleNamespace(GetActivePlaceNodeID=lambda: ""),
            GetInteractionNode=lambda: SimpleNamespace(SwitchToViewTransformMode=lambda: None),
        )),
    )
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    monkeypatch.setattr(ui_reslice, "volume_affine_lps", lambda node: np.eye(4) if node is vol_node else (_ for _ in ()).throw(ui_reslice.ResliceMeasureError("Chưa có volume CBCT hợp lệ")))

    graph = session.gate.graph
    snap_before = ({key: (a.state, a.version) for key, a in graph.a.items()}, len(graph.log))

    # 1. Valid sampling populates BOTH 14-line legacy text AND 11x5 concentric table, F06-clean, ReviewGraph unchanged.
    panel._sample_profile()
    assert len(panel.profile.toPlainText().splitlines()) == 14
    assert panel.gv_profile_table.row_count == 11
    assert panel.gv_profile_table.col_count == 5
    assert panel._last_concentric_profile is not None
    assert "GV chưa hiệu chuẩn" in panel.gv_profile_summary.text
    _assert_no_f06_forbidden(panel.gv_profile_summary.text, context="panel summary")
    for h in panel.gv_profile_table.headers:
        _assert_no_f06_forbidden(h, context="panel header")
    for item in panel.gv_profile_table.cells.values():
        _assert_no_f06_forbidden(item.text, context="panel cell")
    assert ({key: (a.state, a.version) for key, a in graph.a.items()}, len(graph.log)) == snap_before

    # 2. Moving pose clears stale readings immediately.
    current["pose"] = pose.replaced(platform_lps=(12.5, 12.0, 2.0))
    panel._on_implant_changed()
    assert panel.profile.toPlainText() == ""
    assert panel.gv_profile_table.row_count == 0
    assert panel._last_concentric_profile is None

    # 3. Missing volume or missing pose does NOT crash; fails closed with F06-clean message.
    session.demo_scene = SimpleNamespace(volume_node=None)
    panel._sample_profile()
    assert panel.gv_profile_table.row_count == 0
    _assert_no_f06_forbidden(panel.gv_profile_summary.text, context="missing volume")
    _assert_no_f06_forbidden(panel.profile.toPlainText(), context="missing volume profile")

    session.demo_scene = SimpleNamespace(volume_node=vol_node)
    current["pose"] = None
    panel._sample_profile()
    assert panel.gv_profile_table.row_count == 0
    _assert_no_f06_forbidden(panel.gv_profile_summary.text, context="missing pose")

    # 4. Outer-ring OOB fails closed on 3-layer table without crashing.
    current["pose"] = edit.EditPose((1.5, 12.0, 2.0), (0.0, 0.0, 1.0), 4.0, 10.0)
    panel._sample_profile()
    assert panel.gv_profile_table.row_count == 0
    assert panel._last_concentric_profile is None
    _assert_no_f06_forbidden(panel.gv_profile_summary.text, context="outer ring oob")

    # 5. Ruler observers + preview observers + table cleanly cleared on dispose().
    ruler_obs: dict[int, object] = {}
    ruler_node = SimpleNamespace(
        GetScene=lambda: SimpleNamespace(RemoveNode=lambda _n: None),
        GetID=lambda: "R1",
        RemoveObserver=lambda tag: ruler_obs.pop(tag, None),
    )
    ruler_obs[99] = object()
    panel._rulers["distance"] = ruler_node
    panel._ruler_tags["distance"] = [99]
    panel.dispose()
    assert observers == {}
    assert ruler_obs == {}
    assert panel._rulers == {}
    assert panel.gv_profile_table.row_count == 0
    assert ({key: (a.state, a.version) for key, a in graph.a.items()}, len(graph.log)) == snap_before
