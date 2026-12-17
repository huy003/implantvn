"""Wave 11 V2-80 deep CAD geometry P2 closure & Windows performance hardening tests.

Covers all 4 deliverables (100% synthetic unit/analytic probes + local demo bundle checks):
1. AUDIT-V221 P2-2 (`ivn/multi_implant.py`, `ivn/bridge.py`): arbitrary N >= 0 `adjacent_meshes`
   (3-6 implant/tooth supports), permutation invariance, SE(3) ||t|| = 1000 mm invariance,
   closed-mesh containment, and fail-closed rejection of None/empty/NaN/Inf/bool/degenerate meshes.
2. AUDIT-V242 P2-1 (`ivn/guide_window.py`): `_clip_aperture_z`, `_opening_profile`,
   `build_guide_with_windows`, and `check_drill_stop` stability across +-1e-14..+-1e-9 mm boundary offsets under SE(3) ||t|| = 1000 mm,
   0 RuntimeWarning, Euler & SI = 0 preservation.
3. AUDIT-V237 P2-2 & performance (`ivn/print_model.py`): `_frame` and `hollow_print_model` /
   `build_hollow_model` SO(3)/SE(3) ||t|| = 1000 mm invariance (Euler = 2, SI = 0, tight volume
   and min_wall_mm stability) and vectorized `_boundary_edges` / `_roof` throughput.
4. BSP-M3-05 & BSP-M5-05 L6 readiness (`ivn/sinus.py`): SE(3) ||t|| = 1000 mm invariance across
   `segment_sinus_roi`, `residual_bone_height`, `sinus_lift_dome`, and `sinus_readiness_metrics`
   (with ridge graft augmentation), strict fail-closed on NaN/Inf/bool/FOV-truncated/uncertified
   inputs, 0 RuntimeWarning, zero-PHI schema check, and `real_lower` / `real_upper` verification.
"""
from __future__ import annotations

from dataclasses import replace
import math
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import bridge, frames, guide_window as gw, multi_implant as mi, print_model as pm, sinus
from ivn.catalog import CatalogReview, HandpiecePreset, ReviewedImplant, ReviewedSleeve
from ivn.crown import CollisionSettings, CrownError, VirtualCrownSpec
from ivn.crown_tibase import load_crown_tibase_params
from ivn.decision.model import ImplantPlan
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.guide import DrillKitSpec, SleeveSpec, place_sleeve
from ivn.guide_body import FootprintSpec, WindowSpec
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from tests.test_crown_eval import box as crown_box, config as crown_config
from tests.test_guide_body import _tooth as guide_tooth_box


def _rigid_1000mm(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=seed).as_matrix()
    raw_t = rng.normal(size=3)
    raw_t = raw_t / np.linalg.norm(raw_t) * 1000.0
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = raw_t
    frames.assert_rigid(mat)
    return mat


def _closed_box_mesh(
    center_lps: tuple[float, float, float],
    half_extents_mm: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center_lps
    hx, hy, hz = half_extents_mm
    v = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return v, f


def _make_grid_surface(nx: int, ny: int, lx: float, ly: float, z_fn) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, lx, nx)
    ys = np.linspace(0.0, ly, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zz = z_fn(xx, yy)
    v = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    i = np.arange(nx - 1, dtype=np.int64)[:, None]
    j = np.arange(ny - 1, dtype=np.int64)[None, :]
    a = (i * ny + j).ravel()
    b = ((i + 1) * ny + j).ravel()
    c = ((i + 1) * ny + j + 1).ravel()
    d = (i * ny + j + 1).ravel()
    f = np.empty((2 * len(a), 3), dtype=np.int64)
    f[0::2] = np.column_stack([a, b, c])
    f[1::2] = np.column_stack([a, c, d])
    return v, f


# ===========================================================================
# 1. AUDIT-V221 P2-2: ivn/multi_implant.py & ivn/bridge.py (>2 adjacent meshes)
# ===========================================================================


_MI_HP = HandpiecePreset("H", "K", 18.0, 23.0, "synthetic")
_MI_KIT = DrillKitSpec(0.5, (18.0, 25.0), "K", ("I",), _MI_HP)


def _make_mi_site(
    fdi: int,
    platform_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float] = (0.0, 0.0, 1.0),
    *,
    diameter_mm: float = 4.0,
    length_mm: float = 10.0,
) -> mi.ImplantSite:
    plan = ImplantPlan(
        "standard",
        diameter_mm,
        length_mm,
        platform_lps,
        axis_lps,
        "none",
        catalog_ref="I",
    )
    sleeve = SleeveSpec(3.0, 5.0, 4.0, 2.0)
    return mi.ImplantSite(fdi, plan, sleeve, 15.0)


def _make_mi_review(
    sites: list[mi.ImplantSite],
    *,
    apex_diameter_mm: float = 3.4,
) -> CatalogReview:
    sleeves = tuple(
        ReviewedSleeve(
            "S",
            (
                s.sleeve.inner_diameter_mm,
                s.sleeve.outer_diameter_mm,
                s.sleeve.height_mm,
                s.sleeve.offset_mm,
            ),
            None,
        )
        for s in sites
    )
    implants = tuple(
        ReviewedImplant("I", s.plan.diameter_mm, apex_diameter_mm, s.plan.length_mm)
        for s in sites
    )
    return CatalogReview("1", (), implants, sleeves, "K", _MI_HP)


def test_item1_multi_implant_6_adjacent_meshes_permutation_and_se3_1000mm() -> None:
    """Support N = 0..6 adjacent tooth meshes on a 4-implant arch with permutation & SE(3) 1000 mm invariance."""
    sites_x = (-18.0, -6.0, 6.0, 18.0)
    fdis = (16, 14, 24, 26)
    sites = [_make_mi_site(fdi, (x_pos, 0.0, 0.0)) for fdi, x_pos in zip(fdis, sites_x)]
    rev = _make_mi_review(sites, apex_diameter_mm=3.4)
    pose0 = np.eye(4, dtype=np.float64)

    # 6 adjacent tooth boxes along the arch (implant body z in [0, 10], r(z=0)=2.0; sleeve z in [-6, -2], r_slv=2.5):
    # Box 0 face at x = -21.65 -> exact gap to R16 coronal rim (x = -20.0, z = 0) is 1.65 mm!
    adj_centers_half = [
        ((-23.15, 0.0, 4.0), (1.5, 2.0, 4.0)),  # gap = (-20.0) - (-21.65) = 1.65 mm to R16 body
        ((-12.0, 0.0, 4.0), (1.8, 2.0, 4.0)),   # between R16 (-18) and R14 (-6): gap = 4.0 - 1.8 = 2.20 mm
        ((0.0, 0.0, 4.0), (1.7, 2.0, 4.0)),     # central teeth between R14 (-6) and R24 (+6): gap = 2.30 mm
        ((12.0, 0.0, 4.0), (1.9, 2.0, 4.0)),    # between R24 (+6) and R26 (+18): gap = 2.10 mm
        ((23.5, 0.0, 4.0), (1.5, 2.0, 4.0)),    # distal to R26 (+18): gap = 2.00 mm
        ((0.0, 8.5, 4.0), (12.0, 1.5, 4.0)),    # palatal ridge block at y in [7.0, 10.0]: gap >= 5.0 mm
    ]
    adj_meshes = [_closed_box_mesh(c, h) for c, h in adj_centers_half]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_empty = mi.check_common_insertion_path(
            sites,
            insertion_pose_lps=pose0,
            catalog_review=rev,
            kit=_MI_KIT,
            min_surface_distance_mm=3.0,
            max_axis_angle_deg=15.0,
            min_sleeve_gap_mm=1.0,
            adjacent_meshes=(),
        )
        assert res_empty.compatible is True
        assert res_empty.adjacent_clearances_mm == ()
        assert res_empty.min_adjacent_clearance_mm is None

        res_ref = mi.check_common_insertion_path(
            sites,
            insertion_pose_lps=pose0,
            catalog_review=rev,
            kit=_MI_KIT,
            min_surface_distance_mm=3.0,
            max_axis_angle_deg=15.0,
            min_sleeve_gap_mm=1.0,
            adjacent_meshes=adj_meshes,
            min_adjacent_clearance_mm=1.5,
        )

    assert res_ref.compatible is True
    assert res_ref.violations == ()
    assert len(res_ref.adjacent_clearances_mm) == 6
    assert len(res_ref.site_adjacent_clearances_mm) == 4
    assert res_ref.min_adjacent_clearance_mm == pytest.approx(1.65, abs=1e-6)
    assert res_ref.min_clearance_mm == pytest.approx(1.65, abs=1e-6)

    # Raising min_adjacent_clearance_mm to 1.80 mm flags R16:adjacent_clearance deterministically:
    res_tight = mi.check_common_insertion_path(
        sites,
        insertion_pose_lps=pose0,
        catalog_review=rev,
        kit=_MI_KIT,
        min_surface_distance_mm=3.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=1.0,
        adjacent_meshes=adj_meshes,
        min_adjacent_clearance_mm=1.80,
    )
    assert res_tight.compatible is False
    assert res_tight.violations == ("R16:adjacent_clearance",)

    # Permutation invariance over all 6 adjacent_meshes:
    rng = np.random.default_rng(2080)
    for _ in range(10):
        perm = rng.permutation(len(adj_meshes)).tolist()
        permuted = [adj_meshes[idx] for idx in perm]
        res_p = mi.check_common_insertion_path(
            sites,
            insertion_pose_lps=pose0,
            catalog_review=rev,
            kit=_MI_KIT,
            min_surface_distance_mm=3.0,
            max_axis_angle_deg=15.0,
            min_sleeve_gap_mm=1.0,
            adjacent_meshes=permuted,
            min_adjacent_clearance_mm=1.80,
        )
        assert res_p.compatible == res_tight.compatible
        assert res_p.violations == res_tight.violations
        assert res_p.min_adjacent_clearance_mm == pytest.approx(
            res_ref.min_adjacent_clearance_mm, abs=1e-12
        )
        assert res_p.min_clearance_mm == pytest.approx(res_ref.min_clearance_mm, abs=1e-12)
        np.testing.assert_allclose(
            res_p.site_adjacent_clearances_mm,
            res_ref.site_adjacent_clearances_mm,
            atol=1e-12,
        )

    # SE(3) invariance at ||t|| = 1000 mm across 8 random rigid transforms:
    for seed in range(8):
        mat = _rigid_1000mm(100 + seed)
        rot = mat[:3, :3]
        sites_mov = [
            _make_mi_site(
                s.site_fdi,
                tuple(frames.apply(mat, s.plan.platform_lps)[0]),
                tuple(rot @ np.asarray(s.plan.axis_lps)),
            )
            for s in sites
        ]
        adj_mov = [(frames.apply(mat, vm), fm) for vm, fm in adj_meshes]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res_mov = mi.check_common_insertion_path(
                sites_mov,
                insertion_pose_lps=mat,
                catalog_review=rev,
                kit=_MI_KIT,
                min_surface_distance_mm=3.0,
                max_axis_angle_deg=15.0,
                min_sleeve_gap_mm=1.0,
                adjacent_meshes=adj_mov,
                min_adjacent_clearance_mm=1.5,
            )
        assert res_mov.compatible is True
        assert res_mov.violations == ()
        assert res_mov.min_adjacent_clearance_mm == pytest.approx(
            res_ref.min_adjacent_clearance_mm, abs=1e-9
        )
        assert res_mov.min_clearance_mm == pytest.approx(res_ref.min_clearance_mm, abs=1e-9)
        np.testing.assert_allclose(
            res_mov.adjacent_clearances_mm, res_ref.adjacent_clearances_mm, atol=1e-9
        )


def test_item1_multi_implant_and_bridge_collision_containment_and_fail_closed() -> None:
    """Detect closed-mesh containment / sleeve collision, support >2 bridge proximal meshes, and fail closed."""
    s1 = _make_mi_site(16, (0.0, 0.0, 0.0))
    s2 = _make_mi_site(14, (10.0, 0.0, 0.0))
    rev2 = _make_mi_review([s1, s2], apex_diameter_mm=3.5)
    pose0 = np.eye(4, dtype=np.float64)

    # 1. Closed tooth mesh completely enclosing s1 (no surface crossing) -> collision 0.0 mm!
    enclosing = _closed_box_mesh((0.0, 0.0, 3.0), (4.5, 4.5, 12.0))
    res_enc = mi.check_common_insertion_path(
        [s1, s2],
        insertion_pose_lps=pose0,
        catalog_review=rev2,
        kit=_MI_KIT,
        min_surface_distance_mm=3.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.5,
        adjacent_meshes=[enclosing],
    )
    assert res_enc.compatible is False
    assert "R16:adjacent_collision" in res_enc.violations
    assert res_enc.min_adjacent_clearance_mm == 0.0

    # 2. Sleeve-only collision at z in [-6, -2] (implant body z in [0, 10] is clear):
    sleeve_hit = _closed_box_mesh((-3.2, 0.0, -4.0), (1.0, 1.5, 1.5))  # x reaches -2.2 inside r_slv=2.5
    res_slv = mi.check_common_insertion_path(
        [s1, s2],
        insertion_pose_lps=pose0,
        catalog_review=rev2,
        kit=_MI_KIT,
        min_surface_distance_mm=3.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.5,
        adjacent_meshes=[sleeve_hit],
    )
    assert res_slv.compatible is False
    assert "R16:adjacent_sleeve_collision" in res_slv.violations

    # Valid open manifold IOS patch is accepted by multi_implant without containment false-positive:
    v_ok, f_ok = _closed_box_mesh((-8.0, 0.0, 4.0), (1.0, 1.0, 2.0))
    res_open_patch = mi.check_common_insertion_path(
        [s1, s2],
        insertion_pose_lps=pose0,
        catalog_review=rev2,
        kit=_MI_KIT,
        min_surface_distance_mm=3.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.5,
        adjacent_meshes=[(v_ok, f_ok[:10])],
    )
    assert res_open_patch.compatible is True

    # 3. Fail-closed on invalid adjacent_meshes containers/items/thresholds:
    v_nan = v_ok.copy()
    v_nan[0, 0] = np.nan
    v_inf = v_ok.copy()
    v_inf[0, 1] = np.inf
    for bad_adj in (
        None,
        True,
        "bad",
        {"a": (v_ok, f_ok)},
        [None],
        [True],
        [(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))],
        [(v_nan, f_ok)],
        [(v_inf, f_ok)],
        [(v_ok.astype(bool), f_ok)],
        [(v_ok, f_ok[:, ::-1])],  # inverted closed mesh (signed volume <= 0)
        [(v_ok, np.vstack([f_ok[:2], f_ok[:1]]))],  # duplicate directed edge / non-manifold
    ):
        with pytest.raises(mi.MultiImplantError):
            mi.check_common_insertion_path(
                [s1, s2],
                insertion_pose_lps=pose0,
                catalog_review=rev2,
                kit=_MI_KIT,
                min_surface_distance_mm=3.0,
                max_axis_angle_deg=15.0,
                min_sleeve_gap_mm=0.5,
                adjacent_meshes=bad_adj,  # type: ignore[arg-type]
            )

    for bad_thr in (True, False, -0.01, float("nan"), float("inf"), "1.0"):
        with pytest.raises(mi.MultiImplantError):
            mi.check_common_insertion_path(
                [s1, s2],
                insertion_pose_lps=pose0,
                catalog_review=rev2,
                kit=_MI_KIT,
                min_surface_distance_mm=3.0,
                max_axis_angle_deg=15.0,
                min_sleeve_gap_mm=0.5,
                adjacent_meshes=[(v_ok, f_ok)],
                min_adjacent_clearance_mm=bad_thr,  # type: ignore[arg-type]
            )

    # 4. Bridge supports >2 adjacent_meshes (N = 4) and fails closed on invalid items:
    def _support(x_pos: float, fdi: int) -> bridge.BridgeSupport:
        m = crown_box((x_pos - 2.0, -2.0, -2.0), (x_pos + 2.0, 2.0, 2.0))
        return bridge.BridgeSupport(fdi, (x_pos, 0.0, 0.0), m, m[0][4:], True)

    pontic15 = VirtualCrownSpec(15, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, 4.0, 4.0, (0.0, 1.0, 0.0))
    units = [_support(-6.0, 14), pontic15, _support(6.0, 16)]
    samples = np.array([u.center_lps for u in units if isinstance(u, bridge.BridgeSupport)])
    four_adj = (
        crown_box((-10.0, -2.0, -2.0), (-9.0, 2.0, 2.0)),   # 1.0 mm mesial to R14 (-8)
        crown_box((9.0, -2.0, -2.0), (10.0, 2.0, 2.0)),     # 1.0 mm distal to R16 (+8)
        crown_box((-13.0, -2.0, -2.0), (-11.5, 2.0, 2.0)),  # second mesial tooth (3.5 mm)
        crown_box((11.5, -2.0, -2.0), (13.0, 2.0, 2.0)),    # second distal tooth (3.5 mm)
    )
    design4 = bridge.BridgeDesign(
        units=units,
        connector_width_mm=2.0,
        connector_height_mm=2.4,
        gingival_mesh=crown_box((-9.0, -4.0, 3.0), (9.0, 4.0, 4.0)),
        opposing_mesh=crown_box((-9.0, -4.0, -4.0), (9.0, 4.0, -3.0)),
        adjacent_meshes=four_adj,
    )
    b_settings = bridge.BridgeCollisionSettings(
        CollisionSettings(
            np.array([0.0, 0.0, -1.0]),
            samples,
            crown_config(),
            mesiodistal_lps=np.array([1.0, 0.0, 0.0]),
        ),
        replace(load_crown_tibase_params(gap_mm=0.1, min_thickness_mm=1.2), spacing_mm=0.4),
        0.2,
        0.2,
        0.2,
    )
    br = bridge.build_bridge(design4, collision_settings=b_settings, insertion_pose_lps=pose0)
    assert len(br.proximal_gaps_mm) == 4
    assert br.min_proximal_gap_mm == pytest.approx(1.0, abs=1e-5)

    for bad_bridge_adj in (
        None,
        [None],
        [(v_nan, f_ok)],
        [(v_ok.astype(bool), f_ok)],
        [(v_ok, f_ok[:10])],  # open mesh rejected by bridge proximal audit (CrownEvalError <= CrownError)
    ):
        bad_design = replace(design4, adjacent_meshes=bad_bridge_adj)  # type: ignore[arg-type]
        with pytest.raises(CrownError):
            bridge.build_bridge(bad_design, collision_settings=b_settings, insertion_pose_lps=pose0)


# ===========================================================================
# 2. AUDIT-V242 P2-1: ivn/guide_window.py (+-1e-14..+-1e-9 mm & SE(3) 1000 mm)
# ===========================================================================


def test_item2_guide_window_clip_aperture_z_boundary_and_se3_1000mm() -> None:
    """Verify +-1e-14..+-1e-9 mm aperture Z stability and SE(3) ||t|| = 1000 mm invariance with 0 warnings."""
    depth = 3.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # Grazing triangles inside +-[depth - 1e-9, depth + 1e-9] are consistently retained:
        for sgn in (-1.0, 1.0):
            for eps in (-1e-9, -1e-12, -1e-14, 0.0, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9):
                z_val = sgn * (depth + eps)
                tri_grazing = np.array(
                    [[[0.0, 0.0, z_val], [1.0, 0.0, z_val], [0.0, 1.0, z_val]]], dtype=np.float64
                )
                clipped = gw._clip_aperture_z(tri_grazing, depth)
                assert clipped.shape == (1, 3, 3), f"Flipped at sgn={sgn}, eps={eps}"

            # Straddling triangle with two inside vertices and one vertex at +-(depth + 5e-10 mm):
            # Must NOT collapse to empty [] (fixes plane mismatch between slack and depth)!
            tri_straddle = np.array(
                [[[0.0, 0.0, sgn * 1.0], [1.0, 0.0, sgn * 1.0], [0.0, 1.0, sgn * (depth + 5e-10)]]],
                dtype=np.float64,
            )
            clipped_straddle = gw._clip_aperture_z(tri_straddle, depth)
            assert clipped_straddle.shape[0] >= 1

            # Straddling triangle crossing well beyond slack is clipped cleanly to +-slack:
            tri_far = np.array(
                [[[0.0, 0.0, sgn * 1.0], [1.0, 0.0, sgn * 1.0], [0.0, 1.0, sgn * (depth + 0.5)]]],
                dtype=np.float64,
            )
            clipped_far = gw._clip_aperture_z(tri_far, depth)
            assert clipped_far.shape[0] >= 1
            assert float(np.max(np.abs(clipped_far[:, :, 2]))) <= depth + gw._APERTURE_Z_EPS_MM + 1e-12

            # Strictly outside beyond slack (+-(depth + 1e-6) and +-(depth + 1e-4)) is clipped out cleanly:
            for out_eps in (1e-6, 1e-4):
                z_out = sgn * (depth + out_eps)
                tri_out = np.array(
                    [[[0.0, 0.0, z_out], [1.0, 0.0, z_out], [0.0, 1.0, z_out]]],
                    dtype=np.float64,
                )
                assert gw._clip_aperture_z(tri_out, depth).shape == (0, 3, 3)

    # Fail closed on NaN/Inf/bool/2D inputs to _clip_aperture_z:
    for bad_tri, bad_d in (
        (np.full((1, 3, 3), np.nan), 3.0),
        (np.ones((1, 3, 3), dtype=bool), 3.0),
        (np.zeros((3, 3)), 3.0),
        (np.zeros((1, 3, 3)), float("nan")),
        (np.zeros((1, 3, 3)), True),
        (np.zeros((1, 3, 3)), -1.0),
    ):
        with pytest.raises(gw.GuideWindowError):
            gw._clip_aperture_z(bad_tri, bad_d)  # type: ignore[arg-type]

    # _opening_profile boundary stability across +-1e-14..+-1e-9 mm rim offsets and 16 SE(3) ||t|| = 1000 mm poses:
    corners = np.array([[-2.0, -1.5], [2.0, -1.5], [2.0, 1.5], [-2.0, 1.5]], dtype=np.float64)
    rim_faces: list[tuple[int, int, int]] = []
    for i in range(4):
        j = (i + 1) % 4
        rim_faces.extend(((i, j, i + 4), (i + 4, j, j + 4)))
    rim_faces.extend(((8, 9, 10), (8, 10, 11)))
    faces_arr = np.asarray(rim_faces, dtype=np.int64)
    base_win_frame = np.eye(4, dtype=np.float64)

    for eps in (-1e-9, -1e-13, 0.0, 1e-14, 1e-13, 1e-12, 1e-10, 1e-9):
        rim = np.vstack([np.column_stack((corners, np.full(4, z))) for z in (-2.0 - eps, 2.0 + eps)])
        opposite = np.column_stack((corners * 4.0, np.full(4, 40.0)))
        pts0 = np.vstack((rim, opposite))
        win_ref = WindowSpec(base_win_frame, (4.0, 3.0, 4.0))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            prof_ref = gw._opening_profile(pts0, faces_arr, win_ref, 0.1)
        assert (prof_ref["width_mm"], prof_ref["height_mm"]) == pytest.approx((4.0, 3.0), abs=1e-9)

        for seed in range(16):
            mat = _rigid_1000mm(242 + seed)
            win_m = WindowSpec(mat @ base_win_frame, (4.0, 3.0, 4.0))
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                prof_m = gw._opening_profile(frames.apply(mat, pts0), faces_arr, win_m, 0.1)
            assert (prof_m["width_mm"], prof_m["height_mm"]) == pytest.approx((4.0, 3.0), abs=1e-9)
            local_center = win_m.local(np.array([prof_m["center_lps"]], dtype=np.float64))[0]
            np.testing.assert_allclose(local_center[:2], [0.0, 0.0], atol=1e-10)
            assert abs(float(local_center[2])) <= 2.0 + gw._APERTURE_Z_EPS_MM + 1e-9
            np.testing.assert_allclose(
                prof_m["x_axis_lps"], mat[:3, :3] @ np.asarray(prof_ref["x_axis_lps"]), atol=1e-10
            )

    # Full 3D build_guide_with_windows + drill_stop_pocket + check_drill_stop under SE(3) ||t|| = 1000 mm:
    slicer_dir = str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN")
    if slicer_dir not in sys.path:
        sys.path.insert(0, slicer_dir)
    from ImplantVNLib.logic.guide_window_step import simulated_window_stop

    tooth_v, tooth_f = guide_tooth_box()
    tooth_v = tooth_v.copy()
    tooth_v[:, :2] *= 4.0
    fp_poly = [(-12.5, -12.5), (12.5, -12.5), (12.5, 12.5), (-12.5, 12.5)]
    fp0 = FootprintSpec(fp_poly, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -6.0, 6.0, u_axis_lps=(1.0, 0.0, 0.0))
    win_mat0 = np.eye(4, dtype=np.float64)
    win_mat0[:3, 3] = (-7.0, 0.0, -1.9)
    win_size = (4.0, 3.0, 10.0 + 1e-13)
    plan0 = ImplantPlan("standard", 4.0, 10.0, (4.0, 0.0, 10.0), (0.0, 0.0, 1.0), "none")
    req0 = simulated_window_stop(plan0, np.array([[4.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0]]), 0.3)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        tube0, _seat0, _info0 = gw.drill_stop_pocket(req0, 0.2, 0.3)
        res0 = gw.build_guide_with_windows(
            tooth_v,
            tooth_f,
            footprint=fp0,
            windows=(WindowSpec(win_mat0, win_size),),
            seats=None,
            drill_stop=req0,
            sleeves=(place_sleeve(req0.sequence.plan, req0.sequence.sleeve),),
            thickness_mm=3.0,
            spacing_mm=0.3,
            offset_mm=0.4,
            bore_gap_mm=0.2,
            undercut="none",
            axis_unit_tol=1e-6,
            max_grid_bound_fraction=1.0,
            iso_method="marching_tets",
        )
        ds_ref = gw.check_drill_stop(req0, res0.body, (tube0,), res0.body.vertices, res0.body.faces)

    qc_ref = mesh_topology_report(res0.body.vertices, res0.body.faces)
    assert qc_ref.is_closed_manifold and qc_ref.euler_characteristic == -2
    assert self_intersections(res0.body.vertices, res0.body.faces, check_patch=True)[0] == 0
    assert ds_ref["collar_euler"] == 2 and ds_ref["collar_self_intersections"] == 0
    assert ds_ref["shoulder_measured_mm"] == pytest.approx(3.0, abs=0.02)

    for seed in range(2):
        mat = _rigid_1000mm(280 + seed)
        rot = mat[:3, :3]
        plan_m = ImplantPlan(
            "standard",
            4.0,
            10.0,
            tuple(frames.apply(mat, (4.0, 0.0, 10.0))[0]),
            tuple(rot @ np.array([0.0, 0.0, 1.0])),
            "none",
        )
        req_m = simulated_window_stop(
            plan_m,
            frames.apply(mat, np.array([[4.0, 0.0, 0.0]])),
            frames.apply(mat, np.array([[0.0, 0.0, 0.0]])),
            0.3,
        )
        fp_m = FootprintSpec(
            fp_poly,
            tuple(frames.apply(mat, (0.0, 0.0, 0.0))[0]),
            tuple(rot @ np.array([0.0, 0.0, 1.0])),
            -6.0,
            6.0,
            u_axis_lps=tuple(rot @ np.array([1.0, 0.0, 0.0])),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            tube_m, _seat_m, _info_m = gw.drill_stop_pocket(req_m, 0.2, 0.3)
            res_m = gw.build_guide_with_windows(
                frames.apply(mat, tooth_v),
                tooth_f,
                footprint=fp_m,
                windows=(WindowSpec(mat @ win_mat0, win_size),),
                seats=None,
                drill_stop=req_m,
                sleeves=(place_sleeve(req_m.sequence.plan, req_m.sequence.sleeve),),
                thickness_mm=3.0,
                spacing_mm=0.3,
                offset_mm=0.4,
                bore_gap_mm=0.2,
                undercut="none",
                axis_unit_tol=1e-6,
                max_grid_bound_fraction=1.0,
                iso_method="marching_tets",
            )
            ds_m = gw.check_drill_stop(req_m, res_m.body, (tube_m,), res_m.body.vertices, res_m.body.faces)
        qc_m = mesh_topology_report(res_m.body.vertices, res_m.body.faces)
        assert qc_m.is_closed_manifold
        assert qc_m.euler_characteristic == qc_ref.euler_characteristic
        assert self_intersections(res_m.body.vertices, res_m.body.faces, check_patch=True)[0] == 0
        assert ds_m["collar_euler"] == 2 and ds_m["collar_self_intersections"] == 0
        assert ds_m["shoulder_measured_mm"] == pytest.approx(ds_ref["shoulder_measured_mm"], abs=0.02)
        assert ds_m["radial_clearance_mm"] == pytest.approx(ds_ref["radial_clearance_mm"], abs=0.02)


# ===========================================================================
# 3. AUDIT-V237 P2-2 & Performance: ivn/print_model.py
# ===========================================================================


def test_item3_print_model_se3_1000mm_invariance_and_vectorized_speed() -> None:
    """Verify build_hollow_model / _frame SE(3) 1000 mm invariance, Euler=2, SI=0, and vectorized speed."""
    assert pm.build_hollow_model is pm.hollow_print_model

    def arch_z(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
        r = np.hypot(xx - 7.0, yy - 8.5)
        return np.where(r >= 5.0, 0.0, 4.5 * np.cos(0.5 * math.pi * r / 5.0) ** 2) + 0.08 * xx

    v0, f0 = _make_grid_surface(17, 21, 14.0, 17.0, arch_z)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fr_ref = pm._frame(v0, f0, None)
        model_ref = pm.build_hollow_model(
            v0, f0, wall_mm=1.5, base_offset_mm=4.0, prepare_open_ios=True
        )

    assert model_ref.topology.is_closed_manifold
    assert model_ref.topology.euler_characteristic == 2
    assert model_ref.topology.n_components == 1
    assert model_ref.self_intersections == 0
    assert self_intersections(model_ref.vertices_lps, model_ref.faces, check_patch=True)[0] == 0

    for seed in range(8):
        mat = _rigid_1000mm(237 + seed)
        v_mov = frames.apply(mat, v0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fr_mov = pm._frame(v_mov, f0, None)
            model_mov = pm.build_hollow_model(
                v_mov, f0, wall_mm=1.5, base_offset_mm=4.0, prepare_open_ios=True
            )

        np.testing.assert_allclose(mat[:3, :3].T @ fr_mov[:3, :3], fr_ref[:3, :3], atol=1e-11)
        np.testing.assert_allclose(fr_mov[:3, 3], frames.apply(mat, fr_ref[:3, 3])[0], atol=1e-11)
        assert model_mov.topology.is_closed_manifold
        assert model_mov.topology.euler_characteristic == 2
        assert model_mov.self_intersections == 0
        assert self_intersections(model_mov.vertices_lps, model_mov.faces, check_patch=True)[0] == 0
        assert model_mov.topology.signed_volume == pytest.approx(
            model_ref.topology.signed_volume, rel=5e-4
        )
        assert model_mov.min_wall_mm == pytest.approx(model_ref.min_wall_mm, abs=5e-3)
        assert model_mov.drain_radius_mm == pytest.approx(model_ref.drain_radius_mm, abs=1e-12)

    # Vectorized _boundary_edges + _frame + _roof throughput check on a 45,000-face scan:
    v_dense, f_dense = _make_grid_surface(151, 151, 35.0, 35.0, lambda x, y: 2.0 * np.sin(0.2 * x))
    assert len(f_dense) == 45000
    t0 = time.perf_counter()
    be = pm._boundary_edges(f_dense, len(v_dense))
    fr_d = pm._frame(v_dense, f_dense, None, _bedges=be)
    grid_pts = np.round((v_dense - v_dense.min(axis=0)) / 0.5, 10)
    roof = pm._roof(grid_pts, f_dense, (74, 74))
    dt = time.perf_counter() - t0
    assert len(be) == 4 * 150
    assert np.isfinite(fr_d).all() and np.isfinite(roof).any()
    assert dt < 1.5, f"Vectorized _boundary_edges/_frame/_roof too slow: {dt:.3f}s"


# ===========================================================================
# 4. BSP-M3-05 & BSP-M5-05: ivn/sinus.py L6 Readiness, SE(3) 1000 mm & Real Cases
# ===========================================================================


def _make_synthetic_sinus_case() -> tuple[Volume, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    aff[:3, 3] = [-15.0, -15.0, 0.0]
    kk, jj, ii = np.meshgrid(np.arange(54), np.arange(60), np.arange(60), indexing="ij")
    xm = -15.0 + ii * 0.5
    ym = -15.0 + jj * 0.5
    zm = kk * 0.5
    # Curved bony sinus floor z_floor(x, y) = 10.0 + 0.03*x^2 + 0.02*y^2; crest at z = 4.0 -> RBH(0,0) = 6.0 mm
    z_floor = 10.0 + 0.03 * (xm ** 2) + 0.02 * (ym ** 2)
    in_arch = (np.abs(xm) <= 11.0) & (np.abs(ym) <= 11.0)
    bone = in_arch & (zm >= 4.0) & (zm <= z_floor)
    # 1.5 mm thickened mucosa [z_floor, z_floor + 1.5], enclosed sinus air (z_floor + 1.5, 22.5]
    mucosa = in_arch & (zm > z_floor) & (zm <= z_floor + 1.5) & (zm <= 22.5)
    air = (np.abs(xm) <= 9.5) & (np.abs(ym) <= 9.5) & (zm > z_floor + 1.5) & (zm <= 22.5)
    # Bony roof capping sinus strictly inside FOV (z in (22.5, 24.5])
    roof_bone = in_arch & (zm > 22.5) & (zm <= 24.5)
    data = np.full((54, 60, 60), 40.0, dtype=np.float32)
    data[mucosa] = 90.0
    data[bone | roof_bone] = 950.0
    data[air] = -950.0
    vol = Volume(
        data=data,
        affine=aff,
        spacing=(0.5, 0.5, 0.5),
        series_uid="PHI-SENTINEL-DO-NOT-LEAK-UID",
    )
    roi_lps = ((-12.0, -12.0, 2.0), (12.0, 12.0, 25.0))
    return vol, roi_lps


def test_item4_sinus_se3_1000mm_dome_ridge_graft_and_zero_phi_readiness() -> None:
    """Verify SE(3) ||t|| = 1000 mm invariance across RBH, protrusion, sinus_lift_dome, ridge graft & readiness."""
    vol0, roi0 = _make_synthetic_sinus_case()
    site0 = np.array([0.0, 0.0, 4.0], dtype=np.float64)
    axis0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    graft_v0, graft_f0 = _closed_box_mesh((0.0, 0.0, 3.0), (2.5, 2.5, 1.5))  # 1.0 mm buccal/crestal graft

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        seg0 = sinus.segment_sinus_roi(vol0, roi0, bone_threshold=500.0, air_threshold=-500.0)
        bone_lm0 = LabelMap(seg0.bone_mask, seg0.affine)
        air_lm0 = LabelMap(seg0.air_mask, seg0.affine)

        rbh0 = sinus.residual_bone_height(
            bone_lm0, air_lm0, vol0, site_lps=site0, axis_lps=axis0, error_budget_mm=0.5
        )
        # Under K11h (Owner A), discretized crestal entry crosses a mixed lattice cell so
        # rbh0.rbh_lower_bound_mm is None ("UNKNOWN") and DEFAULT sinus_lift_dome (require_certified_rbh=True)
        # MUST fail closed without passing require_certified_rbh:
        assert rbh0.rbh_lower_bound_mm is None
        assert rbh0.provenance["rbh_status"] == "UNKNOWN"
        with pytest.raises(sinus.SinusError, match="require_certified_rbh=True"):
            sinus.sinus_lift_dome(
                bone_lm0,
                seg0,
                vol0,
                site_lps=site0,
                axis_lps=axis0,
                elevation_height_mm=4.0,
                lift_radius_mm=3.5,
                error_budget_mm=0.5,
                approach="lateral",
            )
        with pytest.raises(sinus.SinusError, match="require_certified_rbh=True"):
            sinus.sinus_lift_dome(
                bone_lm0,
                seg0,
                vol0,
                site_lps=site0,
                axis_lps=axis0,
                elevation_height_mm=4.0,
                lift_radius_mm=3.5,
                error_budget_mm=0.5,
                approach="lateral",
                require_certified_rbh=True,
            )

        dome0 = sinus.sinus_lift_dome(
            bone_lm0,
            seg0,
            vol0,
            site_lps=site0,
            axis_lps=axis0,
            elevation_height_mm=4.0,
            lift_radius_mm=3.5,
            error_budget_mm=0.5,
            approach="lateral",
            require_certified_rbh=False,
        )
        ub0 = sinus.implant_sinus_first_floor_protrusion_upper_bound_mm(
            bone_lm0, vol0, platform_lps=site0, axis_lps=axis0, length_mm=9.5, radius_mm=1.8
        )
        ready_k11h = sinus.sinus_readiness_metrics(
            vol0,
            segmentation=seg0,
            rbh_result=rbh0,
            dome_result=dome0,
            ridge_graft_mesh_vf=(graft_v0, graft_f0),
            min_graft_size_mm=1.0,
            max_graft_size_mm=30.0,
        )
        rbh_cert0 = replace(
            rbh0,
            rbh_lower_bound_mm=5.5,
            rbh_lower_bound_after_budget_mm=5.0,
            provenance={
                **rbh0.provenance,
                "rbh_status": "CERTIFIED",
                "rbh_lower_bound_certified": True,
            },
        )
        ready0 = sinus.sinus_readiness_metrics(
            vol0,
            segmentation=seg0,
            rbh_result=rbh_cert0,
            dome_result=replace(dome0, rbh_status="CERTIFIED", rbh_lower_bound_mm=5.5, rbh_after_budget_mm=5.0),
            ridge_graft_mesh_vf=(graft_v0, graft_f0),
            min_graft_size_mm=1.0,
            max_graft_size_mm=30.0,
        )

    assert dome0.analytic_volume_mm3 == pytest.approx(0.5 * math.pi * (3.5 ** 2) * 4.0, abs=1e-12)
    assert dome0.planned_volume_mm3 == pytest.approx(dome0.analytic_volume_mm3, rel=0.08)
    assert ready_k11h.l6_quant_ready is False
    assert ready_k11h.blocker_code == "RBH_UNCERTIFIED"
    assert ready_k11h.rbh_status == "UNKNOWN"
    assert ready0.l6_quant_ready is True
    assert ready0.blocker_code == "NONE"
    assert ready0.rbh_status == "CERTIFIED"
    assert ready0.ridge_graft_volume_mm3 is not None and ready0.ridge_graft_volume_mm3 > 10.0

    # Zero-PHI verification: sentinel UID and raw coordinates never appear in readiness dict:
    rdict = ready0.as_dict()
    assert "PHI-SENTINEL" not in repr(rdict)
    assert "PHI-SENTINEL" not in repr(seg0.provenance["sinus_readiness_metrics"])
    assert "PHI-SENTINEL" not in repr(rbh0.provenance["sinus_readiness_metrics"])
    allowed_enums = {
        "CBCT_LPS",
        "ESTIMATED",
        "CERTIFIED",
        "UNKNOWN",
        "UNMEASURED",
        "NONE",
        "SINUS_FOV_TRUNCATED",
        "RBH_UNCERTIFIED",
        "SINUS_UNMEASURED",
        "SINUS_ABSENT",
    }
    for key, val in rdict.items():
        if isinstance(val, str):
            assert val in allowed_enums, f"Unexpected free-text string in {key}: {val!r}"

    # Pure translation ||t|| = 1000 mm invariance of segment_sinus_roi + full SE(3) ||t|| = 1000 mm invariance:
    t_shift = np.array([600.0, -600.0, 529.1502622129182], dtype=np.float64)
    assert math.isclose(float(np.linalg.norm(t_shift)), 1000.0, rel_tol=1e-9)
    aff_t = vol0.affine.copy()
    aff_t[:3, 3] += t_shift
    vol_t = Volume(data=vol0.data, affine=aff_t, spacing=vol0.spacing, series_uid=vol0.series_uid)
    roi_t = (
        tuple(float(roi0[0][k] + t_shift[k]) for k in range(3)),
        tuple(float(roi0[1][k] + t_shift[k]) for k in range(3)),
    )
    seg_t = sinus.segment_sinus_roi(vol_t, roi_t, bone_threshold=500.0, air_threshold=-500.0)
    assert np.array_equal(seg_t.bone_mask, seg0.bone_mask)
    assert np.array_equal(seg_t.air_mask, seg0.air_mask)

    for seed in range(6):
        mat = _rigid_1000mm(505 + seed)
        aff_m = mat @ vol0.affine
        vol_m = Volume(data=vol0.data, affine=aff_m, spacing=vol0.spacing, series_uid="SE3-1000")
        bone_m = LabelMap(seg0.bone_mask, aff_m)
        air_m = LabelMap(seg0.air_mask, aff_m)
        site_m = frames.apply(mat, site0)[0]
        axis_m = mat[:3, :3] @ axis0
        graft_vm = frames.apply(mat, graft_v0)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rbh_m = sinus.residual_bone_height(
                bone_m, air_m, vol_m, site_lps=site_m, axis_lps=axis_m, error_budget_mm=0.5
            )
            dome_m = sinus.sinus_lift_dome(
                bone_m,
                air_m,
                vol_m,
                site_lps=site_m,
                axis_lps=axis_m,
                elevation_height_mm=4.0,
                lift_radius_mm=3.5,
                error_budget_mm=0.5,
                approach="lateral",
                require_certified_rbh=False,
            )
            ub_m = sinus.implant_sinus_first_floor_protrusion_upper_bound_mm(
                bone_m, vol_m, platform_lps=site_m, axis_lps=axis_m, length_mm=9.5, radius_mm=1.8
            )
            ready_m_k11h = sinus.sinus_readiness_metrics(
                vol_m,
                bone_mask=bone_m,
                sinus_floor_or_cavity_mask=air_m,
                rbh_result=rbh_m,
                dome_result=dome_m,
                ridge_graft_mesh_vf=(graft_vm, graft_f0),
                min_graft_size_mm=1.0,
                max_graft_size_mm=30.0,
            )
            rbh_cert_m = replace(
                rbh_m,
                rbh_lower_bound_mm=5.5,
                rbh_lower_bound_after_budget_mm=5.0,
                provenance={
                    **rbh_m.provenance,
                    "rbh_status": "CERTIFIED",
                    "rbh_lower_bound_certified": True,
                },
            )
            ready_m = sinus.sinus_readiness_metrics(
                vol_m,
                bone_mask=bone_m,
                sinus_floor_or_cavity_mask=air_m,
                rbh_result=rbh_cert_m,
                dome_result=replace(dome_m, rbh_status="CERTIFIED", rbh_lower_bound_mm=5.5, rbh_after_budget_mm=5.0),
                ridge_graft_mesh_vf=(graft_vm, graft_f0),
                min_graft_size_mm=1.0,
                max_graft_size_mm=30.0,
            )

        assert rbh_m.rbh_mm == pytest.approx(rbh0.rbh_mm, abs=1e-11)
        assert rbh_m.rbh_lower_bound_mm is None
        assert ready_m_k11h.l6_quant_ready is False
        assert ready_m_k11h.blocker_code == "RBH_UNCERTIFIED"
        np.testing.assert_allclose(
            rbh_m.crest_point_lps, frames.apply(mat, rbh0.crest_point_lps)[0], atol=1e-10
        )
        np.testing.assert_allclose(
            rbh_m.sinus_floor_point_lps,
            frames.apply(mat, rbh0.sinus_floor_point_lps)[0],
            atol=1e-10,
        )
        assert ub_m == pytest.approx(ub0, abs=1e-10)
        assert dome_m.planned_volume_mm3 == pytest.approx(dome0.planned_volume_mm3, rel=0.02)
        assert ready_m.l6_quant_ready is True
        assert ready_m.blocker_code == "NONE"
        assert ready_m.ridge_graft_volume_mm3 == pytest.approx(
            ready0.ridge_graft_volume_mm3, rel=0.02
        )


def test_item4_sinus_fail_closed_nan_inf_bool_fov_truncation_and_zero_warnings() -> None:
    """Verify strict fail-closed on NaN/Inf/bool/FOV-truncated/uncertified sinus inputs with 0 RuntimeWarning."""
    vol0, roi0 = _make_synthetic_sinus_case()
    seg0 = sinus.segment_sinus_roi(vol0, roi0, bone_threshold=500.0, air_threshold=-500.0)
    bone_lm0 = LabelMap(seg0.bone_mask, seg0.affine)
    air_lm0 = LabelMap(seg0.air_mask, seg0.affine)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # 1. Bool volume data rejected:
        vol_bool = Volume(
            data=np.ones((10, 10, 10), dtype=bool),
            affine=np.eye(4),
            spacing=(1.0, 1.0, 1.0),
            series_uid="BOOL-VOL",
        )
        with pytest.raises(sinus.SinusError):
            sinus.segment_sinus_roi(vol_bool, ((1.0, 1.0, 1.0), (5.0, 5.0, 5.0)), bone_threshold=1.0, air_threshold=0.0)

        # 2. NaN or Inf inside bone_mask or sinus_mask fails closed in RBH / dome / readiness:
        k_b, j_b, i_b = [int(arr[0]) for arr in np.nonzero(seg0.bone_mask)]
        k_a, j_a, i_a = [int(arr[0]) for arr in np.nonzero(seg0.air_mask)]
        for bad_val, idx in ((np.nan, (k_b, j_b, i_b)), (np.inf, (k_a, j_a, i_a))):
            bad_data = vol0.data.copy()
            bad_data[idx] = bad_val
            bad_vol = Volume(data=bad_data, affine=vol0.affine, spacing=vol0.spacing, series_uid="NAN-VOL")
            with pytest.raises(sinus.SinusError):
                sinus.residual_bone_height(
                    bone_lm0, air_lm0, bad_vol, site_lps=(0.0, 0.0, 4.0), axis_lps=(0.0, 0.0, 1.0), error_budget_mm=0.5
                )
            with pytest.raises(sinus.SinusError):
                sinus.sinus_lift_dome(
                    bone_lm0,
                    air_lm0,
                    bad_vol,
                    site_lps=(0.0, 0.0, 4.0),
                    axis_lps=(0.0, 0.0, 1.0),
                    elevation_height_mm=3.0,
                    lift_radius_mm=3.0,
                    error_budget_mm=0.5,
                )
            with pytest.raises(sinus.SinusError):
                sinus.sinus_readiness_metrics(bad_vol, bone_mask=bone_lm0, sinus_floor_or_cavity_mask=air_lm0)

        # 3. FOV-truncated sinus fails closed in sinus_lift_dome and marks blocker SINUS_FOV_TRUNCATED:
        air_trunc = seg0.air_mask.copy()
        air_trunc[-1, 30, 30] = True
        air_trunc_lm = LabelMap(air_trunc, vol0.affine)
        with pytest.raises(sinus.SinusError):
            sinus.sinus_lift_dome(
                bone_lm0,
                air_trunc_lm,
                vol0,
                site_lps=(0.0, 0.0, 4.0),
                axis_lps=(0.0, 0.0, 1.0),
                elevation_height_mm=3.0,
                lift_radius_mm=3.0,
                error_budget_mm=0.5,
            )
        rbh_trunc = sinus.residual_bone_height(
            bone_lm0, air_trunc_lm, vol0, site_lps=(0.0, 0.0, 4.0), axis_lps=(0.0, 0.0, 1.0), error_budget_mm=0.5
        )
        ready_trunc = sinus.sinus_readiness_metrics(
            vol0, bone_mask=bone_lm0, sinus_floor_or_cavity_mask=air_trunc_lm, rbh_result=rbh_trunc
        )
        assert ready_trunc.l6_quant_ready is False
        assert ready_trunc.truncated_sinus is True
        assert ready_trunc.blocker_code == "SINUS_FOV_TRUNCATED"

        # 4. Bad dome / readiness parameters fail closed:
        for bad_kw in (
            {"elevation_height_mm": 0.0, "lift_radius_mm": 3.0, "error_budget_mm": 0.5},
            {"elevation_height_mm": True, "lift_radius_mm": 3.0, "error_budget_mm": 0.5},
            {"elevation_height_mm": float("nan"), "lift_radius_mm": 3.0, "error_budget_mm": 0.5},
            {"elevation_height_mm": 3.0, "lift_radius_mm": -1.0, "error_budget_mm": 0.5},
            {"elevation_height_mm": 3.0, "lift_radius_mm": 3.0, "error_budget_mm": -0.1},
            {"elevation_height_mm": 3.0, "lift_radius_mm": 3.0, "error_budget_mm": 0.5, "approach": "auto"},
            {"elevation_height_mm": 3.0, "lift_radius_mm": 3.0, "error_budget_mm": 0.5, "supersample": True},
        ):
            with pytest.raises(sinus.SinusError):
                sinus.sinus_lift_dome(
                    bone_lm0,
                    air_lm0,
                    vol0,
                    site_lps=(0.0, 0.0, 4.0),
                    axis_lps=(0.0, 0.0, 1.0),
                    **bad_kw,  # type: ignore[arg-type]
                )

        # Missing graft bounds or malformed graft mesh fails closed:
        gv_ok, gf_ok = _closed_box_mesh((0.0, 0.0, 3.0), (2.0, 2.0, 1.5))
        with pytest.raises(sinus.SinusError):
            sinus.sinus_readiness_metrics(
                vol0, segmentation=seg0, ridge_graft_mesh_vf=(gv_ok, gf_ok)
            )
        with pytest.raises(sinus.SinusError):
            sinus.sinus_readiness_metrics(
                vol0,
                segmentation=seg0,
                ridge_graft_mesh_vf=(gv_ok, gf_ok[:8]),  # open mesh
                min_graft_size_mm=1.0,
                max_graft_size_mm=20.0,
            )


def test_real_lower_and_real_upper_local_bundles_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify real_lower and real_upper local BlueSky bundles when IMPLANTVN_DEMO_BUNDLE_DIR is set."""
    repo_root = Path(__file__).resolve().parents[1]
    bundle_root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not bundle_root:
        for cand_dir in (
            repo_root / "outputs" / "demo_bundles",
            repo_root.parent.parent / "implantvn" / "outputs" / "demo_bundles",
        ):
            if (cand_dir / "real_lower" / "manifest.json").is_file():
                bundle_root = str(cand_dir)
                break
    if not bundle_root or not Path(bundle_root).is_dir():
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not available on this machine")

    slicer_dir = str(repo_root / "slicer" / "ImplantVN")
    if slicer_dir not in sys.path:
        sys.path.insert(0, slicer_dir)
    from ImplantVNLib.logic.real_sample import get_real_bundle

    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", bundle_root)
    for case_id in ("real_lower", "real_upper"):
        bundle = get_real_bundle(case_id)
        aff = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
        sp = tuple(float(v) for v in bundle.meta["spacing_mm"])
        cbct_vol = Volume(
            data=bundle.volume_data,
            affine=aff,
            spacing=(sp[0], sp[1], sp[2]),
            series_uid=bundle.case_id,
        )
        bone_key = "mandible" if case_id == "real_lower" else "maxilla_skull"
        raw_bone = bundle.masks.get(bone_key)
        assert raw_bone is not None
        bone_lm = LabelMap(raw_bone, aff)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            if case_id == "real_lower":
                ready = sinus.sinus_readiness_metrics(
                    cbct_vol, bone_mask=bone_lm, allow_missing_sinus=True
                )
                assert ready.l6_quant_ready is False
                assert ready.blocker_code == "SINUS_ABSENT"
                assert ready.bone_voxel_count > 0
            else:
                # real_upper: verify FOV-truncated upper maxillary air is flagged fail-closed
                nk, nj, ni = cbct_vol.data.shape
                corners = cbct_vol.index_to_lps(
                    np.array([[2, 2, max(2, nk // 2)], [ni - 3, nj - 3, nk - 2]], dtype=np.float64)
                )
                lo_pt = tuple(float(v) for v in np.minimum(corners[0], corners[1]))
                hi_pt = tuple(float(v) for v in np.maximum(corners[0], corners[1]))
                seg_u = sinus.segment_sinus_roi(
                    cbct_vol, (lo_pt, hi_pt), bone_threshold=300.0, air_threshold=-400.0
                )
                ready_u = sinus.sinus_readiness_metrics(cbct_vol, segmentation=seg_u)
                assert ready_u.bone_voxel_count > 0
                assert ready_u.sinus_voxel_count > 0
                assert ready_u.truncated_sinus is True
                assert ready_u.l6_quant_ready is False
                assert ready_u.blocker_code == "SINUS_FOV_TRUNCATED"
                assert np.allclose(seg_u.affine, aff)


# ===========================================================================
# 5. AUDIT-V280 R2 Regressions (P1-1, P2-1, P2-2, P3-1)
# ===========================================================================


def test_r2_p1_1_sinus_lift_dome_default_requires_certified_rbh() -> None:
    """P1-1: sinus_lift_dome defaults to require_certified_rbh=True and rejects RBH=UNKNOWN."""
    # 1. Exact AUDIT-V280 repro: flat slab z in [4, 10] at site=(0.25, 0.25, 4.0) (mixed crest cell -> UNKNOWN)
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    aff[:3, 3] = [-10.0, -10.0, 0.0]
    kk, jj, ii = np.meshgrid(np.arange(48), np.arange(40), np.arange(40), indexing="ij")
    xm = -10.0 + ii * 0.5
    ym = -10.0 + jj * 0.5
    zm = kk * 0.5
    in_arch = (np.abs(xm) <= 8.0) & (np.abs(ym) <= 8.0)
    bone_unk = in_arch & (zm >= 4.0) & (zm <= 10.0)
    mucosa = in_arch & (zm > 10.0) & (zm <= 11.0)
    air = (np.abs(xm) <= 7.0) & (np.abs(ym) <= 7.0) & (zm > 11.0) & (zm <= 20.0)
    roof = in_arch & (zm > 20.0) & (zm <= 22.0)
    data = np.full((48, 40, 40), 40.0, dtype=np.float32)
    data[mucosa] = 80.0
    data[bone_unk | roof] = 900.0
    data[air] = -950.0
    vol = Volume(data=data, affine=aff, spacing=(0.5, 0.5, 0.5), series_uid="P1-1-SLAB")
    bone_lm_unk = LabelMap(bone_unk, aff)
    air_lm = LabelMap(air, aff)

    rbh_unk = sinus.residual_bone_height(
        bone_lm_unk, air_lm, vol, site_lps=(0.25, 0.25, 4.0), axis_lps=(0.0, 0.0, 1.0), error_budget_mm=0.5
    )
    assert rbh_unk.rbh_lower_bound_mm is None
    assert rbh_unk.provenance["rbh_status"] == "UNKNOWN"

    # Calling sinus_lift_dome with DEFAULT parameters (omitting require_certified_rbh) MUST raise SinusError:
    with pytest.raises(sinus.SinusError, match="require_certified_rbh=True"):
        sinus.sinus_lift_dome(
            bone_lm_unk,
            air_lm,
            vol,
            site_lps=(0.25, 0.25, 4.0),
            axis_lps=(0.0, 0.0, 1.0),
            elevation_height_mm=4.0,
            lift_radius_mm=3.5,
            error_budget_mm=0.5,
        )

    # Explicit require_certified_rbh=False permits research envelope while keeping UNKNOWN status:
    dome_unk = sinus.sinus_lift_dome(
        bone_lm_unk,
        air_lm,
        vol,
        site_lps=(0.25, 0.25, 4.0),
        axis_lps=(0.0, 0.0, 1.0),
        elevation_height_mm=4.0,
        lift_radius_mm=3.5,
        error_budget_mm=0.5,
        require_certified_rbh=False,
    )
    assert dome_unk.rbh_status == "UNKNOWN"
    assert dome_unk.rbh_lower_bound_mm is None

    # 2. Signature default MUST be True, non-bool require_certified_rbh rejected, and certified dome ready:
    import inspect

    assert inspect.signature(sinus.sinus_lift_dome).parameters["require_certified_rbh"].default is True
    for bad_flag in (1, 0, None, "False", np.bool_(False)):
        with pytest.raises(sinus.SinusError, match="require_certified_rbh"):
            sinus.sinus_lift_dome(
                bone_lm_unk,
                air_lm,
                vol,
                site_lps=(0.25, 0.25, 4.0),
                axis_lps=(0.0, 0.0, 1.0),
                elevation_height_mm=4.0,
                lift_radius_mm=3.5,
                error_budget_mm=0.5,
                require_certified_rbh=bad_flag,  # type: ignore[arg-type]
            )

    dome_cert = replace(
        dome_unk,
        rbh_status="CERTIFIED",
        rbh_lower_bound_mm=5.5,
        rbh_after_budget_mm=5.0,
    )
    ready_cert = sinus.sinus_readiness_metrics(
        vol,
        bone_mask=bone_lm_unk,
        sinus_floor_or_cavity_mask=air_lm,
        dome_result=dome_cert,
    )
    assert ready_cert.l6_quant_ready is True
    assert ready_cert.blocker_code == "NONE"
    assert ready_cert.rbh_status == "CERTIFIED"
    assert ready_cert.rbh_lower_bound_mm == pytest.approx(5.5, abs=1e-12)


def test_r2_p2_1_sinus_readiness_metrics_dome_only_rejects_phi_and_nonfinite() -> None:
    """P2-1: sinus_readiness_metrics(..., rbh_result=None, dome_result=...) validates enum & finite non-bool floats."""
    vol0, roi0 = _make_synthetic_sinus_case()
    seg0 = sinus.segment_sinus_roi(vol0, roi0, bone_threshold=500.0, air_threshold=-500.0)
    bone_lm0 = LabelMap(seg0.bone_mask, seg0.affine)
    dome0 = sinus.sinus_lift_dome(
        bone_lm0,
        seg0,
        vol0,
        site_lps=(0.0, 0.0, 4.0),
        axis_lps=(0.0, 0.0, 1.0),
        elevation_height_mm=4.0,
        lift_radius_mm=3.5,
        error_budget_mm=0.5,
        require_certified_rbh=False,
    )

    # Valid dome-only call (rbh_result=None) succeeds cleanly with 0 PHI:
    ready_ok = sinus.sinus_readiness_metrics(vol0, segmentation=seg0, dome_result=dome0)
    assert ready_ok.rbh_status == "UNKNOWN"
    assert ready_ok.rbh_lower_bound_mm is None
    assert ready_ok.l6_quant_ready is False
    assert ready_ok.blocker_code == "RBH_UNCERTIFIED"

    # Free-text / PHI / wrong-enum rbh_status MUST fail closed with 0 PHI echoed in SinusError:
    phi_str = "PATIENT_NguyenVanA_0912345678"
    for bad_status in (phi_str, "", "UNMEASURED", "certified", "NONE", None, True, False, 123):
        bad_dome = replace(dome0, rbh_status=bad_status)  # type: ignore[arg-type]
        with pytest.raises(sinus.SinusError) as exc_info:
            sinus.sinus_readiness_metrics(vol0, segmentation=seg0, dome_result=bad_dome)
        assert "PATIENT_NguyenVanA" not in str(exc_info.value)

    # Non-finite, negative, or boolean rbh_lower_bound_mm / rbh_display_mm MUST fail closed:
    for bad_lb in (
        float("nan"),
        float("inf"),
        -float("inf"),
        -0.01,
        True,
        False,
        np.bool_(False),
        np.bool_(True),
        "5.0",
    ):
        bad_dome_lb = replace(dome0, rbh_status="CERTIFIED", rbh_lower_bound_mm=bad_lb)  # type: ignore[arg-type]
        with pytest.raises(sinus.SinusError):
            sinus.sinus_readiness_metrics(vol0, segmentation=seg0, dome_result=bad_dome_lb)

    for bad_disp in (
        float("nan"),
        float("inf"),
        -float("inf"),
        -0.01,
        True,
        False,
        np.bool_(False),
        np.bool_(True),
        None,
        "6.0",
    ):
        bad_dome_disp = replace(dome0, rbh_display_mm=bad_disp)  # type: ignore[arg-type]
        with pytest.raises(sinus.SinusError):
            sinus.sinus_readiness_metrics(vol0, segmentation=seg0, dome_result=bad_dome_disp)

    # Inconsistent status vs lower bound also fails closed:
    with pytest.raises(sinus.SinusError):
        sinus.sinus_readiness_metrics(
            vol0,
            segmentation=seg0,
            dome_result=replace(dome0, rbh_status="CERTIFIED", rbh_lower_bound_mm=None),
        )
    with pytest.raises(sinus.SinusError):
        sinus.sinus_readiness_metrics(
            vol0,
            segmentation=seg0,
            dome_result=replace(dome0, rbh_status="UNKNOWN", rbh_lower_bound_mm=5.5),
        )


def test_r2_p2_2_and_p3_1_guide_window_bool_tolerance_and_zero_area_clip() -> None:
    """P2-2 & P3-1: _opening_profile rejects bool/np.bool_ tolerance; _clip_aperture_z drops zero-area grazing pieces."""
    corners = np.array([[-2.0, -1.5], [2.0, -1.5], [2.0, 1.5], [-2.0, 1.5]], dtype=np.float64)
    rim = np.vstack([np.column_stack((corners, np.full(4, z))) for z in (-2.0, 2.0)])
    faces: list[tuple[int, int, int]] = []
    for i in range(4):
        j = (i + 1) % 4
        faces.extend(((i, j, i + 4), (i + 4, j, j + 4)))
    faces_arr = np.asarray(faces, dtype=np.int64)
    win = WindowSpec(np.eye(4, dtype=np.float64), (4.0, 3.0, 4.0))

    # P2-2: bool and np.bool_ (including False and np.bool_(False)) MUST raise GuideWindowError:
    for bad_tol in (
        False,
        True,
        np.bool_(False),
        np.bool_(True),
        None,
        "0",
        -1e-9,
        float("nan"),
        float("inf"),
        np.array([0.0, 0.0]),
    ):
        with pytest.raises(gw.GuideWindowError):
            gw._opening_profile(rim, faces_arr, win, bad_tol)

    # Genuine numeric zero and positive float tolerances remain valid:
    for ok_tol in (0, 0.0, np.float64(0.0), 0.1):
        prof = gw._opening_profile(rim, faces_arr, win, ok_tol)
        assert (prof["width_mm"], prof["height_mm"]) == pytest.approx((4.0, 3.0), abs=1e-12)

    # P3-1: Triangles touching z = +-(depth + _APERTURE_Z_EPS_MM) from the outside must NOT emit (V0, V0, V0) or line slivers:
    depth = 3.0
    slack = depth + gw._APERTURE_Z_EPS_MM
    for sgn in (-1.0, 1.0):
        # 1 vertex on +-slack, 2 vertices outside -> 0 triangles (no (V0, V0, V0) point degenerate)
        tri_touch1 = np.array(
            [[[0.0, 0.0, sgn * slack], [1.0, 0.0, sgn * (slack + 0.5)], [0.0, 1.0, sgn * (slack + 0.5)]]],
            dtype=np.float64,
        )
        out1 = gw._clip_aperture_z(tri_touch1, depth)
        assert out1.shape == (0, 3, 3)

        # 2 vertices on +-slack, 1 vertex outside -> 0 triangles (no (V0, V0, V1) line degenerate)
        tri_touch2 = np.array(
            [[[0.0, 0.0, sgn * slack], [1.0, 0.0, sgn * slack], [0.0, 1.0, sgn * (slack + 0.5)]]],
            dtype=np.float64,
        )
        out2 = gw._clip_aperture_z(tri_touch2, depth)
        assert out2.shape == (0, 3, 3)

        # 1 vertex on +-slack, 1 vertex inside (z=0), 1 vertex outside -> 1 non-degenerate triangle with area > 0
        tri_cross = np.array(
            [[[0.0, 0.0, sgn * slack], [1.0, 0.0, 0.0], [0.0, 1.0, sgn * (slack + 0.5)]]],
            dtype=np.float64,
        )
        out_cross = gw._clip_aperture_z(tri_cross, depth)
        assert out_cross.shape == (1, 3, 3)
        area_vec = np.cross(out_cross[0, 1] - out_cross[0, 0], out_cross[0, 2] - out_cross[0, 0])
        assert float(np.linalg.norm(area_vec)) > 0.1
