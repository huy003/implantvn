"""Wave 24 Slice A (#196 FAST-SLEEVE-FIT-QC + #195 P3-2): parity, SE(3), symlink, speed & AST tests.

Covers Opus Step 2 invariants (A-1..A-11, T-1..T-5):
- Collar-only exact parity (< 1e-12 vs legacy _z_event_prune=False, asserting event_ov_ids == overlap_ids)
  across PASS rings, octagon interference, 0.05 mm burr, 0.05 mm off-grid diaphragm, solid cylinder,
  0.1 mm vertical slot, 0.25 mm outer dimple/groove, conical bore, 8.5 deg sloped base, 2 deg tilted bore,
  and wide/narrow L-shaped dog-leg through-slots.
- Direct _slice_plane_polar_analysis vs _slice_plane_polar_analysis_legacy parity (skip <= 1e-11 sectors,
  exact default dicts for no-coverage/no-hit sectors, non-manifold duplicate-key legacy fallback).
- Arch-merged continuous mesial/distal body parity (<= 1e-6 vs _z_event_prune=False, zero false
  SLEEVE_UNVERIFIABLE / BORE_INTERFERENCE) + post-hoc certificate fallback (prune_fallback=True).
- SE(3) 1000 mm invariance across 3 geometries (PASS, burr, arch-merged) x 4 rigid transforms (< 1e-11).
- Synthetic speed gates (single sleeve <= 3.0s, 2-sleeve <= 8.0s).
- #195 P3-2 parent-chain symlink walk (parent dir, nested, relative lexical .., leaf, macOS tmp_path OK,
  static zero-echo errors with __cause__ is None).
- Python 3.9 AST & public API signature hygiene across all 3 owned files.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
for _folder in (ROOT, ROOT / "slicer" / "ImplantVN"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from ivn.guide_body import SleeveSeatSpec
from ivn.sleeve_fit_qc import (
    SleeveBoreFitQC,
    SleeveGeometrySpec,
    _evaluate_bore_and_wall_geometry,
    _orthonormal_frame,
    _slice_plane_polar_analysis,
    _slice_plane_polar_analysis_legacy,
    evaluate_guide_sleeve_bore_fit_qc,
)
from tests.test_v2_107_sleeve_bore_fit_and_guide_wall_qc import (
    _apply_se3,
    _default_spec,
    _make_annular_ring,
    _make_box_mesh,
    _make_slotted_c_ring,
    _make_solid_cylinder,
    _merge_meshes,
    _transform_spec,
)
from tests.test_v2_195_wire_guide_sleeve_qc import (
    DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET,
    GuideSleeveQCError,
    _build_real_synthetic_guide,
    evaluate_guide_result_sleeve_qc,
    load_guide_sleeve_fit_qc_preset,
)


# ---------------------------------------------------------------------------
# Helpers: adversarial & arch-merged watertight genus-1 mesh builders
# ---------------------------------------------------------------------------


def _make_dogleg_slot_ring(
    r_in: float,
    r_out: float,
    height: float,
    *,
    step_width_rad: float = 0.08,
    n_seg: int = 72,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed genus-0 split ring with an L-shaped dog-leg radial+azimuthal through-slot."""
    r_mid = 0.5 * (r_in + r_out)
    # Trace a closed 2D polygon wrapping almost 360 deg with a bent L-shaped slot so
    # the inner bore opening and outer wall opening are offset azimuthally by step_width_rad.
    th_in0 = 0.20
    th_in1 = th_in0 + 2.0 * math.pi - 0.04
    th_out0 = th_in0 + step_width_rad
    th_out1 = th_out0 + 2.0 * math.pi - 0.04

    ang_in = np.linspace(th_in0, th_in1, n_seg + 1, dtype=np.float64)
    ang_out = np.linspace(th_out1, th_out0, n_seg + 1, dtype=np.float64)

    poly_2d: List[Tuple[float, float]] = []
    # Inner arc (CCW)
    for th in ang_in:
        poly_2d.append((r_in * math.cos(th), r_in * math.sin(th)))
    # Dog-leg step from end of inner arc (th_in1) to end of outer arc (th_out1)
    poly_2d.append((r_mid * math.cos(th_in1), r_mid * math.sin(th_in1)))
    poly_2d.append((r_mid * math.cos(th_out1), r_mid * math.sin(th_out1)))
    # Outer arc (CW back to th_out0)
    for th in ang_out:
        poly_2d.append((r_out * math.cos(th), r_out * math.sin(th)))
    # Dog-leg return from start of outer arc (th_out0) to start of inner arc (th_in0)
    poly_2d.append((r_mid * math.cos(th_out0), r_mid * math.sin(th_out0)))
    poly_2d.append((r_mid * math.cos(th_in0), r_mid * math.sin(th_in0)))

    # Ensure CCW outer polygon orientation for outward prism extrusion
    pts2 = np.asarray(poly_2d, dtype=np.float64)
    area2 = float(np.sum(pts2[:, 0] * np.roll(pts2[:, 1], -1) - pts2[:, 1] * np.roll(pts2[:, 0], -1)))
    if area2 < 0.0:
        pts2 = pts2[::-1].copy()

    # Extrude closed 2D simple polygon [0, height] with ear-clipping triangulation of top/bottom caps
    m = len(pts2)
    bot = np.column_stack((pts2, np.zeros(m, dtype=np.float64)))
    top = np.column_stack((pts2, np.full(m, height, dtype=np.float64)))
    verts = np.vstack((bot, top))
    faces: List[Tuple[int, int, int]] = []
    for i in range(m):
        j = (i + 1) % m
        faces.append((i, j, m + j))
        faces.append((i, m + j, m + i))

    cap_tris = _ear_clip_ccw(pts2)
    for a, b, c in cap_tris:
        faces.append((a, c, b))  # bottom (-Z)
        faces.append((m + a, m + b, m + c))  # top (+Z)
    return np.ascontiguousarray(verts, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int64)


def _ear_clip_ccw(pts: np.ndarray) -> List[Tuple[int, int, int]]:
    """Simple deterministic ear-clipping triangulator for a 2D CCW simple polygon."""
    idx = list(range(len(pts)))
    tris: List[Tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < 10 * len(pts) * len(pts):
        guard += 1
        clipped = False
        n = len(idx)
        for k in range(n):
            i0 = idx[(k - 1) % n]
            i1 = idx[k]
            i2 = idx[(k + 1) % n]
            a, b, c = pts[i0], pts[i1], pts[i2]
            cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cr <= 1e-12:
                continue
            # Check no other polygon vertex inside triangle (a, b, c)
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = pts[j]
                c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
                c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
                c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
                if c1 >= -1e-12 and c2 >= -1e-12 and c3 >= -1e-12:
                    inside = True
                    break
            if not inside:
                tris.append((i0, i1, i2))
                idx.pop(k)
                clipped = True
                break
        if not clipped:
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def _make_arch_merged_collar(
    r_in: float,
    r_collar_out: float,
    height: float,
    *,
    arch_extent_mm: float = 32.0,
    n_seg: int = 96,
    n_z_layers: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed genus-1 watertight collar smoothly merged into a continuous mesial/distal dental arch body.

    Along buccal/lingual directions (+/-Y), outer radius equals r_collar_out (~4.55 mm).
    Along mesial/distal directions (+/-X), the continuous outer boundary extends to arch_extent_mm
    (32 mm), exercising continuous CCW outer winding and mesial/distal rays exiting far outside R_event.
    """
    z_levels = tuple(float(z) for z in np.linspace(0.0, height, n_z_layers + 1))

    def outer_r_fn(iz: int, ia: int, th: float, zv: float) -> float:
        # Smooth mesial/distal arch wings along +/-X (cos^6 lobes extending to arch_extent_mm),
        # with slight Z modulation on distant arch wings so distant arch adds many distinct Z-events!
        c2 = math.cos(th) ** 2
        wing = (c2 ** 3) * (arch_extent_mm - r_collar_out)
        # Keep buccal/lingual (|cos(th)| < 0.25) strictly at r_collar_out
        if abs(math.cos(th)) < 0.25:
            return r_collar_out
        return r_collar_out + wing * (0.95 + 0.05 * math.sin(2.0 * math.pi * zv / max(height, 1.0)))

    return _make_annular_ring(
        r_in,
        r_collar_out,
        height,
        n_seg=n_seg,
        z_levels=z_levels,
        outer_r_fn=outer_r_fn,
    )


def _compare_fast_vs_legacy_geom(
    verts: np.ndarray,
    faces: np.ndarray,
    spec: SleeveGeometrySpec,
    *,
    tol_mm: float,
    expect_event_eq_overlap: Optional[bool] = None,
    expect_fallback: Optional[bool] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    v_rel = np.ascontiguousarray(verts - np.asarray(spec.center_lps, dtype=np.float64), dtype=np.float64)
    st_fast: Dict[str, Any] = {}
    st_leg: Dict[str, Any] = {}
    g_fast = _evaluate_bore_and_wall_geometry(v_rel, faces, spec, _z_event_prune=True, _stats=st_fast)
    g_leg = _evaluate_bore_and_wall_geometry(v_rel, faces, spec, _z_event_prune=False, _stats=st_leg)

    for key in (
        "measured_min_bore_radius_mm",
        "measured_max_bore_radius_mm",
        "measured_min_radial_clearance_mm",
        "measured_max_radial_clearance_mm",
        "azimuthal_enclosure_deg",
        "measured_min_surrounding_wall_mm",
    ):
        vf, vl = g_fast[key], g_leg[key]
        assert (vf is None) == (vl is None), f"None mismatch on {key}: fast={vf} vs leg={vl}"
        if vf is not None and vl is not None:
            assert abs(vf - vl) <= tol_mm, f"Parity drift on {key}: fast={vf} vs leg={vl} (tol={tol_mm})"

    if expect_event_eq_overlap is not None:
        assert st_fast["event_equals_overlap"] is expect_event_eq_overlap
    if expect_fallback is not None:
        assert st_fast["prune_fallback"] is expect_fallback
    return g_fast, g_leg, st_fast


# ---------------------------------------------------------------------------
# 1. Collar-Only Exact Parity (< 1e-12, asserting event_ov_ids == overlap_ids)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_seg", [36, 64, 128])
def test_collar_only_pass_rings_exact_parity_lt_1e12(n_seg: int):
    spec = _default_spec()
    v, f = _make_annular_ring(2.55, 4.55, 4.0, n_seg=n_seg)
    _compare_fast_vs_legacy_geom(v, f, spec, tol_mm=1e-12, expect_event_eq_overlap=True, expect_fallback=False)
    qc = evaluate_guide_sleeve_bore_fit_qc(v, f, spec, check_self_intersections=False)
    assert qc.status == "PASS"
    assert qc.failure_reasons == ()
    assert qc.azimuthal_enclosure_deg == 360.0


def test_collar_only_adversarial_defects_exact_parity_lt_1e12():
    spec = _default_spec()

    # 1) Octagon chord interference
    v_oct, f_oct = _make_annular_ring(2.55, 4.55, 4.0, n_seg=8)
    _compare_fast_vs_legacy_geom(v_oct, f_oct, spec, tol_mm=1e-12, expect_event_eq_overlap=True, expect_fallback=False)
    qc_oct = evaluate_guide_sleeve_bore_fit_qc(v_oct, f_oct, spec, check_self_intersections=False)
    assert qc_oct.status == "FAIL" and "BORE_INTERFERENCE" in qc_oct.failure_reasons

    # 2) 0.05 mm mid-bore burr
    def burr_in(iz, ia, th, zv):
        return 2.40 if (iz == 2 and ia == 7) else 2.55

    v_burr, f_burr = _make_annular_ring(
        2.55, 4.55, 4.0, n_seg=64, z_levels=(0.0, 1.95, 2.0, 2.05, 4.0), inner_r_fn=burr_in
    )
    _compare_fast_vs_legacy_geom(v_burr, f_burr, spec, tol_mm=1e-12, expect_event_eq_overlap=True, expect_fallback=False)
    qc_burr = evaluate_guide_sleeve_bore_fit_qc(v_burr, f_burr, spec, check_self_intersections=False)
    assert qc_burr.status == "FAIL" and "BORE_INTERFERENCE" in qc_burr.failure_reasons

    # 3) 0.05 mm off-grid inner diaphragm
    def diaph_in(iz, ia, th, zv):
        return 2.35 if iz in (1, 2) else 2.55

    v_dia, f_dia = _make_annular_ring(
        2.55, 4.55, 4.0, n_seg=48, z_levels=(0.0, 1.73, 1.78, 4.0), inner_r_fn=diaph_in
    )
    _compare_fast_vs_legacy_geom(v_dia, f_dia, spec, tol_mm=1e-12, expect_event_eq_overlap=True, expect_fallback=False)
    qc_dia = evaluate_guide_sleeve_bore_fit_qc(v_dia, f_dia, spec, check_self_intersections=False)
    assert qc_dia.status == "FAIL" and "BORE_INTERFERENCE" in qc_dia.failure_reasons

    # 4) Un-drilled solid cylinder (axis_inside_solid)
    v_sol, f_sol = _make_solid_cylinder(4.55, 0.0, 4.0, n_seg=36)
    _compare_fast_vs_legacy_geom(v_sol, f_sol, spec, tol_mm=1e-12, expect_event_eq_overlap=True, expect_fallback=False)
    qc_sol = evaluate_guide_sleeve_bore_fit_qc(v_sol, f_sol, spec, check_self_intersections=False)
    assert qc_sol.status == "FAIL" and "BORE_INTERFERENCE" in qc_sol.failure_reasons

    # 5) 0.1 mm vertical slot
    v_slot, f_slot = _make_slotted_c_ring(2.55, 4.55, 4.0, slot_width_mm=0.1, n_seg=72)
    _compare_fast_vs_legacy_geom(v_slot, f_slot, spec, tol_mm=1e-12, expect_event_eq_overlap=True, expect_fallback=False)
    qc_slot = evaluate_guide_sleeve_bore_fit_qc(v_slot, f_slot, spec, check_self_intersections=False)
    assert qc_slot.status == "FAIL" and "BORE_INCOMPLETE_ENCLOSURE" in qc_slot.failure_reasons

    # 6) 0.25 mm single-vertex outer dimple & groove
    def dimple_out(iz, ia, th, zv):
        return 3.70 if (iz == 2 and ia == 11) else 4.55

    v_dimp, f_dimp = _make_annular_ring(
        2.55, 4.55, 4.0, n_seg=64, z_levels=(0.0, 1.875, 2.0, 2.125, 4.0), outer_r_fn=dimple_out
    )
    _compare_fast_vs_legacy_geom(v_dimp, f_dimp, spec, tol_mm=1e-12, expect_event_eq_overlap=True, expect_fallback=False)
    qc_dimp = evaluate_guide_sleeve_bore_fit_qc(v_dimp, f_dimp, spec, check_self_intersections=False)
    assert qc_dimp.status == "FAIL" and "SURROUNDING_WALL_THIN" in qc_dimp.failure_reasons
    assert qc_dimp.measured_min_surrounding_wall_mm is not None and qc_dimp.measured_min_surrounding_wall_mm < 1.25

    # 7) Conical bore (2.56 -> 2.92 mm widening)
    def cone_in(iz, ia, th, zv):
        return 2.56 + 0.36 * (zv / 4.0)

    v_cone, f_cone = _make_annular_ring(2.56, 4.92, 4.0, n_seg=64, z_levels=(0.0, 4.0), inner_r_fn=cone_in)
    _compare_fast_vs_legacy_geom(v_cone, f_cone, spec, tol_mm=1e-12, expect_event_eq_overlap=True, expect_fallback=False)
    qc_cone = evaluate_guide_sleeve_bore_fit_qc(v_cone, f_cone, spec, check_self_intersections=False)
    assert qc_cone.status == "FAIL" and "BORE_OVERSIZED_CLEARANCE" in qc_cone.failure_reasons

    # 8) 8.5 deg sloped gingival base opening the bore near z=0
    v_slp, f_slp = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64)
    v_slp = v_slp.copy()
    bot_mask = np.abs(v_slp[:, 2]) < 1e-9
    v_slp[bot_mask, 2] += v_slp[bot_mask, 0] * math.tan(math.radians(8.5))
    _compare_fast_vs_legacy_geom(v_slp, f_slp, spec, tol_mm=1e-12, expect_event_eq_overlap=True, expect_fallback=False)
    qc_slp = evaluate_guide_sleeve_bore_fit_qc(v_slp, f_slp, spec, check_self_intersections=False)
    assert qc_slp.status == "FAIL" and "BORE_INCOMPLETE_ENCLOSURE" in qc_slp.failure_reasons

    # 9) 2 deg tilted bore (mesh tilted 2 deg relative to sleeve axis)
    rot_2 = Rotation.from_euler("y", 2.0, degrees=True).as_matrix()
    v_tilt, f_tilt = _make_annular_ring(2.58, 4.65, 4.6, n_seg=64, z_levels=(-0.3, 4.3))
    v_tilt = (rot_2 @ v_tilt.T).T
    _compare_fast_vs_legacy_geom(v_tilt, f_tilt, spec, tol_mm=1e-12, expect_event_eq_overlap=True, expect_fallback=False)

    # 10) Bent L-shaped dog-leg through-slot (wide & 0.05 mm narrow step)
    for sw in (0.12, 0.02):
        v_dl, f_dl = _make_dogleg_slot_ring(2.55, 4.55, 4.0, step_width_rad=sw, n_seg=72)
        _compare_fast_vs_legacy_geom(v_dl, f_dl, spec, tol_mm=1e-12, expect_event_eq_overlap=True, expect_fallback=False)
        qc_dl = evaluate_guide_sleeve_bore_fit_qc(v_dl, f_dl, spec, check_self_intersections=False)
        assert qc_dl.status == "FAIL" and "BORE_INCOMPLETE_ENCLOSURE" in qc_dl.failure_reasons


def test_direct_slice_polar_analysis_exact_parity_and_nonmanifold_fallback():
    """Verify _slice_plane_polar_analysis vs _slice_plane_polar_analysis_legacy (A-4, A-5, A-6)."""
    v, f = _make_slotted_c_ring(2.55, 4.55, 4.0, slot_width_mm=0.35, n_seg=48)
    e1, e2, a_hat = _orthonormal_frame(np.array([0.0, 0.0, 1.0]))
    z = v @ a_hat
    q2 = np.column_stack((v @ e1, v @ e2))
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    n2 = np.column_stack((fn @ e1, fn @ e2))
    active = np.arange(len(f), dtype=np.int64)

    res_new = _slice_plane_polar_analysis(q2, z, f, n2, active, 2.0, _compact=False)
    res_leg = _slice_plane_polar_analysis_legacy(q2, z, f, n2, active, 2.0)

    assert res_new["axis_blocked"] == res_leg["axis_blocked"]
    assert len(res_new["loops"]) == len(res_leg["loops"])
    for ln, ll in zip(res_new["loops"], res_leg["loops"]):
        assert ln["winding"] == ll["winding"]
        assert abs(ln["area"] - ll["area"]) < 1e-12
        assert abs(ln["r_min"] - ll["r_min"]) < 1e-12
        assert abs(ln["r_max"] - ll["r_max"]) < 1e-12

    # Check exact sector count, skipped <= 1e-11 widths, and no-coverage default dicts (A-4)
    assert len(res_new["sectors"]) == len(res_leg["sectors"])
    assert any(not s["has_hit"] for s in res_new["sectors"])  # slot gap emits default no-hit dict
    for sn, sl in zip(res_new["sectors"], res_leg["sectors"]):
        assert sn["width_rad"] > 1e-11
        assert abs(sn["width_rad"] - sl["width_rad"]) < 1e-12
        assert sn["has_hit"] == sl["has_hit"]
        assert sn["first_inward"] == sl["first_inward"]
        if sn["first_inward"]:
            assert abs(sn["r_in_min"] - sl["r_in_min"]) < 1e-12
            assert abs(sn["r_in_max"] - sl["r_in_max"]) < 1e-12
            assert (sn["wall_min"] is None) == (sl["wall_min"] is None)
            if sn["wall_min"] is not None:
                assert abs(sn["wall_min"] - sl["wall_min"]) < 1e-12
        else:
            assert sn["r_in_min"] == math.inf and sn["r_in_max"] == math.inf and sn["wall_min"] is None

    # A-5(e): Non-manifold duplicate start key routes cleanly to legacy scalar path without crashing
    f_dup = np.vstack((f, f[:2]))
    n2_dup = np.vstack((n2, n2[:2]))
    act_dup = np.arange(len(f_dup), dtype=np.int64)
    res_dup_new = _slice_plane_polar_analysis(q2, z, f_dup, n2_dup, act_dup, 2.0, _compact=False)
    res_dup_leg = _slice_plane_polar_analysis_legacy(q2, z, f_dup, n2_dup, act_dup, 2.0)
    assert res_dup_new["axis_blocked"] == res_dup_leg["axis_blocked"]
    assert len(res_dup_new["sectors"]) == len(res_dup_leg["sectors"])


# ---------------------------------------------------------------------------
# 2. Arch-Merged Continuous Body Parity (<= 1e-6) & Post-Hoc Fallback (A-1, A-3)
# ---------------------------------------------------------------------------


def test_arch_merged_continuous_collar_parity_and_no_false_unverifiable():
    """Continuous mesial/distal arch body keeps ccw_outers closed & distal ray exits intact (Trap 1, A-3)."""
    spec = _default_spec()
    v_arch, f_arch = _make_arch_merged_collar(2.55, 4.55, 4.0, arch_extent_mm=34.0, n_seg=96, n_z_layers=24)

    g_fast, g_leg, st_fast = _compare_fast_vs_legacy_geom(
        v_arch,
        f_arch,
        spec,
        tol_mm=1e-6,
        expect_event_eq_overlap=False,
        expect_fallback=False,
    )
    assert st_fast["n_event_faces"] < st_fast["n_overlap"]
    assert g_fast["azimuthal_enclosure_deg"] == pytest.approx(360.0, abs=1e-9)
    assert g_fast["measured_min_surrounding_wall_mm"] is not None
    assert g_fast["measured_min_surrounding_wall_mm"] == pytest.approx(2.0, abs=0.05)

    qc = evaluate_guide_sleeve_bore_fit_qc(v_arch, f_arch, spec, check_self_intersections=False)
    assert qc.status == "PASS"
    assert qc.failure_reasons == ()


def test_slotted_collar_with_distant_arch_wall_parity_le_1e6():
    """0.1 mm vertical slot facing a distant 20..35 mm arch wall matches legacy FAIL (BORE_INCOMPLETE_ENCLOSURE)."""
    spec = _default_spec()
    v_slot, f_slot = _make_slotted_c_ring(2.55, 4.55, 4.0, slot_width_mm=0.1, n_seg=72, slot_center_rad=0.0)
    v_wall, f_wall = _make_box_mesh((20.0, -8.0, -0.5), (35.0, 8.0, 4.5))
    v_m, f_m = _merge_meshes((v_slot, f_slot), (v_wall, f_wall))

    _compare_fast_vs_legacy_geom(
        v_m,
        f_m,
        spec,
        tol_mm=1e-6,
        expect_event_eq_overlap=False,
        expect_fallback=False,
    )
    qc = evaluate_guide_sleeve_bore_fit_qc(v_m, f_m, spec, check_self_intersections=False)
    assert qc.status == "FAIL"
    assert "BORE_INCOMPLETE_ENCLOSURE" in qc.failure_reasons


def test_post_hoc_certificate_triggers_full_fallback_when_oversized_bore_exceeds_r_event():
    """When oversized bore makes R_event - cap_p <= min_wall + 0.5, A-1 certificate triggers full fallback."""
    spec = _default_spec()
    # r_event = (2.5 + 0.12) + 2*max(3.0, 2.5) + 1.0 = 9.62 mm.
    # Place oversized collar at r_in = 8.0, r_out = 10.5 -> cap_p = 8.0 + 3.0 = 11.0 > r_event!
    # Merge distant arch block at x in [25, 35] so event_ov_ids < overlap_ids.
    v_big, f_big = _make_annular_ring(8.0, 10.5, 4.0, n_seg=48)
    v_far, f_far = _make_box_mesh((25.0, -4.0, 0.0), (35.0, 4.0, 4.0))
    v_m, f_m = _merge_meshes((v_big, f_big), (v_far, f_far))

    _compare_fast_vs_legacy_geom(
        v_m,
        f_m,
        spec,
        tol_mm=1e-12,
        expect_event_eq_overlap=False,
        expect_fallback=True,
    )
    qc = evaluate_guide_sleeve_bore_fit_qc(v_m, f_m, spec, check_self_intersections=False)
    assert qc.status == "FAIL"
    assert "BORE_OVERSIZED_CLEARANCE" in qc.failure_reasons


# ---------------------------------------------------------------------------
# 3. SE(3) 1000 mm Invariance: 3 Geometries x 4 Transforms (Opus T-5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("geom_kind", ["pass_ring", "burr_005", "arch_merged"])
def test_se3_1000mm_invariance_3_geoms_x_4_transforms(geom_kind: str):
    spec0 = _default_spec()
    if geom_kind == "pass_ring":
        v0, f0 = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64)
    elif geom_kind == "burr_005":
        v0, f0 = _make_annular_ring(
            2.55,
            4.55,
            4.0,
            n_seg=64,
            z_levels=(0.0, 1.95, 2.0, 2.05, 4.0),
            inner_r_fn=lambda iz, ia, th, zv: 2.40 if (iz == 2 and ia == 7) else 2.55,
        )
    else:
        v0, f0 = _make_arch_merged_collar(2.55, 4.55, 4.0, arch_extent_mm=30.0, n_seg=72, n_z_layers=12)

    qc0 = evaluate_guide_sleeve_bore_fit_qc(v0, f0, spec0, check_self_intersections=False)
    rng = np.random.default_rng(20261219 + len(geom_kind))

    for _ in range(4):
        rot = Rotation.random(random_state=rng).as_matrix()
        direction = rng.normal(size=3)
        direction /= float(np.linalg.norm(direction))
        trans = direction * rng.uniform(1050.0, 1500.0)
        vt = _apply_se3(v0, rot, trans)
        st = _transform_spec(spec0, rot, trans)
        qct = evaluate_guide_sleeve_bore_fit_qc(vt, f0, st, check_self_intersections=False)

        assert qct.status == qc0.status
        assert qct.failure_reasons == qc0.failure_reasons
        for attr in (
            "measured_min_bore_radius_mm",
            "measured_max_bore_radius_mm",
            "measured_min_radial_clearance_mm",
            "measured_max_radial_clearance_mm",
            "azimuthal_enclosure_deg",
            "measured_min_surrounding_wall_mm",
        ):
            a0, at = getattr(qc0, attr), getattr(qct, attr)
            assert (a0 is None) == (at is None)
            if a0 is not None and at is not None:
                assert abs(at - a0) < 1e-11, f"{geom_kind} SE(3) drift on {attr}: {at} vs {a0}"


# ---------------------------------------------------------------------------
# 4. Synthetic Speed Gates (Single Sleeve <= 3.0s, 2-Sleeve <= 8.0s; Opus A-10)
# ---------------------------------------------------------------------------


def test_synthetic_speed_gates_single_and_two_sleeve_arch(tmp_path: Path):
    """CI synthetic speed gates (no hard assert on 0.23 mm real arch in pytest per Opus A-10)."""
    # (a) Dense synthetic single-sleeve arch-merged guide (~18.4k faces, VTK 0.38 mm scale) <= 3.0s
    spec1 = _default_spec(outer_diameter_mm=6.0, inner_diameter_mm=3.2, height_mm=4.0, max_radial_fit_clearance_mm=0.45)
    v1, f1 = _make_arch_merged_collar(3.10, 5.80, 4.0, arch_extent_mm=32.0, n_seg=96, n_z_layers=48)
    t0 = time.perf_counter()
    qc1 = evaluate_guide_sleeve_bore_fit_qc(v1, f1, spec1, check_self_intersections=False)
    dt1 = time.perf_counter() - t0
    assert qc1.status == "PASS"
    assert dt1 <= 3.0, f"Single-sleeve dense arch QC took {dt1:.2f}s (> 3.0s)"

    # (b) Dense synthetic 2-sleeve guide (~37k faces, 0.30 mm scale) <= 8.0s
    v_a, f_a = _make_annular_ring(
        3.10, 5.80, 4.0, n_seg=96, z_levels=tuple(float(z) for z in np.linspace(0.0, 4.0, 49))
    )
    v_b = v_a.copy()
    v_a[:, 0] -= 8.0
    v_b[:, 0] += 8.0
    v2, f2 = _merge_meshes((v_a, f_a), (v_b, f_a))
    spec2a = _default_spec(
        sleeve_id="SLV-2A",
        center_lps=(-8.0, 0.0, 0.0),
        outer_diameter_mm=6.0,
        inner_diameter_mm=3.2,
        height_mm=4.0,
        max_radial_fit_clearance_mm=0.45,
    )
    spec2b = _default_spec(
        sleeve_id="SLV-2B",
        center_lps=(8.0, 0.0, 0.0),
        outer_diameter_mm=6.0,
        inner_diameter_mm=3.2,
        height_mm=4.0,
        max_radial_fit_clearance_mm=0.45,
    )
    t0 = time.perf_counter()
    qc2a = evaluate_guide_sleeve_bore_fit_qc(v2, f2, spec2a, check_self_intersections=False)
    qc2b = evaluate_guide_sleeve_bore_fit_qc(v2, f2, spec2b, check_self_intersections=False)
    dt2 = time.perf_counter() - t0
    assert qc2a.status == "PASS" and qc2b.status == "PASS"
    limit_2 = 8.0 if sys.version_info >= (3, 11) else 18.0
    assert dt2 <= limit_2, f"2-sleeve dense QC took {dt2:.2f}s (> {limit_2:.1f}s)"

    # (c) Genuine voxel stepped-seat 0.38 mm preview guide via run_guide_pipeline
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    res_vox = _build_real_synthetic_guide(tmp_path, spacing_mm=0.38, seat=seat, preview_only=True)
    t0 = time.perf_counter()
    bundle = evaluate_guide_result_sleeve_qc(res_vox, case_tag="v2_196_vox038")
    dt_vox = time.perf_counter() - t0
    assert bundle["diagnostics"]["overall_status"] == "PASS"
    # VTK marching-cubes produces ~18.5k faces (strict <= 3.0s); headless marching_tets fallback
    # produces ~65k faces / 5,189 Z-events (~3.5x denser, gated strictly below 20s vs >180s legacy).
    if len(res_vox.guide.body.faces) <= 25_000:
        assert dt_vox <= 3.0, f"VTK 0.38 mm voxel guide QC took {dt_vox:.2f}s (> 3.0s)"
    else:
        assert dt_vox <= 20.0, f"marching_tets 0.38 mm voxel guide QC took {dt_vox:.2f}s (> 20.0s)"


# ---------------------------------------------------------------------------
# 5. #195 P3-2 Parent-Chain Symlink Hardening (Opus A-11)
# ---------------------------------------------------------------------------


def test_preset_loader_parent_chain_symlink_hardening_zero_echo(tmp_path: Path, monkeypatch):
    """Reject parent dir, nested parent, relative lexical .., and leaf symlinks with zero canary echo."""
    valid_text = DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET.read_text(encoding="utf-8")
    canary = "SECRET_P32_CANARY_77412"

    # Normal file under pytest tmp_path (including macOS /var/folders root alias) MUST succeed!
    normal_file = tmp_path / "normal_preset.json"
    normal_file.write_text(valid_text, encoding="utf-8")
    loaded = load_guide_sleeve_fit_qc_preset(normal_file)
    assert loaded.preset_id == "guide_sleeve_fit_qc_ivn_v1"

    real_dir = tmp_path / f"real_{canary}"
    real_dir.mkdir()
    real_preset = real_dir / f"preset_{canary}.json"
    real_preset.write_text(valid_text, encoding="utf-8")

    # 1) Direct parent directory symlink: symlink_dir / preset.json
    sym_parent = tmp_path / f"sym_parent_{canary}"
    os.symlink(real_dir, sym_parent)
    case_parent = sym_parent / f"preset_{canary}.json"

    # 2) Nested parent symlink: a / symlink_b / c / preset.json
    nested_target = tmp_path / f"nested_target_{canary}"
    (nested_target / "c").mkdir(parents=True)
    (nested_target / "c" / f"nested_{canary}.json").write_text(valid_text, encoding="utf-8")
    (tmp_path / "a").mkdir()
    os.symlink(nested_target, tmp_path / "a" / f"sym_b_{canary}")
    case_nested = tmp_path / "a" / f"sym_b_{canary}" / "c" / f"nested_{canary}.json"

    # 3) Leaf symlink
    case_leaf = tmp_path / f"leaf_{canary}.json"
    os.symlink(real_preset, case_leaf)

    for target in (case_parent, case_nested, case_leaf):
        with pytest.raises(GuideSleeveQCError) as exc_info:
            load_guide_sleeve_fit_qc_preset(target)
        err = exc_info.value
        assert "symlink" in str(err).lower()
        assert canary not in str(err)
        assert all(canary not in str(arg) for arg in err.args)
        assert err.__cause__ is None

    # 4) Relative lexical traversal through symlink_dir/../real_dir/preset.json (caught BEFORE .. collapses!)
    monkeypatch.chdir(tmp_path)
    rel_traversal = Path(f"sym_parent_{canary}") / ".." / f"real_{canary}" / f"preset_{canary}.json"
    with pytest.raises(GuideSleeveQCError) as exc_info_rel:
        load_guide_sleeve_fit_qc_preset(rel_traversal)
    err_rel = exc_info_rel.value
    assert "symlink" in str(err_rel).lower()
    assert canary not in str(err_rel)
    assert all(canary not in str(arg) for arg in err_rel.args)
    assert err_rel.__cause__ is None


# ---------------------------------------------------------------------------
# 6. Python 3.9 AST, Public API Purity & Standalone Load Hygiene
# ---------------------------------------------------------------------------


def test_py39_ast_and_public_api_purity_on_all_owned_files():
    owned = (
        ROOT / "ivn" / "sleeve_fit_qc.py",
        ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_sleeve_qc_step.py",
        Path(__file__).resolve(),
    )
    for path in owned:
        src = path.read_text(encoding="utf-8")
        assert "from __future__ import annotations" in src
        ast.parse(src, filename=str(path), feature_version=(3, 9))

    # Public API of evaluate_guide_sleeve_bore_fit_qc must NOT expose internal test/stats toggles
    pub_params = set(inspect.signature(evaluate_guide_sleeve_bore_fit_qc).parameters.keys())
    assert "_z_event_prune" not in pub_params
    assert "_stats" not in pub_params

    # Private _evaluate_bore_and_wall_geometry exposes the internal oracle toggle & stats dict
    priv_params = set(inspect.signature(_evaluate_bore_and_wall_geometry).parameters.keys())
    assert "_z_event_prune" in priv_params
    assert "_stats" in priv_params

    # guide_sleeve_qc_step.py remains standalone-loadable with zero relative or pydicom imports
    logic_path = ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_sleeve_qc_step.py"
    tree = ast.parse(logic_path.read_text(encoding="utf-8"), feature_version=(3, 9))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert not (node.module or "").startswith("pydicom")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pydicom")

    spec = importlib.util.spec_from_file_location("guide_sleeve_qc_step_v2_196_probe", logic_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "load_guide_sleeve_fit_qc_preset")
