"""V2-136 (BSP-M5-08 / BSP-M7-06) — Zygomatic & Pterygoid Extra-Maxillary Anchorage
Engagement, Sinus-Wall Path & Orbital/Foramen Safety Corridor QC Test Suite.

Covers:
1. Analytical Quad-Zygoma PASS (all 4 trajectory modes, bilateral closed zygomatic blocks,
   orbital floor, neurovascular corridor, ridge-crest polyline).
2. Insufficient apical engagement FAIL (thin bone + partial cortical graze where axis
   engagement passes but continuous 360-deg frustum enclosure fails + exact 45-deg oblique slab).
3. Narrow 0.1 mm orbital-floor dip collision FAIL & descending-palatine neurovascular intrusion
   FAIL (continuous frustum-to-triangle clearance, zero discrete sampling blind spots).
4. Drill-tip overextension piercing exit cortex AND orbital floor FAIL.
5. Converging Quad-Zygoma inter-implant collision & clearance FAIL (parallel, skewed, tapered,
   drill-tip collision) + palatal cantilever exceeded FAIL.
6. Non-intersecting bone NO_ANCHORAGE_BONE_INTERSECTION fail-closed.
7. SE(3)-invariant vertex welding & topology fail-closed (valid unwelded STL soup PASS vs
   unwelded inverted box, folded self-intersecting box, open bone, non-manifold edge,
   self-intersecting open orbital sheet FAIL + MESH_TOPOLOGY_INVALID report invariant).
8. 16x SE(3) 1000 mm invariance (< 1e-11) + scale-aware ULP boundary (1e-9 * max(1, |thr|))
   exact PASS vs 1e-4 violation FAIL across all 6 quantitative codes.
9. 1e200 / 1e-200 / 1e-320 axis norm safety, numeric/container hardening (NaN/Inf/10**400/
   2**63/bool/EvilFloat/EvilInt/EvilList/EvilTuple), and NFC/NFD duplicate site_id rejection.
10. Forged PASS, forged pairwise clearance, EvilStr values & __dict__ keys (all 5 dataclasses
    AND ReviewGraph.__dict__), ReviewGraph subclass, class @property shadowing, and full
    validate() + ivn.phi_f06_guard monkeypatch resistance.
11. Zero-echo PHI / DICOM / F06 / homoglyph / path / digit-run rejection + clean ASCII &
    UTF-8 Vietnamese allowlist across all identifiers & diagnostics JSON.
12. ReviewGraph immutability, zero duplicated regexes, allow_nan=False JSON, and live
    real_lower & real_upper smoke via get_real_bundle().
"""
from __future__ import annotations

from collections import UserList
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, List, Optional, Tuple
import warnings

import numpy as np
import pytest
from scipy.spatial import ConvexHull

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_LIB_PARENT) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB_PARENT))

import ivn.phi_f06_guard as guard_mod
import ivn.zygomatic_anchorage_qc as zyg_mod
from ivn.review import Artifact, ReviewError, ReviewGraph
from ivn.zygomatic_anchorage_qc import (
    ZYGOMATIC_QC_FAILURE_REASONS,
    ZYGOMATIC_TRAJECTORY_MODES,
    ZygomaticAnchorageError,
    ZygomaticAnchorageQC,
    ZygomaticAnchorageThresholds,
    ZygomaticImplantMeasurement,
    ZygomaticImplantSpec,
    ZygomaticPairMeasurement,
    evaluate_zygomatic_anchorage_qc,
)

try:
    from ImplantVNLib.logic.zygomatic_anchorage_step import (
        ZygomaticAnchorageStepError,
        _frustum_pair_mirror,
        _project_frustum_mirror,
        zygomatic_anchorage_diagnostics,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "pydicom":
        raise
    import importlib.util as _ilu

    _step_path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "zygomatic_anchorage_step.py"
    _step_spec = _ilu.spec_from_file_location("zygomatic_anchorage_step_standalone", _step_path)
    assert _step_spec is not None and _step_spec.loader is not None
    _step_mod = _ilu.module_from_spec(_step_spec)
    _step_spec.loader.exec_module(_step_mod)
    ZygomaticAnchorageStepError = _step_mod.ZygomaticAnchorageStepError
    _frustum_pair_mirror = _step_mod._frustum_pair_mirror
    _project_frustum_mirror = _step_mod._project_frustum_mirror
    zygomatic_anchorage_diagnostics = _step_mod.zygomatic_anchorage_diagnostics


# =============================================================================
# Mesh Builders, SE(3) Helpers & Adversarial Subclasses
# =============================================================================


class EvilFloat(float):
    pass


class EvilInt(int):
    pass


class EvilStr(str):
    pass


class EvilList(list):
    pass


class EvilTuple(tuple):
    pass


class FakeReviewGraph(ReviewGraph):
    pass


def _make_closed_box(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Outward-oriented closed manifold box mesh (8 vertices, 12 faces)."""
    v = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (-z)
            [4, 5, 6], [4, 6, 7],  # top (+z)
            [0, 1, 5], [0, 5, 4],  # front (-y)
            [1, 2, 6], [1, 6, 5],  # right (+x)
            [2, 3, 7], [2, 7, 6],  # back (+y)
            [3, 0, 4], [3, 4, 7],  # left (-x)
        ],
        dtype=np.int64,
    )
    return v, f


def _combine_meshes(
    meshes: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    vs: List[np.ndarray] = []
    fs: List[np.ndarray] = []
    off = 0
    for v, f in meshes:
        vs.append(np.asarray(v, dtype=np.float64))
        fs.append(np.asarray(f, dtype=np.int64) + off)
        off += len(v)
    return np.vstack(vs), np.vstack(fs)


def _unweld_mesh(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an indexed mesh into an unwelded STL-style triangle soup (3*M unique vertices)."""
    tri = v[f]
    v_soup = tri.reshape(-1, 3).copy()
    f_soup = np.arange(len(v_soup), dtype=np.int64).reshape(-1, 3)
    return v_soup, f_soup


def _make_flat_plane_patch(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z: float,
) -> Tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return v, f


def _make_plane_with_narrow_dip(
    x_dip: float,
    y_dip: float,
    z_base: float,
    z_tip: float,
    half_width: float = 0.05,
    span: float = 40.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Open manifold plane at z=z_base with a tiny 2*half_width (0.1 mm) pyramid dip down to z_tip."""
    hw = half_width
    v = np.array(
        [
            # Outer ring (0..3)
            [x_dip - span, y_dip - span, z_base],
            [x_dip + span, y_dip - span, z_base],
            [x_dip + span, y_dip + span, z_base],
            [x_dip - span, y_dip + span, z_base],
            # Inner tiny square rim (4..7)
            [x_dip - hw, y_dip - hw, z_base],
            [x_dip + hw, y_dip - hw, z_base],
            [x_dip + hw, y_dip + hw, z_base],
            [x_dip - hw, y_dip + hw, z_base],
            # Dip apex (8)
            [x_dip, y_dip, z_tip],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            # Outer border quads (CCW from +z)
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
            # Pyramid dip faces (CCW from +z)
            [4, 5, 8],
            [5, 6, 8],
            [6, 7, 8],
            [7, 4, 8],
        ],
        dtype=np.int64,
    )
    return v, f


def _random_se3(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    rot = q * d
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] *= -1.0
    t_dir = rng.standard_normal(3)
    t_dir /= np.linalg.norm(t_dir)
    return rot, t_dir * float(t_norm)


def _se3_pts(rot: np.ndarray, trans: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return (rot @ pts.T).T + trans


def _se3_pt(rot: np.ndarray, trans: np.ndarray, pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def _se3_vec(rot: np.ndarray, vec: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _base_thresholds(**overrides: Any) -> ZygomaticAnchorageThresholds:
    kw: dict[str, Any] = {
        "min_apical_bone_engagement_mm": 10.0,
        "min_orbital_floor_clearance_mm": 2.0,
        "min_neurovascular_clearance_mm": 2.0,
        "max_apical_protrusion_past_cortex_mm": 1.5,
        "min_inter_zygomatic_clearance_mm": 3.0,
        "max_coronal_palatal_cantilever_mm": 5.0,
    }
    kw.update(overrides)
    return ZygomaticAnchorageThresholds(**kw)


def _quad_zygoma_scene() -> Tuple[
    List[ZygomaticImplantSpec],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    ZygomaticAnchorageThresholds,
]:
    """Analytical Quad-Zygoma bilateral scene: 4 implants engaging left/right zygomatic blocks."""
    # Right zygoma block: x in [-42, -18], y in [-15, 25], z in [25, 42]
    # Left zygoma block:  x in [18, 42],  y in [-15, 25], z in [25, 42]
    bone_v, bone_f = _combine_meshes(
        [
            _make_closed_box(-42.0, -18.0, -15.0, 25.0, 25.0, 42.0),
            _make_closed_box(18.0, 42.0, -15.0, 25.0, 25.0, 42.0),
        ]
    )
    # Orbital floor plane at z = 47.0 mm (clearance from apex at z = 41.0 is 6.0 mm)
    orb_v, orb_f = _make_flat_plane_patch(-50.0, 50.0, -30.0, 30.0, 47.0)
    # Neurovascular corridor blocks (infraorbital / descending palatine) well clear at y = -26..-22
    nv_v, nv_f = _make_closed_box(-45.0, 45.0, -28.0, -22.0, 10.0, 45.0)
    # Ridge crest polyline passing near implant platforms at z = 0
    ridge = np.array(
        [[-30.0, 10.0, 0.0], [-30.0, -5.0, 0.0], [0.0, -12.0, 0.0], [30.0, -5.0, 0.0], [30.0, 10.0, 0.0]],
        dtype=np.float64,
    )
    implants = [
        ZygomaticImplantSpec("ZYG_13", (-30.0, -4.0, 0.0), (0.0, 0.0, 1.0), 41.0, 4.2, 3.6, 0.5, "extra_maxillary"),
        ZygomaticImplantSpec("ZYG_16", (-30.0, 8.0, 0.0), (0.0, 0.0, 1.0), 41.0, 4.2, 3.6, 0.5, "intrasinus"),
        ZygomaticImplantSpec("ZYG_23", (30.0, -4.0, 0.0), (0.0, 0.0, 1.0), 41.0, 4.2, 3.6, 0.5, "sinus_slot"),
        ZygomaticImplantSpec("PTG_26", (30.0, 8.0, 0.0), (0.0, 0.0, 1.0), 41.0, 4.2, 3.6, 0.5, "pterygoid"),
    ]
    th = _base_thresholds()
    return implants, bone_v, bone_f, orb_v, orb_f, nv_v, nv_f, ridge, th


# =============================================================================
# 1. Analytical Quad-Zygoma PASS & Trajectory Modes
# =============================================================================


def test_01_analytical_quad_zygoma_pass_and_diagnostics() -> None:
    implants, bone_v, bone_f, orb_v, orb_f, nv_v, nv_f, ridge, th = _quad_zygoma_scene()
    qc = evaluate_zygomatic_anchorage_qc(
        implants,
        bone_v,
        bone_f,
        thresholds=th,
        orbital_floor_vertices_lps=orb_v,
        orbital_floor_faces=orb_f,
        neurovascular_vertices_lps=nv_v,
        neurovascular_faces=nv_f,
        ridge_crest_reference_lps=ridge,
        case_id="QUAD-ZYG-01",
    )
    assert qc.status == "PASS" and qc.passed is True and qc.failure_reasons == ()
    assert qc.n_implants == 4 and qc.n_pairs == 6
    # Bone z in [25, 42], implant z in [0, 41], drill tip reaches 41.5 <= 42 -> eng = 16.0, protrusion = 0.0
    assert qc.min_apical_bone_engagement_mm == pytest.approx(16.0, abs=1e-12)
    assert qc.max_apical_cortex_protrusion_mm == pytest.approx(0.0, abs=1e-12)
    # Orbital floor at z = 47.0, drill tip at z = 41.5 -> exact clearance = 5.5 mm
    assert qc.min_orbital_floor_clearance_mm == pytest.approx(5.5, abs=1e-12)
    # Neurovascular box y in [-28, -22], z in [10, 45]; anterior tapered implant at y = -4 (r0=2.1 -> r1=1.8 over L=41).
    # Closest point is from corner (y=-22, z=10) perpendicular to the slanted frustum wall:
    r_at_10 = 2.1 - 0.3 * (10.0 / 41.0)
    expected_nv_clearance = (18.0 - r_at_10) * (41.0 / math.hypot(41.0, 0.3))
    assert qc.min_neurovascular_clearance_mm == pytest.approx(expected_nv_clearance, abs=1e-12)
    # Closest pair: ZYG_13 (-30, -4) and ZYG_16 (-30, 8), separation = 12 - 2.1 - 2.1 = 7.8 mm
    assert qc.min_inter_zygomatic_clearance_mm == pytest.approx(7.8, abs=1e-12)
    assert qc.max_palatal_cantilever_mm == pytest.approx(0.0, abs=1e-12)
    assert {m.trajectory_mode for m in qc.per_implant} == ZYGOMATIC_TRAJECTORY_MODES

    diag = zygomatic_anchorage_diagnostics(qc, case_tag="quad_pass")
    assert diag["status"] == "PASS" and diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["not_for_clinical_use"] is True
    json.dumps(diag, allow_nan=False)


# =============================================================================
# 2. Insufficient Apical Engagement, Partial Cortical Graze & Oblique 45-Deg Slab
# =============================================================================


def test_02_insufficient_apical_engagement_partial_graze_and_oblique_slab() -> None:
    # (a) Thin bone slab: z in [28, 34] (6.0 mm) < 10.0 mm threshold -> FAIL
    bone_thin_v, bone_thin_f = _make_closed_box(-15.0, 15.0, -15.0, 15.0, 28.0, 34.0)
    imp = ZygomaticImplantSpec("ZYG_THIN", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 34.0, 4.0, 4.0)
    qc_thin = evaluate_zygomatic_anchorage_qc([imp], bone_thin_v, bone_thin_f, thresholds=_base_thresholds())
    assert qc_thin.status == "FAIL" and qc_thin.passed is False
    assert qc_thin.min_apical_bone_engagement_mm == pytest.approx(6.0, abs=1e-12)
    assert qc_thin.failure_reasons == ("APICAL_ANCHORAGE_INSUFFICIENT",)

    # (b) Partial cortical graze: centerline is 0.5 mm inside x = 10.0 wall over z in [20, 35] (15 mm axis),
    # while implant radius is 2.0 mm -> 1.5 mm of frustum sticks outside cortex -> full-frustum eng == 0.0!
    bone_graze_v, bone_graze_f = _make_closed_box(-10.0, 10.0, -15.0, 15.0, 20.0, 35.0)
    imp_graze = ZygomaticImplantSpec("ZYG_GRAZE", (9.5, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 4.0)
    qc_graze = evaluate_zygomatic_anchorage_qc([imp_graze], bone_graze_v, bone_graze_f, thresholds=_base_thresholds())
    assert qc_graze.status == "FAIL"
    assert qc_graze.per_implant[0].axis_bone_engagement_mm == pytest.approx(15.0, abs=1e-12)
    assert qc_graze.per_implant[0].apical_bone_engagement_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_graze.failure_reasons == ("APICAL_ANCHORAGE_INSUFFICIENT",)

    # (c) Exact 45-degree oblique slab: z in [20, 35] (vertical thickness 15 mm), implant along (1, 0, 1)/sqrt(2), r=2 mm.
    # Axis enters at t_in = 20*sqrt(2), exits at t_out = 35*sqrt(2) -> axis_eng = 15*sqrt(2).
    # Oblique entry & exit faces each slice frustum across +/- r*tan(45 deg) = +/- 2 mm -> full-frustum eng = 15*sqrt(2) - 4.0!
    bone_wide_v, bone_wide_f = _make_closed_box(-100.0, 100.0, -100.0, 100.0, 20.0, 35.0)
    inv_s2 = 1.0 / math.sqrt(2.0)
    imp_45 = ZygomaticImplantSpec("ZYG_45", (0.0, 0.0, 0.0), (inv_s2, 0.0, inv_s2), 55.0, 4.0, 4.0)
    qc_45 = evaluate_zygomatic_anchorage_qc(
        [imp_45],
        bone_wide_v,
        bone_wide_f,
        thresholds=_base_thresholds(max_apical_protrusion_past_cortex_mm=20.0),
    )
    assert qc_45.per_implant[0].axis_bone_engagement_mm == pytest.approx(15.0 * math.sqrt(2.0), abs=1e-11)
    assert qc_45.per_implant[0].apical_bone_engagement_mm == pytest.approx(15.0 * math.sqrt(2.0) - 4.0, abs=1e-11)
    assert qc_45.per_implant[0].apical_cortex_protrusion_mm == pytest.approx(55.0 - 35.0 * math.sqrt(2.0), abs=1e-11)
    assert qc_45.status == "PASS"


# =============================================================================
# 3. Narrow 0.1 mm Orbital-Floor Dip & Neurovascular Corridor Violations
# =============================================================================


def test_03_narrow_0_1mm_orbital_dip_and_neurovascular_corridor_fail() -> None:
    bone_v, bone_f = _make_closed_box(-15.0, 15.0, -15.0, 15.0, 20.0, 36.0)
    imp = ZygomaticImplantSpec("ZYG_16", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 4.0)

    # Orbital floor flat at z = 42.0 (7 mm clear) EXCEPT a 0.1 mm wide dip at (1.5, 0.0) reaching z = 35.8 (0.8 mm clear < 2.0)
    orb_dip_v, orb_dip_f = _make_plane_with_narrow_dip(1.5, 0.0, z_base=42.0, z_tip=35.8, half_width=0.05)
    qc_dip = evaluate_zygomatic_anchorage_qc(
        [imp],
        bone_v,
        bone_f,
        thresholds=_base_thresholds(),
        orbital_floor_vertices_lps=orb_dip_v,
        orbital_floor_faces=orb_dip_f,
    )
    assert qc_dip.status == "FAIL"
    assert qc_dip.min_orbital_floor_clearance_mm == pytest.approx(0.8, abs=1e-11)
    assert qc_dip.per_implant[0].orbital_floor_collision is False
    assert qc_dip.failure_reasons == ("ORBITAL_FLOOR_CLEARANCE_VIOLATION",)

    # Dip pierces right into the implant body (z_tip = 34.5 <= 35.0) -> exact 0.0 clearance & collision=True even if thr=0.0!
    orb_pierce_v, orb_pierce_f = _make_plane_with_narrow_dip(1.2, 0.0, z_base=42.0, z_tip=34.5, half_width=0.05)
    qc_pierce = evaluate_zygomatic_anchorage_qc(
        [imp],
        bone_v,
        bone_f,
        thresholds=_base_thresholds(min_orbital_floor_clearance_mm=0.0),
        orbital_floor_vertices_lps=orb_pierce_v,
        orbital_floor_faces=orb_pierce_f,
    )
    assert qc_pierce.status == "FAIL"
    assert qc_pierce.min_orbital_floor_clearance_mm == 0.0
    assert qc_pierce.per_implant[0].orbital_floor_collision is True
    assert qc_pierce.failure_reasons == ("ORBITAL_FLOOR_CLEARANCE_VIOLATION",)

    # Neurovascular descending palatine canal intrusion (1.0 mm clear < 2.0 mm threshold)
    nv_v, nv_f = _make_closed_box(3.0, 6.0, -2.0, 2.0, 5.0, 25.0)  # implant radius 2.0 -> gap = 3.0 - 2.0 = 1.0 mm
    qc_nv = evaluate_zygomatic_anchorage_qc(
        [imp],
        bone_v,
        bone_f,
        thresholds=_base_thresholds(),
        neurovascular_vertices_lps=nv_v,
        neurovascular_faces=nv_f,
    )
    assert qc_nv.status == "FAIL"
    assert qc_nv.min_neurovascular_clearance_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_nv.failure_reasons == ("NEUROVASCULAR_CORRIDOR_VIOLATION",)

    # Implant completely enclosed inside closed neurovascular hazard volume -> exact 0.0 & collision=True
    nv_big_v, nv_big_f = _make_closed_box(-50.0, 50.0, -50.0, 50.0, -10.0, 60.0)
    qc_enc = evaluate_zygomatic_anchorage_qc(
        [imp],
        bone_v,
        bone_f,
        thresholds=_base_thresholds(min_neurovascular_clearance_mm=0.0),
        neurovascular_vertices_lps=nv_big_v,
        neurovascular_faces=nv_big_f,
    )
    assert qc_enc.status == "FAIL"
    assert qc_enc.min_neurovascular_clearance_mm == 0.0
    assert qc_enc.per_implant[0].neurovascular_collision is True
    assert qc_enc.failure_reasons == ("NEUROVASCULAR_CORRIDOR_VIOLATION",)


# =============================================================================
# 4. Drill-Tip Overextension Piercing Exit Cortex & Orbital Floor FAIL
# =============================================================================


def test_04_drill_tip_overextension_piercing_cortex_and_orbital_floor() -> None:
    bone_v, bone_f = _make_closed_box(-15.0, 15.0, -15.0, 15.0, 20.0, 36.0)
    orb_v, orb_f = _make_flat_plane_patch(-30.0, 30.0, -30.0, 30.0, 38.5)
    th = _base_thresholds(
        min_apical_bone_engagement_mm=10.0,
        min_orbital_floor_clearance_mm=2.0,
        max_apical_protrusion_past_cortex_mm=1.5,
    )

    # Without drill overextension: body ends at z=35.0 inside bone [20,36], 3.5 mm below orbital floor -> PASS!
    imp_safe = ZygomaticImplantSpec("ZYG_SAFE", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.4, 3.6, 0.0)
    qc_safe = evaluate_zygomatic_anchorage_qc(
        [imp_safe],
        bone_v,
        bone_f,
        thresholds=th,
        orbital_floor_vertices_lps=orb_v,
        orbital_floor_faces=orb_f,
    )
    assert qc_safe.status == "PASS"
    assert qc_safe.max_apical_cortex_protrusion_mm == 0.0
    assert qc_safe.min_orbital_floor_clearance_mm == pytest.approx(3.5, abs=1e-12)

    # With 4.0 mm drill-tip overextension: tip reaches z=39.0 -> protrudes 3.0 mm past exit cortex z=36.0 (>1.5)
    # AND pierces right through the orbital floor at z=38.5 -> BOTH failures triggered!
    imp_over = ZygomaticImplantSpec("ZYG_OVER", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.4, 3.6, 4.0)
    qc_over = evaluate_zygomatic_anchorage_qc(
        [imp_over],
        bone_v,
        bone_f,
        thresholds=th,
        orbital_floor_vertices_lps=orb_v,
        orbital_floor_faces=orb_f,
    )
    assert qc_over.status == "FAIL"
    assert qc_over.max_apical_cortex_protrusion_mm == pytest.approx(3.0, abs=1e-12)
    assert qc_over.min_orbital_floor_clearance_mm == 0.0
    assert qc_over.per_implant[0].orbital_floor_collision is True
    assert qc_over.failure_reasons == (
        "ORBITAL_FLOOR_CLEARANCE_VIOLATION",
        "EXCESSIVE_APICAL_CORTEX_PROTRUSION",
    )


# =============================================================================
# 5. Converging Quad-Zygoma Inter-Implant Collision & Palatal Cantilever FAIL
# =============================================================================


def test_05_converging_quad_zygoma_collision_and_palatal_cantilever_fail() -> None:
    bone_v, bone_f = _make_closed_box(-30.0, 30.0, -30.0, 30.0, 20.0, 45.0)
    th = _base_thresholds(min_inter_zygomatic_clearance_mm=3.0, max_coronal_palatal_cantilever_mm=5.0)

    # (a) Two converging implants whose apices cross inside the zygoma -> exact 0.0 collision
    imp_a = ZygomaticImplantSpec("ZYG_ANT", (-10.0, 0.0, 0.0), (0.25, 0.0, 1.0), 42.0, 4.2, 3.6)
    imp_b = ZygomaticImplantSpec("ZYG_POST", (10.0, 0.0, 0.0), (-0.25, 0.0, 1.0), 42.0, 4.2, 3.6)
    qc_col = evaluate_zygomatic_anchorage_qc([imp_a, imp_b], bone_v, bone_f, thresholds=th)
    assert qc_col.status == "FAIL"
    assert qc_col.min_inter_zygomatic_clearance_mm == 0.0
    assert qc_col.pairwise[0].collision is True
    assert "INTER_ZYGOMATIC_COLLISION" in qc_col.failure_reasons

    # (b) Two parallel implants separated by 6.0 mm center-to-center, D=4.0 -> surface gap = 2.0 mm (< 3.0 mm) -> FAIL
    imp_p1 = ZygomaticImplantSpec("ZYG_P1", (-3.0, 0.0, 0.0), (0.0, 0.0, 1.0), 38.0, 4.0, 4.0)
    imp_p2 = ZygomaticImplantSpec("ZYG_P2", (3.0, 0.0, 0.0), (0.0, 0.0, 1.0), 38.0, 4.0, 4.0)
    qc_close = evaluate_zygomatic_anchorage_qc([imp_p1, imp_p2], bone_v, bone_f, thresholds=th)
    assert qc_close.status == "FAIL"
    assert qc_close.min_inter_zygomatic_clearance_mm == pytest.approx(2.0, abs=1e-12)
    assert qc_close.pairwise[0].collision is False
    assert qc_close.failure_reasons == ("INTER_ZYGOMATIC_COLLISION",)

    # (b2) Two perpendicular skewed cylindrical implants along X and Y separated by 8.0 mm in Z, D=4.0 -> exact gap = 4.0 mm -> PASS!
    imp_sk1 = ZygomaticImplantSpec("ZYG_SK1", (-15.0, 0.0, 26.0), (1.0, 0.0, 0.0), 30.0, 4.0, 4.0)
    imp_sk2 = ZygomaticImplantSpec("ZYG_SK2", (0.0, -15.0, 34.0), (0.0, 1.0, 0.0), 30.0, 4.0, 4.0)
    qc_skew = evaluate_zygomatic_anchorage_qc([imp_sk1, imp_sk2], bone_v, bone_f, thresholds=th)
    assert qc_skew.min_inter_zygomatic_clearance_mm == pytest.approx(4.0, abs=1e-12)
    assert qc_skew.pairwise[0].collision is False

    # (b3) Drill-tip overextension of implant 1 collides with implant 2 even though bodies have 3.5 mm clearance!
    imp_dt1 = ZygomaticImplantSpec("ZYG_DT1", (-15.0, 0.0, 30.0), (1.0, 0.0, 0.0), 10.0, 4.0, 3.6, 5.0)
    imp_dt2 = ZygomaticImplantSpec("ZYG_DT2", (0.0, -15.0, 30.0), (0.0, 1.0, 0.0), 30.0, 4.0, 3.6, 0.0)
    qc_dt_col = evaluate_zygomatic_anchorage_qc([imp_dt1, imp_dt2], bone_v, bone_f, thresholds=th)
    assert qc_dt_col.min_inter_zygomatic_clearance_mm == 0.0
    assert qc_dt_col.pairwise[0].collision is True
    assert "INTER_ZYGOMATIC_COLLISION" in qc_dt_col.failure_reasons

    # (c) Palatal cantilever exceeded: ridge crest at y=0, implant platform shifted palatally to y=-7.5 (> 5.0)
    imp_pal = ZygomaticImplantSpec("ZYG_PAL", (0.0, -7.5, 0.0), (0.0, 0.0, 1.0), 38.0, 4.0, 4.0)
    qc_pal_pt = evaluate_zygomatic_anchorage_qc(
        [imp_pal],
        bone_v,
        bone_f,
        thresholds=th,
        ridge_crest_reference_lps=(0.0, 0.0, 0.0),
    )
    assert qc_pal_pt.status == "FAIL"
    assert qc_pal_pt.max_palatal_cantilever_mm == pytest.approx(7.5, abs=1e-12)
    assert qc_pal_pt.failure_reasons == ("PALATAL_CANTILEVER_EXCEEDED",)

    # Per-site dict ridge crest also gives exact 7.5 mm
    qc_pal_dict = evaluate_zygomatic_anchorage_qc(
        [imp_pal],
        bone_v,
        bone_f,
        thresholds=th,
        ridge_crest_reference_lps={"ZYG_PAL": (0.0, 0.0, 0.0)},
    )
    assert qc_pal_dict.max_palatal_cantilever_mm == pytest.approx(7.5, abs=1e-12)
    assert qc_pal_dict.failure_reasons == ("PALATAL_CANTILEVER_EXCEEDED",)


# =============================================================================
# 6. Non-Intersecting Bone NO_ANCHORAGE_BONE_INTERSECTION
# =============================================================================


def test_06_no_anchorage_bone_intersection_fail_closed() -> None:
    bone_v, bone_f = _make_closed_box(20.0, 40.0, -10.0, 10.0, 20.0, 40.0)
    imp_miss = ZygomaticImplantSpec("ZYG_MISS", (-25.0, 0.0, 0.0), (0.0, 0.0, 1.0), 40.0, 4.0, 3.6)
    qc = evaluate_zygomatic_anchorage_qc([imp_miss], bone_v, bone_f, thresholds=_base_thresholds())
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.per_implant[0].has_bone_intersection is False
    assert qc.per_implant[0].apical_bone_engagement_mm == 0.0
    assert qc.per_implant[0].axis_bone_engagement_mm == 0.0
    assert qc.per_implant[0].apical_cortex_protrusion_mm == 0.0
    assert "NO_ANCHORAGE_BONE_INTERSECTION" in qc.failure_reasons
    assert "APICAL_ANCHORAGE_INSUFFICIENT" in qc.failure_reasons


# =============================================================================
# 7. Vertex Welding & Mesh Topology Fail-Closed (Unwelded Soup, Inverted, Self-Int)
# =============================================================================


def test_07_unwelded_valid_soup_pass_vs_inverted_self_intersecting_open_fail() -> None:
    bone_v, bone_f = _make_closed_box(-15.0, 15.0, -15.0, 15.0, 20.0, 38.0)
    imp = ZygomaticImplantSpec("ZYG_1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 36.0, 4.0, 4.0)
    th = _base_thresholds()

    # (a) Valid unwelded STL-style triangle soup (36 vertices, 12 faces) welds cleanly & matches indexed box!
    soup_v, soup_f = _unweld_mesh(bone_v, bone_f)
    assert len(soup_v) == 36
    qc_idx = evaluate_zygomatic_anchorage_qc([imp], bone_v, bone_f, thresholds=th)
    qc_soup = evaluate_zygomatic_anchorage_qc([imp], soup_v, soup_f, thresholds=th)
    assert qc_soup.status == "PASS"
    assert qc_soup.min_apical_bone_engagement_mm == pytest.approx(qc_idx.min_apical_bone_engagement_mm, abs=1e-13)

    # (b) Unwelded INVERTED closed box (flipped winding, negative signed volume) MUST FAIL!
    inv_v, inv_f = _unweld_mesh(bone_v, bone_f[:, [0, 2, 1]])
    with pytest.raises(ZygomaticAnchorageError, match="MESH_TOPOLOGY_INVALID"):
        evaluate_zygomatic_anchorage_qc([imp], inv_v, inv_f, thresholds=th)

    # (c) Unwelded SELF-INTERSECTING closed box (corner pierces bottom face even with positive signed volume!) -> FAIL!
    v_fold = bone_v.copy()
    v_fold[6] = [0.5, 0.5, 10.0]  # top corner pushed below bottom z=20.0 -> self-intersects!
    fold_soup_v, fold_soup_f = _unweld_mesh(v_fold, bone_f)
    with pytest.raises(ZygomaticAnchorageError, match="MESH_TOPOLOGY_INVALID"):
        evaluate_zygomatic_anchorage_qc([imp], fold_soup_v, fold_soup_f, thresholds=th)

    # (d) Open anchorage bone (1 face removed) -> FAIL!
    with pytest.raises(ZygomaticAnchorageError, match="MESH_TOPOLOGY_INVALID"):
        evaluate_zygomatic_anchorage_qc([imp], bone_v, bone_f[:-1], thresholds=th)

    # (e) Non-manifold edge (3rd triangle attached to edge [0, 1]) -> FAIL!
    v_nm = np.vstack([bone_v, [[0.0, -25.0, 20.0]]])
    f_nm = np.vstack([bone_f, [[0, 1, 8]]])
    with pytest.raises(ZygomaticAnchorageError, match="MESH_TOPOLOGY_INVALID"):
        evaluate_zygomatic_anchorage_qc([imp], v_nm, f_nm, thresholds=th)

    # (f) Self-intersecting open orbital floor sheet (two crossing quads) -> FAIL!
    v_cross = np.array(
        [
            [-10.0, -10.0, 45.0], [10.0, -10.0, 45.0], [10.0, 10.0, 45.0], [-10.0, 10.0, 45.0],
            [-10.0, 0.0, 40.0], [10.0, 0.0, 40.0], [10.0, 0.0, 50.0], [-10.0, 0.0, 50.0],
        ],
        dtype=np.float64,
    )
    f_cross = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64)
    with pytest.raises(ZygomaticAnchorageError, match="MESH_TOPOLOGY_INVALID"):
        evaluate_zygomatic_anchorage_qc(
            [imp],
            bone_v,
            bone_f,
            thresholds=th,
            orbital_floor_vertices_lps=v_cross,
            orbital_floor_faces=f_cross,
        )

    # (g) Fail-closed MESH_TOPOLOGY_INVALID report passes validate() & diagnostics as FAIL (never PASS!)
    qc_topo_fail = ZygomaticAnchorageQC(
        case_id="TOPO-FAIL-01",
        thresholds=th,
        implants=(imp,),
        per_implant=(),
        pairwise=(),
        n_implants=1,
        n_pairs=0,
        anchorage_bone_mesh_valid=False,
        orbital_floor_supplied=False,
        neurovascular_supplied=False,
        ridge_crest_supplied=False,
        min_apical_bone_engagement_mm=None,
        max_apical_cortex_protrusion_mm=None,
        min_orbital_floor_clearance_mm=None,
        min_neurovascular_clearance_mm=None,
        min_inter_zygomatic_clearance_mm=None,
        max_palatal_cantilever_mm=None,
        status="FAIL",
        passed=False,
        failure_reasons=("MESH_TOPOLOGY_INVALID",),
    )
    diag_tf = zygomatic_anchorage_diagnostics(qc_topo_fail, case_tag="topo_fail")
    assert diag_tf["status"] == "FAIL" and diag_tf["failure_reasons"] == ["MESH_TOPOLOGY_INVALID"]
    assert all(v is None for v in diag_tf["metrics"].values())


# =============================================================================
# 8. 16x SE(3) 1000 mm Invariance (< 1e-11) & Scale-Aware ULP Boundary
# =============================================================================


def test_08_se3_1000mm_invariance_16_seeds_and_ulp_boundary() -> None:
    bone_v, bone_f = _make_closed_box(-40.0, 40.0, -30.0, 30.0, 22.0, 40.0)
    bone_soup_v, bone_soup_f = _unweld_mesh(bone_v, bone_f)  # test unwelded STL soup under SE(3)!
    orb_v, orb_f = _make_plane_with_narrow_dip(-5.0, 2.0, z_base=48.0, z_tip=44.5, half_width=0.1)
    nv_v, nv_f = _make_closed_box(-35.0, 35.0, -24.0, -18.0, 12.0, 38.0)
    ridge = np.array([[-15.0, -3.0, 0.0], [15.0, -3.0, 0.0]], dtype=np.float64)

    # Two oblique, tapered implants with drill overextension
    implants = [
        ZygomaticImplantSpec("ZYG_A", (-12.0, -1.0, 0.0), (0.15, 0.05, 0.9874208829065749), 42.0, 4.4, 3.6, 1.0, "extra_maxillary"),
        ZygomaticImplantSpec("ZYG_B", (10.0, 2.0, 0.0), (-0.12, -0.04, 0.9919677414109796), 42.0, 4.2, 3.4, 0.8, "intrasinus"),
    ]
    th_loose = _base_thresholds(
        min_apical_bone_engagement_mm=0.0,
        min_orbital_floor_clearance_mm=0.0,
        min_neurovascular_clearance_mm=0.0,
        max_apical_protrusion_past_cortex_mm=50.0,
        min_inter_zygomatic_clearance_mm=0.0,
        max_coronal_palatal_cantilever_mm=50.0,
    )
    base = evaluate_zygomatic_anchorage_qc(
        implants,
        bone_soup_v,
        bone_soup_f,
        thresholds=th_loose,
        orbital_floor_vertices_lps=orb_v,
        orbital_floor_faces=orb_f,
        neurovascular_vertices_lps=nv_v,
        neurovascular_faces=nv_f,
        ridge_crest_reference_lps=ridge,
    )
    assert base.status == "PASS"
    assert base.min_apical_bone_engagement_mm is not None and base.min_apical_bone_engagement_mm > 10.0
    assert base.max_apical_cortex_protrusion_mm is not None and base.max_apical_cortex_protrusion_mm > 0.5
    assert base.min_orbital_floor_clearance_mm is not None and base.min_orbital_floor_clearance_mm > 1.0
    assert base.min_neurovascular_clearance_mm is not None and base.min_neurovascular_clearance_mm > 5.0
    assert base.min_inter_zygomatic_clearance_mm is not None and base.min_inter_zygomatic_clearance_mm > 5.0
    assert base.max_palatal_cantilever_mm is not None and base.max_palatal_cantilever_mm > 1.0

    # Exact-boundary thresholds (PASS on all 16 SE(3) poses) vs 1e-4 tighter violation (FAIL all 6 codes on all 16 poses)
    th_exact = ZygomaticAnchorageThresholds(
        min_apical_bone_engagement_mm=base.min_apical_bone_engagement_mm,
        min_orbital_floor_clearance_mm=base.min_orbital_floor_clearance_mm,
        min_neurovascular_clearance_mm=base.min_neurovascular_clearance_mm,
        max_apical_protrusion_past_cortex_mm=base.max_apical_cortex_protrusion_mm,
        min_inter_zygomatic_clearance_mm=base.min_inter_zygomatic_clearance_mm,
        max_coronal_palatal_cantilever_mm=base.max_palatal_cantilever_mm,
    )
    th_viol = ZygomaticAnchorageThresholds(
        min_apical_bone_engagement_mm=base.min_apical_bone_engagement_mm + 1e-4,
        min_orbital_floor_clearance_mm=base.min_orbital_floor_clearance_mm + 1e-4,
        min_neurovascular_clearance_mm=base.min_neurovascular_clearance_mm + 1e-4,
        max_apical_protrusion_past_cortex_mm=base.max_apical_cortex_protrusion_mm - 1e-4,
        min_inter_zygomatic_clearance_mm=base.min_inter_zygomatic_clearance_mm + 1e-4,
        max_coronal_palatal_cantilever_mm=base.max_palatal_cantilever_mm - 1e-4,
    )

    for seed in range(1, 17):
        rot, trans = _random_se3(seed + 1360, t_norm=1000.0)
        imp_r = [
            ZygomaticImplantSpec(
                sl.site_id,
                _se3_pt(rot, trans, sl.platform_lps),
                _se3_vec(rot, sl.axis_coronal_to_apical_lps),
                sl.length_mm,
                sl.coronal_diameter_mm,
                sl.apical_diameter_mm,
                sl.drill_tip_overextend_mm,
                sl.trajectory_mode,
            )
            for sl in implants
        ]
        bv_r = _se3_pts(rot, trans, bone_soup_v)
        ov_r = _se3_pts(rot, trans, orb_v)
        nv_r = _se3_pts(rot, trans, nv_v)
        rg_r = _se3_pts(rot, trans, ridge)

        qc_p = evaluate_zygomatic_anchorage_qc(
            imp_r,
            bv_r,
            bone_soup_f,
            thresholds=th_exact,
            orbital_floor_vertices_lps=ov_r,
            orbital_floor_faces=orb_f,
            neurovascular_vertices_lps=nv_r,
            neurovascular_faces=nv_f,
            ridge_crest_reference_lps=rg_r,
        )
        assert qc_p.status == "PASS" and qc_p.failure_reasons == ()
        for attr in (
            "min_apical_bone_engagement_mm",
            "max_apical_cortex_protrusion_mm",
            "min_orbital_floor_clearance_mm",
            "min_neurovascular_clearance_mm",
            "min_inter_zygomatic_clearance_mm",
            "max_palatal_cantilever_mm",
        ):
            assert abs(getattr(qc_p, attr) - getattr(base, attr)) < 1e-11

        qc_f = evaluate_zygomatic_anchorage_qc(
            imp_r,
            bv_r,
            bone_soup_f,
            thresholds=th_viol,
            orbital_floor_vertices_lps=ov_r,
            orbital_floor_faces=orb_f,
            neurovascular_vertices_lps=nv_r,
            neurovascular_faces=nv_f,
            ridge_crest_reference_lps=rg_r,
        )
        assert qc_f.status == "FAIL"
        assert qc_f.failure_reasons == (
            "APICAL_ANCHORAGE_INSUFFICIENT",
            "ORBITAL_FLOOR_CLEARANCE_VIOLATION",
            "NEUROVASCULAR_CORRIDOR_VIOLATION",
            "EXCESSIVE_APICAL_CORTEX_PROTRUSION",
            "INTER_ZYGOMATIC_COLLISION",
            "PALATAL_CANTILEVER_EXCEEDED",
        )


# =============================================================================
# 9. 1e200 / 1e-320 Axis Norm Safety, Numeric/Container & NFC/NFD Duplicate IDs
# =============================================================================


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e-320])
def test_09_extreme_axis_norm_safety_1e200_and_subnormal(scale: float) -> None:
    bone_v, bone_f = _make_closed_box(-60.0, 60.0, -60.0, 60.0, 20.0, 38.0)
    th = _base_thresholds(max_apical_protrusion_past_cortex_mm=30.0)
    # Use exact equal components (scale, 0, scale) so IEEE-754 subnormal 1e-320 has zero ratio quantization error.
    imp_ref = ZygomaticImplantSpec("ZYG_REF", (0.0, 0.0, 0.0), (1.0, 0.0, 1.0), 45.0, 4.0, 3.6)
    imp_sc = ZygomaticImplantSpec("ZYG_REF", (0.0, 0.0, 0.0), (scale, 0.0, scale), 45.0, 4.0, 3.6)

    qc_ref = evaluate_zygomatic_anchorage_qc([imp_ref], bone_v, bone_f, thresholds=th)
    qc_sc = evaluate_zygomatic_anchorage_qc([imp_sc], bone_v, bone_f, thresholds=th)
    assert qc_sc.min_apical_bone_engagement_mm == pytest.approx(qc_ref.min_apical_bone_engagement_mm, abs=1e-13)
    assert qc_sc.max_apical_cortex_protrusion_mm == pytest.approx(qc_ref.max_apical_cortex_protrusion_mm, abs=1e-13)

    diag = zygomatic_anchorage_diagnostics(qc_sc, case_tag="scale_ok")
    assert diag["status"] == "PASS"
    json.dumps(diag, allow_nan=False)


def test_10_numeric_container_hardening_and_nfc_nfd_duplicate_site_id() -> None:
    bone_v, bone_f = _make_closed_box(-15.0, 15.0, -15.0, 15.0, 20.0, 38.0)
    th = _base_thresholds()
    good_imp = ZygomaticImplantSpec("ZYG_1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 36.0, 4.0, 3.6)

    # Spec invalid inputs
    for bad_kw in [
        {"axis_coronal_to_apical_lps": (0.0, 0.0, 0.0)},
        {"axis_coronal_to_apical_lps": (float("nan"), 0.0, 1.0)},
        {"axis_coronal_to_apical_lps": (True, 0.0, 1.0)},
        {"axis_coronal_to_apical_lps": EvilList([0.0, 0.0, 1.0])},
        {"axis_coronal_to_apical_lps": EvilTuple((0.0, 0.0, 1.0))},
        {"platform_lps": (1e200, 0.0, 0.0)},
        {"platform_lps": (10**400, 0.0, 0.0)},
        {"length_mm": 0.0},
        {"length_mm": -10.0},
        {"length_mm": float("inf")},
        {"length_mm": True},
        {"length_mm": EvilFloat(35.0)},
        {"coronal_diameter_mm": 0.0},
        {"apical_diameter_mm": -1.0},
        {"drill_tip_overextend_mm": -0.1},
        {"trajectory_mode": "unknown_mode"},
        {"trajectory_mode": EvilStr("extra_maxillary")},
    ]:
        base_kw: dict[str, Any] = {
            "site_id": "S1",
            "platform_lps": (0.0, 0.0, 0.0),
            "axis_coronal_to_apical_lps": (0.0, 0.0, 1.0),
            "length_mm": 36.0,
            "coronal_diameter_mm": 4.0,
            "apical_diameter_mm": 3.6,
            "drill_tip_overextend_mm": 0.0,
            "trajectory_mode": "extra_maxillary",
        }
        base_kw.update(bad_kw)
        with pytest.raises(ZygomaticAnchorageError):
            ZygomaticImplantSpec(**base_kw)

    # Thresholds invalid inputs
    for bad_th in [
        {"min_apical_bone_engagement_mm": -0.1},
        {"min_orbital_floor_clearance_mm": float("nan")},
        {"min_neurovascular_clearance_mm": True},
        {"max_apical_protrusion_past_cortex_mm": EvilFloat(1.0)},
        {"min_inter_zygomatic_clearance_mm": 10**400},
        {"max_coronal_palatal_cantilever_mm": float("inf")},
    ]:
        with pytest.raises(ZygomaticAnchorageError):
            _base_thresholds(**bad_th)

    # Mesh bad arrays: NaN, Inf, 1e200, bool, 10**400, 2**63 uint64
    v_nan = bone_v.copy()
    v_nan[0, 0] = float("nan")
    with pytest.raises(ZygomaticAnchorageError):
        evaluate_zygomatic_anchorage_qc([good_imp], v_nan, bone_f, thresholds=th)
    v_big = bone_v.copy()
    v_big[0, 0] = 1e200
    with pytest.raises(ZygomaticAnchorageError):
        evaluate_zygomatic_anchorage_qc([good_imp], v_big, bone_f, thresholds=th)
    with pytest.raises(ZygomaticAnchorageError):
        evaluate_zygomatic_anchorage_qc([good_imp], np.ones((8, 3), dtype=bool), bone_f, thresholds=th)
    with pytest.raises(ZygomaticAnchorageError):
        evaluate_zygomatic_anchorage_qc([good_imp], bone_v, [[0, 1, 10**400]], thresholds=th)
    with pytest.raises(ZygomaticAnchorageError):
        evaluate_zygomatic_anchorage_qc([good_imp], bone_v, np.array([[0, 1, 2**63]], dtype=np.uint64), thresholds=th)

    # Empty implants, half-supplied optional meshes
    with pytest.raises(ZygomaticAnchorageError):
        evaluate_zygomatic_anchorage_qc([], bone_v, bone_f, thresholds=th)
    with pytest.raises(ZygomaticAnchorageError):
        evaluate_zygomatic_anchorage_qc([good_imp], bone_v, bone_f, thresholds=th, orbital_floor_vertices_lps=bone_v)
    with pytest.raises(ZygomaticAnchorageError):
        evaluate_zygomatic_anchorage_qc([good_imp], bone_v, bone_f, thresholds=th, neurovascular_faces=bone_f)

    # Duplicate site_id: exact ASCII duplicate AND Unicode NFC vs NFD duplicate ("máng_1" vs "ma\u0301ng_1")!
    i_nfc = ZygomaticImplantSpec("m\u00e1ng_1", (-5.0, 0.0, 0.0), (0.0, 0.0, 1.0), 36.0, 4.0, 3.6)
    i_nfd = ZygomaticImplantSpec("ma\u0301ng_1", (5.0, 0.0, 0.0), (0.0, 0.0, 1.0), 36.0, 4.0, 3.6)
    with pytest.raises(ZygomaticAnchorageError):
        evaluate_zygomatic_anchorage_qc([i_nfc, i_nfd], bone_v, bone_f, thresholds=th)


# =============================================================================
# 10. Forged PASS, EvilStr, Class @property, ReviewGraph Strictness & Monkeypatch
# =============================================================================


def test_11_tamper_forged_pass_evilstr_property_reviewgraph_and_monkeypatch() -> None:
    bone_v, bone_f = _make_closed_box(-30.0, 30.0, -30.0, 30.0, 20.0, 35.0)
    imp_a = ZygomaticImplantSpec("ZYG_1", (-10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 4.0)
    imp_b = ZygomaticImplantSpec("ZYG_2", (-7.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 4.0)  # collides (gap -1 < 0)!
    th = _base_thresholds()
    qc_fail = evaluate_zygomatic_anchorage_qc([imp_a, imp_b], bone_v, bone_f, thresholds=th)
    assert qc_fail.status == "FAIL" and qc_fail.failure_reasons == ("INTER_ZYGOMATIC_COLLISION",)

    qc_ok = evaluate_zygomatic_anchorage_qc([imp_a], bone_v, bone_f, thresholds=th)
    assert qc_ok.status == "PASS"

    # (a) Forged PASS directly in constructor
    forged_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
    forged_kw.update({"status": "PASS", "passed": True, "failure_reasons": ()})
    with pytest.raises(ZygomaticAnchorageError):
        ZygomaticAnchorageQC(**forged_kw)

    # (b) Forged pairwise clearance (claiming 10.0 mm clearance when implants actually collide!)
    forged_pair = ZygomaticPairMeasurement("ZYG_1", "ZYG_2", 10.0, False)
    forged_pair_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
    forged_pair_kw.update(
        {
            "pairwise": (forged_pair,),
            "min_inter_zygomatic_clearance_mm": 10.0,
            "status": "PASS",
            "passed": True,
            "failure_reasons": (),
        }
    )
    with pytest.raises(ZygomaticAnchorageError):
        ZygomaticAnchorageQC(**forged_pair_kw)

    # (c) Forged governance flags
    for fk, fv in [
        ("evidence_tier", "CLINICAL"),
        ("review_mode", "approved"),
        ("requires_doctor_confirmation", False),
        ("frame", "RAS"),
        ("units", "cm"),
    ]:
        bad_kw = dict(object.__getattribute__(qc_ok, "__dict__"))
        bad_kw[fk] = fv
        with pytest.raises(ZygomaticAnchorageError):
            ZygomaticAnchorageQC(**bad_kw)

    # (d) EvilStr key in dataclass __dict__ AND EvilStr key in ReviewGraph.__dict__ AND ReviewGraph subclass!
    qc_ek = evaluate_zygomatic_anchorage_qc([imp_a], bone_v, bone_f, thresholds=th)
    raw_d = object.__getattribute__(qc_ek, "__dict__")
    raw_d[EvilStr("status")] = raw_d.pop("status")
    with pytest.raises(ZygomaticAnchorageError):
        ZygomaticAnchorageQC.validate(qc_ek)
    with pytest.raises(ZygomaticAnchorageStepError):
        zygomatic_anchorage_diagnostics(qc_ek)

    rg_evil = ReviewGraph()
    rg_evil.add(Artifact("g", "mesh"))
    rg_d = object.__getattribute__(rg_evil, "__dict__")
    rg_d[EvilStr("a")] = rg_d.pop("a")
    with pytest.raises(ZygomaticAnchorageStepError):
        zygomatic_anchorage_diagnostics(qc_ok, case_tag="rg_evil", review_graph=rg_evil)

    with pytest.raises(ZygomaticAnchorageStepError):
        zygomatic_anchorage_diagnostics(qc_ok, case_tag="rg_sub", review_graph=FakeReviewGraph())

    # (e) Class-level @property shadowing on ALL 5 dataclasses
    for cls, attr in [
        (ZygomaticAnchorageQC, "status"),
        (ZygomaticAnchorageThresholds, "min_apical_bone_engagement_mm"),
        (ZygomaticImplantSpec, "length_mm"),
        (ZygomaticImplantMeasurement, "apical_bone_engagement_mm"),
        (ZygomaticPairMeasurement, "min_clearance_mm"),
    ]:
        target_qc = qc_fail if cls is ZygomaticPairMeasurement else qc_ok
        had = attr in cls.__dict__
        orig = cls.__dict__.get(attr)
        try:
            setattr(cls, attr, property(lambda self: "PASS"))
            with pytest.raises(ZygomaticAnchorageError):
                ZygomaticAnchorageQC.validate(target_qc)
            with pytest.raises(ZygomaticAnchorageStepError):
                zygomatic_anchorage_diagnostics(target_qc)
        finally:
            if had:
                setattr(cls, attr, orig)
            else:
                delattr(cls, attr)

    # (f) Full monkeypatch resistance: patch ALL .validate() methods + ivn.phi_f06_guard functions!
    orig_v = (
        ZygomaticAnchorageQC.validate,
        ZygomaticAnchorageThresholds.validate,
        ZygomaticImplantSpec.validate,
        ZygomaticImplantMeasurement.validate,
        ZygomaticPairMeasurement.validate,
    )
    orig_g = (
        guard_mod.validate_clean_identifier,
        guard_mod.validate_clean_nested_payload,
        guard_mod.validate_closed_failure_reasons,
        guard_mod.validate_strict_dataclass_dict,
    )
    try:
        ZygomaticAnchorageQC.validate = lambda self: None  # type: ignore[assignment]
        ZygomaticAnchorageThresholds.validate = lambda self: None  # type: ignore[assignment]
        ZygomaticImplantSpec.validate = lambda self: None  # type: ignore[assignment]
        ZygomaticImplantMeasurement.validate = lambda self: None  # type: ignore[assignment]
        ZygomaticPairMeasurement.validate = lambda self: None  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = lambda v, **kw: v  # type: ignore[assignment]
        guard_mod.validate_clean_nested_payload = lambda *a, **kw: None  # type: ignore[assignment]
        guard_mod.validate_closed_failure_reasons = lambda r, *a, **kw: r  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = lambda inst, *a, **kw: dict(object.__getattribute__(inst, "__dict__"))  # type: ignore[assignment]

        # Forged PASS under monkeypatched validate MUST be rejected!
        tampered_pass = ZygomaticAnchorageQC(**forged_kw)
        with pytest.raises(ZygomaticAnchorageStepError):
            zygomatic_anchorage_diagnostics(tampered_pass)

        # Forged pairwise clearance under monkeypatched validate MUST be rejected!
        tampered_pair = ZygomaticAnchorageQC(**forged_pair_kw)
        with pytest.raises(ZygomaticAnchorageStepError):
            zygomatic_anchorage_diagnostics(tampered_pair)

        # Forged NFC/NFD duplicate site_id under monkeypatched validate MUST be rejected!
        i_nfc = ZygomaticImplantSpec("m\u00e1ng_1", (-10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 4.0)
        i_nfd = ZygomaticImplantSpec("ma\u0301ng_1", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 4.0)
        dup_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
        dup_kw["implants"] = (i_nfc, i_nfd)
        tampered_dup = ZygomaticAnchorageQC(**dup_kw)
        with pytest.raises(ZygomaticAnchorageStepError):
            zygomatic_anchorage_diagnostics(tampered_dup)

        # PHI injection under monkeypatched ivn.phi_f06_guard MUST be rejected with 0 echo!
        with pytest.raises(ZygomaticAnchorageStepError) as exc_phi:
            zygomatic_anchorage_diagnostics(qc_ok, case_tag="PatientName=SecretZygoma")
        assert "SecretZygoma" not in str(exc_phi.value)
    finally:
        (
            ZygomaticAnchorageQC.validate,
            ZygomaticAnchorageThresholds.validate,
            ZygomaticImplantSpec.validate,
            ZygomaticImplantMeasurement.validate,
            ZygomaticPairMeasurement.validate,
        ) = orig_v  # type: ignore[assignment]
        (
            guard_mod.validate_clean_identifier,
            guard_mod.validate_clean_nested_payload,
            guard_mod.validate_closed_failure_reasons,
            guard_mod.validate_strict_dataclass_dict,
        ) = orig_g  # type: ignore[assignment]


# =============================================================================
# 11. Zero-Echo PHI / DICOM / F06 Rejection & Clean Vietnamese Allowlist
# =============================================================================

_PHI_DICOM_F06_PAYLOADS = [
    ("PatientName=NguyenVanA", "NguyenVanA"),
    ("PatientBirthTime-1200", "PatientBirthTime"),
    ("AccessionNumber=991122", "991122"),
    ("image_position_patient_mm", "image_position_patient_mm"),
    ("Benh_Nhan_TranVanB", "TranVanB"),
    ("Ho_Va_Ten_LeVanC", "LeVanC"),
    ("So_Dien_Thoai_0912345678", "0912345678"),
    ("SITEDOB=20000101", "20000101"),
    ("doctor@clinic.vn", "clinic.vn"),
    ("123-45-6789", "45-6789"),
    ("1,2,3,4,5,6,7,8,9", "1,2,3"),
    ("/" + "Users/secret/zygoma.stl", "secret"),
    ("C:" + "\\clinic\\zygoma.dcm", "clinic"),
    ("Hounsfield_850", "850"),
    ("Misch_D2", "Misch"),
    ("cortical_bone_1", "cortical"),
    ("SITEHU850", "850"),
    ("GVmean", "GVmean"),
    ("GV_700", "700"),
    ("SITEd2", "SITEd2"),
    ("pa\u03c4ient_01", "pa\u03c4ient"),
    ("H\u03bfu\u03b7sfield_850", "850"),
    ("\u202eZYG_16", "ZYG_16"),
]


@pytest.mark.parametrize(("bad_id", "secret"), _PHI_DICOM_F06_PAYLOADS)
def test_12_phi_dicom_f06_zero_echo_across_all_identifiers(bad_id: str, secret: str) -> None:
    bone_v, bone_f = _make_closed_box(-15.0, 15.0, -15.0, 15.0, 20.0, 36.0)
    th = _base_thresholds()
    clean_imp = ZygomaticImplantSpec("ZYG_16", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 3.6)

    with pytest.raises(ZygomaticAnchorageError) as e1:
        ZygomaticImplantSpec(bad_id, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 3.6)
    assert bad_id not in str(e1.value) and secret not in str(e1.value) and e1.value.__cause__ is None

    with pytest.raises(ZygomaticAnchorageError) as e2:
        evaluate_zygomatic_anchorage_qc([clean_imp], bone_v, bone_f, thresholds=th, case_id=bad_id)
    assert bad_id not in str(e2.value) and secret not in str(e2.value) and e2.value.__cause__ is None

    qc_clean = evaluate_zygomatic_anchorage_qc([clean_imp], bone_v, bone_f, thresholds=th)
    with pytest.raises(ZygomaticAnchorageStepError) as e3:
        zygomatic_anchorage_diagnostics(qc_clean, case_tag=bad_id)
    assert bad_id not in str(e3.value) and secret not in str(e3.value) and e3.value.__cause__ is None


@pytest.mark.parametrize(
    "clean_id",
    [
        "ZYG-16",
        "PTG_26",
        "QUAD_1",
        "SITE_ID_4",
        "BUILD_1",
        "thu_nghiem_1",
        "chu_vi_1",
        "huấn_luyện_mô_hình",
        "neo_gò_má_r16",
        "trụ_chân_bướm_1",
    ],
)
def test_13_clean_ascii_and_vietnamese_allowlist_pass_end_to_end(clean_id: str) -> None:
    bone_v, bone_f = _make_closed_box(-15.0, 15.0, -15.0, 15.0, 20.0, 36.0)
    imp = ZygomaticImplantSpec(clean_id, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 3.6)
    qc = evaluate_zygomatic_anchorage_qc([imp], bone_v, bone_f, thresholds=_base_thresholds(), case_id=clean_id)
    assert qc.status == "PASS" and qc.case_id == clean_id
    diag = zygomatic_anchorage_diagnostics(qc, case_tag=clean_id)
    assert diag["status"] == "PASS" and diag["case_tag"] == clean_id and diag["case_id"] == clean_id
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 12. ReviewGraph Immutability, Closed Enum & Zero Duplicated Regexes
# =============================================================================


def test_14_review_graph_immutability_closed_enum_and_zero_regex_duplication() -> None:
    bone_v, bone_f = _make_closed_box(-15.0, 15.0, -15.0, 15.0, 20.0, 36.0)
    imp = ZygomaticImplantSpec("ZYG_16", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 3.6)
    qc = evaluate_zygomatic_anchorage_qc([imp], bone_v, bone_f, thresholds=_base_thresholds())

    rg = ReviewGraph()
    rg.add(Artifact("cbct_vol", "volume"))
    rg.add(Artifact("zygoma_plan", "plan", depends_on=["cbct_vol"]))
    snap_before = deepcopy((rg.a, rg.log))

    diag = zygomatic_anchorage_diagnostics(qc, case_tag="rg_immut", review_graph=rg)
    assert diag["review_graph_attached"] is True and diag["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap_before
    assert rg.can_render("zygoma_plan") is False
    with pytest.raises(ReviewError):
        rg.transition("zygoma_plan", "under_review", by="ai_agent")

    assert ZYGOMATIC_QC_FAILURE_REASONS == (
        "APICAL_ANCHORAGE_INSUFFICIENT",
        "ORBITAL_FLOOR_CLEARANCE_VIOLATION",
        "NEUROVASCULAR_CORRIDOR_VIOLATION",
        "EXCESSIVE_APICAL_CORTEX_PROTRUSION",
        "INTER_ZYGOMATIC_COLLISION",
        "PALATAL_CANTILEVER_EXCEEDED",
        "MESH_TOPOLOGY_INVALID",
        "NO_ANCHORAGE_BONE_INTERSECTION",
    )
    assert "re" not in zyg_mod.__dict__
    core_src = (_REPO_ROOT / "ivn" / "zygomatic_anchorage_qc.py").read_text(encoding="utf-8")
    step_src = (_SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "zygomatic_anchorage_step.py").read_text(encoding="utf-8")
    assert "import re" not in core_src and "import re" not in step_src
    assert "from ivn.phi_f06_guard import" in core_src and "from ivn.phi_f06_guard import" in step_src


def test_14b_canonical_review_graph_log_and_tampering(monkeypatch: pytest.MonkeyPatch) -> None:
    bone_v, bone_f = _make_closed_box(-15.0, 15.0, -15.0, 15.0, 20.0, 36.0)
    imp = ZygomaticImplantSpec("ZYG_16", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 3.6)
    qc = evaluate_zygomatic_anchorage_qc([imp], bone_v, bone_f, thresholds=_base_thresholds())
    graph = ReviewGraph()
    graph.add(Artifact("zygoma_plan", "plan"))
    raw = vars(graph)
    # V2-138 #134 exposes the audit list through a property. Older graphs store log directly.
    log_key = "_log_entries" if "_log_entries" in raw else "log"
    log = raw[log_key]
    assert graph.log is log
    before = deepcopy(raw)
    assert zygomatic_anchorage_diagnostics(qc, review_graph=graph)["review_graph_attached"]
    assert raw == before and graph.log is log

    with monkeypatch.context() as patch:
        patch.setitem(raw, log_key, EvilList())
        with pytest.raises(ZygomaticAnchorageStepError, match="INVALID_REVIEW_GRAPH_STATE"):
            zygomatic_anchorage_diagnostics(qc, review_graph=graph)
    with monkeypatch.context() as patch:
        patch.setitem(raw, "log" if log_key == "_log_entries" else "_log_entries", [])
        with pytest.raises(ZygomaticAnchorageStepError, match="INVALID_REVIEW_GRAPH_DICT_FIELDS"):
            zygomatic_anchorage_diagnostics(qc, review_graph=graph)
    for name in {"log", log_key}:
        with monkeypatch.context() as patch:
            patch.setattr(ReviewGraph, name, property(lambda self: pytest.fail("descriptor invoked")), raising=False)
            with pytest.raises(ZygomaticAnchorageStepError, match="INVALID_REVIEW_GRAPH_DESCRIPTOR"):
                zygomatic_anchorage_diagnostics(qc, review_graph=graph)


# =============================================================================
# 13. Live Anonymized BlueSky Demo Bundles Smoke via get_real_bundle (real_lower & real_upper)
# =============================================================================


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


def _oriented_convex_hull_mesh(points_lps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build a guaranteed outward-oriented closed manifold ConvexHull mesh from real CBCT mask points."""
    hull = ConvexHull(points_lps)
    uniq = np.unique(hull.simplices)
    v = points_lps[uniq].astype(np.float64)
    f = np.searchsorted(uniq, hull.simplices).astype(np.int64)
    center = v.mean(axis=0)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol6 = np.einsum("ij,ij->i", a - center, np.cross(b - center, c - center))
    flip = vol6 < 0.0
    if np.any(flip):
        f[flip] = f[flip][:, [0, 2, 1]]
    return v, f


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_15_real_lower_and_real_upper_zygomatic_qc_via_get_real_bundle(
    case_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in sandbox environment")

    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_root))
    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    aff = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    mask_key = "maxilla" if "maxilla" in bundle.masks else next(iter(bundle.masks.keys()))
    bone_mask = np.asarray(bundle.masks[mask_key], dtype=bool)
    kz, jz, iz = np.nonzero(bone_mask)
    assert len(kz) >= 1000

    # Extract real CBCT_LPS segmented jaw/zygomatic bone envelope (closed manifold ConvexHull)
    stride = max(1, len(kz) // 2500)
    ijk = np.column_stack((iz[::stride], jz[::stride], kz[::stride])).astype(np.float64)
    bone_pts = (aff[:3, :3] @ ijk.T).T + aff[:3, 3]
    bone_v, bone_f = _oriented_convex_hull_mesh(bone_pts)

    # Derive bilateral posterior anchorage trajectories directly from real CBCT_LPS segmented bone bounds
    b_min = bone_v.min(axis=0)
    b_max = bone_v.max(axis=0)
    b_ctr = 0.5 * (b_min + b_max)
    span_x = float(b_max[0] - b_min[0])
    span_z = float(b_max[2] - b_min[2])
    assert span_x > 30.0 and span_z > 15.0

    # Superior orbital-floor reference plane 5 mm superior to the segmented bone crown
    orb_z = float(b_max[2]) + 5.0
    orb_v, orb_f = _make_flat_plane_patch(
        float(b_min[0]) - 10.0, float(b_max[0]) + 10.0,
        float(b_min[1]) - 10.0, float(b_max[1]) + 10.0,
        orb_z,
    )

    # Bilateral extra-maxillary / pterygoid implants anchored through real CBCT bone core
    z_start = float(b_min[2]) - 8.0
    length_pass = float(b_max[2] - z_start) - 1.0  # ends 1 mm inside superior cortex, 6 mm below orbital floor
    x_off = min(10.0, 0.2 * span_x)
    ridge = np.array([[b_ctr[0] - x_off, b_ctr[1], z_start], [b_ctr[0] + x_off, b_ctr[1], z_start]], dtype=np.float64)

    implants_pass = [
        ZygomaticImplantSpec(f"{case_key}_R", (float(b_ctr[0] - x_off), float(b_ctr[1]), z_start), (0.0, 0.0, 1.0), length_pass, 4.0, 3.4, 0.0, "extra_maxillary"),
        ZygomaticImplantSpec(f"{case_key}_L", (float(b_ctr[0] + x_off), float(b_ctr[1]), z_start), (0.0, 0.0, 1.0), length_pass, 4.0, 3.4, 0.0, "pterygoid"),
    ]
    th = _base_thresholds(
        min_apical_bone_engagement_mm=8.0,
        min_orbital_floor_clearance_mm=2.0,
        max_apical_protrusion_past_cortex_mm=2.0,
        min_inter_zygomatic_clearance_mm=3.0,
        max_coronal_palatal_cantilever_mm=5.0,
    )

    qc_pass = evaluate_zygomatic_anchorage_qc(
        implants_pass,
        bone_v,
        bone_f,
        thresholds=th,
        orbital_floor_vertices_lps=orb_v,
        orbital_floor_faces=orb_f,
        ridge_crest_reference_lps=ridge,
        case_id=f"ZYG_{case_key}",
    )
    assert qc_pass.status == "PASS" and qc_pass.failure_reasons == ()
    assert qc_pass.min_apical_bone_engagement_mm is not None and qc_pass.min_apical_bone_engagement_mm >= 8.0

    # Over-extended drill tip pierces superior cortex & orbital floor -> FAIL
    implants_over = [
        ZygomaticImplantSpec(f"{case_key}_R", (float(b_ctr[0] - x_off), float(b_ctr[1]), z_start), (0.0, 0.0, 1.0), length_pass, 4.0, 3.4, 7.0, "extra_maxillary"),
        implants_pass[1],
    ]
    qc_fail = evaluate_zygomatic_anchorage_qc(
        implants_over,
        bone_v,
        bone_f,
        thresholds=th,
        orbital_floor_vertices_lps=orb_v,
        orbital_floor_faces=orb_f,
        ridge_crest_reference_lps=ridge,
        case_id=f"ZYG_{case_key}_OVER",
    )
    assert qc_fail.status == "FAIL"
    assert "ORBITAL_FLOOR_CLEARANCE_VIOLATION" in qc_fail.failure_reasons
    assert "EXCESSIVE_APICAL_CORTEX_PROTRUSION" in qc_fail.failure_reasons

    # SE(3) 1000 mm invariance on real CBCT_LPS coordinates
    rot, trans = _random_se3(13615 if case_key == "real_lower" else 13616, t_norm=1000.0)
    qc_se3 = evaluate_zygomatic_anchorage_qc(
        [
            ZygomaticImplantSpec(
                sl.site_id,
                _se3_pt(rot, trans, sl.platform_lps),
                _se3_vec(rot, sl.axis_coronal_to_apical_lps),
                sl.length_mm, sl.coronal_diameter_mm, sl.apical_diameter_mm,
                sl.drill_tip_overextend_mm, sl.trajectory_mode,
            )
            for sl in implants_pass
        ],
        _se3_pts(rot, trans, bone_v),
        bone_f,
        thresholds=th,
        orbital_floor_vertices_lps=_se3_pts(rot, trans, orb_v),
        orbital_floor_faces=orb_f,
        ridge_crest_reference_lps=_se3_pts(rot, trans, ridge),
        case_id=f"ZYG_{case_key}",
    )
    assert qc_se3.status == "PASS"
    assert abs(qc_se3.min_apical_bone_engagement_mm - qc_pass.min_apical_bone_engagement_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.min_orbital_floor_clearance_mm - qc_pass.min_orbital_floor_clearance_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.min_inter_zygomatic_clearance_mm - qc_pass.min_inter_zygomatic_clearance_mm) < 1e-11  # type: ignore[operator]

    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}_zyg", "plan"))
    snap = deepcopy((rg.a, rg.log))
    diag = zygomatic_anchorage_diagnostics(qc_pass, case_tag=case_key, review_graph=rg)
    assert diag["status"] == "PASS" and diag["phi_free"] is True and diag["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap
    json.dumps(diag, allow_nan=False)


# =============================================================================
# 14. AUDIT-V2136 R2 Regression Suite (3 P1 + 3 P2 + 3 P3 Closure Proofs)
# =============================================================================


def _forge_dataclass_instance(cls: Any, fields_dict: dict[str, Any]) -> Any:
    inst = object.__new__(cls)
    object.__getattribute__(inst, "__dict__").update(fields_dict)
    return inst


def test_16_audit_p1_1_slab_reparam_se3_quad_zygoma_box_and_tilted_orbital() -> None:
    # (a) 30x SE(3) 1000 mm invariance on _quad_zygoma_scene() (previously 28/30 FAIL with 0.0 mm)
    implants, bone_v, bone_f, orb_v, orb_f, nv_v, nv_f, ridge, th = _quad_zygoma_scene()
    qc_id = evaluate_zygomatic_anchorage_qc(
        implants, bone_v, bone_f, thresholds=th,
        orbital_floor_vertices_lps=orb_v, orbital_floor_faces=orb_f,
        neurovascular_vertices_lps=nv_v, neurovascular_faces=nv_f,
        ridge_crest_reference_lps=ridge,
    )
    assert qc_id.status == "PASS"
    for seed in range(1, 31):
        rot, trans = _random_se3(seed + 100, t_norm=1000.0)
        imp_r = [
            ZygomaticImplantSpec(
                s.site_id, _se3_pt(rot, trans, s.platform_lps),
                _se3_vec(rot, s.axis_coronal_to_apical_lps),
                s.length_mm, s.coronal_diameter_mm, s.apical_diameter_mm,
                s.drill_tip_overextend_mm, s.trajectory_mode,
            )
            for s in implants
        ]
        qc_r = evaluate_zygomatic_anchorage_qc(
            imp_r, _se3_pts(rot, trans, bone_v), bone_f, thresholds=th,
            orbital_floor_vertices_lps=_se3_pts(rot, trans, orb_v), orbital_floor_faces=orb_f,
            neurovascular_vertices_lps=_se3_pts(rot, trans, nv_v), neurovascular_faces=nv_f,
            ridge_crest_reference_lps=_se3_pts(rot, trans, ridge),
        )
        assert qc_r.status == "PASS" and qc_r.failure_reasons == ()
        for attr in (
            "min_apical_bone_engagement_mm",
            "max_apical_cortex_protrusion_mm",
            "min_orbital_floor_clearance_mm",
            "min_neurovascular_clearance_mm",
            "min_inter_zygomatic_clearance_mm",
            "max_palatal_cantilever_mm",
        ):
            assert abs(getattr(qc_r, attr) - getattr(qc_id, attr)) < 1e-11

    # (b) 50x SE(3) 1000 mm on closed neurovascular box hazard (previously 43/50 FAIL with 0.0 mm)
    bv2, bf2 = _make_closed_box(-15.0, 15.0, -15.0, 15.0, 20.0, 36.0)
    nv2_v, nv2_f = _make_closed_box(7.0, 57.0, -30.0, 30.0, 10.0, 20.0)
    imp2 = ZygomaticImplantSpec("ZYG_1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.0, 4.0)
    th2 = _base_thresholds()
    for seed in range(1, 51):
        rot, trans = _random_se3(seed + 900, t_norm=1000.0)
        imp_r = ZygomaticImplantSpec(
            "ZYG_1", _se3_pt(rot, trans, imp2.platform_lps),
            _se3_vec(rot, imp2.axis_coronal_to_apical_lps), 35.0, 4.0, 4.0,
        )
        qc_r = evaluate_zygomatic_anchorage_qc(
            [imp_r], _se3_pts(rot, trans, bv2), bf2, thresholds=th2,
            neurovascular_vertices_lps=_se3_pts(rot, trans, nv2_v), neurovascular_faces=nv2_f,
        )
        assert qc_r.status == "PASS" and qc_r.per_implant[0].neurovascular_collision is False
        assert abs(qc_r.min_neurovascular_clearance_mm - 5.0) < 1e-11  # type: ignore[operator]

    # (c) Identity slightly tilted orbital-floor triangle across gaps 0.5..20 mm and dt 1e-12..1e-6
    for gap in (0.5, 2.0, 5.0, 10.0, 20.0):
        for dt in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12, 0.0):
            ov3 = np.array(
                [[2.0 + gap, -20.0, 10.0], [2.0 + gap, 20.0, 10.0 + dt], [32.0 + gap, 0.0, 10.0 + 2.0 * dt]],
                dtype=np.float64,
            )
            of3 = np.array([[0, 1, 2]], dtype=np.int64)
            qc_t = evaluate_zygomatic_anchorage_qc(
                [imp2], bv2, bf2, thresholds=_base_thresholds(min_orbital_floor_clearance_mm=0.1),
                orbital_floor_vertices_lps=ov3, orbital_floor_faces=of3,
            )
            assert qc_t.status == "PASS" and qc_t.per_implant[0].orbital_floor_collision is False
            assert abs(qc_t.min_orbital_floor_clearance_mm - gap) < 1e-11  # type: ignore[operator]

    # (d) Control: large oblique triangle slicing strictly through frustum interior MUST still be 0.0 collision
    ov_pierce = np.array([[-50.0, -50.0, 70.0], [50.0, -50.0, -30.0], [0.0, 80.0, 20.0]], dtype=np.float64)
    of_pierce = np.array([[0, 1, 2]], dtype=np.int64)
    qc_p = evaluate_zygomatic_anchorage_qc(
        [imp2], bv2, bf2, thresholds=_base_thresholds(min_orbital_floor_clearance_mm=0.0),
        orbital_floor_vertices_lps=ov_pierce, orbital_floor_faces=of_pierce,
    )
    assert qc_p.status == "FAIL" and qc_p.min_orbital_floor_clearance_mm == 0.0
    assert qc_p.per_implant[0].orbital_floor_collision is True


def test_17_audit_p1_2_gjk_support_degen_tet_5deg_false_pass_collision_and_symmetry() -> None:
    bv_big, bf_big = _make_closed_box(-100.0, 100.0, -100.0, 100.0, 10.0, 100.0)
    ang5 = math.radians(5.0)
    p1_a = (0.0, 0.0, 0.0)
    u1_a = (0.0, 0.0, 1.0)
    p2_a = (-2.0 * math.cos(ang5), 0.0, 45.02 + 2.0 * math.sin(ang5))
    u2_a = (math.sin(ang5), 0.0, math.cos(ang5))
    th_fp = _base_thresholds(
        min_apical_bone_engagement_mm=0.0,
        max_apical_protrusion_past_cortex_mm=50.0,
        min_inter_zygomatic_clearance_mm=0.030,
    )

    # (a) 50x SE(3) 1000 mm on 5-deg 0.020 mm gap (previously seeds 12, 33, 36, 49 gave FALSE-PASS)
    for seed in range(1, 51):
        rot, trans = _random_se3(seed + 1500, t_norm=1000.0)
        ia = ZygomaticImplantSpec("A", _se3_pt(rot, trans, p1_a), _se3_vec(rot, u1_a), 45.0, 4.0, 4.0)
        ib = ZygomaticImplantSpec("B", _se3_pt(rot, trans, p2_a), _se3_vec(rot, u2_a), 45.0, 4.0, 4.0)
        qc_r = evaluate_zygomatic_anchorage_qc([ia, ib], _se3_pts(rot, trans, bv_big), bf_big, thresholds=th_fp)
        assert qc_r.status == "FAIL" and "INTER_ZYGOMATIC_COLLISION" in qc_r.failure_reasons
        assert abs(qc_r.min_inter_zygomatic_clearance_mm - 0.020) < 1e-11  # type: ignore[operator]
        if seed in (12, 33, 36, 49):
            diag = zygomatic_anchorage_diagnostics(qc_r, case_tag=f"p12_s{seed}")
            assert diag["status"] == "FAIL"

    # (b) 5-deg 5.0 mm & 2.995 mm FALSE-COLLISION seeds (2690, 2065 + 50 seeds) + 45-deg drift (seed 17 + 50 seeds)
    for s_exact, gap in ((2690, 5.0), (2065, 2.995)):
        rot, trans = _random_se3(s_exact, t_norm=1000.0)
        p2_b = (-2.1 * math.cos(ang5), 0.0, 45.0 + gap + 2.1 * math.sin(ang5))
        ia = ZygomaticImplantSpec("A", _se3_pt(rot, trans, p1_a), _se3_vec(rot, u1_a), 45.0, 4.2, 4.2)
        ib = ZygomaticImplantSpec("B", _se3_pt(rot, trans, p2_b), _se3_vec(rot, u2_a), 45.0, 4.2, 4.2)
        qc_r = evaluate_zygomatic_anchorage_qc(
            [ia, ib], _se3_pts(rot, trans, bv_big), bf_big,
            thresholds=_base_thresholds(
                min_apical_bone_engagement_mm=0.0,
                max_apical_protrusion_past_cortex_mm=50.0,
                min_inter_zygomatic_clearance_mm=2.5,
            ),
        )
        assert qc_r.status == "PASS" and qc_r.pairwise[0].collision is False
        assert abs(qc_r.min_inter_zygomatic_clearance_mm - gap) < 1e-11  # type: ignore[operator]
        diag = zygomatic_anchorage_diagnostics(qc_r, case_tag=f"p12_c{s_exact}")
        assert diag["status"] == "PASS"

    p2_5 = (-2.1 * math.cos(ang5), 0.0, 50.0 + 2.1 * math.sin(ang5))
    for seed in range(1, 51):
        rot, trans = _random_se3(seed + 2500, t_norm=1000.0)
        pa_r, ua_r = np.asarray(_se3_pt(rot, trans, p1_a)), np.asarray(_se3_vec(rot, u1_a))
        pb_r, ub_r = np.asarray(_se3_pt(rot, trans, p2_5)), np.asarray(_se3_vec(rot, u2_a))
        dc, cc = zyg_mod._frustum_pair_distance(pa_r, ua_r, 45.0, 2.1, 2.1, pb_r, ub_r, 45.0, 2.1, 2.1)
        dm, cm = _frustum_pair_mirror(pa_r, ua_r, 45.0, 2.1, 2.1, pb_r, ub_r, 45.0, 2.1, 2.1)
        assert not cc and not cm and abs(dc - 5.0) < 1e-11 and abs(dm - 5.0) < 1e-11

    ang45 = math.radians(45.0)
    p2_45 = (-1.5, 0.0, 47.0)
    u2_45 = (math.sin(ang45), 0.0, math.cos(ang45))
    d45_ref, _ = zyg_mod._frustum_pair_distance(
        np.array(p1_a), np.array(u1_a), 45.0, 2.0, 2.0,
        np.array(p2_45), np.array(u2_45), 45.0, 2.0, 2.0,
    )
    for seed in range(1, 51):
        rot, trans = _random_se3(seed + 1500, t_norm=1000.0)
        dc, cc = zyg_mod._frustum_pair_distance(
            np.asarray(_se3_pt(rot, trans, p1_a)), np.asarray(_se3_vec(rot, u1_a)), 45.0, 2.0, 2.0,
            np.asarray(_se3_pt(rot, trans, p2_45)), np.asarray(_se3_vec(rot, u2_45)), 45.0, 2.0, 2.0,
        )
        assert not cc and abs(dc - d45_ref) < 1e-11

    # (c) Overlapping nearly-parallel & skewed cylinders permutation symmetry (core AND mirror)
    for ang, pen in ((1e-5, 1e-4), (1e-6, 1e-5)):
        pa = np.array([0.0, 0.0, 0.0])
        ua = np.array([0.0, 0.0, 1.0])
        pb = np.array([4.0 - pen + 100.0 * math.sin(ang), 0.0, 0.0])
        ub = np.array([-math.sin(ang), 0.0, math.cos(ang)])
        assert zyg_mod._frustum_pair_distance(pa, ua, 100.0, 2.0, 2.0, pb, ub, 100.0, 2.0, 2.0) == (0.0, True)
        assert zyg_mod._frustum_pair_distance(pb, ub, 100.0, 2.0, 2.0, pa, ua, 100.0, 2.0, 2.0) == (0.0, True)
        assert _frustum_pair_mirror(pa, ua, 100.0, 2.0, 2.0, pb, ub, 100.0, 2.0, 2.0) == (0.0, True)
        assert _frustum_pair_mirror(pb, ub, 100.0, 2.0, 2.0, pa, ua, 100.0, 2.0, 2.0) == (0.0, True)

        # Skewed cylinders mid-overlap and mid-separation at z=50
        u_sk = np.array([0.0, math.sin(ang), math.cos(ang)])
        p_ov = np.array([4.0 - pen, 0.0, 50.0]) - 50.0 * u_sk
        assert zyg_mod._frustum_pair_distance(pa, ua, 100.0, 2.0, 2.0, p_ov, u_sk, 100.0, 2.0, 2.0) == (0.0, True)
        assert zyg_mod._frustum_pair_distance(p_ov, u_sk, 100.0, 2.0, 2.0, pa, ua, 100.0, 2.0, 2.0) == (0.0, True)
        p_sp = np.array([4.0 + pen, 0.0, 50.0]) - 50.0 * u_sk
        dab_s = zyg_mod._frustum_pair_distance(pa, ua, 100.0, 2.0, 2.0, p_sp, u_sk, 100.0, 2.0, 2.0)
        dba_s = zyg_mod._frustum_pair_distance(p_sp, u_sk, 100.0, 2.0, 2.0, pa, ua, 100.0, 2.0, 2.0)
        assert dab_s[1] is False and dba_s[1] is False
        assert abs(dab_s[0] - pen) < 1e-11 and abs(dba_s[0] - pen) < 1e-11


@pytest.mark.parametrize("reverse", [False, True], ids=["AB", "BA"])
@pytest.mark.parametrize("gap", [0.0, 1e-10], ids=["contact", "separated"])
def test_17b_exact_rim_contact_at_zero_minimum(reverse: bool, gap: float) -> None:
    vertices, faces = _make_closed_box(-100.0, 100.0, -100.0, 100.0, 10.0, 100.0)
    rot, trans = _random_se3(2690, t_norm=1000.0)
    angle = math.radians(5.0)
    sine, cosine = math.sin(angle), math.cos(angle)
    # B's lowest point (0, 2, 45 + gap) is directly above A's apical rim.
    a = ZygomaticImplantSpec(
        "A", _se3_pt(rot, trans, (0.0, 0.0, 0.0)), _se3_vec(rot, (0.0, 0.0, 1.0)), 45.0, 4.0, 4.0,
    )
    b = ZygomaticImplantSpec(
        "B", _se3_pt(rot, trans, (-2.0 * cosine, 2.0, 45.0 + 2.0 * sine + gap)),
        _se3_vec(rot, (sine, 0.0, cosine)), 45.0, 4.0, 4.0,
    )
    th = _base_thresholds(
        min_apical_bone_engagement_mm=0.0,
        max_apical_protrusion_past_cortex_mm=50.0,
        min_inter_zygomatic_clearance_mm=0.0,
    )
    qc = evaluate_zygomatic_anchorage_qc(
        [b, a] if reverse else [a, b], _se3_pts(rot, trans, vertices), faces, thresholds=th,
    )
    contact = gap == 0.0
    status = "FAIL" if contact else "PASS"
    reasons = ("INTER_ZYGOMATIC_COLLISION",) if contact else ()
    clearance = 0.0 if contact else pytest.approx(gap, abs=1e-12)
    assert qc.status == status and qc.failure_reasons == reasons
    assert qc.pairwise[0].collision is contact and qc.pairwise[0].min_clearance_mm == clearance
    diag = zygomatic_anchorage_diagnostics(qc)
    assert diag["status"] == status and diag["failure_reasons"] == list(reasons)
    assert diag["pairwise"][0]["collision"] is contact and diag["pairwise"][0]["min_clearance_mm"] == clearance


def test_18_audit_p1_3_nfkc_duplicate_site_ids_rejected() -> None:
    bone_v, bone_f = _make_closed_box(-30.0, 30.0, -30.0, 30.0, 20.0, 38.0)
    th = _base_thresholds()
    nfkc_pairs = [
        ("ZYG_1", "ZYG_\u00b9"),
        ("ZYG_2", "ZYG_\u00b2"),
        ("ZYG_1", "\uff3a\uff39\uff27_1"),
        ("fi_1", "\ufb01_1"),
        ("ZYG_I", "ZYG_\u2160"),
        ("ZYG_1", "ZYG_\u2081"),
    ]
    ref_qc = evaluate_zygomatic_anchorage_qc(
        [
            ZygomaticImplantSpec("REF_A", (-10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 36.0, 4.0, 4.0),
            ZygomaticImplantSpec("REF_B", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 36.0, 4.0, 4.0),
        ],
        bone_v, bone_f, thresholds=th,
    )
    for s1, s2 in nfkc_pairs:
        i1 = ZygomaticImplantSpec(s1, (-10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 36.0, 4.0, 4.0)
        i2 = ZygomaticImplantSpec(s2, (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 36.0, 4.0, 4.0)
        with pytest.raises(ZygomaticAnchorageError, match="DUPLICATE_SITE_ID"):
            evaluate_zygomatic_anchorage_qc([i1, i2], bone_v, bone_f, thresholds=th)
        with pytest.raises(ZygomaticAnchorageError, match="DUPLICATE_PAIR_SITE_ID"):
            ZygomaticPairMeasurement(s1, s2, 5.0, False)
        forged_d = dict(object.__getattribute__(ref_qc, "__dict__"))
        forged_d["implants"] = (i1, i2)
        with pytest.raises(ZygomaticAnchorageStepError):
            zygomatic_anchorage_diagnostics(_forge_dataclass_instance(ZygomaticAnchorageQC, forged_d))


def test_18b_fullwidth_digit_rejected_at_construction_or_as_duplicate() -> None:
    a = ZygomaticImplantSpec("ZYG_1", (-10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 36.0, 4.0, 4.0)
    try:
        b = ZygomaticImplantSpec("ZYG_\uff11", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 36.0, 4.0, 4.0)
    except ZygomaticAnchorageError as exc:
        assert str(exc) == "site_id: FORBIDDEN_UNICODE_CATEGORY"
    else:
        bone_v, bone_f = _make_closed_box(-30.0, 30.0, -30.0, 30.0, 20.0, 38.0)
        with pytest.raises(ZygomaticAnchorageError, match="DUPLICATE_SITE_ID"):
            evaluate_zygomatic_anchorage_qc([a, b], bone_v, bone_f, thresholds=_base_thresholds())
    with pytest.raises(ZygomaticAnchorageError, match="FORBIDDEN_UNICODE_CATEGORY|DUPLICATE_PAIR_SITE_ID"):
        ZygomaticPairMeasurement("ZYG_1", "ZYG_\uff11", 5.0, False)


def test_19_audit_p2_1_citardauq_quadratic_and_v_notched_prism() -> None:
    iv1 = zyg_mod._solve_quadratic_le_zero(1.1e-15, 1.0, -0.02, 0.0, 10.0)
    assert len(iv1) == 1 and iv1[0][0] == pytest.approx(0.0, abs=1e-15) and iv1[0][1] == pytest.approx(0.02, abs=1e-14)
    iv2 = zyg_mod._solve_quadratic_le_zero(-1.1e-15, -1.0, 0.02, 0.0, 10.0)
    assert len(iv2) == 1 and iv2[0][0] == pytest.approx(0.02, abs=1e-14) and iv2[0][1] == pytest.approx(10.0, abs=1e-15)
    iv3 = zyg_mod._solve_quadratic_le_zero(1.1e-13, 100.0, -1.0, 0.0, 10.0)
    assert len(iv3) == 1 and iv3[0][0] == pytest.approx(0.0, abs=1e-15) and iv3[0][1] == pytest.approx(0.01, abs=1e-14)

    # Closed V-notched bone prism whose notch ridge slope matches tapered implant |k_rad| = 1/90 +- 1e-13
    def _v_notched_prism(m: float) -> Tuple[np.ndarray, np.ndarray]:
        def _ring(z: float) -> List[List[float]]:
            yn = 2.0 + m * (z - 10.0)
            return [
                [-20.0, -20.0, z], [20.0, -20.0, z], [20.0, 20.0, z],
                [10.0, 20.0, z], [0.0, yn, z], [-10.0, 20.0, z], [-20.0, 20.0, z],
            ]
        v = np.array(_ring(10.0) + _ring(45.0) + [[0.0, -5.0, 10.0], [0.0, -5.0, 45.0]], dtype=np.float64)
        faces: List[List[int]] = []
        for i in range(7):
            j = (i + 1) % 7
            faces.append([14, j, i])
            faces.append([15, 7 + i, 7 + j])
            faces.append([i, j, 7 + j])
            faces.append([i, 7 + j, 7 + i])
        return v, np.array(faces, dtype=np.int64)

    imp_tap = ZygomaticImplantSpec("ZYG_TAP", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 45.0, 4.4, 3.4)
    th_strict = _base_thresholds(min_apical_bone_engagement_mm=31.0001)
    for eps_s in (-1e-13, 0.0, 1e-13):
        m = 1.0 / 90.0 + eps_s
        exact_eng = 45.0 - (0.2 + 10.0 * m) / (m + 1.0 / 90.0)
        vp, fp = _v_notched_prism(m)
        qc = evaluate_zygomatic_anchorage_qc([imp_tap], vp, fp, thresholds=th_strict)
        assert qc.status == "FAIL" and qc.failure_reasons == ("APICAL_ANCHORAGE_INSUFFICIENT",)
        assert abs(qc.min_apical_bone_engagement_mm - exact_eng) < 1e-11  # type: ignore[operator]


def test_20_audit_p2_2_subnormal_1e_200_overextend_and_length_safe() -> None:
    bv, bf = _make_closed_box(-15.0, 15.0, -15.0, 15.0, 20.0, 36.0)
    ov, of = _make_flat_plane_patch(-30.0, 30.0, -30.0, 30.0, 45.0)
    th = _base_thresholds()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for sub in (1e-200, 1e-320):
            imp_over = ZygomaticImplantSpec("T1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 35.0, 4.2, 3.6, sub)
            qc1 = evaluate_zygomatic_anchorage_qc(
                [imp_over], bv, bf, thresholds=th,
                orbital_floor_vertices_lps=ov, orbital_floor_faces=of,
            )
            assert qc1.status == "PASS" and qc1.min_orbital_floor_clearance_mm == pytest.approx(10.0, abs=1e-11)

            imp_tiny = ZygomaticImplantSpec("T2", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), sub, sub, sub, 0.0)
            qc2 = evaluate_zygomatic_anchorage_qc(
                [imp_tiny], bv, bf, thresholds=_base_thresholds(min_apical_bone_engagement_mm=0.0),
                orbital_floor_vertices_lps=ov, orbital_floor_faces=of,
            )
            assert qc2.status == "FAIL" and "NO_ANCHORAGE_BONE_INTERSECTION" in qc2.failure_reasons

            pr = _project_frustum_mirror(np.array([5.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), sub, 1.8, 1.8)
            assert np.all(np.isfinite(pr))
            d_c, c_c = zyg_mod._frustum_pair_distance(
                np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), sub, sub, sub,
                np.array([5.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), sub, sub, sub,
            )
            d_m, c_m = _frustum_pair_mirror(
                np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), sub, sub, sub,
                np.array([5.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), sub, sub, sub,
            )
            assert not c_c and not c_m and abs(d_c - 5.0) < 1e-12 and abs(d_m - 5.0) < 1e-12
    assert len(caught) == 0


def test_21_audit_p2_3_p3_1_p3_3_forged_invariants_exact_implants_and_distal_drill_protrusion() -> None:
    bv, bf = _make_closed_box(-50.0, 50.0, -50.0, 50.0, 10.0, 50.0)
    ov, of = _make_flat_plane_patch(-50.0, 50.0, -50.0, 50.0, 60.0)
    nv, nf = _make_closed_box(25.0, 40.0, -10.0, 10.0, 10.0, 40.0)
    i1 = ZygomaticImplantSpec("P1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 38.0, 4.0, 4.0, 0.0)
    i2 = ZygomaticImplantSpec("P2", (7.0 - 5e-9, 0.0, 0.0), (0.0, 0.0, 1.0), 38.0, 4.0, 4.0, 0.0)
    th_zero = _base_thresholds(
        min_apical_bone_engagement_mm=0.0,
        min_orbital_floor_clearance_mm=0.0,
        min_neurovascular_clearance_mm=0.0,
    )
    qc1 = evaluate_zygomatic_anchorage_qc(
        [i1], bv, bf, thresholds=th_zero,
        orbital_floor_vertices_lps=ov, orbital_floor_faces=of,
        neurovascular_vertices_lps=nv, neurovascular_faces=nf,
    )
    qc_pair_fail = evaluate_zygomatic_anchorage_qc(
        [i1, i2], bv, bf, thresholds=_base_thresholds(min_inter_zygomatic_clearance_mm=3.0),
    )
    assert qc_pair_fail.status == "FAIL" and qc_pair_fail.failure_reasons == ("INTER_ZYGOMATIC_COLLISION",)

    # (a) P2-3 #1..#4 forged measurement invariants rejected in core AND monkeypatched step wrapper
    m_base = dict(object.__getattribute__(qc1.per_implant[0], "__dict__"))
    forged_cases = [
        {"has_bone_intersection": True, "axis_bone_engagement_mm": 0.0, "apical_bone_engagement_mm": 0.0},
        {"axis_bone_engagement_mm": 38.0, "apical_bone_engagement_mm": 38.0, "apical_cortex_protrusion_mm": 38.0},
        {"apical_bone_engagement_mm": m_base["axis_bone_engagement_mm"] + 5e-10},
        {"orbital_floor_clearance_mm": 5e-13, "orbital_floor_collision": False},
        {"orbital_floor_clearance_mm": 5e-13, "orbital_floor_collision": True},
        {"neurovascular_clearance_mm": 5e-13, "neurovascular_collision": False},
        {"neurovascular_clearance_mm": 5e-13, "neurovascular_collision": True},
    ]
    orig_val = ZygomaticAnchorageQC.validate
    try:
        for upd in forged_cases:
            md = dict(m_base)
            md.update(upd)
            with pytest.raises(ZygomaticAnchorageError):
                ZygomaticImplantMeasurement(**md)
            qd = dict(object.__getattribute__(qc1, "__dict__"))
            qd["per_implant"] = (_forge_dataclass_instance(ZygomaticImplantMeasurement, md),)
            qd["min_apical_bone_engagement_mm"] = md["apical_bone_engagement_mm"]
            qd["max_apical_cortex_protrusion_mm"] = md["apical_cortex_protrusion_mm"]
            qd["min_orbital_floor_clearance_mm"] = md["orbital_floor_clearance_mm"]
            qd["min_neurovascular_clearance_mm"] = md["neurovascular_clearance_mm"]
            ZygomaticAnchorageQC.validate = lambda self: None  # type: ignore[assignment]
            with pytest.raises(ZygomaticAnchorageStepError):
                zygomatic_anchorage_diagnostics(_forge_dataclass_instance(ZygomaticAnchorageQC, qd))
            ZygomaticAnchorageQC.validate = orig_val  # type: ignore[assignment]

        for bad_clr, bad_col in ((5e-13, False), (5e-13, True)):
            with pytest.raises(ZygomaticAnchorageError):
                ZygomaticPairMeasurement("P1", "P2", bad_clr, bad_col)

        # (b) P2-3 #5 boundary-slacked pairwise forgery rejected in core AND monkeypatched step wrapper
        fkw = dict(object.__getattribute__(qc_pair_fail, "__dict__"))
        fkw.update(
            {
                "pairwise": (ZygomaticPairMeasurement("P1", "P2", 3.0 - 2.5e-9, False),),
                "min_inter_zygomatic_clearance_mm": 3.0 - 2.5e-9,
                "status": "PASS",
                "passed": True,
                "failure_reasons": (),
            }
        )
        with pytest.raises(ZygomaticAnchorageError):
            ZygomaticAnchorageQC(**fkw)
        ZygomaticAnchorageQC.validate = lambda self: None  # type: ignore[assignment]
        with pytest.raises(ZygomaticAnchorageStepError):
            zygomatic_anchorage_diagnostics(_forge_dataclass_instance(ZygomaticAnchorageQC, fkw))
    finally:
        ZygomaticAnchorageQC.validate = orig_val  # type: ignore[assignment]

    # (c) P3-1 exact list/tuple container enforcement for implants
    for bad_seq in (EvilList([i1]), EvilTuple((i1,)), UserList([i1])):
        with pytest.raises(ZygomaticAnchorageError, match="INVALID_SEQUENCE"):
            evaluate_zygomatic_anchorage_qc(bad_seq, bv, bf, thresholds=th_zero)  # type: ignore[arg-type]

    # (d) P3-3 distal bone block hit solely by drill-tip overextension cannot mask exit-cortex protrusion
    b_two_v, b_two_f = _combine_meshes(
        [
            _make_closed_box(-15.0, 15.0, -15.0, 15.0, 10.0, 26.0),
            _make_closed_box(-15.0, 15.0, -15.0, 15.0, 33.0, 40.0),
        ]
    )
    imp_p33 = ZygomaticImplantSpec("ZYG_DISTAL", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 25.0, 4.0, 4.0, 10.0)
    qc_p33 = evaluate_zygomatic_anchorage_qc(
        [imp_p33], b_two_v, b_two_f,
        thresholds=_base_thresholds(max_apical_protrusion_past_cortex_mm=1.5),
    )
    assert qc_p33.status == "FAIL"
    assert qc_p33.max_apical_cortex_protrusion_mm == pytest.approx(9.0, abs=1e-12)
    assert "EXCESSIVE_APICAL_CORTEX_PROTRUSION" in qc_p33.failure_reasons
