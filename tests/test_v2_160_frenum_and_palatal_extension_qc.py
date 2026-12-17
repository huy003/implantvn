"""V2-160 (BSP-M6-14) analytical, adversarial, SE(3), governance, and real-case tests
for surgical guide soft-tissue frenum relief, mental-foramen flange clearance & posterior
palatal vibrating-line extension QC.
"""
from __future__ import annotations

import ast
import collections
from copy import deepcopy
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
from typing import List, Optional, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_LIB_PARENT) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB_PARENT))

import ivn.frenum_palatal_extension_qc as fpe_mod
import ivn.phi_f06_guard as phi_guard_mod
from ivn.frenum_palatal_extension_qc import (
    ALLOWED_ANATOMY_KINDS,
    FRENUM_PALATAL_ALLOWED_FAILURE_REASONS,
    FRENUM_PALATAL_FAILURE_REASONS,
    AnatomicalReliefPolylineSpec,
    FrenumPalatalExtensionQC,
    FrenumPalatalExtensionQCError,
    FrenumPalatalThresholds,
    ReliefClearanceMeasurement,
    VibratingLinePlaneSpec,
    evaluate_frenum_palatal_extension_qc,
)
from ivn.review import Artifact, ReviewError, ReviewGraph

try:
    import ImplantVNLib.logic.frenum_palatal_extension_step as fpe_step_mod
    from ImplantVNLib.logic.frenum_palatal_extension_step import (
        FrenumPalatalExtensionStepError,
        frenum_palatal_extension_diagnostics,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "pydicom":
        raise
    import importlib.util as _ilu

    _step_path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "frenum_palatal_extension_step.py"
    _step_spec = _ilu.spec_from_file_location("frenum_palatal_extension_step_standalone", _step_path)
    assert _step_spec is not None and _step_spec.loader is not None
    fpe_step_mod = _ilu.module_from_spec(_step_spec)
    _step_spec.loader.exec_module(fpe_step_mod)
    FrenumPalatalExtensionStepError = fpe_step_mod.FrenumPalatalExtensionStepError
    frenum_palatal_extension_diagnostics = fpe_step_mod.frenum_palatal_extension_diagnostics


# =============================================================================
# Analytical Mesh, SE(3), & Fixture Helpers
# =============================================================================


def _closed_box_mesh(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed, manifold, outward-oriented rectangular prism in CBCT_LPS (mm)."""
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
            [2, 3, 7], [2, 7, 6],  # back (+y)
            [0, 4, 7], [0, 7, 3],  # left (-x)
            [1, 2, 6], [1, 6, 5],  # right (+x)
        ],
        dtype=np.int64,
    )
    return v, f


def _stl_soup(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Explode an indexed mesh into an unwelded 3*F-vertex STL triangle soup."""
    v_soup = v[f.ravel()].copy()
    f_soup = np.arange(len(v_soup), dtype=np.int64).reshape(-1, 3)
    return v_soup, f_soup


def _outward_tetrahedron(offset: Tuple[float, float, float] = (0.0, 0.0, 0.0), scale: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    ox, oy, oz = offset
    v = np.array(
        [
            [ox, oy, oz],
            [ox + scale, oy, oz],
            [ox, oy + scale, oz],
            [ox, oy, oz + scale],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ],
        dtype=np.int64,
    )
    return v, f


def _random_se3(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic proper rotation R (SO(3), det=+1) and translation t with ||t|| == t_norm."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    rot = q @ np.diag(d)
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] = -rot[:, 0]
    t_dir = rng.standard_normal(3)
    t_dir /= float(np.linalg.norm(t_dir))
    return rot, t_dir * float(t_norm)


def _apply_se3_pts(rot: np.ndarray, trans: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ rot.T + trans[None, :]


def _exact_signed_volume_mm3(v: np.ndarray, f: np.ndarray) -> float:
    """Exact rational signed volume of the binary float64 mesh ``(v, f)``."""
    pts = [(Fraction(float(r[0])), Fraction(float(r[1])), Fraction(float(r[2]))) for r in v]
    p0 = pts[0]
    rel = [(p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]) for p in pts]
    acc = Fraction(0)
    for row in f:
        a = rel[int(row[0])]
        b = rel[int(row[1])]
        c = rel[int(row[2])]
        acc += (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )
    return float(acc / 6)


def _apply_se3_polyline(
    rot: np.ndarray, trans: np.ndarray, spec: AnatomicalReliefPolylineSpec
) -> AnatomicalReliefPolylineSpec:
    arr = np.asarray(spec.points_lps, dtype=np.float64)
    arr_t = _apply_se3_pts(rot, trans, arr)
    pts_t = tuple((float(r[0]), float(r[1]), float(r[2])) for r in arr_t)
    return AnatomicalReliefPolylineSpec(
        relief_id=spec.relief_id,
        anatomy_kind=spec.anatomy_kind,
        points_lps=pts_t,
        required_clearance_mm=spec.required_clearance_mm,
    )


def _apply_se3_plane(
    rot: np.ndarray, trans: np.ndarray, plane: VibratingLinePlaneSpec
) -> VibratingLinePlaneSpec:
    p_t = rot @ np.asarray(plane.plane_point_lps, dtype=np.float64) + trans
    n_t = rot @ np.asarray(plane.anterior_normal_lps, dtype=np.float64)
    return VibratingLinePlaneSpec(
        plane_point_lps=(float(p_t[0]), float(p_t[1]), float(p_t[2])),
        anterior_normal_lps=(float(n_t[0]), float(n_t[1]), float(n_t[2])),
        enforce_posterior_limit=plane.enforce_posterior_limit,
    )


def _base_thresholds(**overrides: float) -> FrenumPalatalThresholds:
    params = dict(
        min_frenum_clearance_margin_mm=0.0,
        min_mental_emergence_clearance_mm=3.0,
        max_posterior_palatal_overextension_mm=0.0,
        min_flange_edge_thickness_mm=1.5,
        max_flange_extension_depth_mm=12.0,
    )
    params.update(overrides)
    return FrenumPalatalThresholds(**params)


def _maxillary_pass_fixture() -> Tuple[
    np.ndarray, np.ndarray, List[AnatomicalReliefPolylineSpec], VibratingLinePlaneSpec, FrenumPalatalThresholds
]:
    """Analytical maxillary guide block x in [-20, 20], y in [-15, 0] (y=-15 anterior, y=0 vibrating line), z in [0, 8]."""
    v, f = _closed_box_mesh(-20.0, 20.0, -15.0, 0.0, 0.0, 8.0)
    relief = [
        AnatomicalReliefPolylineSpec(
            relief_id="LAB-FRN-1",
            anatomy_kind="labial_frenum",
            points_lps=((-2.0, -18.5, 2.0), (2.0, -18.5, 2.0)),  # exact dist = 3.5 mm
            required_clearance_mm=2.0,
        ),
        AnatomicalReliefPolylineSpec(
            relief_id="BUC-FRN-L",
            anatomy_kind="buccal_frenum",
            points_lps=((-24.0, -10.0, 3.0), (-24.0, -5.0, 3.0)),  # exact dist = 4.0 mm
            required_clearance_mm=2.5,
        ),
        AnatomicalReliefPolylineSpec(
            relief_id="HAM-NOTCH-R",
            anatomy_kind="hamular_notch",
            points_lps=((23.0, 0.0, 1.0), (23.0, 0.0, 5.0)),  # exact dist = 3.0 mm
            required_clearance_mm=1.5,
        ),
    ]
    # Anterior direction in CBCT_LPS is -Y: dot(p - plane_point, (0, -1, 0)) >= 0 means y <= 2.0 (anterior to y=2.0).
    vib = VibratingLinePlaneSpec(
        plane_point_lps=(0.0, 2.0, 0.0),
        anterior_normal_lps=(0.0, -1.0, 0.0),
        enforce_posterior_limit=True,
    )
    thr = _base_thresholds()
    return v, f, relief, vib, thr


# =============================================================================
# 1. Analytical Maxillary PASS & All 6 Anatomy Kinds
# =============================================================================


def test_01_analytical_maxillary_guide_clears_frenum_and_vibrating_line_pass() -> None:
    v, f, relief, vib, thr = _maxillary_pass_fixture()
    qc = evaluate_frenum_palatal_extension_qc(
        v,
        f,
        relief_structures=relief,
        vibrating_line=vib,
        flange_edge_thickness_mm=2.2,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
        case_id="FRN-MAX-1",
    )
    assert qc.status == "PASS" and qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.mesh_topology_valid is True
    assert qc.n_guide_vertices == 8 and qc.n_guide_faces == 12
    assert qc.n_relief_structures == 3 and qc.n_frenum_structures == 3 and qc.n_mental_emergence_structures == 0
    # Box 40 x 15 x 8 -> volume = 4800, surface area = 2*(40*15 + 40*8 + 15*8) = 2080
    assert qc.guide_volume_mm3 == pytest.approx(4800.0, abs=1e-12)
    assert qc.guide_surface_area_mm2 == pytest.approx(2080.0, abs=1e-12)
    assert qc.min_frenum_clearance_mm == pytest.approx(3.0, abs=1e-12)
    assert qc.min_frenum_margin_mm == pytest.approx(1.5, abs=1e-12)
    assert qc.min_mental_emergence_clearance_mm is None
    assert qc.min_mental_emergence_margin_mm is None
    assert qc.posterior_palatal_overextension_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.phi_free is True

    # Exercise all 6 anatomy kinds simultaneously with vibrating_line=None (mandibular full-arch pass).
    v_m, f_m = _closed_box_mesh(-10.0, 10.0, -10.0, 10.0, 0.0, 5.0)
    all_kinds_relief = [
        AnatomicalReliefPolylineSpec("K-LAB", "labial_frenum", ((-2.0, -14.0, 2.0), (2.0, -14.0, 2.0)), 2.0),
        AnatomicalReliefPolylineSpec("K-BUC", "buccal_frenum", ((-14.0, -2.0, 2.0), (-14.0, 2.0, 2.0)), 2.0),
        AnatomicalReliefPolylineSpec("K-LNG", "lingual_frenum", ((-2.0, 14.0, 2.0), (2.0, 14.0, 2.0)), 2.0),
        AnatomicalReliefPolylineSpec("K-MYL", "mylohyoid_ridge", ((14.0, -2.0, 1.0), (14.0, 2.0, 1.0)), 2.0),
        AnatomicalReliefPolylineSpec("K-HAM", "hamular_notch", ((14.0, 14.0, 1.0), (14.0, 14.0, 4.0)), 2.0),
        AnatomicalReliefPolylineSpec("K-MNT", "mental_nerve_emergence", ((-15.0, -4.0, 1.0), (-15.0, -2.0, 1.0)), 3.0),
    ]
    assert {s.anatomy_kind for s in all_kinds_relief} == ALLOWED_ANATOMY_KINDS
    qc_m = evaluate_frenum_palatal_extension_qc(
        v_m,
        f_m,
        relief_structures=all_kinds_relief,
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=7.0,
        thresholds=_base_thresholds(),
        case_id="FRN-MAND-ALL6",
    )
    assert qc_m.status == "PASS" and qc_m.passed is True
    assert qc_m.n_frenum_structures == 5 and qc_m.n_mental_emergence_structures == 1
    assert qc_m.min_frenum_clearance_mm == pytest.approx(4.0, abs=1e-12)
    assert qc_m.min_mental_emergence_clearance_mm == pytest.approx(5.0, abs=1e-12)
    assert qc_m.posterior_palatal_overextension_mm is None
    assert qc_m.vibrating_line_enforced is False


# =============================================================================
# 2. Continuous Segment-to-Triangle Distance (Zero Vertex-Only Blind Spots!)
# =============================================================================


def test_02_midsegment_frenum_impingement_far_from_vertices_and_buried_interior_fail() -> None:
    v, f = _closed_box_mesh(0.0, 10.0, 0.0, 10.0, 0.0, 10.0)
    thr = _base_thresholds()

    # (a) Long segment parallel to top face z=10 at z=10.75, y=5, x from -15 to +25:
    # Endpoints are > 15 mm away, nearest box vertex to segment is sqrt(5^2 + 0.75^2) = 5.056 mm away,
    # yet true continuous distance at mid-segment is EXACTLY 0.75 mm (< required 2.0 mm -> FAIL)!
    seg_par = AnatomicalReliefPolylineSpec(
        relief_id="FRN-MID-PAR",
        anatomy_kind="labial_frenum",
        points_lps=((-15.0, 5.0, 10.75), (25.0, 5.0, 10.75)),
        required_clearance_mm=2.0,
    )
    qc_par = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=[seg_par], vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_par.status == "FAIL" and qc_par.failure_reasons == ("FRENUM_IMPINGEMENT_VIOLATION",)
    assert qc_par.min_frenum_clearance_mm == pytest.approx(0.75, abs=1e-12)
    assert qc_par.min_frenum_margin_mm == pytest.approx(-1.25, abs=1e-12)

    # (b) Oblique skew segment from (-10, 5, 12) to (20, 5, 10.5):
    # Closest point is mid-segment to mid-edge x=10, z=10, y=5 with exact analytical distance 30 / sqrt(902.25)!
    expected_skew = 30.0 / math.sqrt(902.25)
    seg_skew = AnatomicalReliefPolylineSpec(
        relief_id="FRN-MID-SKEW",
        anatomy_kind="buccal_frenum",
        points_lps=((-10.0, 5.0, 12.0), (20.0, 5.0, 10.5)),
        required_clearance_mm=1.5,
    )
    qc_skew = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=[seg_skew], vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_skew.status == "FAIL" and qc_skew.failure_reasons == ("FRENUM_IMPINGEMENT_VIOLATION",)
    assert qc_skew.min_frenum_clearance_mm == pytest.approx(expected_skew, abs=1e-12)

    # (c) Segment piercing transversely right through triangle interiors (endpoints 10 mm outside, vertices > 7 mm away).
    seg_pierce = AnatomicalReliefPolylineSpec(
        relief_id="FRN-PIERCE",
        anatomy_kind="lingual_frenum",
        points_lps=((-10.0, 5.0, 5.0), (20.0, 5.0, 5.0)),
        required_clearance_mm=1.5,
    )
    qc_pierce = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=[seg_pierce], vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_pierce.status == "FAIL" and qc_pierce.failure_reasons == ("FRENUM_IMPINGEMENT_VIOLATION",)
    assert qc_pierce.min_frenum_clearance_mm == pytest.approx(0.0, abs=1e-14)

    # (d) Polyline completely buried strictly INSIDE the closed solid guide (4 mm from every face, 0 face hits!):
    # Van Oosterom generalized winding number catches buried interior -> exact 0.0 mm FAIL!
    seg_buried = AnatomicalReliefPolylineSpec(
        relief_id="FRN-BURIED",
        anatomy_kind="mylohyoid_ridge",
        points_lps=((4.0, 5.0, 5.0), (6.0, 5.0, 5.0)),
        required_clearance_mm=2.0,
    )
    qc_buried = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=[seg_buried], vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_buried.status == "FAIL" and qc_buried.failure_reasons == ("FRENUM_IMPINGEMENT_VIOLATION",)
    assert qc_buried.min_frenum_clearance_mm == pytest.approx(0.0, abs=1e-14)

    # (e) Coplanar overlapping segment lying right on top face z=10, and zero-length point polyline at z=11.25.
    seg_cop = AnatomicalReliefPolylineSpec(
        relief_id="FRN-COP",
        anatomy_kind="hamular_notch",
        points_lps=((-5.0, 5.0, 10.0), (15.0, 5.0, 10.0)),
        required_clearance_mm=1.0,
    )
    qc_cop = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=[seg_cop], vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_cop.min_frenum_clearance_mm == pytest.approx(0.0, abs=1e-14) and qc_cop.status == "FAIL"

    seg_zero = AnatomicalReliefPolylineSpec(
        relief_id="FRN-ZERO-SEG",
        anatomy_kind="labial_frenum",
        points_lps=((5.0, 5.0, 11.25), (5.0, 5.0, 11.25)),
        required_clearance_mm=1.0,
    )
    qc_zero = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=[seg_zero], vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_zero.min_frenum_clearance_mm == pytest.approx(1.25, abs=1e-12) and qc_zero.status == "PASS"

    # Check the original-coordinate replay independently of its precision trigger.
    for spec, expected in (
        (seg_par, 0.75), (seg_skew, expected_skew), (seg_pierce, 0.0),
        (seg_buried, 0.0), (seg_cop, 0.0), (seg_zero, 1.25),
    ):
        measured = fpe_mod._original_polyline_clearance(np.asarray(spec.points_lps), v[f], 1e-12)
        assert measured == pytest.approx(expected, abs=1e-14)

    # (f) Independent SciPy numerical optimization cross-check across 30 randomized 3D skew,
    # obtuse, skinny, and near-parallel (1e-7 rad) triangle-segment pairs!
    from scipy.optimize import minimize

    rng = np.random.default_rng(16002)
    for trial in range(30):
        # Build an arbitrary non-degenerate 3D triangle + arbitrary segment (including near-parallel on mod 5).
        tri_pts = rng.uniform(-5.0, 5.0, size=(3, 3))
        while float(np.linalg.norm(np.cross(tri_pts[1] - tri_pts[0], tri_pts[2] - tri_pts[0]))) < 0.2:
            tri_pts = rng.uniform(-5.0, 5.0, size=(3, 3))
        if trial % 5 == 0:
            edge_dir = tri_pts[1] - tri_pts[0]
            edge_dir = edge_dir / float(np.linalg.norm(edge_dir))
            perp = np.cross(edge_dir, np.array([0.0, 0.0, 1.0]) if abs(edge_dir[2]) < 0.9 else np.array([1.0, 0.0, 0.0]))
            perp = perp / float(np.linalg.norm(perp))
            p0 = tri_pts[0] + 1.2 * perp - 0.5 * edge_dir
            p1 = p0 + 4.0 * (edge_dir + 1e-7 * perp)
        else:
            p0 = rng.uniform(-8.0, 8.0, size=3)
            p1 = rng.uniform(-8.0, 8.0, size=3)

        # Evaluate our exact continuous distance components (excluding intersection -> direct convex QP min).
        tri_batch = tri_pts[None, :, :]
        d_sq = min(
            float(fpe_mod._point_to_triangles_dist_sq(p0, tri_batch)[0]),
            float(fpe_mod._point_to_triangles_dist_sq(p1, tri_batch)[0]),
            float(fpe_mod._segment_to_segments_dist_sq(p0, p1, tri_pts[0:1], tri_pts[1:2])[0]),
            float(fpe_mod._segment_to_segments_dist_sq(p0, p1, tri_pts[1:2], tri_pts[2:3])[0]),
            float(fpe_mod._segment_to_segments_dist_sq(p0, p1, tri_pts[2:3], tri_pts[0:1])[0]),
        )
        # Check transverse segment-triangle hit via TriangleBVH.
        seg_d = p1 - p0
        if float(np.dot(seg_d, seg_d)) > 0.0:
            bvh_one = fpe_mod.TriangleBVH(tri_pts, np.array([[0, 1, 2]], dtype=np.int64))
            hits_one, _ = bvh_one.intersections(p0, seg_d, mode="segment")
            if len(hits_one) > 0:
                d_sq = 0.0
        exact_dist = math.sqrt(max(0.0, d_sq))

        # Independent multi-start convex optimization over (t in [0,1], u>=0, v>=0, u+v<=1).
        def _obj(x: np.ndarray) -> float:
            pt_s = p0 + x[0] * (p1 - p0)
            pt_t = tri_pts[0] + x[1] * (tri_pts[1] - tri_pts[0]) + x[2] * (tri_pts[2] - tri_pts[0])
            diff = pt_s - pt_t
            return float(np.dot(diff, diff))

        best_opt = math.inf
        for start in ([0.5, 0.25, 0.25], [0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [0.5, 0.0, 0.5]):
            res = minimize(
                _obj,
                np.array(start, dtype=np.float64),
                method="SLSQP",
                bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
                constraints=[{"type": "ineq", "fun": lambda x: 1.0 - x[1] - x[2]}],
                options={"ftol": 1e-14, "maxiter": 200},
            )
            if res.fun < best_opt:
                best_opt = float(res.fun)
        opt_dist = math.sqrt(max(0.0, best_opt))
        assert exact_dist == pytest.approx(opt_dist, abs=1e-5)
        assert exact_dist <= opt_dist + 1e-7


# =============================================================================
# 3. Mental-Foramen Emergence Impingement, Posterior Vibrating Line, & Flange Edge/Depth
# =============================================================================


def test_03_mental_emergence_vibrating_line_flange_edge_and_depth_violations() -> None:
    v, f, relief_safe, _vib, thr = _maxillary_pass_fixture()

    # (a) Mental emergence impingement ONLY (labial/buccal frenum safe -> only MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION).
    mental_bad = AnatomicalReliefPolylineSpec(
        relief_id="MNT-FOR-L",
        anatomy_kind="mental_nerve_emergence",
        points_lps=((-21.5, -10.0, 2.0), (-21.5, -6.0, 2.0)),  # exact dist = 1.5 mm < 3.0 mm
        required_clearance_mm=2.0,
    )
    qc_mnt = evaluate_frenum_palatal_extension_qc(
        v,
        f,
        relief_structures=relief_safe + [mental_bad],
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
    )
    assert qc_mnt.status == "FAIL" and qc_mnt.passed is False
    assert qc_mnt.failure_reasons == ("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",)
    assert qc_mnt.min_mental_emergence_clearance_mm == pytest.approx(1.5, abs=1e-12)
    assert qc_mnt.min_frenum_clearance_mm == pytest.approx(3.0, abs=1e-12)

    # (b) Mental emergence violates per-structure required_clearance_mm (4.0) even if >= threshold (3.0),
    # and bilateral mental emergence (left safe 5.0 mm, right impinged 3.5 mm < req 4.0 mm) fails cleanly.
    mental_left_safe = AnatomicalReliefPolylineSpec(
        relief_id="MNT-FOR-L-SAFE",
        anatomy_kind="mental_nerve_emergence",
        points_lps=((-25.0, -10.0, 2.0), (-25.0, -6.0, 2.0)),  # exact dist = 5.0 mm
        required_clearance_mm=3.0,
    )
    mental_req_bad = AnatomicalReliefPolylineSpec(
        relief_id="MNT-FOR-R",
        anatomy_kind="mental_nerve_emergence",
        points_lps=((23.5, -10.0, 2.0), (23.5, -6.0, 2.0)),  # exact dist = 3.5 mm (< req 4.0)
        required_clearance_mm=4.0,
    )
    qc_mnt_req = evaluate_frenum_palatal_extension_qc(
        v,
        f,
        relief_structures=[mental_left_safe, mental_req_bad],
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
    )
    assert qc_mnt_req.status == "FAIL"
    assert qc_mnt_req.failure_reasons == ("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",)
    assert qc_mnt_req.min_mental_emergence_clearance_mm == pytest.approx(3.5, abs=1e-12)
    assert qc_mnt_req.min_mental_emergence_margin_mm == pytest.approx(-0.5, abs=1e-12)

    # Positive extra frenum safety margin buffer (min_frenum_clearance_margin_mm = 2.0 > 1.5 -> FAIL).
    qc_buf_fail = evaluate_frenum_palatal_extension_qc(
        v,
        f,
        relief_structures=relief_safe,
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=_base_thresholds(min_frenum_clearance_margin_mm=2.0),
    )
    assert qc_buf_fail.status == "FAIL" and qc_buf_fail.failure_reasons == ("FRENUM_IMPINGEMENT_VIOLATION",)

    # (c) Flange extending 3.0 mm posterior past vibrating line (box reaches y=0, plane at y=-3, anterior=-Y).
    vib_over = VibratingLinePlaneSpec(
        plane_point_lps=(0.0, -3.0, 0.0),
        anterior_normal_lps=(0.0, -1.0, 0.0),
        enforce_posterior_limit=True,
    )
    qc_over = evaluate_frenum_palatal_extension_qc(
        v,
        f,
        relief_structures=relief_safe,
        vibrating_line=vib_over,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
    )
    assert qc_over.status == "FAIL"
    assert qc_over.failure_reasons == ("POSTERIOR_VIBRATING_LINE_OVEREXTENSION",)
    assert qc_over.posterior_palatal_overextension_mm == pytest.approx(3.0, abs=1e-12)

    # With enforce_posterior_limit=False -> still reports 3.0 mm over-extension, but does NOT fail!
    vib_unenforced = VibratingLinePlaneSpec(
        plane_point_lps=(0.0, -3.0, 0.0),
        anterior_normal_lps=(0.0, -1.0, 0.0),
        enforce_posterior_limit=False,
    )
    qc_un = evaluate_frenum_palatal_extension_qc(
        v,
        f,
        relief_structures=relief_safe,
        vibrating_line=vib_unenforced,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
    )
    assert qc_un.status == "PASS" and qc_un.failure_reasons == ()
    assert qc_un.posterior_palatal_overextension_mm == pytest.approx(3.0, abs=1e-12)

    # (d) Thin knife-edge flange (0.4 mm and 0.0 mm) & over-deep vestibule flange (15.5 mm).
    qc_thin = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=relief_safe, vibrating_line=None, flange_edge_thickness_mm=0.4, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_thin.status == "FAIL" and qc_thin.failure_reasons == ("FLANGE_EDGE_TOO_THIN",)

    qc_knife0 = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=relief_safe, vibrating_line=None, flange_edge_thickness_mm=0.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_knife0.status == "FAIL" and qc_knife0.failure_reasons == ("FLANGE_EDGE_TOO_THIN",)

    qc_deep = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=relief_safe, vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=15.5, thresholds=thr
    )
    assert qc_deep.status == "FAIL" and qc_deep.failure_reasons == ("FLANGE_DEPTH_EXCEEDED",)

    # (e) All 5 non-topology violations simultaneously -> exact canonical failure reason order!
    frenum_bad = AnatomicalReliefPolylineSpec("FRN-BAD", "labial_frenum", ((-1.0, -15.5, 2.0), (1.0, -15.5, 2.0)), 2.0)
    qc_all5 = evaluate_frenum_palatal_extension_qc(
        v,
        f,
        relief_structures=[frenum_bad, mental_bad],
        vibrating_line=vib_over,
        flange_edge_thickness_mm=0.5,
        flange_extension_depth_mm=16.0,
        thresholds=thr,
    )
    assert qc_all5.status == "FAIL"
    assert qc_all5.failure_reasons == (
        "FRENUM_IMPINGEMENT_VIOLATION",
        "MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",
        "POSTERIOR_VIBRATING_LINE_OVEREXTENSION",
        "FLANGE_EDGE_TOO_THIN",
        "FLANGE_DEPTH_EXCEEDED",
    )


# =============================================================================
# 4. Mesh Topology: Unwelded STL-Soup Valid PASS vs Inverted/Open/Self-Int FAIL
# =============================================================================


def test_04_unwelded_stl_soup_pass_vs_inverted_open_nonmanifold_pinch_selfint_fail() -> None:
    v, f, relief, vib, thr = _maxillary_pass_fixture()

    # (a) Valid unwelded 36-vertex STL soup PASS and matches indexed mesh!
    v_soup, f_soup = _stl_soup(v, f)
    assert len(v_soup) == 36 and len(f_soup) == 12
    qc_idx = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    qc_soup = evaluate_frenum_palatal_extension_qc(
        v_soup, f_soup, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_soup.status == "PASS" and qc_soup.mesh_topology_valid is True
    assert qc_soup.n_guide_vertices == 8 and qc_soup.n_guide_faces == 12
    assert qc_soup.min_frenum_clearance_mm == pytest.approx(qc_idx.min_frenum_clearance_mm, abs=1e-14)  # type: ignore[arg-type]
    assert qc_soup.guide_volume_mm3 == pytest.approx(qc_idx.guide_volume_mm3, abs=1e-12)  # type: ignore[arg-type]

    # (b) Stray unreferenced vertex far posterior (-Y / +Y) MUST NOT corrupt vibrating-line over-extension!
    v_stray = np.vstack([v, np.array([[0.0, 500.0, 0.0]], dtype=np.float64)])
    qc_stray = evaluate_frenum_palatal_extension_qc(
        v_stray, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_stray.status == "PASS" and qc_stray.posterior_palatal_overextension_mm == pytest.approx(0.0, abs=1e-14)

    # (c) Inverted winding (indexed AND unwelded 36-vertex STL soup) -> MESH_TOPOLOGY_INVALID!
    f_inv = f[:, [0, 2, 1]]
    v_soup_inv, f_soup_inv = _stl_soup(v, f_inv)
    for vi, fi in ((v, f_inv), (v_soup_inv, f_soup_inv)):
        qc_inv = evaluate_frenum_palatal_extension_qc(
            vi, fi, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
        )
        assert qc_inv.mesh_topology_valid is False
        assert qc_inv.status == "FAIL" and qc_inv.passed is False
        assert qc_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
        assert qc_inv.min_frenum_clearance_mm is None
        assert qc_inv.posterior_palatal_overextension_mm is None
        assert qc_inv.per_structure == ()

    # (d) Open mesh (1 face removed from box -> 3 boundary edges) -> MESH_TOPOLOGY_INVALID!
    qc_open = evaluate_frenum_palatal_extension_qc(
        v, f[:-1], relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_open.mesh_topology_valid is False and qc_open.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (e) Non-manifold edge (extra fin face attached to box edge) -> MESH_TOPOLOGY_INVALID!
    v_nm = np.vstack([v, np.array([[0.0, 0.0, 15.0]], dtype=np.float64)])
    f_nm = np.vstack([f, np.array([[4, 5, 8]], dtype=np.int64)])
    qc_nm = evaluate_frenum_palatal_extension_qc(
        v_nm, f_nm, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_nm.mesh_topology_valid is False and qc_nm.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (f) Pinch vertex (two outward tetrahedra sharing only the origin vertex) -> MESH_TOPOLOGY_INVALID!
    vt1, ft1 = _outward_tetrahedron((0.0, 0.0, 0.0), scale=2.0)
    vt2 = np.array([[0.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -2.0]], dtype=np.float64)
    ft2 = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]], dtype=np.int64)
    v_pinch = np.vstack([vt1, vt2[1:]])
    f_pinch = np.vstack([ft1, np.where(ft2 == 0, 0, ft2 + 3)])
    qc_pinch = evaluate_frenum_palatal_extension_qc(
        v_pinch, f_pinch, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_pinch.mesh_topology_valid is False and qc_pinch.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (g) Self-intersecting closed mesh: (1) two overlapping outward boxes, (2) single pinched-through box!
    vb1, fb1 = _closed_box_mesh(0.0, 4.0, 0.0, 4.0, 0.0, 4.0)
    vb2, fb2 = _closed_box_mesh(2.0, 6.0, 2.0, 6.0, 2.0, 6.0)
    v_si1 = np.vstack([vb1, vb2])
    f_si1 = np.vstack([fb1, fb2 + len(vb1)])
    qc_si1 = evaluate_frenum_palatal_extension_qc(
        v_si1, f_si1, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_si1.mesh_topology_valid is False and qc_si1.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # Push top corner vertex (4,4,4) past bottom face to (2,2,-3) -> closed manifold positive volume yet self-intersecting!
    v_si2 = vb1.copy()
    v_si2[6] = np.array([2.0, 2.0, -3.0], dtype=np.float64)
    qc_si2 = evaluate_frenum_palatal_extension_qc(
        v_si2, fb1, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_si2.mesh_topology_valid is False and qc_si2.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (h) Degenerate face (duplicate index in face & zero-area collinear vertices).
    f_dup = f.copy()
    f_dup[0] = np.array([0, 0, 1], dtype=np.int64)
    qc_dup = evaluate_frenum_palatal_extension_qc(
        v, f_dup, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_dup.mesh_topology_valid is False and qc_dup.failure_reasons == ("MESH_TOPOLOGY_INVALID",)


# =============================================================================
# 5. 16x SE(3) 1000 mm Invariance, Scale-Aware ULP Boundary, & Permutation Invariance
# =============================================================================


def test_05_16x_se3_1000mm_invariance_ulp_boundary_and_permutation_invariance() -> None:
    v_base, f_base = _closed_box_mesh(-12.0, 12.0, -10.0, 0.0, 0.0, 6.0)
    relief_base = [
        AnatomicalReliefPolylineSpec("FRN-A", "labial_frenum", ((-3.0, -12.0, 2.0), (3.0, -12.0, 2.0)), 2.0),  # dist = 2.0, margin = 0.0 EXACT!
        AnatomicalReliefPolylineSpec("FRN-B", "buccal_frenum", ((-15.0, -8.0, 3.0), (-15.0, -2.0, 3.0)), 2.5),  # dist = 3.0, margin = 0.5
        AnatomicalReliefPolylineSpec("MNT-L", "mental_nerve_emergence", ((15.0, -6.0, 2.0), (15.0, -3.0, 2.0)), 3.0),  # dist = 3.0 EXACT!
    ]
    # Vibrating line at y = -1.5 -> over-extension = 1.5 mm EXACT!
    vib_base = VibratingLinePlaneSpec(
        plane_point_lps=(0.0, -1.5, 0.0),
        anterior_normal_lps=(0.0, -1.0, 0.0),
        enforce_posterior_limit=True,
    )
    # Exact-boundary thresholds (every single check sits right on the boundary!)
    thr_exact = FrenumPalatalThresholds(
        min_frenum_clearance_margin_mm=0.0,
        min_mental_emergence_clearance_mm=3.0,
        max_posterior_palatal_overextension_mm=1.5,
        min_flange_edge_thickness_mm=1.5,
        max_flange_extension_depth_mm=10.0,
    )
    qc0 = evaluate_frenum_palatal_extension_qc(
        v_base,
        f_base,
        relief_structures=relief_base,
        vibrating_line=vib_base,
        flange_edge_thickness_mm=1.5,
        flange_extension_depth_mm=10.0,
        thresholds=thr_exact,
        case_id="SE3-BOUNDARY",
    )
    assert qc0.status == "PASS" and qc0.passed is True and qc0.failure_reasons == ()
    assert qc0.min_frenum_clearance_mm == pytest.approx(2.0, abs=1e-13)
    assert qc0.min_frenum_margin_mm == pytest.approx(0.0, abs=1e-13)
    assert qc0.min_mental_emergence_clearance_mm == pytest.approx(3.0, abs=1e-13)
    assert qc0.posterior_palatal_overextension_mm == pytest.approx(1.5, abs=1e-13)

    # 16x SE(3) 1000 mm rigid transforms (including unwelded STL soup on alternating poses!)
    for trial in range(16):
        rot, trans = _random_se3(16000 + trial, t_norm=1000.0)
        v_t_idx = _apply_se3_pts(rot, trans, v_base)
        vol_oracle = _exact_signed_volume_mm3(v_t_idx, f_base)
        v_t = v_t_idx
        f_t = f_base
        if trial % 2 == 1:
            v_t, f_t = _stl_soup(v_t, f_t)
        rel_t = [_apply_se3_polyline(rot, trans, s) for s in relief_base]
        vib_t = _apply_se3_plane(rot, trans, vib_base)
        qc_t = evaluate_frenum_palatal_extension_qc(
            v_t,
            f_t,
            relief_structures=rel_t,
            vibrating_line=vib_t,
            flange_edge_thickness_mm=1.5,
            flange_extension_depth_mm=10.0,
            thresholds=thr_exact,
            case_id="SE3-BOUNDARY",
        )
        assert qc_t.status == "PASS" and qc_t.passed is True and qc_t.failure_reasons == ()
        assert abs(qc_t.min_frenum_clearance_mm - qc0.min_frenum_clearance_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_t.min_frenum_margin_mm - qc0.min_frenum_margin_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_t.min_mental_emergence_clearance_mm - qc0.min_mental_emergence_clearance_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_t.posterior_palatal_overextension_mm - qc0.posterior_palatal_overextension_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_t.guide_surface_area_mm2 - qc0.guide_surface_area_mm2) < 1e-11  # type: ignore[operator]
        # Compare volume against exact signed volume of the transformed float64 input vertices
        # (separating float64 vertex-transform ULP roundoff at ||t||=1000 from solver error).
        assert abs(qc_t.guide_volume_mm3 - vol_oracle) < 1e-11  # type: ignore[operator]
        assert abs(vol_oracle - qc0.guide_volume_mm3) < 1e-10  # type: ignore[operator]
        assert frenum_palatal_extension_diagnostics([qc_t])["status"] == "PASS"

    # Genuine 1e-4 mm violations beyond exact boundary MUST FAIL!
    thr_fail_frn = FrenumPalatalThresholds(1e-4, 3.0, 1.5, 1.5, 10.0)
    assert evaluate_frenum_palatal_extension_qc(
        v_base, f_base, relief_structures=relief_base, vibrating_line=vib_base, flange_edge_thickness_mm=1.5, flange_extension_depth_mm=10.0, thresholds=thr_fail_frn
    ).failure_reasons == ("FRENUM_IMPINGEMENT_VIOLATION",)

    thr_fail_mnt = FrenumPalatalThresholds(0.0, 3.0 + 1e-4, 1.5, 1.5, 10.0)
    assert evaluate_frenum_palatal_extension_qc(
        v_base, f_base, relief_structures=relief_base, vibrating_line=vib_base, flange_edge_thickness_mm=1.5, flange_extension_depth_mm=10.0, thresholds=thr_fail_mnt
    ).failure_reasons == ("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",)

    thr_fail_vib = FrenumPalatalThresholds(0.0, 3.0, 1.5 - 1e-4, 1.5, 10.0)
    assert evaluate_frenum_palatal_extension_qc(
        v_base, f_base, relief_structures=relief_base, vibrating_line=vib_base, flange_edge_thickness_mm=1.5, flange_extension_depth_mm=10.0, thresholds=thr_fail_vib
    ).failure_reasons == ("POSTERIOR_VIBRATING_LINE_OVEREXTENSION",)

    # Permutation invariance: permute relief_structures, reverse polylines, shuffle vertices/faces & cyclic face rotation.
    rng = np.random.default_rng(16099)
    v_perm_idx = rng.permutation(len(v_base))
    inv_perm = np.empty_like(v_perm_idx)
    inv_perm[v_perm_idx] = np.arange(len(v_base))
    v_perm = v_base[v_perm_idx]
    f_perm = inv_perm[f_base[rng.permutation(len(f_base))]]
    f_perm = np.roll(f_perm, 1, axis=1)  # cyclic (a, b, c) -> (c, a, b) preserves outward orientation
    rel_rev = [
        AnatomicalReliefPolylineSpec(s.relief_id, s.anatomy_kind, tuple(reversed(s.points_lps)), s.required_clearance_mm)
        for s in reversed(relief_base)
    ]
    qc_perm = evaluate_frenum_palatal_extension_qc(
        v_perm,
        f_perm,
        relief_structures=rel_rev,
        vibrating_line=vib_base,
        flange_edge_thickness_mm=1.5,
        flange_extension_depth_mm=10.0,
        thresholds=thr_exact,
        case_id="SE3-BOUNDARY",
    )
    assert qc_perm == qc0


# =============================================================================
# 6. 1e200 / 1e-320 Scaled-Norm Safety
# =============================================================================


def test_06_vibrating_line_normal_1e200_and_1e320_scaled_norm_safety() -> None:
    v, f = _closed_box_mesh(-10.0, 10.0, -10.0, 0.0, 0.0, 5.0)
    thr = _base_thresholds(max_posterior_palatal_overextension_mm=0.0)

    # Oblique direction (3, -4, 0) -> unit (0.6, -0.8, 0.0)
    # Plane at (0, -2, 0): dot((0, -2, 0) - (x, y, z), (0.6, -0.8, 0)) = -0.6*x + 0.8*(y + 2)
    # Max over x in [-10, 10], y in [-10, 0] is at x=-10, y=0 -> 6.0 + 1.6 = 7.6 mm!
    for scale in (1.0, 1e200, 1e-200, 1e-320):
        vib = VibratingLinePlaneSpec(
            plane_point_lps=(0.0, -2.0, 0.0),
            anterior_normal_lps=(3.0 * scale, -4.0 * scale, 0.0),
            enforce_posterior_limit=True,
        )
        u = vib.unit_anterior_normal_lps()
        assert u[0] == pytest.approx(0.6, abs=1e-13)
        assert u[1] == pytest.approx(-0.8, abs=1e-13)
        assert u[2] == pytest.approx(0.0, abs=1e-15)

        qc = evaluate_frenum_palatal_extension_qc(
            v,
            f,
            relief_structures=(),
            vibrating_line=vib,
            flange_edge_thickness_mm=2.0,
            flange_extension_depth_mm=8.0,
            thresholds=thr,
            case_id="VIB-SCALE",
        )
        assert qc.status == "FAIL" and qc.failure_reasons == ("POSTERIOR_VIBRATING_LINE_OVEREXTENSION",)
        assert qc.posterior_palatal_overextension_mm == pytest.approx(7.6, abs=1e-11)
        diag = frenum_palatal_extension_diagnostics([qc])
        json.dumps(diag, allow_nan=False)

    # Zero, NaN, Inf, and 10**400 normals fail closed with domain error (NEVER raw OverflowError/ZeroDivisionError).
    for bad_n in ((0.0, 0.0, 0.0), (float("nan"), 1.0, 0.0), (float("inf"), 0.0, 0.0), (10**400, 0.0, 0.0)):
        with pytest.raises(FrenumPalatalExtensionQCError):
            VibratingLinePlaneSpec((0.0, 0.0, 0.0), bad_n)  # type: ignore[arg-type]


# =============================================================================
# 7. Zero Hardcoded Defaults, Strict Types, & NFC/NFD/NFKC Duplicate ID Rejection
# =============================================================================


def test_07_zero_hardcoded_defaults_input_coercion_and_unicode_dup_id_rejection() -> None:
    with pytest.raises(TypeError):
        FrenumPalatalThresholds()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        AnatomicalReliefPolylineSpec("R1", "labial_frenum", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        VibratingLinePlaneSpec((0.0, 0.0, 0.0))  # type: ignore[call-arg]

    class _EvilFloat(float):
        pass

    class _EvilInt(int):
        pass

    class _EvilList(list):
        pass

    # Invalid domains, bools, NaN/Inf, subclasses, uint64 overflow, float faces.
    with pytest.raises(FrenumPalatalExtensionQCError):
        AnatomicalReliefPolylineSpec("R1", "unknown_anatomy", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), 1.0)
    with pytest.raises(FrenumPalatalExtensionQCError):
        AnatomicalReliefPolylineSpec("R1", "labial_frenum", ((0.0, 0.0, 0.0),), 1.0)
    with pytest.raises(FrenumPalatalExtensionQCError):
        AnatomicalReliefPolylineSpec("R1", "labial_frenum", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), 0.0)
    with pytest.raises(FrenumPalatalExtensionQCError):
        AnatomicalReliefPolylineSpec("R1", "labial_frenum", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), _EvilFloat(1.0))
    with pytest.raises(FrenumPalatalExtensionQCError):
        AnatomicalReliefPolylineSpec("R1", "labial_frenum", ((0.0, 0.0, 0.0), (1e200, 0.0, 0.0)), 1.0)
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalThresholds(0.0, 3.0, 0.0, 0.0, 10.0)  # min_flange_edge_thickness_mm == 0 forbidden
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalThresholds(True, 3.0, 0.0, 1.5, 10.0)  # type: ignore[arg-type]
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalThresholds(0.0, 3.0, 0.0, 1.5, float("nan"))
    with pytest.raises(FrenumPalatalExtensionQCError):
        VibratingLinePlaneSpec((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), enforce_posterior_limit=1)  # type: ignore[arg-type]

    v, f, relief, vib, thr = _maxillary_pass_fixture()
    with pytest.raises(FrenumPalatalExtensionQCError):
        evaluate_frenum_palatal_extension_qc(
            v, np.array([[0, 1, (1 << 63) + 1]], dtype=np.uint64), relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
        )
    with pytest.raises(FrenumPalatalExtensionQCError):
        evaluate_frenum_palatal_extension_qc(
            v, np.array([[0.0, 1.0, 2.0]], dtype=np.float64), relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
        )
    with pytest.raises(FrenumPalatalExtensionQCError):
        evaluate_frenum_palatal_extension_qc(
            v, f, relief_structures=_EvilList(relief), vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
        )
    with pytest.raises(FrenumPalatalExtensionQCError):
        evaluate_frenum_palatal_extension_qc(
            v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=_EvilInt(2), flange_extension_depth_mm=8.0, thresholds=thr
        )
    with pytest.raises(FrenumPalatalExtensionQCError):
        evaluate_frenum_palatal_extension_qc(
            v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=-0.1, flange_extension_depth_mm=8.0, thresholds=thr
        )

    # Non-ASCII decimal digits fail the identifier guard before duplicate checks.
    forbidden = "FRN\uff11"
    with pytest.raises(FrenumPalatalExtensionQCError) as exc:
        AnatomicalReliefPolylineSpec(forbidden, "labial_frenum", ((0., 0., 0.), (1., 0., 0.)), 1.0)
    assert str(exc.value) == "relief_id: FORBIDDEN_UNICODE_CATEGORY"
    with pytest.raises(FrenumPalatalExtensionQCError) as exc:
        evaluate_frenum_palatal_extension_qc(
            v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0,
            flange_extension_depth_mm=8.0, thresholds=thr, case_id=forbidden,
        )
    assert str(exc.value) == "case_id: FORBIDDEN_UNICODE_CATEGORY"

    # NFC / NFD / NFKC duplicate relief_id rejection in core evaluator!
    dup_pairs = [
        ("FRN-1", "FRN-1"),
        ("H\u00e0m_1", "Ha\u0300m_1"),      # NFC vs NFD Vietnamese
        ("ＦＲＮ1", "FRN1"),                 # NFKC fullwidth letters
        ("FRN¹", "FRN1"),                    # NFKC superscript
        ("FRN\u00a01", "FRN 1"),            # NFKC non-breaking space
        ("\ufb01_frn", "fi_frn"),           # NFKC ligature
    ]
    for id_a, id_b in dup_pairs:
        s_a = AnatomicalReliefPolylineSpec(id_a, "labial_frenum", ((-2.0, -18.0, 2.0), (2.0, -18.0, 2.0)), 1.0)
        s_b = AnatomicalReliefPolylineSpec(id_b, "buccal_frenum", ((-24.0, -8.0, 2.0), (-24.0, -4.0, 2.0)), 1.0)
        with pytest.raises(FrenumPalatalExtensionQCError, match="DUPLICATE_RELIEF_ID"):
            evaluate_frenum_palatal_extension_qc(
                v, f, relief_structures=[s_a, s_b], vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
            )

    # NFC / NFD / NFKC duplicate case_id rejection in chairside diagnostics wrapper!
    for id_a, id_b in dup_pairs:
        qc_a = evaluate_frenum_palatal_extension_qc(
            v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr, case_id=id_a
        )
        qc_b = evaluate_frenum_palatal_extension_qc(
            v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr, case_id=id_b
        )
        with pytest.raises(FrenumPalatalExtensionStepError, match="DUPLICATE_CASE_ID"):
            frenum_palatal_extension_diagnostics([qc_a, qc_b])


# =============================================================================
# 8. Forged PASS, EvilStr, @property Shadowing, Isoperimetric Forge, & Monkeypatches
# =============================================================================


def test_08_forged_pass_evilstr_property_isoperimetric_and_monkeypatch_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v, f, relief, vib, thr = _maxillary_pass_fixture()
    qc_pass = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    qc_fail = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=0.5, flange_extension_depth_mm=8.0, thresholds=thr
    )

    class _EvilStr(str):
        pass

    # (a) Forged PASS on failing QC & forged governance flags.
    forged_pass = deepcopy(qc_fail)
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "passed", True)
    object.__setattr__(forged_pass, "failure_reasons", ())
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalExtensionQC.validate(forged_pass)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([forged_pass])

    for gov_field, bad_val in (
        ("evidence_tier", "CLINICAL"),
        ("review_mode", "approved"),
        ("requires_doctor_confirmation", False),
        ("phi_free", False),
        ("guide_volume_mm3", 1e8),  # violates 3D isoperimetric bound 36*pi*V^2 <= A^3!
        ("vibrating_line_normal_unit_lps", (1e200, 0.0, 0.0)),
    ):
        forged_g = deepcopy(qc_pass)
        object.__setattr__(forged_g, gov_field, bad_val)
        with pytest.raises(FrenumPalatalExtensionQCError):
            FrenumPalatalExtensionQC.validate(forged_g)
        with pytest.raises(FrenumPalatalExtensionStepError):
            frenum_palatal_extension_diagnostics([forged_g])

    # Forged per_structure margin, impinged flip, and NFC/NFD dup relief_id inside QC struct.
    forged_m_imp = deepcopy(qc_pass)
    bad_m0 = deepcopy(qc_pass.per_structure[0])
    object.__setattr__(bad_m0, "impinged", True)
    object.__setattr__(forged_m_imp, "per_structure", (bad_m0,) + qc_pass.per_structure[1:])
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalExtensionQC.validate(forged_m_imp)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([forged_m_imp])

    forged_m_dup = deepcopy(qc_pass)
    dup_a = ReliefClearanceMeasurement("H\u00e0m_1", "labial_frenum", 2.0, 4.0, 2.0, False)
    dup_b = ReliefClearanceMeasurement("Ha\u0300m_1", "buccal_frenum", 2.0, 4.0, 2.0, False)
    object.__setattr__(forged_m_dup, "per_structure", (dup_a, dup_b))
    object.__setattr__(forged_m_dup, "n_relief_structures", 2)
    object.__setattr__(forged_m_dup, "n_frenum_structures", 2)
    object.__setattr__(forged_m_dup, "min_frenum_clearance_mm", 4.0)
    object.__setattr__(forged_m_dup, "min_frenum_margin_mm", 2.0)
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalExtensionQC.validate(forged_m_dup)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([forged_m_dup])

    # (b) EvilStr value and EvilStr __dict__ key spoofing.
    forged_evil_val = deepcopy(qc_pass)
    object.__setattr__(forged_evil_val, "case_id", _EvilStr("FRN-MAX-1"))
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalExtensionQC.validate(forged_evil_val)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([forged_evil_val])

    forged_evil_key = deepcopy(qc_pass)
    raw_d = object.__getattribute__(forged_evil_key, "__dict__")
    val_cid = raw_d.pop("case_id")
    raw_d[_EvilStr("case_id")] = val_cid
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalExtensionQC.validate(forged_evil_key)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([forged_evil_key])

    # (c) Subclass with @property shadowing on QC & Thresholds.
    class _ShadowQC(FrenumPalatalExtensionQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sh_qc = object.__new__(_ShadowQC)
    object.__getattribute__(sh_qc, "__dict__").update(object.__getattribute__(qc_pass, "__dict__"))
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalExtensionQC.validate(sh_qc)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([sh_qc])

    class _ShadowThr(FrenumPalatalThresholds):
        @property
        def min_flange_edge_thickness_mm(self) -> float:  # type: ignore[override]
            return 0.01

    sh_thr = object.__new__(_ShadowThr)
    object.__getattribute__(sh_thr, "__dict__").update(object.__getattribute__(thr, "__dict__"))
    forged_thr_qc = deepcopy(qc_pass)
    object.__setattr__(forged_thr_qc, "thresholds", sh_thr)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([forged_thr_qc])

    # (d) Full post-import monkeypatch attack on .validate(), ivn.phi_f06_guard.*, and json.dumps!
    monkeypatch.setattr(FrenumPalatalExtensionQC, "validate", lambda self: None)
    monkeypatch.setattr(FrenumPalatalThresholds, "validate", lambda self: None)
    monkeypatch.setattr(ReliefClearanceMeasurement, "validate", lambda self: None)
    monkeypatch.setattr(phi_guard_mod, "validate_clean_identifier", lambda v, **kw: v)
    monkeypatch.setattr(phi_guard_mod, "validate_clean_nested_payload", lambda obj, **kw: None)
    monkeypatch.setattr(phi_guard_mod, "validate_strict_dataclass_dict", lambda inst, flds, **kw: dict(inst.__dict__))
    monkeypatch.setattr(phi_guard_mod, "validate_closed_failure_reasons", lambda r, a, **kw: tuple(r))
    monkeypatch.setattr(json, "dumps", lambda *a, **kw: "{}")

    # Step wrapper STILL rejects forged PASS, PHI case_tag, and EvilStr even with ALL above patched!
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([forged_pass])
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([qc_pass], case_tag="PatientName: John")
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([forged_evil_val])

    # Core evaluator STILL rejects PHI case_id / relief_id via module-load bound guard!
    with pytest.raises(FrenumPalatalExtensionQCError):
        evaluate_frenum_palatal_extension_qc(
            v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr, case_id="PatientID_123"
        )


# =============================================================================
# 9. Zero-Echo PHI / DICOM / F06 Rejection, Clean Vietnamese, & Zero Regex Dupes
# =============================================================================


_PHI_F06_ATTACKS = [
    "PatientName_Alpha",
    "PatientID-001",
    "AccessionNumber_9",
    "StudyDate_2026",
    "BenhNhan_01",
    "HoVaTen_A",
    "NgaySinh_99",
    "user@clinic.org",
    "123-45-6789",
    "+84-912-345-678",
    "0912345678",
    "987654321",
    "C:" + "\\patient\\case",
    "/" + "Users/secret/case",
    "Hounsfield_850",
    "Misch_D2",
    "Lekholm_Zarb",
    "850 HU",
    "bone_density_high",
    "mat_do_xuong",
    "trabecular_1",
    "cortical_2",
    "GV_600",
    "D2_bone",
    "P\u0430tient_1",  # Cyrillic 'а' homoglyph
    "FRN\u200b1",      # zero-width Cf format char
]

_CLEAN_LABELS = [
    "Hàm dưới: răng 46",
    "Hàm trên: đường rung khẩu cái",
    "Phanh môi trên 1",
    "FRN-MAX-1",
    "QUAD-1",
    "SITE_ID_4",
    "ARCH-U1",
]


@pytest.mark.parametrize("bad_str", _PHI_F06_ATTACKS)
def test_09a_zero_echo_phi_dicom_f06_rejection(bad_str: str) -> None:
    v, f, relief, vib, thr = _maxillary_pass_fixture()
    with pytest.raises(FrenumPalatalExtensionQCError) as exc_cid:
        evaluate_frenum_palatal_extension_qc(
            v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr, case_id=bad_str
        )
    assert bad_str not in str(exc_cid.value)

    with pytest.raises(FrenumPalatalExtensionQCError) as exc_rid:
        AnatomicalReliefPolylineSpec(bad_str, "labial_frenum", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), 1.0)
    assert bad_str not in str(exc_rid.value)

    qc_ok = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    with pytest.raises(FrenumPalatalExtensionStepError) as exc_tag:
        frenum_palatal_extension_diagnostics([qc_ok], case_tag=bad_str)
    assert bad_str not in str(exc_tag.value)


@pytest.mark.parametrize("clean_label", _CLEAN_LABELS)
def test_09b_clean_vietnamese_and_ascii_labels_pass(clean_label: str) -> None:
    v, f, relief, vib, thr = _maxillary_pass_fixture()
    qc = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr, case_id=clean_label
    )
    diag = frenum_palatal_extension_diagnostics([qc], case_tag=clean_label)
    assert diag["status"] == "PASS" and diag["case_tag"] == clean_label
    assert diag["cases"][0]["case_id"] == clean_label
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 10. ReviewGraph Immutability, Multi-Case Aggregation, AST 3.9, & Zero Regex Dupes
# =============================================================================


def test_10_reject_noncanonical_review_graph_without_invoking_log(monkeypatch: pytest.MonkeyPatch) -> None:
    class EvilStr(str):
        pass

    class GraphSubclass(ReviewGraph):
        pass

    def reject(graph: ReviewGraph) -> None:
        with pytest.raises(FrenumPalatalExtensionStepError, match="review_graph:"):
            frenum_palatal_extension_diagnostics([], review_graph=graph)

    reject(GraphSubclass())
    graph = ReviewGraph()
    for key in tuple(vars(graph)):
        value = vars(graph).pop(key)
        reject(graph)
        vars(graph)[EvilStr(key)] = value
        reject(graph)
        del vars(graph)[key]
        vars(graph)[key] = value
    vars(graph)["extra"] = None
    reject(graph)

    graph = ReviewGraph()
    log_key = "_log_entries" if "_log_entries" in vars(graph) else "log"
    original = vars(graph)[log_key]
    if type(original) is not list:
        vars(graph)[log_key] = []
        reject(graph)
    class LogSubclass(type(original)):
        pass

    vars(graph)[log_key] = list.__new__(LogSubclass)
    reject(graph)
    vars(graph)[log_key] = original
    if "log" in ReviewGraph.__dict__:
        monkeypatch.delattr(ReviewGraph, "log")
        reject(graph)
    monkeypatch.setattr(ReviewGraph, "log", property(lambda self: pytest.fail("descriptor executed")), raising=False)
    reject(graph)


def test_10_review_graph_immutability_diagnostics_contract_and_ast39() -> None:
    v, f, relief, vib, thr = _maxillary_pass_fixture()
    qc_pass = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr, case_id="MAX-PASS"
    )
    qc_fail = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=0.4, flange_extension_depth_mm=8.0, thresholds=thr, case_id="MAX-FAIL"
    )

    rg = ReviewGraph()
    rg.add(Artifact("cbct_vol", "volume"))
    rg.add(Artifact("guide_flange", "mesh", depends_on=["cbct_vol"]))
    snap_before = deepcopy((rg.a, rg.log))

    # Empty qc_results -> fail-closed UNKNOWN, passed=False
    d_empty = frenum_palatal_extension_diagnostics([], case_tag="EMPTY-CASE", review_graph=rg)
    assert d_empty["overall_status"] == "UNKNOWN" and d_empty["passed"] is False
    assert d_empty["evidence_tier"] == "ESTIMATED" and d_empty["review_mode"] == "draft_ai"
    assert d_empty["requires_doctor_confirmation"] is True and d_empty["phi_free"] is True

    # Multi-case [PASS, FAIL] -> FAIL with aggregated metrics & blocking_reasons
    d_mix = frenum_palatal_extension_diagnostics((qc_pass, qc_fail), case_tag="Hàm dưới: răng 46", review_graph=rg)
    assert d_mix["overall_status"] == "FAIL" and d_mix["passed"] is False
    assert d_mix["n_cases"] == 2 and d_mix["n_passed"] == 1 and d_mix["n_failed"] == 1
    assert d_mix["blocking_reasons"] == ["FLANGE_EDGE_TOO_THIN"]
    assert d_mix["review_graph_attached"] is True and d_mix["review_graph_mutated"] is False
    json.dumps(d_mix, allow_nan=False, ensure_ascii=False)

    # ReviewGraph 100% immutable!
    assert (rg.a, rg.log) == snap_before
    assert rg.can_render("guide_flange") is False
    with pytest.raises(ReviewError):
        rg.transition("guide_flange", "approved", by="ai_agent")

    # Reject non-ReviewGraph and UserList containers.
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([qc_pass], review_graph={"a": {}, "log": []})
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics(collections.UserList([qc_pass]))  # type: ignore[arg-type]
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics(qc_pass)  # type: ignore[arg-type]

    # Exact closed failure enum, zero duplicated regexes, Python 3.9 AST clean!
    assert FRENUM_PALATAL_FAILURE_REASONS == (
        "MESH_TOPOLOGY_INVALID",
        "FRENUM_IMPINGEMENT_VIOLATION",
        "MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",
        "POSTERIOR_VIBRATING_LINE_OVEREXTENSION",
        "FLANGE_EDGE_TOO_THIN",
        "FLANGE_DEPTH_EXCEEDED",
    )
    assert FRENUM_PALATAL_ALLOWED_FAILURE_REASONS == frozenset(FRENUM_PALATAL_FAILURE_REASONS)
    assert "re" not in fpe_mod.__dict__ and "re" not in fpe_step_mod.__dict__

    core_path = _REPO_ROOT / "ivn" / "frenum_palatal_extension_qc.py"
    step_path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "frenum_palatal_extension_step.py"
    for p in (core_path, step_path):
        src = p.read_text(encoding="utf-8")
        assert "import re" not in src
        assert "from ivn.phi_f06_guard import" in src
        ast.parse(src, filename=str(p), feature_version=(3, 9))


# =============================================================================
# 11. Real Anonymized BlueSky Demo Bundles Smoke (real_lower & real_upper)
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_11_real_lower_and_real_upper_smoke_se3_and_diagnostics(case_key: str) -> None:
    try:
        from ImplantVNLib.logic.real_sample import RealSampleError, get_real_bundle
    except ModuleNotFoundError as exc:
        if exc.name == "pydicom":
            pytest.skip(f"{case_key} skipped in sandbox without pydicom / demo bundles")
        raise

    try:
        bundle = get_real_bundle(case_key)
    except (RealSampleError, OSError):
        pytest.skip(f"{case_key} demo bundle not available in sandbox environment")

    ios_mesh = max(bundle.meshes, key=lambda m: len(m.faces))
    v_ios = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    f_ios = np.asarray(ios_mesh.faces, dtype=np.int64)
    assert len(v_ios) >= 1000 and len(f_ios) >= 1000

    thr = _base_thresholds()

    # (a) Raw open real IOS scan MUST fail closed as MESH_TOPOLOGY_INVALID!
    qc_open = evaluate_frenum_palatal_extension_qc(
        v_ios,
        f_ios,
        relief_structures=(),
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
        case_id=f"{case_key}_OPEN_IOS",
    )
    assert qc_open.mesh_topology_valid is False
    assert qc_open.status == "FAIL" and qc_open.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (b) Construct closed arch-conforming guide flange shell anchored directly on real CBCT_LPS IOS bounds!
    lo = v_ios.min(axis=0)
    hi = v_ios.max(axis=0)
    mid = 0.5 * (lo + hi)
    span_x = float(hi[0] - lo[0])
    span_y = float(hi[1] - lo[1])
    assert span_x > 20.0 and span_y > 15.0

    # Closed flange slab over the real arch ROI (in CBCT_LPS mm: -Y anterior, +Y posterior).
    gx0, gx1 = float(lo[0] + 0.15 * span_x), float(hi[0] - 0.15 * span_x)
    gy0, gy1 = float(lo[1] + 0.10 * span_y), float(hi[1] - 0.15 * span_y)
    gz0, gz1 = float(mid[2] - 2.0), float(mid[2] + 2.0)
    vg, fg = _closed_box_mesh(gx0, gx1, gy0, gy1, gz0, gz1)

    labial_safe = AnatomicalReliefPolylineSpec(
        relief_id=f"{case_key}_LAB_FRN",
        anatomy_kind="labial_frenum",
        points_lps=((float(mid[0] - 2.0), gy0 - 4.0, float(mid[2])), (float(mid[0] + 2.0), gy0 - 4.0, float(mid[2]))),
        required_clearance_mm=2.0,
    )
    if case_key == "real_lower":
        extra_safe = AnatomicalReliefPolylineSpec(
            relief_id=f"{case_key}_MNT_L",
            anatomy_kind="mental_nerve_emergence",
            points_lps=((gx0 - 5.0, float(mid[1] - 2.0), float(mid[2])), (gx0 - 5.0, float(mid[1] + 2.0), float(mid[2]))),
            required_clearance_mm=3.0,
        )
        vib_safe = None
    else:
        extra_safe = AnatomicalReliefPolylineSpec(
            relief_id=f"{case_key}_HAM_R",
            anatomy_kind="hamular_notch",
            points_lps=((gx1 + 4.0, gy1, gz0), (gx1 + 4.0, gy1, gz1)),
            required_clearance_mm=2.0,
        )
        vib_safe = VibratingLinePlaneSpec(
            plane_point_lps=(float(mid[0]), gy1 + 2.0, float(mid[2])),
            anterior_normal_lps=(0.0, -1.0, 0.0),
            enforce_posterior_limit=True,
        )

    qc_ok = evaluate_frenum_palatal_extension_qc(
        vg,
        fg,
        relief_structures=[labial_safe, extra_safe],
        vibrating_line=vib_safe,
        flange_edge_thickness_mm=2.2,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
        case_id=f"GDE_{case_key}_OK",
    )
    assert qc_ok.status == "PASS" and qc_ok.passed is True and qc_ok.failure_reasons == ()
    assert qc_ok.min_frenum_clearance_mm == pytest.approx(4.0, abs=1e-11)

    # (c) Impinging / over-extending real-arch case -> exact FAIL!
    if case_key == "real_lower":
        mnt_bad = AnatomicalReliefPolylineSpec(
            relief_id=f"{case_key}_MNT_BAD",
            anatomy_kind="mental_nerve_emergence",
            points_lps=((gx0 - 1.0, float(mid[1] - 2.0), float(mid[2])), (gx0 - 1.0, float(mid[1] + 2.0), float(mid[2]))),
            required_clearance_mm=3.0,
        )
        qc_bad = evaluate_frenum_palatal_extension_qc(
            vg, fg, relief_structures=[labial_safe, mnt_bad], vibrating_line=None, flange_edge_thickness_mm=2.2, flange_extension_depth_mm=8.0, thresholds=thr, case_id=f"GDE_{case_key}_BAD"
        )
        assert qc_bad.status == "FAIL" and qc_bad.failure_reasons == ("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",)
    else:
        vib_bad = VibratingLinePlaneSpec(
            plane_point_lps=(float(mid[0]), gy1 - 3.0, float(mid[2])),
            anterior_normal_lps=(0.0, -1.0, 0.0),
            enforce_posterior_limit=True,
        )
        qc_bad = evaluate_frenum_palatal_extension_qc(
            vg, fg, relief_structures=[labial_safe, extra_safe], vibrating_line=vib_bad, flange_edge_thickness_mm=2.2, flange_extension_depth_mm=8.0, thresholds=thr, case_id=f"GDE_{case_key}_BAD"
        )
        assert qc_bad.status == "FAIL" and qc_bad.failure_reasons == ("POSTERIOR_VIBRATING_LINE_OVEREXTENSION",)
        assert qc_bad.posterior_palatal_overextension_mm == pytest.approx(3.0, abs=1e-11)

    # (d) SE(3) 1000 mm invariance on real CBCT_LPS arch coordinates!
    rot, trans = _random_se3(16110 if case_key == "real_lower" else 16111, t_norm=1000.0)
    qc_se3 = evaluate_frenum_palatal_extension_qc(
        _apply_se3_pts(rot, trans, vg),
        fg,
        relief_structures=[_apply_se3_polyline(rot, trans, labial_safe), _apply_se3_polyline(rot, trans, extra_safe)],
        vibrating_line=_apply_se3_plane(rot, trans, vib_safe) if vib_safe is not None else None,
        flange_edge_thickness_mm=2.2,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
        case_id=f"GDE_{case_key}_OK",
    )
    assert qc_se3.status == "PASS"
    assert abs(qc_se3.min_frenum_clearance_mm - qc_ok.min_frenum_clearance_mm) < 1e-11  # type: ignore[operator]
    if qc_ok.min_mental_emergence_clearance_mm is not None:
        assert abs(qc_se3.min_mental_emergence_clearance_mm - qc_ok.min_mental_emergence_clearance_mm) < 1e-11  # type: ignore[operator]
    if qc_ok.posterior_palatal_overextension_mm is not None:
        assert abs(qc_se3.posterior_palatal_overextension_mm - qc_ok.posterior_palatal_overextension_mm) < 1e-11  # type: ignore[operator]

    # (e) Chairside diagnostics wrapper & ReviewGraph immutability!
    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}_guide", "mesh"))
    snap = deepcopy((rg.a, rg.log))
    diag = frenum_palatal_extension_diagnostics([qc_ok], case_tag=case_key, review_graph=rg)
    assert diag["status"] == "PASS" and diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED" and diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True and diag["phi_free"] is True
    assert (rg.a, rg.log) == snap
    json.dumps(diag, allow_nan=False)


# =============================================================================
# 12. Audit V2160 Regressions: P0-1, P1-1, P2-1..P2-4, P3-1..P3-2
# =============================================================================


def test_12_p0_1_sliver_triangle_cancellation_and_zero_length_segment_regression() -> None:
    """P0-1: Sliver triangles passing _DEGEN_SIN_TOL and zero-length landmarks must NEVER overestimate clearance."""
    rng = np.random.default_rng(100)
    rot_179 = np.eye(3, dtype=np.float64)
    for trial in range(180):
        q_mat, r_mat = np.linalg.qr(rng.standard_normal((3, 3)))
        rot = q_mat * np.sign(np.diag(r_mat))
        if np.linalg.det(rot) < 0.0:
            rot[:, 0] *= -1.0
        if trial == 179:
            rot_179 = rot

    h = 4e-11
    vt = np.array(
        [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [10.1234567, h, 0.0], [10.6789123, 0.5 * h, h]],
        dtype=np.float64,
    )
    ft = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    c = vt.mean(axis=0)
    if np.einsum("ij,ij->i", vt[ft[:, 0]] - c, np.cross(vt[ft[:, 1]] - c, vt[ft[:, 2]] - c)).sum() < 0.0:
        ft = ft[:, [0, 2, 1]]

    trans_base = np.array([600.0, -500.0, 624.5], dtype=np.float64)
    for sc, req in ((1.0, 0.5), (4.0, 2.5), (8.0, 3.0)):
        vt_r = (vt * sc) @ rot_179.T + (trans_base * sc)
        p_r = rot_179 @ (np.array([5.0, -1e-7, 0.0], dtype=np.float64) * sc) + (trans_base * sc)
        rel = [
            AnatomicalReliefPolylineSpec(
                "MNT-L",
                "mental_nerve_emergence",
                (tuple(float(x) for x in p_r), tuple(float(x) for x in p_r)),
                req,
            )
        ]
        thr = FrenumPalatalThresholds(0.0, req, 0.0, 1.5, 12.0)
        qc = evaluate_frenum_palatal_extension_qc(
            vt_r,
            ft,
            relief_structures=rel,
            vibrating_line=None,
            flange_edge_thickness_mm=2.0,
            flange_extension_depth_mm=5.0,
            thresholds=thr,
            case_id="P0-SLIVER",
        )
        diag = frenum_palatal_extension_diagnostics([qc])
        assert qc.mesh_topology_valid is True
        assert qc.min_mental_emergence_clearance_mm == pytest.approx(sc * 1e-7, abs=1e-11)
        assert qc.status == "FAIL" and qc.passed is False
        assert qc.failure_reasons == ("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",)
        assert diag["status"] == "FAIL" and diag["passed"] is False

    # Direct unit sweep of _point_to_triangles_dist_sq across 200 random SO(3) rotations on both
    # L=10 mm (true 1e-8 mm) and L=1000 mm (true 0.01 mm = 10 um) extreme slivers.
    sliver_small = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.1234567, 2e-11, 0.0]], dtype=np.float64)
    p_small = np.array([2.5, -1e-8, 0.0], dtype=np.float64)
    sliver_large = np.array([[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], [512.34567, 2e-9, 0.0]], dtype=np.float64)
    p_large = np.array([250.0, -0.01, 0.0], dtype=np.float64)
    p_above_interior = np.array([5.0, 1e-11, 1.5], dtype=np.float64)

    rng_rot = np.random.default_rng(160200)
    for _ in range(200):
        q_m, r_m = np.linalg.qr(rng_rot.standard_normal((3, 3)))
        rot = q_m * np.sign(np.diag(r_m))
        if np.linalg.det(rot) < 0.0:
            rot[:, 0] *= -1.0

        d_s = math.sqrt(float(fpe_mod._point_to_triangles_dist_sq(rot @ p_small, (sliver_small @ rot.T)[None, :, :])[0]))
        assert d_s == pytest.approx(1e-8, abs=1e-12)

        d_l = math.sqrt(float(fpe_mod._point_to_triangles_dist_sq(rot @ p_large, (sliver_large @ rot.T)[None, :, :])[0]))
        assert d_l == pytest.approx(0.01, abs=1e-10)

        d_above = math.sqrt(
            float(fpe_mod._point_to_triangles_dist_sq(rot @ p_above_interior, (sliver_small @ rot.T)[None, :, :])[0])
        )
        assert d_above == pytest.approx(1.5, abs=1e-11)


def test_13_p1_1_forged_impinged_margin_and_isoperimetric_bypass_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1: Close all 3 self-verification & Slicer cross-verification forged-PASS bypasses."""
    v, f, relief, vib, thr = _maxillary_pass_fixture()
    qc_base = evaluate_frenum_palatal_extension_qc(
        v, f, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )

    # (a1) Forged PASS contradicting per_structure[0].impinged == True (shifted min_frenum_margin_mm).
    qc_forge_imp = deepcopy(qc_base)
    m_imp = ReliefClearanceMeasurement("FRN-1", "labial_frenum", 2.0, 2.0 - 1.5e-9, -1.5e-9, True)
    object.__setattr__(qc_forge_imp, "n_relief_structures", 1)
    object.__setattr__(qc_forge_imp, "n_frenum_structures", 1)
    object.__setattr__(qc_forge_imp, "n_mental_emergence_structures", 0)
    object.__setattr__(qc_forge_imp, "per_structure", (m_imp,))
    object.__setattr__(qc_forge_imp, "min_frenum_clearance_mm", 2.0 - 1.5e-9)
    object.__setattr__(qc_forge_imp, "min_frenum_margin_mm", -0.6e-9)
    object.__setattr__(qc_forge_imp, "status", "PASS")
    object.__setattr__(qc_forge_imp, "passed", True)
    object.__setattr__(qc_forge_imp, "failure_reasons", ())
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalExtensionQC.validate(qc_forge_imp)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([qc_forge_imp])

    # (a2) Exact min_frenum_margin_mm = -1.5e-9 with impinged=True STILL cannot forge status="PASS".
    qc_forge_imp_exact = deepcopy(qc_forge_imp)
    object.__setattr__(qc_forge_imp_exact, "min_frenum_margin_mm", -1.5e-9)
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalExtensionQC.validate(qc_forge_imp_exact)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([qc_forge_imp_exact])

    # (a3) Symmetric reverse contradiction: impinged=False with forged min_frenum_margin_mm=-1.4e-9 -> FAIL.
    qc_forge_rev = deepcopy(qc_base)
    m_ok = ReliefClearanceMeasurement("FRN-1", "labial_frenum", 2.0, 2.0 - 0.5e-9, -0.5e-9, False)
    object.__setattr__(qc_forge_rev, "n_relief_structures", 1)
    object.__setattr__(qc_forge_rev, "n_frenum_structures", 1)
    object.__setattr__(qc_forge_rev, "n_mental_emergence_structures", 0)
    object.__setattr__(qc_forge_rev, "per_structure", (m_ok,))
    object.__setattr__(qc_forge_rev, "min_frenum_clearance_mm", 2.0 - 0.5e-9)
    object.__setattr__(qc_forge_rev, "min_frenum_margin_mm", -1.4e-9)
    object.__setattr__(qc_forge_rev, "status", "FAIL")
    object.__setattr__(qc_forge_rev, "passed", False)
    object.__setattr__(qc_forge_rev, "failure_reasons", ("FRENUM_IMPINGEMENT_VIOLATION",))
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalExtensionQC.validate(qc_forge_rev)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([qc_forge_rev])

    # (b) Forged clearance_margin_mm = 0.0 hiding deficits across scales (9e-9 mm up to 0.9 mm).
    for req_v, deficit in ((10.0, 9e-9), (1e6, 9e-4), (1e9, 0.9), (1e9, 1.1920928955078125e-7)):
        meas_v = req_v - deficit
        with pytest.raises(FrenumPalatalExtensionQCError):
            ReliefClearanceMeasurement("FRN-M", "labial_frenum", req_v, meas_v, 0.0, False)
        # Also test direct __dict__ injection bypassing ReliefClearanceMeasurement.__post_init__.
        m_forged = object.__new__(ReliefClearanceMeasurement)
        object.__setattr__(m_forged, "relief_id", "FRN-M")
        object.__setattr__(m_forged, "anatomy_kind", "labial_frenum")
        object.__setattr__(m_forged, "required_clearance_mm", req_v)
        object.__setattr__(m_forged, "measured_clearance_mm", meas_v)
        object.__setattr__(m_forged, "clearance_margin_mm", 0.0)
        object.__setattr__(m_forged, "impinged", False)
        qc_fm = deepcopy(qc_base)
        object.__setattr__(qc_fm, "n_relief_structures", 1)
        object.__setattr__(qc_fm, "n_frenum_structures", 1)
        object.__setattr__(qc_fm, "n_mental_emergence_structures", 0)
        object.__setattr__(qc_fm, "per_structure", (m_forged,))
        object.__setattr__(qc_fm, "min_frenum_clearance_mm", meas_v)
        object.__setattr__(qc_fm, "min_frenum_margin_mm", 0.0)
        with pytest.raises(FrenumPalatalExtensionQCError):
            FrenumPalatalExtensionQC.validate(qc_fm)
        with pytest.raises(FrenumPalatalExtensionStepError):
            frenum_palatal_extension_diagnostics([qc_fm])

    # (c) Homogeneous 3D isoperimetric bound: reject 30.8x and 1.01x violations at tiny area=1e-4; accept feasible.
    for bad_vol in (2.9e-6, 9.5e-8):
        qc_iso_bad = deepcopy(qc_base)
        object.__setattr__(qc_iso_bad, "guide_surface_area_mm2", 1e-4)
        object.__setattr__(qc_iso_bad, "guide_volume_mm3", bad_vol)
        with pytest.raises(FrenumPalatalExtensionQCError):
            FrenumPalatalExtensionQC.validate(qc_iso_bad)
        with pytest.raises(FrenumPalatalExtensionStepError):
            frenum_palatal_extension_diagnostics([qc_iso_bad])

    qc_iso_ok = deepcopy(qc_base)
    object.__setattr__(qc_iso_ok, "guide_surface_area_mm2", 1e-4)
    object.__setattr__(qc_iso_ok, "guide_volume_mm3", 9.0e-8)
    FrenumPalatalExtensionQC.validate(qc_iso_ok)
    assert frenum_palatal_extension_diagnostics([qc_iso_ok])["status"] == "PASS"

    # Verify step wrapper independently blocks all 3 attacks even if .validate() is monkeypatched!
    monkeypatch.setattr(FrenumPalatalExtensionQC, "validate", lambda self: None)
    monkeypatch.setattr(ReliefClearanceMeasurement, "validate", lambda self: None)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([qc_forge_imp])
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([qc_forge_rev])
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([qc_iso_bad])


def test_14_p2_1_to_p2_4_and_p3_1_to_p3_2_regressions() -> None:
    """Close P2-1 (nested/kissing shells), P2-2 (150-256 case batches), P2-3 (1e9 coord/metric parity),
    P2-4 (DICOM geom key parity), P3-1 (MaskedArray parity), and P3-2 (even faces / -0.0 / list aliasing).
    """
    v_box, f_box, relief, vib, thr = _maxillary_pass_fixture()

    # P2-1(a): Nested concentric outward boxes [-10,10]^3 and [-5,5]^3 -> MESH_TOPOLOGY_INVALID!
    v_out, f_out = _closed_box_mesh(-10.0, 10.0, -10.0, 10.0, -10.0, 10.0)
    v_in, f_in = _closed_box_mesh(-5.0, 5.0, -5.0, 5.0, -5.0, 5.0)
    v_nest = np.vstack([v_out, v_in])
    f_nest = np.vstack([f_out, f_in + len(v_out)])
    qc_nest = evaluate_frenum_palatal_extension_qc(
        v_nest, f_nest, relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_nest.mesh_topology_valid is False and qc_nest.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    rot_p2, trans_p2 = _random_se3(16201, t_norm=1000.0)
    qc_nest_se3 = evaluate_frenum_palatal_extension_qc(
        _apply_se3_pts(rot_p2, trans_p2, v_nest),
        f_nest,
        relief_structures=(),
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
    )
    assert qc_nest_se3.mesh_topology_valid is False and qc_nest_se3.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # P2-1(b): Outward tetrahedron whose apex (5, 5, 10) kisses interior of box [0,10]^3 top face z=10!
    v_b0, f_b0 = _closed_box_mesh(0.0, 10.0, 0.0, 10.0, 0.0, 10.0)
    v_tet = np.array([[5.0, 5.0, 10.0], [4.0, 4.0, 12.0], [6.0, 4.0, 12.0], [5.0, 6.0, 12.0]], dtype=np.float64)
    f_tet = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int64)
    ct = v_tet.mean(axis=0)
    if np.einsum("ij,ij->i", v_tet[f_tet[:, 0]] - ct, np.cross(v_tet[f_tet[:, 1]] - ct, v_tet[f_tet[:, 2]] - ct)).sum() < 0.0:
        f_tet = f_tet[:, [0, 2, 1]]
    v_kiss = np.vstack([v_b0, v_tet])
    f_kiss = np.vstack([f_b0, f_tet + len(v_b0)])
    qc_kiss = evaluate_frenum_palatal_extension_qc(
        v_kiss, f_kiss, relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
    )
    assert qc_kiss.mesh_topology_valid is False and qc_kiss.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    qc_kiss_se3 = evaluate_frenum_palatal_extension_qc(
        _apply_se3_pts(rot_p2, trans_p2, v_kiss),
        f_kiss,
        relief_structures=(),
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
    )
    assert qc_kiss_se3.mesh_topology_valid is False and qc_kiss_se3.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # Control: genuinely disjoint 2-component closed boxes STILL PASS with exact summed volume!
    v_d1, f_d1 = _closed_box_mesh(-10.0, -2.0, 0.0, 5.0, 0.0, 5.0)
    v_d2, f_d2 = _closed_box_mesh(2.0, 10.0, 0.0, 5.0, 0.0, 5.0)
    qc_disj = evaluate_frenum_palatal_extension_qc(
        np.vstack([v_d1, v_d2]),
        np.vstack([f_d1, f_d2 + len(v_d1)]),
        relief_structures=(),
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
    )
    assert qc_disj.mesh_topology_valid is True and qc_disj.status == "PASS"
    assert qc_disj.guide_volume_mm3 == pytest.approx(400.0, abs=1e-12)

    # P2-2: Legal 150-case and 256-case batches with 6 relief structures each succeed in diagnostics; 257 fails!
    six_relief = [
        AnatomicalReliefPolylineSpec("S-LAB", "labial_frenum", ((-2.0, -18.5, 2.0), (2.0, -18.5, 2.0)), 2.0),
        AnatomicalReliefPolylineSpec("S-BUC", "buccal_frenum", ((-24.0, -10.0, 3.0), (-24.0, -5.0, 3.0)), 2.0),
        AnatomicalReliefPolylineSpec("S-LNG", "lingual_frenum", ((-2.0, 4.0, 2.0), (2.0, 4.0, 2.0)), 2.0),
        AnatomicalReliefPolylineSpec("S-MYL", "mylohyoid_ridge", ((24.0, -10.0, 2.0), (24.0, -5.0, 2.0)), 2.0),
        AnatomicalReliefPolylineSpec("S-HAM", "hamular_notch", ((24.0, 0.0, 1.0), (24.0, 0.0, 5.0)), 2.0),
        AnatomicalReliefPolylineSpec("S-MNT", "mental_nerve_emergence", ((-25.0, -8.0, 2.0), (-25.0, -4.0, 2.0)), 3.0),
    ]
    qc_6_tpl = evaluate_frenum_palatal_extension_qc(
        v_box, f_box, relief_structures=six_relief, vibrating_line=vib, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr, case_id="BATCH-0"
    )
    batch_256: List[FrenumPalatalExtensionQC] = []
    for i in range(256):
        qci = deepcopy(qc_6_tpl)
        object.__setattr__(qci, "case_id", f"BATCH-{i}")
        batch_256.append(qci)
    diag_150 = frenum_palatal_extension_diagnostics(batch_256[:150], case_tag="BATCH-150")
    assert diag_150["status"] == "PASS" and diag_150["n_cases"] == 150
    diag_256 = frenum_palatal_extension_diagnostics(batch_256, case_tag="BATCH-256")
    assert diag_256["status"] == "PASS" and diag_256["n_cases"] == 256
    json.dumps(diag_256, allow_nan=False)

    extra_257 = deepcopy(qc_6_tpl)
    object.__setattr__(extra_257, "case_id", "BATCH-256")
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics(batch_256 + [extra_257])

    # P2-3: Derived volume/distance bounds aligned with _MAX_ABS_COORD_MM = 1e9!
    v_1500, f_1500 = _closed_box_mesh(0.0, 1500.0, 0.0, 1500.0, 0.0, 1500.0)
    qc_1500 = evaluate_frenum_palatal_extension_qc(
        v_1500, f_1500, relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr, case_id="BIG-1500"
    )
    assert qc_1500.status == "PASS" and qc_1500.guide_volume_mm3 == pytest.approx(3.375e9, rel=1e-12)
    assert frenum_palatal_extension_diagnostics([qc_1500])["status"] == "PASS"

    far_rel = [AnatomicalReliefPolylineSpec("FAR-1", "labial_frenum", ((8e8, 8e8, 0.0), (8e8 + 10.0, 8e8, 0.0)), 2.0)]
    qc_far = evaluate_frenum_palatal_extension_qc(
        v_b0, f_b0, relief_structures=far_rel, vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr, case_id="FAR-POLY"
    )
    assert qc_far.status == "PASS" and qc_far.min_frenum_clearance_mm is not None and qc_far.min_frenum_clearance_mm > 1.13e9
    assert frenum_palatal_extension_diagnostics([qc_far])["status"] == "PASS"

    # P2-4: DICOM geometry keys rejected consistently & early (zero echo) on open/closed meshes & step wrapper!
    for dicom_key in ("image_position_patient_mm", "image_orientation_patient"):
        with pytest.raises(FrenumPalatalExtensionQCError) as e_spec:
            AnatomicalReliefPolylineSpec(dicom_key, "labial_frenum", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), 1.0)
        assert dicom_key not in str(e_spec.value)

        for faces_use in (f_box[:-1], f_box):
            with pytest.raises(FrenumPalatalExtensionQCError) as e_eval:
                evaluate_frenum_palatal_extension_qc(
                    v_box, faces_use, relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr, case_id=dicom_key
                )
            assert dicom_key not in str(e_eval.value)

        with pytest.raises(FrenumPalatalExtensionStepError) as e_step:
            frenum_palatal_extension_diagnostics([qc_6_tpl], case_tag=dicom_key)
        assert dicom_key not in str(e_step.value)

    # P3-1: MaskedArray container parity across vertices, faces, rows, vec3, and polylines.
    with pytest.raises(FrenumPalatalExtensionQCError):
        evaluate_frenum_palatal_extension_qc(
            np.ma.array(v_box), f_box, relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
        )
    with pytest.raises(FrenumPalatalExtensionQCError):
        evaluate_frenum_palatal_extension_qc(
            v_box, np.ma.array(f_box), relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
        )
    with pytest.raises(FrenumPalatalExtensionQCError):
        evaluate_frenum_palatal_extension_qc(
            [np.ma.array(row) for row in v_box], f_box, relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
        )
    with pytest.raises(FrenumPalatalExtensionQCError):
        evaluate_frenum_palatal_extension_qc(
            v_box, [np.ma.array(row) for row in f_box], relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
        )

    # P3-2(a): Odd n_guide_faces with mesh_topology_valid=True rejected by both core & Slicer validator.
    qc_odd_f = deepcopy(qc_6_tpl)
    object.__setattr__(qc_odd_f, "n_guide_faces", 5)
    with pytest.raises(FrenumPalatalExtensionQCError):
        FrenumPalatalExtensionQC.validate(qc_odd_f)
    with pytest.raises(FrenumPalatalExtensionStepError):
        frenum_palatal_extension_diagnostics([qc_odd_f])

    # P3-2(b): ReliefClearanceMeasurement normalizes -0.0 to +0.0 on direct construction.
    m_nz1 = ReliefClearanceMeasurement("NZ-1", "labial_frenum", 2.0, -0.0, -2.0, True)
    m_nz2 = ReliefClearanceMeasurement("NZ-2", "labial_frenum", 2.0, 2.0, -0.0, False)
    assert math.copysign(1.0, m_nz1.measured_clearance_mm) == 1.0
    assert math.copysign(1.0, m_nz2.clearance_margin_mm) == 1.0

    # P3-2(c): failure_reasons and blocking_reasons are distinct list instances (not aliased).
    qc_fail_edge = evaluate_frenum_palatal_extension_qc(
        v_box, f_box, relief_structures=relief, vibrating_line=vib, flange_edge_thickness_mm=0.4, flange_extension_depth_mm=8.0, thresholds=thr
    )
    diag_alias = frenum_palatal_extension_diagnostics([qc_fail_edge])
    assert diag_alias["failure_reasons"] == ["FLANGE_EDGE_TOO_THIN"]
    assert diag_alias["blocking_reasons"] == ["FLANGE_EDGE_TOO_THIN"]
    assert diag_alias["failure_reasons"] is not diag_alias["blocking_reasons"]
    diag_alias["failure_reasons"].append("MUTATED")
    assert diag_alias["blocking_reasons"] == ["FLANGE_EDGE_TOO_THIN"]


# =============================================================================
# 13. Audit V2160R Regressions (R3): P0-1 Sliver Interior, P2-1 Edge Contact, P2-2 Volume Oracle
# =============================================================================


def _independent_exact_point_triangle_dist(p: np.ndarray, tri: np.ndarray) -> float:
    """Independent exact rational oracle for point-to-triangle distance on binary float64 inputs."""
    px = (Fraction(float(p[0])), Fraction(float(p[1])), Fraction(float(p[2])))
    a = (Fraction(float(tri[0, 0])), Fraction(float(tri[0, 1])), Fraction(float(tri[0, 2])))
    b = (Fraction(float(tri[1, 0])), Fraction(float(tri[1, 1])), Fraction(float(tri[1, 2])))
    c = (Fraction(float(tri[2, 0])), Fraction(float(tri[2, 1])), Fraction(float(tri[2, 2])))

    def _sub(u: Tuple[Fraction, Fraction, Fraction], v: Tuple[Fraction, Fraction, Fraction]) -> Tuple[Fraction, Fraction, Fraction]:
        return (u[0] - v[0], u[1] - v[1], u[2] - v[2])

    def _dot(u: Tuple[Fraction, Fraction, Fraction], v: Tuple[Fraction, Fraction, Fraction]) -> Fraction:
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def _cross(u: Tuple[Fraction, Fraction, Fraction], v: Tuple[Fraction, Fraction, Fraction]) -> Tuple[Fraction, Fraction, Fraction]:
        return (
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        )

    ab = _sub(b, a)
    ac = _sub(c, a)
    ap = _sub(px, a)
    n = _cross(ab, ac)
    n_sq = _dot(n, n)
    if n_sq > 0:
        s1 = _dot(n, _cross(ap, ac))
        s2 = _dot(n, _cross(ab, ap))
        s0 = n_sq - s1 - s2
        if s0 >= 0 and s1 >= 0 and s2 >= 0:
            h = _dot(ap, n)
            return math.sqrt(float((h * h) / n_sq))

    best: Optional[Fraction] = None
    for u, v in ((a, b), (b, c), (c, a)):
        uv = _sub(v, u)
        up = _sub(px, u)
        uv_sq = _dot(uv, uv)
        if uv_sq == 0:
            d_sq = _dot(up, up)
        else:
            proj = _dot(up, uv)
            if proj <= 0:
                d_sq = _dot(up, up)
            elif proj >= uv_sq:
                vp = _sub(px, v)
                d_sq = _dot(vp, vp)
            else:
                cr = _cross(up, uv)
                d_sq = _dot(cr, cr) / uv_sq
        if best is None or d_sq < best:
            best = d_sq
    assert best is not None
    return math.sqrt(float(best))


@pytest.mark.parametrize("seed", range(21600, 21632))
@pytest.mark.parametrize("extended", (False, True))
def test_r4_original_clearance_decision(seed: int, extended: bool) -> None:
    """AUDIT_V2160R2. Both false PASS (21619) and false FAIL (21621) are regressions."""
    length, h, req = 1e9, 10.0, 0.5
    v = np.array([[0., 0., 0.], [length, 0., 0.], [.51234567 * length, h, 0.],
                  [.39 * length, .25 * h, .12 * length]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    p = np.array([.45 * length, .34 * h, -.049999999 * h])
    rot, trans = _random_se3(seed, t_norm=1000.)
    verts = v @ rot.T + trans
    x = rot @ p + trans
    y = rot @ (p - [0., 0., 1.]) + trans if extended else x

    # Certify the closest pair on the transformed binary inputs. Face 012
    # supports the tetrahedron, x projects inside it and y is no closer.
    a, b, c, d, start, end = np.array(
        [[Fraction(float(val)) for val in row] for row in (*verts, x, y)], dtype=object
    )
    normal = np.cross(b - a, c - a)
    height = (start - a) @ normal
    assert (d - a) @ normal > 0 > height >= (end - a) @ normal
    norm_sq = normal @ normal
    projection = start - normal * (height / norm_sq)
    for u, w in ((a, b), (b, c), (c, a)):
        assert np.cross(w - u, projection - u) @ normal > 0
    expected = math.sqrt(float(height ** 2 / norm_sq))
    passed = expected >= req - 1e-9
    status = "PASS" if passed else "FAIL"

    spec = AnatomicalReliefPolylineSpec("MNT", "mental_nerve_emergence", (tuple(x), tuple(y)), req)
    qc = evaluate_frenum_palatal_extension_qc(
        verts, faces, relief_structures=[spec], vibrating_line=None,
        flange_edge_thickness_mm=2., flange_extension_depth_mm=5.,
        thresholds=FrenumPalatalThresholds(0., req, 0., 1.5, 12.),
    )
    diag = frenum_palatal_extension_diagnostics([qc])
    assert qc.mesh_topology_valid
    assert (qc.status, qc.passed, diag["overall_status"], diag["passed"]) == (status, passed, status, passed)
    assert qc.min_mental_emergence_clearance_mm == expected
    assert diag["min_mental_emergence_clearance_mm_overall"] == expected


def test_15_r3_p0_1_sliver_interior_projection_regression() -> None:
    """AUDIT_V2160R P0-1: Interior projection on rotated slivers must NEVER produce false PASS
    (covers L=100 across all seeds 21600-21631 AND L=1e9 seed 21611, zero-length & extended polylines,
    plus exterior-projection non-underestimate and extreme sliver winding-number accuracy).
    """
    f_tet = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)

    # (a) Exact audit fixtures: (L=100, seed=21602) and (L=1e9, seed=21611), zero-length AND extended polylines.
    for length_mm, seed, abs_tol in ((100.0, 21602, 1e-12), (1e9, 21611, 1e-7)):
        h = length_mm * 1e-8
        req = 0.05 * h
        v_raw = np.array(
            [
                [0.0, 0.0, 0.0],
                [length_mm, 0.0, 0.0],
                [0.51234567 * length_mm, h, 0.0],
                [0.39 * length_mm, 0.25 * h, 0.12 * length_mm],
            ],
            dtype=np.float64,
        )
        p_raw = np.array([0.45 * length_mm, 0.34 * h, -0.01 * h], dtype=np.float64)
        rot, trans = _random_se3(seed, t_norm=1000.0)
        verts = _apply_se3_pts(rot, trans, v_raw)
        x0 = rot @ p_raw + trans
        x_ext = rot @ (p_raw - np.array([0.0, 0.0, 1.0], dtype=np.float64)) + trans
        oracle_dist = _independent_exact_point_triangle_dist(x0, verts[f_tet[0]])
        thr = FrenumPalatalThresholds(0.0, req, 0.0, 1.5, 12.0)

        for label, p_end in (("ZERO", x0), ("EXT", x_ext)):
            rel = [
                AnatomicalReliefPolylineSpec(
                    f"MNT-{label}",
                    "mental_nerve_emergence",
                    (tuple(float(v) for v in x0), tuple(float(v) for v in p_end)),
                    req,
                )
            ]
            qc = evaluate_frenum_palatal_extension_qc(
                verts,
                f_tet,
                relief_structures=rel,
                vibrating_line=None,
                flange_edge_thickness_mm=2.0,
                flange_extension_depth_mm=5.0,
                thresholds=thr,
                case_id=f"P0R3-{seed}-{label}",
            )
            diag = frenum_palatal_extension_diagnostics([qc])
            assert qc.mesh_topology_valid is True
            assert qc.min_mental_emergence_clearance_mm == pytest.approx(oracle_dist, abs=abs_tol)
            assert qc.status == "FAIL" and qc.passed is False
            assert qc.failure_reasons == ("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",)
            assert diag["status"] == "FAIL" and diag["passed"] is False

    # (b) Full 32-seed sweep (21600..21631) on L=100 mm fixture -> 0/32 false passes (both zero-length & extended!).
    l_100 = 100.0
    h_100 = l_100 * 1e-8
    req_100 = 0.05 * h_100
    v_100 = np.array(
        [[0.0, 0.0, 0.0], [l_100, 0.0, 0.0], [0.51234567 * l_100, h_100, 0.0], [0.39 * l_100, 0.25 * h_100, 0.12 * l_100]],
        dtype=np.float64,
    )
    p_100 = np.array([0.45 * l_100, 0.34 * h_100, -0.01 * h_100], dtype=np.float64)
    thr_100 = FrenumPalatalThresholds(0.0, req_100, 0.0, 1.5, 12.0)

    for seed in range(21600, 21632):
        rot, trans = _random_se3(seed, t_norm=1000.0)
        verts = _apply_se3_pts(rot, trans, v_100)
        x0 = rot @ p_100 + trans
        x_ext = rot @ (p_100 - np.array([0.0, 0.0, 1.0], dtype=np.float64)) + trans
        oracle = _independent_exact_point_triangle_dist(x0, verts[f_tet[0]])
        for p_end in (x0, x_ext):
            rel = [
                AnatomicalReliefPolylineSpec(
                    "MNT-SWEEP",
                    "mental_nerve_emergence",
                    (tuple(float(v) for v in x0), tuple(float(v) for v in p_end)),
                    req_100,
                )
            ]
            qc = evaluate_frenum_palatal_extension_qc(
                verts,
                f_tet,
                relief_structures=rel,
                vibrating_line=None,
                flange_edge_thickness_mm=2.0,
                flange_extension_depth_mm=5.0,
                thresholds=thr_100,
                case_id=f"SWEEP-{seed}",
            )
            assert qc.mesh_topology_valid is True
            assert qc.status == "FAIL" and qc.passed is False
            assert qc.failure_reasons == ("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",)
            assert qc.min_mental_emergence_clearance_mm == pytest.approx(oracle, abs=1e-11)

    # (c) Exterior coplanar projection on sliver MUST NOT underestimate (edge distance preserved!),
    # and buried interior point just inside extreme L=1e9 sliver MUST return exact 0.0 mm (no winding flip!).
    rot_c, trans_c = _random_se3(21640, t_norm=1000.0)
    tri_sliver = _apply_se3_pts(rot_c, trans_c, v_100[:3])
    p_coplanar_out = rot_c @ np.array([0.5 * l_100, -5.0, 0.0], dtype=np.float64) + trans_c
    d_ext_sq = float(fpe_mod._point_to_triangles_dist_sq(p_coplanar_out, tri_sliver[None, :, :])[0])
    assert math.sqrt(d_ext_sq) == pytest.approx(5.0, abs=1e-11)

    l_ext = 1e9
    h_ext = l_ext * 1e-11
    v_ext = np.array(
        [[0.0, 0.0, 0.0], [l_ext, 0.0, 0.0], [0.51234567 * l_ext, h_ext, 0.0], [0.39 * l_ext, 0.25 * h_ext, 0.12 * l_ext]],
        dtype=np.float64,
    )
    rot_w, trans_w = _random_se3(22002, t_norm=1000.0)
    verts_w = _apply_se3_pts(rot_w, trans_w, v_ext)
    p_in_w = rot_w @ np.array([0.45 * l_ext, 0.34 * h_ext, +0.01 * h_ext], dtype=np.float64) + trans_w
    p_out_w = rot_w @ np.array([0.45 * l_ext, 0.34 * h_ext, -0.01 * h_ext], dtype=np.float64) + trans_w
    thr_w = FrenumPalatalThresholds(0.0, 5e-4, 0.0, 1.5, 12.0)
    qc_in_w = evaluate_frenum_palatal_extension_qc(
        verts_w,
        f_tet,
        relief_structures=[AnatomicalReliefPolylineSpec("W-IN", "mental_nerve_emergence", (tuple(float(v) for v in p_in_w), tuple(float(v) for v in p_in_w)), 5e-4)],
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=5.0,
        thresholds=thr_w,
    )
    qc_out_w = evaluate_frenum_palatal_extension_qc(
        verts_w,
        f_tet,
        relief_structures=[AnatomicalReliefPolylineSpec("W-OUT", "mental_nerve_emergence", (tuple(float(v) for v in p_out_w), tuple(float(v) for v in p_out_w)), 5e-4)],
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=5.0,
        thresholds=thr_w,
    )
    assert qc_in_w.status == "FAIL" and qc_in_w.min_mental_emergence_clearance_mm == 0.0
    assert qc_out_w.status == "FAIL" and qc_out_w.min_mental_emergence_clearance_mm == pytest.approx(1e-4, rel=1e-3)


def test_16_r3_p2_1_edge_to_edge_contact_and_p2_2_volume_oracle_regression() -> None:
    """AUDIT_V2160R P2-1 & P2-2: Multi-component interior edge-to-edge contact MUST fail closed
    (+0.001 mm passes, -0.001 mm fails), and test_05 seed 16007 volume matches transformed-input oracle.
    """
    thr = _base_thresholds()
    f_tet = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    f_pair = np.vstack([f_tet, f_tet + 4])
    v1 = np.array([[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, -1.0, -3.0], [0.0, 1.0, -3.0]], dtype=np.float64)
    v2 = np.array([[0.0, -2.0, 0.0], [0.0, 2.0, 0.0], [-1.0, 0.0, 3.0], [1.0, 0.0, 3.0]], dtype=np.float64)

    # (a) Exact P2-1 fixture: dz=0.0 touches at (0,0,0) interior edge-to-edge -> FAIL (raw, SE3 1000mm, STL soup).
    v_touch = np.vstack([v1, v2])
    v_touch_soup, f_touch_soup = _stl_soup(v_touch, f_pair)
    rot_e, trans_e = _random_se3(21701, t_norm=1000.0)
    for vi, fi in (
        (v_touch, f_pair),
        (v_touch_soup, f_touch_soup),
        (_apply_se3_pts(rot_e, trans_e, v_touch), f_pair),
    ):
        qc_touch = evaluate_frenum_palatal_extension_qc(
            vi, fi, relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
        )
        diag_touch = frenum_palatal_extension_diagnostics([qc_touch])
        assert qc_touch.mesh_topology_valid is False
        assert qc_touch.guide_volume_mm3 is None
        assert qc_touch.status == "FAIL" and qc_touch.passed is False
        assert qc_touch.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
        assert diag_touch["status"] == "FAIL" and diag_touch["passed"] is False

    # (b) +0.001 mm separation PASSES with volume 10.0; -0.001 mm penetration FAILS (both raw and SE3 1000mm).
    v_sep = np.vstack([v1, v2 + np.array([0.0, 0.0, 0.001], dtype=np.float64)])
    for vi in (v_sep, _apply_se3_pts(rot_e, trans_e, v_sep)):
        qc_sep = evaluate_frenum_palatal_extension_qc(
            vi, f_pair, relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
        )
        assert qc_sep.mesh_topology_valid is True and qc_sep.status == "PASS"
        assert qc_sep.guide_volume_mm3 == pytest.approx(10.0, abs=1e-11)
        assert frenum_palatal_extension_diagnostics([qc_sep])["status"] == "PASS"

    v_pen = np.vstack([v1, v2 + np.array([0.0, 0.0, -0.001], dtype=np.float64)])
    for vi in (v_pen, _apply_se3_pts(rot_e, trans_e, v_pen)):
        qc_pen = evaluate_frenum_palatal_extension_qc(
            vi, f_pair, relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0, thresholds=thr
        )
        assert qc_pen.mesh_topology_valid is False and qc_pen.status == "FAIL"
        assert qc_pen.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (c) Adversarial edge contacts: near-parallel (1e-7 rad) edge crossing & ridge-across-face (no vertex contact).
    ang = 1e-7
    v2_np = np.array([[-2.0, -2.0 * ang, 0.0], [2.0, 2.0 * ang, 0.0], [0.0, -1.0, 3.0], [0.0, 1.0, 3.0]], dtype=np.float64)
    c_np = v2_np.mean(axis=0)
    f2_np = f_tet.copy()
    if np.einsum("ij,ij->i", v2_np[f2_np[:, 0]] - c_np, np.cross(v2_np[f2_np[:, 1]] - c_np, v2_np[f2_np[:, 2]] - c_np)).sum() < 0.0:
        f2_np = f2_np[:, [0, 2, 1]]
    qc_np = evaluate_frenum_palatal_extension_qc(
        np.vstack([v1, v2_np]),
        np.vstack([f_tet, f2_np + 4]),
        relief_structures=(),
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
    )
    assert qc_np.mesh_topology_valid is False and qc_np.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    v_box, f_box = _closed_box_mesh(-1.0, 1.0, -1.0, 1.0, -2.0, 0.0)
    v_ridge = np.array([[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, -1.0, 3.0], [0.0, 1.0, 3.0]], dtype=np.float64)
    c_r = v_ridge.mean(axis=0)
    f_ridge = f_tet.copy()
    if np.einsum("ij,ij->i", v_ridge[f_ridge[:, 0]] - c_r, np.cross(v_ridge[f_ridge[:, 1]] - c_r, v_ridge[f_ridge[:, 2]] - c_r)).sum() < 0.0:
        f_ridge = f_ridge[:, [0, 2, 1]]
    qc_ridge = evaluate_frenum_palatal_extension_qc(
        np.vstack([v_box, v_ridge]),
        np.vstack([f_box, f_ridge + len(v_box)]),
        relief_structures=(),
        vibrating_line=None,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
    )
    assert qc_ridge.mesh_topology_valid is False and qc_ridge.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (d) P2-2: Explicit seed 16007 transformed-input volume oracle check (indexed & unwelded STL soup).
    v_05, f_05 = _closed_box_mesh(-12.0, 12.0, -10.0, 0.0, 0.0, 6.0)
    rot_07, trans_07 = _random_se3(16007, t_norm=1000.0)
    v_07 = _apply_se3_pts(rot_07, trans_07, v_05)
    vol_07_oracle = _exact_signed_volume_mm3(v_07, f_05)
    v_07_soup, f_07_soup = _stl_soup(v_07, f_05)
    for vi, fi in ((v_07, f_05), (v_07_soup, f_07_soup)):
        qc_07 = evaluate_frenum_palatal_extension_qc(
            vi, fi, relief_structures=(), vibrating_line=None, flange_edge_thickness_mm=1.5, flange_extension_depth_mm=10.0, thresholds=thr
        )
        assert qc_07.status == "PASS" and qc_07.passed is True and qc_07.failure_reasons == ()
        assert abs(qc_07.guide_volume_mm3 - vol_07_oracle) < 1e-11  # type: ignore[operator]
        assert abs(vol_07_oracle - 1440.0) < 1e-10
        assert frenum_palatal_extension_diagnostics([qc_07])["status"] == "PASS"


# =============================================================================
# 14. Audit V2160R3 Regressions (R5): P0-1 Vibrating-Line Exactness,
#     P1-1 Welded Original-Frame STL Soup Clearance, & P1-2 ReviewGraph Hardening
# =============================================================================


def _independent_exact_posterior_overextension_oracle(
    verts: np.ndarray,
    plane_pt: Tuple[float, float, float],
    normal_raw: Tuple[float, float, float],
) -> float:
    """Independent exact Fraction + 100-digit Decimal oracle for posterior over-extension."""
    pf = (Fraction(plane_pt[0]), Fraction(plane_pt[1]), Fraction(plane_pt[2]))
    nf = (Fraction(normal_raw[0]), Fraction(normal_raw[1]), Fraction(normal_raw[2]))
    n_sq = nf[0] * nf[0] + nf[1] * nf[1] + nf[2] * nf[2]
    assert n_sq > 0
    max_num = Fraction(0)
    for row in verts:
        vx, vy, vz = Fraction(float(row[0])), Fraction(float(row[1])), Fraction(float(row[2]))
        num = (pf[0] - vx) * nf[0] + (pf[1] - vy) * nf[1] + (pf[2] - vz) * nf[2]
        if num > max_num:
            max_num = num
    if max_num <= 0:
        return 0.0
    val_sq = (max_num * max_num) / n_sq
    with localcontext() as ctx:
        ctx.prec = 100
        return float((Decimal(val_sq.numerator) / Decimal(val_sq.denominator)).sqrt())


def _load_build_review_graph():
    try:
        from ImplantVNLib.logic.workflow_gate import build_review_graph

        return build_review_graph
    except ModuleNotFoundError as exc:
        if exc.name != "pydicom":
            raise
        import importlib.util as ilu

        wg_path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "workflow_gate.py"
        wg_spec = ilu.spec_from_file_location("workflow_gate_standalone", wg_path)
        assert wg_spec is not None and wg_spec.loader is not None
        wg_mod = ilu.module_from_spec(wg_spec)
        sys.modules[wg_spec.name] = wg_mod
        wg_spec.loader.exec_module(wg_mod)
        return wg_mod.build_review_graph


def test_17_r5_p0_1_recentering_and_tangential_lever_arm_vibrating_line_exactness() -> None:
    """AUDIT_V2160R3 P0-1: Zero false passes and zero false failures across all 64 trials of
    Repro A (L=1e9 recentering) and all 64 trials of Repro B (5e8 tangential lever arm) in
    both core and chairside diagnostics.
    """
    thr = FrenumPalatalThresholds(0.0, 0.5, 0.5, 1.5, 12.0)
    ceiling = 0.5 + 1e-9

    # (a) Repro A: L=1e9, h=10.0 tetrahedron across seeds 21600..21631 x delta in {0.500000005, 0.499999995}.
    v_tet = np.array(
        [[0.0, 0.0, 0.0], [1e9, 0.0, 0.0], [0.51234567e9, 10.0, 0.0], [0.39e9, 2.5, 1.2e8]],
        dtype=np.float64,
    )
    f_tet = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)

    for seed in range(21600, 21632):
        rot, trans = _random_se3(seed, t_norm=1000.0)
        verts = _apply_se3_pts(rot, trans, v_tet)
        n_arr = rot @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        n_vec = (float(n_arr[0]), float(n_arr[1]), float(n_arr[2]))
        for delta in (0.500000005, 0.499999995):
            pt_arr = verts[0] + delta * np.asarray(n_vec, dtype=np.float64)
            pt = (float(pt_arr[0]), float(pt_arr[1]), float(pt_arr[2]))
            oracle = _independent_exact_posterior_overextension_oracle(verts, pt, n_vec)
            exp_passed = oracle <= ceiling
            exp_status = "PASS" if exp_passed else "FAIL"
            exp_reasons = () if exp_passed else ("POSTERIOR_VIBRATING_LINE_OVEREXTENSION",)
            # Verify delta=0.500000005 strictly fails and delta=0.499999995 strictly passes.
            assert exp_passed is (delta < 0.5)

            vib = VibratingLinePlaneSpec(pt, n_vec, True)
            qc = evaluate_frenum_palatal_extension_qc(
                verts,
                f_tet,
                relief_structures=(),
                vibrating_line=vib,
                flange_edge_thickness_mm=2.0,
                flange_extension_depth_mm=5.0,
                thresholds=thr,
                case_id=f"R5-REPROA-{seed}",
            )
            diag = frenum_palatal_extension_diagnostics([qc])
            assert qc.posterior_palatal_overextension_mm == oracle
            assert (qc.status, qc.passed, qc.failure_reasons) == (exp_status, exp_passed, exp_reasons)
            assert (diag["overall_status"], diag["passed"]) == (exp_status, exp_passed)
            assert diag["max_posterior_palatal_overextension_mm_overall"] == oracle

            # Verify STL-soup and extreme power-of-2 scaled normals on seed=21605 (audit false-PASS witness).
            if seed == 21605:
                vs, fs = _stl_soup(verts, f_tet)
                for scale_pow in (1.0, float(2**600), math.ldexp(1.0, -800)):
                    n_scaled = (n_vec[0] * scale_pow, n_vec[1] * scale_pow, n_vec[2] * scale_pow)
                    qc_sc = evaluate_frenum_palatal_extension_qc(
                        vs,
                        fs,
                        relief_structures=(),
                        vibrating_line=VibratingLinePlaneSpec(pt, n_scaled, True),
                        flange_edge_thickness_mm=2.0,
                        flange_extension_depth_mm=5.0,
                        thresholds=thr,
                        case_id="R5-REPROA-SOUP",
                    )
                    assert qc_sc.posterior_palatal_overextension_mm == oracle
                    assert (qc_sc.status, qc_sc.passed, qc_sc.failure_reasons) == (exp_status, exp_passed, exp_reasons)

    # (b) Repro B: 10x10x10 mm box near origin + 5e8 tangential lever arm across seeds 21600..21631.
    v_box, f_box = _closed_box_mesh(0.0, 10.0, 0.0, 10.0, 0.0, 10.0)
    for seed in range(21600, 21632):
        rot, trans = _random_se3(seed, t_norm=10.0)
        verts = _apply_se3_pts(rot, trans, v_box)
        n_arr = rot @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        n_vec = (float(n_arr[0]), float(n_arr[1]), float(n_arr[2]))
        tangential = rot @ np.array([0.0, 5e8, 0.0], dtype=np.float64)
        for delta in (0.500000005, 0.499999995):
            pt_arr = verts[0] + delta * n_arr + tangential
            pt = (float(pt_arr[0]), float(pt_arr[1]), float(pt_arr[2]))
            oracle = _independent_exact_posterior_overextension_oracle(verts, pt, n_vec)
            exp_passed = oracle <= ceiling
            exp_status = "PASS" if exp_passed else "FAIL"
            exp_reasons = () if exp_passed else ("POSTERIOR_VIBRATING_LINE_OVEREXTENSION",)

            qc = evaluate_frenum_palatal_extension_qc(
                verts,
                f_box,
                relief_structures=(),
                vibrating_line=VibratingLinePlaneSpec(pt, n_vec, True),
                flange_edge_thickness_mm=2.0,
                flange_extension_depth_mm=5.0,
                thresholds=thr,
                case_id=f"R5-REPROB-{seed}",
            )
            diag = frenum_palatal_extension_diagnostics([qc])
            assert qc.posterior_palatal_overextension_mm == oracle
            assert (qc.status, qc.passed, qc.failure_reasons) == (exp_status, exp_passed, exp_reasons)
            assert (diag["overall_status"], diag["passed"]) == (exp_status, exp_passed)
            assert diag["max_posterior_palatal_overextension_mm_overall"] == oracle

    # (c) Zero-threshold tangential lever-arm sign boundary (thr_max_post_over == 0.0, ceiling == 1e-9).
    thr_zero = FrenumPalatalThresholds(0.0, 0.5, 0.0, 1.5, 12.0)
    rot_z, trans_z = _random_se3(21620, t_norm=10.0)
    verts_z = _apply_se3_pts(rot_z, trans_z, v_box)
    n_z = tuple(float(x) for x in (rot_z @ np.array([1.0, 0.0, 0.0], dtype=np.float64)))
    tang_z = rot_z @ np.array([0.0, 5e8, 0.0], dtype=np.float64)
    for delta_z in (5e-8, -5e-8):
        pt_z_arr = verts_z[0] + delta_z * np.asarray(n_z, dtype=np.float64) + tang_z
        pt_z = (float(pt_z_arr[0]), float(pt_z_arr[1]), float(pt_z_arr[2]))
        oracle_z = _independent_exact_posterior_overextension_oracle(verts_z, pt_z, n_z)
        exp_pass_z = oracle_z <= 1e-9
        qc_z = evaluate_frenum_palatal_extension_qc(
            verts_z,
            f_box,
            relief_structures=(),
            vibrating_line=VibratingLinePlaneSpec(pt_z, n_z, True),
            flange_edge_thickness_mm=2.0,
            flange_extension_depth_mm=5.0,
            thresholds=thr_zero,
        )
        assert qc_z.posterior_palatal_overextension_mm == oracle_z
        assert qc_z.passed is exp_pass_z


def test_18_r5_p1_1_welded_stl_soup_original_frame_monotonic_clearance() -> None:
    """AUDIT_V2160R3 P1-1: Original-frame recheck inside the roundoff band MUST evaluate on the
    welded closed mesh v_welded_lps[f_topo] (never switching to unwelded open STL soup v_arr[f_arr]).
    """
    v_box, f_box = _closed_box_mesh(0.0, 5e8, 0.0, 5e8, 0.0, 5e8)
    v_soup_base, f_soup = _stl_soup(v_box, f_box)
    thr = FrenumPalatalThresholds(0.0, 0.5, 0.0, 1.5, 12.0)

    def _query_y(vs: np.ndarray, yq: float, req: float = 0.5) -> FrenumPalatalExtensionQC:
        pt = (2.5e8, yq, 2.5e8)
        spec = AnatomicalReliefPolylineSpec("MNT-SOUP", "mental_nerve_emergence", (pt, pt), req)
        return evaluate_frenum_palatal_extension_qc(
            vs,
            f_soup,
            relief_structures=[spec],
            vibrating_line=None,
            flange_edge_thickness_mm=2.0,
            flange_extension_depth_mm=5.0,
            thresholds=FrenumPalatalThresholds(0.0, req, 0.0, 1.5, 12.0),
        )

    # (a) dy = -0.1 mm on the two y=0 front-face triangles (faces 4, 5 -> vertices 12..17).
    # Welded front-face y at (2.5e8, *, 2.5e8) is -1/24 = -0.041666666666666664 mm.
    vs_neg = v_soup_base.copy()
    vs_neg[12:18, 1] -= 0.1
    qc_neg_out = _query_y(vs_neg, -0.54169)
    qc_neg_in = _query_y(vs_neg, -0.54167)
    qc_neg_in_fail = _query_y(vs_neg, -0.541663)
    qc_neg_out_fail = _query_y(vs_neg, -0.54166)
    assert qc_neg_out.mesh_topology_valid is True and qc_neg_in.mesh_topology_valid is True
    assert qc_neg_out.status == "PASS" and qc_neg_out.passed is True
    assert qc_neg_in.status == "PASS" and qc_neg_in.passed is True
    assert qc_neg_in_fail.status == "FAIL" and qc_neg_in_fail.failure_reasons == ("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",)
    assert qc_neg_out_fail.status == "FAIL" and qc_neg_out_fail.failure_reasons == ("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",)
    assert qc_neg_out.min_mental_emergence_clearance_mm == pytest.approx(0.54169 - 1.0 / 24.0, abs=1e-7)
    assert qc_neg_in.min_mental_emergence_clearance_mm == pytest.approx(0.54167 - 1.0 / 24.0, abs=1e-12)
    assert qc_neg_in_fail.min_mental_emergence_clearance_mm == pytest.approx(0.541663 - 1.0 / 24.0, abs=1e-12)
    assert qc_neg_out_fail.min_mental_emergence_clearance_mm == pytest.approx(0.54166 - 1.0 / 24.0, abs=1e-7)
    # Moving 20 nm closer (-0.54169 -> -0.54167) decreases clearance smoothly by ~20 nm (zero 58.35 um jump!).
    step_20nm = qc_neg_out.min_mental_emergence_clearance_mm - qc_neg_in.min_mental_emergence_clearance_mm  # type: ignore[operator]
    assert step_20nm == pytest.approx(2e-5, abs=5e-8)

    # Monotonic sweep across both sides of the roundoff band and the 0.5 mm threshold for dy = -0.1 mm.
    ys_neg = [-0.54160, -0.54165, -0.54166, -0.54166667, -0.54167, -0.54168, -0.54169, -0.54172, -0.54180]
    dists_neg = [_query_y(vs_neg, yq).min_mental_emergence_clearance_mm for yq in ys_neg]
    for d_closer, d_farther in zip(dists_neg, dists_neg[1:]):
        assert d_closer is not None and d_farther is not None
        assert d_farther > d_closer

    # (b) dy = +0.1 mm on the two y=0 front-face triangles (welded front-face y at center is +1/24 mm).
    vs_pos = v_soup_base.copy()
    vs_pos[12:18, 1] += 0.1
    qc_pos_in = _query_y(vs_pos, -0.45833)
    qc_pos_out = _query_y(vs_pos, -0.458355)
    assert qc_pos_in.status == "FAIL" and qc_pos_in.failure_reasons == ("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",)
    assert qc_pos_out.status == "PASS" and qc_pos_out.passed is True
    assert qc_pos_in.min_mental_emergence_clearance_mm == pytest.approx(0.45833 + 1.0 / 24.0, abs=1e-12)
    assert qc_pos_out.min_mental_emergence_clearance_mm == pytest.approx(0.458355 + 1.0 / 24.0, abs=1e-7)
    # Moving farther (-0.45833 -> -0.458355) MUST strictly increase measured clearance by ~25 nm!
    step_25nm = qc_pos_out.min_mental_emergence_clearance_mm - qc_pos_in.min_mental_emergence_clearance_mm  # type: ignore[operator]
    assert step_25nm == pytest.approx(2.5e-5, abs=5e-8)

    ys_pos = [-0.45828, -0.45832, -0.45833, -0.45833333, -0.45834, -0.458355, -0.45838, -0.45845]
    dists_pos = [_query_y(vs_pos, yq).min_mental_emergence_clearance_mm for yq in ys_pos]
    for d_closer, d_farther in zip(dists_pos, dists_pos[1:]):
        assert d_closer is not None and d_farther is not None
        assert d_farther > d_closer

    # (c) Buried query inside welded mesh with req < roundoff MUST trigger _original_polyline_clearance
    # on the closed welded mesh and return exact 0.0 mm FAIL (never open-soup winding leakage).
    qc_buried_band = _query_y(vs_pos, 0.08, req=2e-6)
    assert qc_buried_band.status == "FAIL" and qc_buried_band.min_mental_emergence_clearance_mm == 0.0

    # (d) Vibrating-line over-extension on displaced STL soup uses welded vertex cluster means.
    # Corner (5e8, 0, 5e8) (corner 5) has 4 incident faces, 2 shifted by dy = -0.1 -> welded y = -0.05 mm.
    vib_weld = VibratingLinePlaneSpec(
        plane_point_lps=(2.5e8, 0.45, 2.5e8),
        anterior_normal_lps=(0.0, 1.0, 0.0),
        enforce_posterior_limit=True,
    )
    qc_vib_weld = evaluate_frenum_palatal_extension_qc(
        vs_neg,
        f_soup,
        relief_structures=(),
        vibrating_line=vib_weld,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=5.0,
        thresholds=thr,
    )
    assert qc_vib_weld.posterior_palatal_overextension_mm == pytest.approx(0.50, abs=1e-12)


def test_19_r5_p1_2_review_graph_mro_descriptors_events_and_artifact_tampering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT_V2160R3 P1-2: Reject descriptor shadowing across ReviewGraph.__mro__ & Artifact.__mro__,
    overridden __getattribute__/__getattr__/__dict__, non-list/corrupt _events, EvilStr keys in a,
    and tampered Artifact items, while preserving valid clinical ReviewGraph workflows read-only.
    """
    build_review_graph = _load_build_review_graph()
    v, f, relief, vib, thr = _maxillary_pass_fixture()
    qc = evaluate_frenum_palatal_extension_qc(
        v,
        f,
        relief_structures=relief,
        vibrating_line=vib,
        flange_edge_thickness_mm=2.0,
        flange_extension_depth_mm=8.0,
        thresholds=thr,
    )

    class EvilStr(str):
        pass

    class NonDataTrapDescriptor:
        def __get__(self, obj, objtype=None):  # pragma: no cover - must NEVER execute
            pytest.fail("injected non-data descriptor executed")

    # 1. Positive baseline: mandible, maxilla, both, plus valid clinician transitions & cascade supersede.
    for pathway, exp_count in (("mandible", 13), ("maxilla", 13), ("both", 14)):
        g_ok = build_review_graph(pathway)
        assert len(g_ok.a) == exp_count and len(g_ok.log) == exp_count
        snap_ok = deepcopy((g_ok.a, g_ok.log, g_ok.events()))
        diag_ok = frenum_palatal_extension_diagnostics([qc], case_tag=f"RG-{pathway}", review_graph=g_ok)
        assert diag_ok["status"] == "PASS" and diag_ok["review_graph_attached"] is True
        assert diag_ok["review_graph_mutated"] is False
        assert (g_ok.a, g_ok.log, g_ok.events()) == snap_ok

    g_flow = build_review_graph("mandible")
    g_flow.transition("case_intake", "under_review", by="BS. Minh", note="create")
    g_flow.transition("case_intake", "approved", by="BS. Minh", note="duyệt hồ sơ")
    g_flow.new_version("case_intake", by="BS. Minh")
    snap_flow = deepcopy((g_flow.a, g_flow.log, g_flow.events()))
    diag_flow = frenum_palatal_extension_diagnostics([qc], review_graph=g_flow)
    assert diag_flow["status"] == "PASS" and (g_flow.a, g_flow.log, g_flow.events()) == snap_flow

    def _assert_reject(graph_obj: object) -> None:
        with pytest.raises(FrenumPalatalExtensionStepError, match="review_graph:"):
            frenum_palatal_extension_diagnostics([qc], review_graph=graph_obj)

    # 2. Exact P1-2 descriptor attacks on ReviewGraph._log_entries, ReviewGraph.a, and all _GRAPH_FIELDS!
    g_desc = build_review_graph("mandible")
    for field_name in tuple(vars(g_desc)):
        for injected in (
            property(lambda self: [] if field_name != "a" else {}),
            property(lambda self: pytest.fail(f"property {field_name} executed")),
            NonDataTrapDescriptor(),
            "class_attr_shadow",
        ):
            with monkeypatch.context() as mp:
                mp.setattr(ReviewGraph, field_name, injected, raising=False)
                _assert_reject(g_desc)

    # 3. Overridden ReviewGraph.__getattribute__ / __getattr__ / Artifact descriptors.
    with monkeypatch.context() as mp:
        mp.setattr(ReviewGraph, "__getattribute__", lambda self, name: object.__getattribute__(self, name))
        _assert_reject(g_desc)
    with monkeypatch.context() as mp:
        mp.setattr(ReviewGraph, "__getattr__", lambda self, name: None, raising=False)
        _assert_reject(g_desc)
    with monkeypatch.context() as mp:
        mp.setattr(Artifact, "__getattribute__", lambda self, name: object.__getattribute__(self, name))
        _assert_reject(g_desc)
    for art_field in ("id", "kind", "version", "state", "depends_on"):
        with monkeypatch.context() as mp:
            mp.setattr(Artifact, art_field, property(lambda self: pytest.fail("Artifact property executed")), raising=False)
            _assert_reject(g_desc)

    # 4. Corrupt / desynced _events & cross-graph _AuditLogList owner swap.
    for bad_events in (None, (), {}, "bad", [], [None] * 13):
        g_ev = build_review_graph("mandible")
        g_ev._events = bad_events  # type: ignore[assignment]
        _assert_reject(g_ev)

    g_ev_tamper = build_review_graph("mandible")
    g_ev_tamper._events[0] = dict(g_ev_tamper._events[0], by="forged_actor")
    _assert_reject(g_ev_tamper)

    g_ev_key = build_review_graph("mandible")
    ev0 = dict(g_ev_key._events[0])
    t_val = ev0.pop("t")
    ev0[EvilStr("t")] = t_val
    g_ev_key._events[0] = ev0
    _assert_reject(g_ev_key)

    g_swap_a = build_review_graph("mandible")
    g_swap_b = build_review_graph("mandible")
    g_swap_a._log_entries = g_swap_b._log_entries
    _assert_reject(g_swap_a)

    # 5. EvilStr keys and tampered Artifact entries in g.a!
    g_evil_add = build_review_graph("mandible")
    g_evil_add.a[EvilStr("forged")] = "bad"  # type: ignore[assignment]
    _assert_reject(g_evil_add)

    g_evil_swap = build_review_graph("mandible")
    art_ci = g_evil_swap.a.pop("case_intake")
    g_evil_swap.a[EvilStr("case_intake")] = art_ci
    spec_ci = g_evil_swap._artifact_specs.pop("case_intake")
    g_evil_swap._artifact_specs[EvilStr("case_intake")] = spec_ci
    _assert_reject(g_evil_swap)

    g_bad_art_val = build_review_graph("mandible")
    g_bad_art_val.a["case_intake"] = "bad"  # type: ignore[assignment]
    _assert_reject(g_bad_art_val)

    for attr_k, bad_v in (
        ("id", "other_id"),
        ("id", EvilStr("case_intake")),
        ("kind", "forged_kind"),
        ("kind", EvilStr("intake")),
        ("version", 0),
        ("version", True),
        ("state", "forged_state"),
        ("state", EvilStr("draft_ai")),
        ("depends_on", ()),
        ("depends_on", ["nonexistent_dep"]),
        ("depends_on", [EvilStr("fdi_site")]),
    ):
        g_art_t = build_review_graph("mandible")
        object.__setattr__(g_art_t.a["case_intake"], attr_k, bad_v)
        _assert_reject(g_art_t)

    g_art_extra = build_review_graph("mandible")
    object.__getattribute__(g_art_extra.a["case_intake"], "__dict__")["extra"] = 1
    _assert_reject(g_art_extra)

    # Forged cyclic dependency even when _artifact_specs and _events are co-mutated.
    g_cycle = build_review_graph("mandible")
    g_cycle.a["case_intake"].depends_on = ["fdi_site"]
    g_cycle._artifact_specs["case_intake"] = ("intake", ("fdi_site",))
    g_cycle._events[0] = dict(g_cycle._events[0], depends_on=("fdi_site",))
    _assert_reject(g_cycle)


@pytest.fixture
def r6_qc() -> FrenumPalatalExtensionQC:
    vertices, faces = _closed_box_mesh(0, 10, 0, 10, 0, 10)
    qc = evaluate_frenum_palatal_extension_qc(
        vertices, faces, relief_structures=[],
        vibrating_line=VibratingLinePlaneSpec((0.2, 0.0, 0.0), (1.0, 0.0, 0.0)),
        flange_edge_thickness_mm=2.0, flange_extension_depth_mm=8.0,
        thresholds=_base_thresholds(max_posterior_palatal_overextension_mm=0.5),
    )
    assert qc.status == "PASS"
    return qc


@pytest.mark.parametrize("field", ["a", "_artifact_specs", "_version_bump_ns", "_chain_bindings"])
def test_20_r6_reject_keys_before_comparison(r6_qc, field):
    g = _load_build_review_graph()("mandible")

    class K(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            g._events.clear()
            return str.__eq__(self, other)

    if field == "a":
        g.a[K("case_intake")] = g.a.pop("case_intake")
    elif field == "_artifact_specs":
        g._artifact_specs[K("case_intake")] = g._artifact_specs.pop("case_intake")
    elif field == "_version_bump_ns":
        g._version_bump_ns[K("case_intake")] = 1
    else:
        g._chain_bindings[((K("case_intake"), 1),)] = {}
    before = deepcopy(g._events)
    assert len(before) == 13
    with pytest.raises(FrenumPalatalExtensionStepError, match="review_graph:"):
        frenum_palatal_extension_diagnostics([r6_qc], review_graph=g)
    assert len(g._events) == len(g.log) == 13
    assert g._events == before


def test_21_r6_reject_shadowed_audit_owner_without_invoking_descriptor(r6_qc, monkeypatch):
    g = _load_build_review_graph()("mandible")
    foreign = ReviewGraph()
    log = g.log
    before = deepcopy(g._events)

    def trap(*args):
        pytest.fail("an audit log hook ran during inspection")

    for name, hook in (("_owner", property(lambda self: foreign)), ("_owner", property(trap)),
                       ("__getattribute__", trap), ("__getattr__", trap),
                       ("__len__", trap), ("__iter__", trap)):
        with monkeypatch.context() as mp:
            mp.setattr(type(log), name, hook, raising=False)
            with pytest.raises(FrenumPalatalExtensionStepError, match="review_graph:"):
                frenum_palatal_extension_diagnostics([r6_qc], review_graph=g)
        assert log._owner is g and g._events == before and not foreign._events


@pytest.mark.parametrize("change", [
    "version", "state", "unknown", "manual", "from", "anchor", "cascade", "missing_cascade",
])
def test_22_r6_reject_inconsistent_history(r6_qc, change):
    g = _load_build_review_graph()("mandible")
    if change == "version":
        g.a["case_intake"].version = 2
        assert g.version_anchor("case_intake", 2) is None
    elif change == "state":
        g.a["case_intake"].state = "rejected"
    elif change in ("unknown", "manual", "from"):
        g.transition("case_intake", "under_review", by="BS. Minh")
        if change == "from":
            g._events[-1]["from"] = g.log[-1]["from"] = "edited_by_clinician"
        else:
            g._events[-1]["op"] = change
    else:
        g.new_version("case_intake", by="BS. Minh")
        if change == "anchor":
            g.new_version("case_intake", by="BS. Minh")
            g._events[13]["version"] = 3  # Corrupt only the intermediate anchor.
        elif change == "missing_cascade":
            removed = g._events.pop()
            g.log.pop()
            assert removed["op"] == "cascade_superseded"
            g.a[removed["artifact"]].state = removed["from"]
        else:
            assert g._events[-1]["op"] == "cascade_superseded"
            g._events[-1]["version"] += 1
    before = deepcopy((g.a, list(g.log), g._events))
    with pytest.raises(FrenumPalatalExtensionStepError, match="review_graph:"):
        frenum_palatal_extension_diagnostics([r6_qc], review_graph=g)
    assert (g.a, g.log, g._events) == before


def test_23_r6_replay_preserves_versions_transitions_and_copies(r6_qc):
    build = _load_build_review_graph()
    g = build("mandible")
    g.transition("case_intake", "under_review", by="BS. Minh", note="new version 2")
    transitioned = deepcopy(g)
    g.new_version("case_intake", by="BS. Minh")
    g._log("case_intake", "edited_by_clinician", "edited_by_clinician", "edit", "BS. Minh")
    g.new_version("case_intake", by="system", state="draft_ai")
    assert all(g.version_anchor("case_intake", v) for v in (1, 2, 3))
    assert g.bind_chain_decision(
        "case_intake", decision_kinds=frozenset(), payload_digest="digest", approved_scope=None,
        decision_seal="seal", decided_ns=1, mode="clinician",
    )
    imported = ReviewGraph()
    imported.add(Artifact("existing", "volume", version=4))
    imported.new_version("existing", by="BS. Minh")
    for graph in (ReviewGraph(), build("maxilla"), build("both"), transitioned, g, deepcopy(g), imported):
        before = deepcopy(vars(graph))
        identities = {key: id(value) for key, value in vars(graph).items()}
        diag = frenum_palatal_extension_diagnostics([r6_qc], review_graph=graph)
        assert diag["status"] == "PASS" and diag["review_graph_mutated"] is False
        assert vars(graph) == before and graph.log._owner is graph
        assert {key: id(value) for key, value in vars(graph).items()} == identities
    assert frenum_palatal_extension_diagnostics([r6_qc], review_graph=None)["review_graph_attached"] is False
