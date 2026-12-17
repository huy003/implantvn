"""V2-147 (BSP-M4-09) — Guided Bone Regeneration (GBR) Tenting-Screw Purchase,
Membrane Dome Space-Maintenance & Implant Dehiscence Coverage QC Test Suite.

Covers:
1. Analytical 2-screw & 3-screw horizontal buccal GBR dome PASS (stadium footprint, sloped
   3-screw triangle dome exact barycentric graft thickness, 3-screw collinear ridge span,
   and concave L-shaped buccal dehiscence bone defect).
2. Insufficient bone purchase FAIL (shallow purchase, short screw stopping before bone,
   and screw missing bone completely with None standoff).
3. Distal/lingual cortex over-penetration FAIL + bicortical fossa reentry shaft-length
   conservation law.
4. Tenting height too low (flush/buried) & too high (flap-tension risk) FAIL.
5. Continuous 3D cylinder-to-polyline-segment obstacle clearance FAIL across all 6 obstacle
   kinds (planned_implant, tooth_root, ian_canal, mental_foramen, sinus_floor, incisive_canal),
   including midpoint-only perforation of a 40 mm single-segment polyline and exact flat-tip
   cylinder vs canal clearance.
6. Crossing/skew inter-screw 3D cylinder collision & parallel crowding FAIL.
7. Excessive unsupported adjacent screw-head span FAIL & insufficient screw count FAIL.
8. Uncovered defect target FAIL (outside footprint, insufficient thickness, protruding outside
   dome, and opposite-side lingual target occluded by solid bone).
9. Unwelded 36-vertex STL-soup valid PASS vs unwelded inverted STL-soup, open mesh,
   non-manifold T-edge, inconsistent winding, pinch-vertex, degenerate face, and
   self-intersecting funnel MESH_TOPOLOGY_INVALID FAIL.
10. 16x SE(3) 1000 mm invariance (< 1e-11), ray-on-shared-edge/vertex solid-angle stability,
    scale-aware ULP boundary (1e-9 * max(1.0, abs(thr))) across 16 SE(3) poses, and full
    permutation invariance across screws, targets, obstacles, and mesh faces/vertices.
11. 1e200 / 1e-300 axis safety, NaN/Inf/bool/1e200/10**400/uint64/subclass container hardening,
    and NFC/NFD/NFKC duplicate identifier rejection.
12. Tamper-proof & monkeypatch-proof diagnostics (forged PASS, metric nudge, broken length
    conservation, EvilStr values & __dict__ keys, @property subclass & class descriptor
    injection, monkeypatched .validate() + ivn.phi_f06_guard + json.dumps, zero regex dup).
13. Zero-echo PHI / DICOM PS3.15 / F06 rejection + clean Vietnamese ("Hàm dưới: răng 46")
    allowlist + ReviewGraph 100% immutability.
14. Real anonymized BlueSky cases (real_lower & real_upper) smoke via get_real_bundle(case_key).
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
from dataclasses import replace
import itertools
import json
import math
import os
from pathlib import Path
import sys
import unicodedata
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SLICER_LIB_PARENT) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB_PARENT))

import ivn.gbr_tenting_qc as gbr_mod
import ivn.phi_f06_guard as guard_mod
from ivn.gbr_tenting_qc import (
    DefectCoverageMeasurement,
    DefectCoverageTargetSpec,
    GBR_ALLOWED_OBSTACLE_KINDS,
    GBR_TENTING_FAILURE_REASONS,
    GbrObstaclePolylineSpec,
    GbrTentingQC,
    GbrTentingQCError,
    GbrTentingThresholds,
    TentingScrewMeasurement,
    TentingScrewSpec,
    evaluate_gbr_tenting_qc,
)
from ivn.review import Artifact, ReviewError, ReviewGraph

try:
    from ImplantVNLib.logic.gbr_tenting_step import (
        GbrTentingStepError,
        gbr_tenting_diagnostics,
    )
    import ImplantVNLib.logic.gbr_tenting_step as step_mod
except ModuleNotFoundError as _exc:
    if _exc.name != "pydicom":
        raise
    import importlib.util as _ilu

    _step_path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "gbr_tenting_step.py"
    _step_spec = _ilu.spec_from_file_location("gbr_tenting_step_standalone", _step_path)
    assert _step_spec is not None and _step_spec.loader is not None
    step_mod = _ilu.module_from_spec(_step_spec)  # type: ignore[assignment]
    _step_spec.loader.exec_module(step_mod)
    GbrTentingStepError = step_mod.GbrTentingStepError
    gbr_tenting_diagnostics = step_mod.gbr_tenting_diagnostics


# =============================================================================
# Adversarial Subclasses & Analytic Mesh / SE(3) Fixtures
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


def _closed_box_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Outward-oriented watertight 8-vertex, 12-triangle rectangular bone block."""
    verts = np.array(
        [
            [x0, y0, z0],  # 0
            [x1, y0, z0],  # 1
            [x1, y1, z0],  # 2
            [x0, y1, z0],  # 3
            [x0, y0, z1],  # 4
            [x1, y0, z1],  # 5
            [x1, y1, z1],  # 6
            [x0, y1, z1],  # 7
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # -Z bottom
            [4, 5, 6],
            [4, 6, 7],  # +Z top
            [0, 1, 5],
            [0, 5, 4],  # -Y lingual
            [2, 3, 7],
            [2, 7, 6],  # +Y buccal
            [1, 2, 6],
            [1, 6, 5],  # +X
            [3, 0, 4],
            [3, 4, 7],  # -X
        ],
        dtype=np.int64,
    )
    return verts, faces


def _concave_l_dehiscence_bone_mesh() -> Tuple[np.ndarray, np.ndarray]:
    """Watertight outward-oriented concave L-shaped alveolar ridge with coronal buccal dehiscence.

    Cross-section in (Y, Z) extruded along X in [-10, 10]:
    - Basal bone (Z in [-6, 0]): full width Y in [-8, 0].
    - Coronal crest (Z in [0, 6]): recessed buccal dehiscence step at Y in [-8, -3]
      (leaving a 3 mm deep x 6 mm tall buccal bone defect in Y in [-3, 0], Z in [0, 6]!).
    """
    poly_yz = [
        (-8.0, -6.0),  # 0 lingual-apical
        (0.0, -6.0),   # 1 buccal-apical
        (0.0, 0.0),    # 2 buccal defect ledge
        (-3.0, 0.0),   # 3 concave inner corner
        (-3.0, 6.0),   # 4 recessed buccal crest
        (-8.0, 6.0),   # 5 lingual crest
    ]
    n = len(poly_yz)
    verts_list: List[List[float]] = []
    for x in (-10.0, 10.0):
        for y, z in poly_yz:
            verts_list.append([x, y, z])
    verts = np.asarray(verts_list, dtype=np.float64)

    # CCW polygon triangulation in (Y, Z): basal rectangle (0,1,2,3) + coronal rectangle (0,3,4,5).
    cap_tris = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)]
    faces_list: List[List[int]] = []
    # -X cap (outward normal = -X -> reverse CCW in YZ)
    for a, b, c in cap_tris:
        faces_list.append([a, c, b])
    # +X cap (outward normal = +X -> keep CCW in YZ)
    for a, b, c in cap_tris:
        faces_list.append([n + a, n + b, n + c])
    # Side walls around perimeter
    for k in range(n):
        kn = (k + 1) % n
        a0, b0 = k, kn
        a1, b1 = n + k, n + kn
        # Along +X x edge_CCW: outward normal in YZ is (dz, -dy) -> [a0, b0, b1], [a0, b1, a1]
        faces_list.append([a0, b0, b1])
        faces_list.append([a0, b1, a1])
    return verts, np.asarray(faces_list, dtype=np.int64)


def _random_se3(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    rot = q * d
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] *= -1.0
    t_dir = rng.standard_normal(3)
    t_dir /= np.linalg.norm(t_dir)
    return rot, t_dir * float(t_norm)


def _se3_pt(rot: np.ndarray, trans: np.ndarray, pt: Sequence[float]) -> Tuple[float, float, float]:
    p = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(p[0]), float(p[1]), float(p[2]))


def _se3_vec(rot: np.ndarray, vec: Sequence[float]) -> Tuple[float, float, float]:
    v = rot @ np.asarray(vec, dtype=np.float64)
    return (float(v[0]), float(v[1]), float(v[2]))


def _base_thresholds(**overrides: Any) -> GbrTentingThresholds:
    kw: dict[str, Any] = {
        "min_tenting_screws": 2,
        "min_intraosseous_purchase_mm": 3.5,
        "max_apical_overpenetration_mm": 0.25,
        "min_tenting_dome_height_mm": 1.5,
        "max_tenting_dome_height_mm": 4.5,
        "min_obstacle_clearance_mm": 1.5,
        "min_inter_screw_clearance_mm": 2.0,
        "max_inter_screw_span_mm": 10.0,
    }
    kw.update(overrides)
    return GbrTentingThresholds(**kw)


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        try:
            if (cand / "real_lower" / "manifest.json").is_file() and (
                cand / "real_upper" / "manifest.json"
            ).is_file():
                return cand
        except OSError:
            continue
    return None


# =============================================================================
# 1. Analytical 2-Screw & 3-Screw Horizontal Buccal GBR Dome PASS
# =============================================================================


def test_01_analytical_2_screw_and_3_screw_horizontal_buccal_gbr_dome_pass() -> None:
    # Residual bone block: X in [-12, 12], Y in [-8, 0] (Y=0 buccal defect wall, Y=-8 lingual cortex), Z in [-6, 6].
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds()

    # (A) 2-screw horizontal buccal GBR dome: heads at Y=+3.0, X=-3.5 & +3.5, Z=0.0, axis=(0,-1,0), L=7.5 mm.
    # Exact analytical values:
    # - standoff = 3.0 mm, purchase = 4.5 mm, overpenetration = 0.0 mm
    # - inter-screw 3D cylinder clearance = 7.0 - 2*0.75 = 5.50 mm
    # - adjacent screw-head span = 7.00 mm
    # - defect target at (0.0, 0.0, 0.8) lies inside 2-screw stadium footprint (|z|=0.8 <= head_radius=1.5)
    #   with exact regenerated graft thickness = 3.0 - 0.0 = 3.00 mm (margin = +0.80 mm over required 2.20 mm)!
    screws_2 = [
        TentingScrewSpec("TS_1", (-3.5, 3.0, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 3.0),
        TentingScrewSpec("TS_2", (3.5, 3.0, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 3.0),
    ]
    targets_2 = [
        DefectCoverageTargetSpec("DEH_BUCCAL_1", (0.0, 0.0, 0.8), 2.20),
    ]
    obstacles_2 = [
        # Planned implant at X=0, Z in [-5, 4], Y=-4.0 (safety_radius=1.75) -> shaft at X=+-3.5, Y in [-4.5, 3.0]:
        # closest centerline distance in XY is |X|=3.5 -> clearance = 3.5 - 0.75 - 1.75 = 1.00? Wait: place screws at X=+-4.5:
        GbrObstaclePolylineSpec("IAN_46", "ian_canal", ((-10.0, -4.0, -5.5), (10.0, -4.0, -5.5)), 1.50),
    ]
    # Vertical clearance from horizontal screw shafts (Z=0, radius 0.75) to IAN at Z=-5.5 (safety 1.50):
    # Y-ranges overlap at Y=-4.0, so exact 3D cylinder-to-segment clearance = 5.5 - 0.75 - 1.50 = 3.25 mm!
    qc2 = evaluate_gbr_tenting_qc(
        screws_2,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        defect_targets=targets_2,
        obstacles=obstacles_2,
        thresholds=thr,
        case_id="GBR-46-2S",
    )
    assert qc2.status == "PASS" and qc2.passed is True and qc2.failure_reasons == ()
    assert qc2.mesh_topology_valid is True
    assert qc2.min_intraosseous_purchase_mm == pytest.approx(4.50, abs=1e-12)
    assert qc2.max_apical_overpenetration_mm == pytest.approx(0.0, abs=1e-12)
    assert qc2.min_tenting_standoff_mm == pytest.approx(3.00, abs=1e-12)
    assert qc2.max_tenting_standoff_mm == pytest.approx(3.00, abs=1e-12)
    assert qc2.min_inter_screw_clearance_mm == pytest.approx(5.50, abs=1e-12)
    assert qc2.max_inter_screw_span_mm == pytest.approx(7.00, abs=1e-12)
    assert qc2.min_obstacle_clearance_mm == pytest.approx(3.25, abs=1e-12)
    assert qc2.min_defect_graft_thickness_mm == pytest.approx(3.00, abs=1e-12)
    assert qc2.min_defect_thickness_margin_mm == pytest.approx(0.80, abs=1e-12)
    assert qc2.all_defects_covered is True

    diag2 = gbr_tenting_diagnostics(qc2, case_tag="GBR-2S")
    assert diag2["status"] == "PASS" and diag2["passed"] is True
    assert json.loads(json.dumps(diag2, allow_nan=False))["metrics"]["min_intraosseous_purchase_mm"] == pytest.approx(4.50)

    # (B) 3-screw sloped triangle horizontal buccal GBR dome over concave L-shaped buccal dehiscence defect!
    # Concave defect has recessed coronal buccal face at Y = -3.0 for Z in [0, 6], basal ledge at Y = 0.0 for Z in [-6, 0].
    v_conc, f_conc = _concave_l_dehiscence_bone_mesh()
    # Two apical screws into basal bone (Y <= 0) at (X=+-4.0, Y=+1.8, Z=-2.0) -> standoff=1.8, L=7.0 -> purchase=5.2!
    # One coronal screw into recessed crest (Y <= -3.0) at (X=0.0, Y=+0.6, Z=+3.0) -> standoff=3.6 (0.6 to -3.0!), L=8.0 -> purchase=4.4!
    # Notice canopy heights along +Y: h1 = h2 = +1.8 at Z=-2.0, h3 = +0.6 at Z=+3.0!
    # Upper support uses all three +Z rims (Z=-0.6, -0.6, 4.4). At Z=1.5 the
    # minimum coronal weight is (1.5+0.6)/5=0.42. The two basal weights are
    # 0.29 each, so the canopy is at Y=1.296, or 4.296 mm above Y=-3.
    screws_3 = [
        TentingScrewSpec("TS_AP_L", (-4.0, 1.8, -2.0), (0.0, -1.0, 0.0), 7.0, 0.70, 1.4, 1.8),
        TentingScrewSpec("TS_AP_R", (4.0, 1.8, -2.0), (0.0, -1.0, 0.0), 7.0, 0.70, 1.4, 1.8),
        TentingScrewSpec("TS_CR_M", (0.0, 0.6, 3.0), (0.0, -1.0, 0.0), 8.0, 0.70, 1.4, 3.6),
    ]
    targets_3 = [
        DefectCoverageTargetSpec("DEH_CREST", (0.0, -3.0, 1.5), 3.00),
    ]
    # Acute triangle side lengths: |AB| = 8.0, |AC| = |BC| = sqrt(4^2 + 1.2^2 + 5^2) = sqrt(42.44) = 6.51459899 -> max span = 8.00!
    qc3 = evaluate_gbr_tenting_qc(
        screws_3,
        bone_vertices_lps=v_conc,
        bone_faces=f_conc,
        defect_targets=targets_3,
        thresholds=thr,
        case_id="GBR-46-3S",
    )
    assert qc3.status == "PASS" and qc3.passed is True and qc3.failure_reasons == ()
    assert qc3.per_screw[0].measured_standoff_mm == pytest.approx(1.80, abs=1e-12)
    assert qc3.per_screw[0].intraosseous_purchase_mm == pytest.approx(5.20, abs=1e-12)
    assert qc3.per_screw[2].measured_standoff_mm == pytest.approx(3.60, abs=1e-12)
    assert qc3.per_screw[2].intraosseous_purchase_mm == pytest.approx(4.40, abs=1e-12)
    assert qc3.max_apical_overpenetration_mm == pytest.approx(0.0, abs=1e-12)
    assert qc3.max_inter_screw_span_mm == pytest.approx(8.00, abs=1e-12)
    assert qc3.min_defect_graft_thickness_mm == pytest.approx(4.296, abs=1e-12)
    assert qc3.min_defect_thickness_margin_mm == pytest.approx(1.296, abs=1e-12)

    # (C) 3-screw collinear ridge (-6, 0, +6): outer chord is 12 mm (> max_span 8.5 mm), but middle screw reduces
    # adjacent spans to 6.0 mm <= 8.5 mm -> MUST PASS!
    screws_col = [
        TentingScrewSpec("C1", (-6.0, 2.5, 0.0), (0.0, -1.0, 0.0), 7.0, 0.70, 1.4, 2.5),
        TentingScrewSpec("C2", (0.0, 2.5, 0.0), (0.0, -1.0, 0.0), 7.0, 0.70, 1.4, 2.5),
        TentingScrewSpec("C3", (6.0, 2.5, 0.0), (0.0, -1.0, 0.0), 7.0, 0.70, 1.4, 2.5),
    ]
    qc_col = evaluate_gbr_tenting_qc(
        screws_col,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        thresholds=_base_thresholds(max_inter_screw_span_mm=8.5),
    )
    assert qc_col.status == "PASS"
    assert qc_col.max_inter_screw_span_mm == pytest.approx(6.0, abs=1e-12)


# =============================================================================
# 2. Purchase, Over-Penetration & Tenting Height FAIL Modes
# =============================================================================


def test_02_insufficient_bone_purchase_and_missed_bone_fail() -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds(min_intraosseous_purchase_mm=3.5)

    # (a) Screw 2 engages only 1.8 mm of cortical bone (< 3.5 mm)
    screws_shallow = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.0, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 4.3, 0.75, 1.5, 2.5),
    ]
    qc_sh = evaluate_gbr_tenting_qc(screws_shallow, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr)
    assert qc_sh.status == "FAIL" and qc_sh.passed is False
    assert qc_sh.min_intraosseous_purchase_mm == pytest.approx(1.80, abs=1e-12)
    assert qc_sh.failure_reasons == ("INSUFFICIENT_SCREW_PURCHASE",)

    # (b) Screw stops short of bone (head at Y=+4.0, L=3.0 -> tip at Y=+1.0; infinite ray hits bone at t=4.0!)
    screws_short = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.0, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 4.0, 0.0), (0.0, -1.0, 0.0), 3.0, 0.75, 1.5, 2.5),
    ]
    qc_short = evaluate_gbr_tenting_qc(screws_short, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr)
    assert qc_short.status == "FAIL"
    assert qc_short.per_screw[1].intraosseous_purchase_mm == 0.0
    assert qc_short.per_screw[1].measured_standoff_mm == pytest.approx(4.0, abs=1e-12)
    assert "INSUFFICIENT_SCREW_PURCHASE" in qc_short.failure_reasons

    # (c) Screw misses bone completely (placed at X=+25 outside bone block) -> standoff is None, triggers both purchase & height FAIL
    screws_miss = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.0, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (25.0, 2.5, 0.0), (0.0, -1.0, 0.0), 7.0, 0.75, 1.5, 2.5),
    ]
    qc_miss = evaluate_gbr_tenting_qc(
        screws_miss,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        thresholds=_base_thresholds(max_inter_screw_span_mm=40.0),
    )
    assert qc_miss.status == "FAIL"
    assert qc_miss.per_screw[1].intraosseous_purchase_mm == 0.0
    assert qc_miss.per_screw[1].measured_standoff_mm is None
    assert qc_miss.failure_reasons == ("INSUFFICIENT_SCREW_PURCHASE", "TENTING_HEIGHT_OUT_OF_RANGE")


def test_03_lingual_cortex_overpenetration_fail() -> None:
    # Bone Y in [-8.0, 0.0] (8.0 mm buccolingual thickness).
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds(max_apical_overpenetration_mm=0.25)

    # Screw 2 at Y=+2.5 with L=12.2 mm traverses [0, 2.5] standoff + [2.5, 10.5] bone (8.0 mm purchase)
    # and protrudes 1.70 mm past lingual cortex Y=-8.0!
    screws = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 12.2, 0.75, 1.5, 2.5),
    ]
    qc = evaluate_gbr_tenting_qc(screws, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr)
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.per_screw[1].measured_standoff_mm == pytest.approx(2.50, abs=1e-12)
    assert qc.per_screw[1].intraosseous_purchase_mm == pytest.approx(8.00, abs=1e-12)
    assert qc.per_screw[1].apical_overpenetration_mm == pytest.approx(1.70, abs=1e-12)
    assert qc.max_apical_overpenetration_mm == pytest.approx(1.70, abs=1e-12)
    assert qc.failure_reasons == ("APICAL_CORTEX_OVERPENETRATION",)
    assert gbr_tenting_diagnostics(qc)["failure_reasons"] == ["APICAL_CORTEX_OVERPENETRATION"]


def test_04_tenting_height_too_low_and_too_high_fail() -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds(min_tenting_dome_height_mm=1.8, max_tenting_dome_height_mm=4.2)

    # (a) Too low: standoff = 0.60 mm (< 1.8 mm) and buried head at Y=-0.50 (standoff = 0.0 mm)
    for y_low, exp_st in ((0.60, 0.60), (-0.50, 0.0)):
        screws_low = [
            TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.0, 0.75, 1.5, 2.5),
            TentingScrewSpec("S2", (3.5, y_low, 0.0), (0.0, -1.0, 0.0), 6.0, 0.75, 1.5, 0.6),
        ]
        qc_low = evaluate_gbr_tenting_qc(screws_low, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr)
        assert qc_low.status == "FAIL"
        assert qc_low.min_tenting_standoff_mm == pytest.approx(exp_st, abs=1e-12)
        assert qc_low.failure_reasons == ("TENTING_HEIGHT_OUT_OF_RANGE",)

    # (b) Too high: standoff = 5.40 mm (> 4.2 mm)
    screws_high = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.0, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 5.4, 0.0), (0.0, -1.0, 0.0), 10.0, 0.75, 1.5, 4.0),
    ]
    qc_high = evaluate_gbr_tenting_qc(screws_high, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr)
    assert qc_high.status == "FAIL"
    assert qc_high.max_tenting_standoff_mm == pytest.approx(5.40, abs=1e-12)
    assert qc_high.failure_reasons == ("TENTING_HEIGHT_OUT_OF_RANGE",)


# =============================================================================
# 3. Continuous Obstacle Midpoint Clearance, Inter-Screw Collision & Span FAIL
# =============================================================================


@pytest.mark.parametrize(
    "obs_kind",
    sorted(GBR_ALLOWED_OBSTACLE_KINDS),
)
def test_05_continuous_polyline_midpoint_obstacle_perforation_fail(obs_kind: str) -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds(min_obstacle_clearance_mm=1.5)

    screws = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.0, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.0, 0.75, 1.5, 2.5),
    ]
    # Single 40 mm segment with ONLY 2 vertices at Z=-20 and Z=+20 passing through X=+3.5, Y=-2.0 (right through S2 shaft
    # at its midpoint Z=0, while both polyline endpoints Z=+-20 are > 19 mm away from S2!).
    obs_pierce = GbrObstaclePolylineSpec(
        obstacle_id=f"OBS_{obs_kind}",
        obstacle_kind=obs_kind,
        points_lps=((3.5, -2.0, -20.0), (3.5, -2.0, 20.0)),
        safety_radius_mm=1.25,
    )
    qc = evaluate_gbr_tenting_qc(
        screws, bone_vertices_lps=v_bone, bone_faces=f_bone, obstacles=[obs_pierce], thresholds=thr
    )
    assert qc.status == "FAIL"
    # Centerline pierces right through axis of S2 (penetration depth into shaft = shaft_radius = 0.75) -> -0.75 - 1.25 = -2.00 mm!
    assert qc.min_obstacle_clearance_mm == pytest.approx(-2.00, abs=1e-11)
    assert qc.failure_reasons == ("OBSTACLE_CLEARANCE_VIOLATION",)

    # Near-miss midpoint breach: obstacle passes at X=3.5 + 2.50 = 6.00 (centerline dist 2.50 -> 2.50 - 0.75 - 1.25 = 0.50 < 1.50)
    obs_near = GbrObstaclePolylineSpec(
        obstacle_id=f"NEAR_{obs_kind}",
        obstacle_kind=obs_kind,
        points_lps=((6.0, -2.0, -20.0), (6.0, -2.0, 20.0)),
        safety_radius_mm=1.25,
    )
    qc_near = evaluate_gbr_tenting_qc(
        screws, bone_vertices_lps=v_bone, bone_faces=f_bone, obstacles=[obs_near], thresholds=thr
    )
    assert qc_near.status == "FAIL"
    assert qc_near.min_obstacle_clearance_mm == pytest.approx(0.50, abs=1e-12)
    assert qc_near.failure_reasons == ("OBSTACLE_CLEARANCE_VIOLATION",)


def test_06_flat_tip_3d_cylinder_vs_ian_canal_exact_axial_clearance() -> None:
    # Vertical crestal tenting screws (head at Z=+3.0, tip at Z=-4.0, L=7.0, shaft_radius=0.75) above bone Z in [-10, 0].
    # Horizontal IAN canal along X in [-15, 15] at Y=0, Z=-8.0 with safety_radius=1.50 mm:
    # True 3D flat-ended right-circular-cylinder clearance = (8.0 - 4.0) - 1.50 = 2.500000 mm (NOT capsule 1.75 mm!).
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -5.0, 5.0, -10.0, 0.0)
    screws = [
        TentingScrewSpec("V1", (-3.0, 0.0, 3.0), (0.0, 0.0, -1.0), 7.0, 0.75, 1.5, 3.0),
        TentingScrewSpec("V2", (3.0, 0.0, 3.0), (0.0, 0.0, -1.0), 7.0, 0.75, 1.5, 3.0),
    ]
    ian = GbrObstaclePolylineSpec("IAN_AXIAL", "ian_canal", ((-15.0, 0.0, -8.0), (15.0, 0.0, -8.0)), 1.50)
    qc = evaluate_gbr_tenting_qc(
        screws,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        obstacles=[ian],
        thresholds=_base_thresholds(min_obstacle_clearance_mm=2.20),
    )
    assert qc.status == "PASS"
    assert qc.min_obstacle_clearance_mm == pytest.approx(2.50, abs=1e-12)


def test_07_crossing_inter_screw_collision_and_excessive_span_fail() -> None:
    v_bone, f_bone = _closed_box_mesh(-14.0, 14.0, -8.0, 0.0, -6.0, 6.0)

    # (a) Crossing shafts: heads are 6.0 mm apart at X=-3 and X=+3 (Y=+2.5), but angled 45 deg inward so shafts
    # intersect at (0, -0.5, 0) inside bone!
    screws_cross = [
        TentingScrewSpec("X1", (-3.0, 2.5, 0.0), (1.0, -1.0, 0.0), 8.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("X2", (3.0, 2.5, 0.0), (-1.0, -1.0, 0.0), 8.5, 0.75, 1.5, 2.5),
    ]
    qc_cross = evaluate_gbr_tenting_qc(
        screws_cross,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        thresholds=_base_thresholds(),
    )
    assert qc_cross.status == "FAIL"
    assert qc_cross.min_inter_screw_clearance_mm is not None and qc_cross.min_inter_screw_clearance_mm < -1.49
    assert qc_cross.failure_reasons == ("INTER_SCREW_COLLISION_OR_CROWDING",)

    # (b) Excessive unsupported adjacent screw-head span: 2 screws 15.0 mm apart (> max_span 10.0 mm)
    screws_wide = [
        TentingScrewSpec("W1", (-7.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("W2", (7.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
    ]
    qc_wide = evaluate_gbr_tenting_qc(
        screws_wide,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        thresholds=_base_thresholds(max_inter_screw_span_mm=10.0),
    )
    assert qc_wide.status == "FAIL"
    assert qc_wide.max_inter_screw_span_mm == pytest.approx(15.0, abs=1e-12)
    assert qc_wide.failure_reasons == ("MEMBRANE_SPAN_UNSUPPORTED",)

    # (c) Insufficient tenting screws (0 screws & 1 screw when min_tenting_screws=2)
    qc_zero = evaluate_gbr_tenting_qc(
        [],
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        defect_targets=[DefectCoverageTargetSpec("T1", (0.0, 0.0, 0.0), 2.0)],
        thresholds=_base_thresholds(min_tenting_screws=2),
    )
    assert qc_zero.status == "FAIL"
    assert qc_zero.failure_reasons == ("INSUFFICIENT_TENTING_SCREWS", "DEFECT_COVERAGE_INSUFFICIENT")
    assert qc_zero.min_intraosseous_purchase_mm is None

    qc_one = evaluate_gbr_tenting_qc(
        [TentingScrewSpec("ONLY_1", (0.0, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5)],
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        thresholds=_base_thresholds(min_tenting_screws=2),
    )
    assert qc_one.status == "FAIL"
    assert qc_one.failure_reasons == ("INSUFFICIENT_TENTING_SCREWS",)
    assert qc_one.min_intraosseous_purchase_mm == pytest.approx(5.0, abs=1e-12)
    assert qc_one.min_inter_screw_clearance_mm is None and qc_one.max_inter_screw_span_mm is None


# =============================================================================
# 4. Uncovered Defect Target & Opposite-Side Bone Occlusion FAIL
# =============================================================================


def test_08_uncovered_defect_target_outside_footprint_thin_graft_and_bone_occluded_fail() -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    screws = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
    ]
    thr = _base_thresholds()

    # (a) Target outside lateral dome footprint (Z=+3.0 > head_radius=1.5)
    qc_out = evaluate_gbr_tenting_qc(
        screws,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        defect_targets=[DefectCoverageTargetSpec("OUT_FP", (0.0, 0.0, 3.0), 1.5)],
        thresholds=thr,
    )
    assert qc_out.status == "FAIL"
    assert qc_out.per_defect_target[0].in_dome_footprint is False
    assert qc_out.per_defect_target[0].achieved_graft_thickness_mm is None
    assert qc_out.failure_reasons == ("DEFECT_COVERAGE_INSUFFICIENT",)

    # (b) Target inside footprint, achieved thickness = 2.0 mm < required 2.8 mm
    qc_thin = evaluate_gbr_tenting_qc(
        screws,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        defect_targets=[DefectCoverageTargetSpec("THIN_GRAFT", (0.0, 0.5, 0.0), 2.8)],
        thresholds=thr,
    )
    assert qc_thin.status == "FAIL"
    assert qc_thin.per_defect_target[0].in_dome_footprint is True
    assert qc_thin.min_defect_graft_thickness_mm == pytest.approx(2.0, abs=1e-12)
    assert qc_thin.min_defect_thickness_margin_mm == pytest.approx(-0.8, abs=1e-12)
    assert qc_thin.failure_reasons == ("DEFECT_COVERAGE_INSUFFICIENT",)

    # (c) Target on opposite (lingual) side Y=-9.0 occluded by solid bone Y in [-8, 0] -> MUST NOT claim 11.5 mm graft!
    qc_occ = evaluate_gbr_tenting_qc(
        screws,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        defect_targets=[DefectCoverageTargetSpec("LINGUAL_OCC", (0.0, -9.0, 0.0), 2.0)],
        thresholds=thr,
    )
    assert qc_occ.status == "FAIL"
    assert qc_occ.per_defect_target[0].in_dome_footprint is True
    assert qc_occ.per_defect_target[0].occluded_by_bone is True
    assert qc_occ.per_defect_target[0].achieved_graft_thickness_mm is None
    assert qc_occ.failure_reasons == ("DEFECT_COVERAGE_INSUFFICIENT",)


# =============================================================================
# 5. Unwelded STL-Soup Valid PASS vs Topology Defects MESH_TOPOLOGY_INVALID FAIL
# =============================================================================


def test_09_unwelded_stl_soup_pass_vs_inverted_open_nonmanifold_selfint_fail() -> None:
    v_box, f_box = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    screws = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
    ]
    thr = _base_thresholds()

    # (A) Unwelded 36-vertex valid outward STL triangle soup -> welds cleanly & PASSES!
    v_soup_ok = v_box[f_box.ravel()].copy()
    f_soup = np.arange(len(v_soup_ok), dtype=np.int64).reshape(-1, 3)
    assert len(v_soup_ok) == 36 and len(f_soup) == 12
    qc_soup_ok = evaluate_gbr_tenting_qc(screws, bone_vertices_lps=v_soup_ok, bone_faces=f_soup, thresholds=thr)
    assert qc_soup_ok.mesh_topology_valid is True and qc_soup_ok.status == "PASS"
    assert qc_soup_ok.min_intraosseous_purchase_mm == pytest.approx(5.0, abs=1e-12)

    # (B) Unwelded 36-vertex INVERTED STL triangle soup -> welds and catches negative volume!
    f_inv = f_box[:, [0, 2, 1]]
    v_soup_inv = v_box[f_inv.ravel()].copy()
    qc_soup_inv = evaluate_gbr_tenting_qc(screws, bone_vertices_lps=v_soup_inv, bone_faces=f_soup, thresholds=thr)
    assert qc_soup_inv.mesh_topology_valid is False and qc_soup_inv.status == "FAIL"
    assert qc_soup_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert qc_soup_inv.min_intraosseous_purchase_mm is None

    # (C) Open mesh (box missing 1 triangle face) -> MESH_TOPOLOGY_INVALID
    qc_open = evaluate_gbr_tenting_qc(screws, bone_vertices_lps=v_box, bone_faces=f_box[:-1], thresholds=thr)
    assert qc_open.mesh_topology_valid is False and qc_open.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (D) Inconsistent winding (1 triangle flipped) -> MESH_TOPOLOGY_INVALID
    f_flip1 = f_box.copy()
    f_flip1[0] = f_flip1[0, [0, 2, 1]]
    qc_flip = evaluate_gbr_tenting_qc(screws, bone_vertices_lps=v_box, bone_faces=f_flip1, thresholds=thr)
    assert qc_flip.mesh_topology_valid is False and qc_flip.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (E) Non-manifold T-fin (extra internal fin sharing interior edge -> 3 faces on 1 edge)
    f_nonman = np.vstack([f_box, np.array([[0, 1, 6]], dtype=np.int64)])
    qc_nm = evaluate_gbr_tenting_qc(screws, bone_vertices_lps=v_box, bone_faces=f_nonman, thresholds=thr)
    assert qc_nm.mesh_topology_valid is False and qc_nm.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (F) Pinch vertex: two outward boxes touching solely at vertex (0, 0, 6)
    v_b2, f_b2 = _closed_box_mesh(0.0, 5.0, 0.0, 5.0, 6.0, 11.0)
    v_pinch = np.vstack([v_box, v_b2])
    # Replace vertex 2 of v_box (12, 0, -6)? Let v_b2[0] = (0, 0, 6) match an added corner or touch v_box[6]=(12,0,6):
    v_b2_shift, f_b2_shift = _closed_box_mesh(12.0, 17.0, 0.0, 5.0, 6.0, 11.0)
    v_pinch = np.vstack([v_box, v_b2_shift])
    f_pinch = np.vstack([f_box, f_b2_shift + len(v_box)])
    qc_pinch = evaluate_gbr_tenting_qc(screws, bone_vertices_lps=v_pinch, bone_faces=f_pinch, thresholds=thr)
    assert qc_pinch.mesh_topology_valid is False and qc_pinch.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (G) Self-intersecting watertight positive-volume funnel box -> MESH_TOPOLOGY_INVALID
    v_fun = np.vstack([v_box, np.array([[0.0, -12.0, 0.0]], dtype=np.float64)])  # vertex 8 pierces lingual wall Y=-8!
    # Replace +Y buccal face ([2,3,7], [2,7,6]) with 4 funnel triangles to vertex 8:
    f_keep = np.vstack([f_box[:6], f_box[8:]])
    f_cone = np.array([[2, 3, 8], [3, 7, 8], [7, 6, 8], [6, 2, 8]], dtype=np.int64)
    f_fun = np.vstack([f_keep, f_cone])
    qc_fun = evaluate_gbr_tenting_qc(screws, bone_vertices_lps=v_fun, bone_faces=f_fun, thresholds=thr)
    assert qc_fun.mesh_topology_valid is False and qc_fun.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert gbr_tenting_diagnostics(qc_fun)["status"] == "FAIL"


# =============================================================================
# 6. 16x SE(3) 1000 mm Invariance (< 1e-11), ULP Boundary & Permutation Invariance
# =============================================================================


def test_10_se3_1000mm_16_poses_ulp_boundary_and_permutation_invariance() -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    # Include a screw ray passing DIRECTLY through the diagonal shared edge of the +Y buccal face
    # (between vertices 2=(12,0,-6) and 7=(-12,0,6), i.e., midpoint (0, 0, 0)!) to prove 4*pi solid-angle
    # parity has zero ray-edge / ray-vertex parity flip across all 16 SE(3) 1000 mm poses!
    screws = [
        TentingScrewSpec("S_EDGE", (0.0, 3.0, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 3.0),
        TentingScrewSpec("S_LEFT", (-5.0, 2.5, -1.5), (0.08, -1.0, 0.04), 7.2, 0.75, 1.5, 2.5),
        TentingScrewSpec("S_RIGHT", (5.0, 2.8, 1.5), (-0.06, -1.0, -0.05), 7.4, 0.75, 1.5, 2.8),
    ]
    targets = [
        DefectCoverageTargetSpec("DT_1", (-1.0, 0.0, 0.0), 2.2),
        DefectCoverageTargetSpec("DT_2", (1.5, 0.0, 0.4), 2.0),
    ]
    obstacles = [
        GbrObstaclePolylineSpec("OBS_IAN", "ian_canal", ((-12.0, -4.5, -5.2), (0.0, -4.8, -5.0), (12.0, -4.5, -5.2)), 1.2),
        GbrObstaclePolylineSpec("OBS_ROOT", "tooth_root", ((-9.5, -2.0, -5.0), (-9.2, -1.8, 4.0)), 1.0),
        GbrObstaclePolylineSpec("OBS_IMP", "planned_implant", ((-2.22, -3.5, 4.0), (-2.22, -3.5, -4.5)), 0.60),
    ]
    thr = _base_thresholds(min_obstacle_clearance_mm=0.8)

    base = evaluate_gbr_tenting_qc(
        screws,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        defect_targets=targets,
        obstacles=obstacles,
        thresholds=thr,
    )
    assert base.status == "PASS" and base.passed is True

    # Exact ULP boundary threshold struct matching base's exact measured values!
    assert base.min_intraosseous_purchase_mm is not None
    assert base.max_apical_overpenetration_mm is not None
    assert base.min_tenting_standoff_mm is not None
    assert base.max_tenting_standoff_mm is not None
    assert base.min_obstacle_clearance_mm is not None
    assert base.min_inter_screw_clearance_mm is not None
    assert base.max_inter_screw_span_mm is not None
    assert base.dome_axis_lps is not None

    thr_exact = GbrTentingThresholds(
        min_tenting_screws=3,
        min_intraosseous_purchase_mm=base.min_intraosseous_purchase_mm,
        max_apical_overpenetration_mm=base.max_apical_overpenetration_mm,
        min_tenting_dome_height_mm=base.min_tenting_standoff_mm,
        max_tenting_dome_height_mm=base.max_tenting_standoff_mm,
        min_obstacle_clearance_mm=base.min_obstacle_clearance_mm,
        min_inter_screw_clearance_mm=base.min_inter_screw_clearance_mm,
        max_inter_screw_span_mm=base.max_inter_screw_span_mm,
    )
    targets_exact = [
        DefectCoverageTargetSpec(
            dt.target_id,
            dt.defect_point_lps,
            pm.achieved_graft_thickness_mm,  # type: ignore[arg-type]
        )
        for dt, pm in zip(targets, base.per_defect_target)
    ]

    qc_exact0 = evaluate_gbr_tenting_qc(
        screws,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        defect_targets=targets_exact,
        obstacles=obstacles,
        thresholds=thr_exact,
    )
    assert qc_exact0.status == "PASS"

    # (A) 16x SE(3) 1000 mm invariance (< 1e-11) AND exact ULP boundary PASS stability!
    metric_attrs = (
        "min_intraosseous_purchase_mm",
        "max_apical_overpenetration_mm",
        "min_tenting_standoff_mm",
        "max_tenting_standoff_mm",
        "min_obstacle_clearance_mm",
        "min_inter_screw_clearance_mm",
        "max_inter_screw_span_mm",
        "min_defect_graft_thickness_mm",
        "min_defect_thickness_margin_mm",
    )
    for seed in range(14700, 14716):
        rot, trans = _random_se3(seed, t_norm=1000.0)
        assert math.isclose(float(np.linalg.norm(trans)), 1000.0, rel_tol=0.0, abs_tol=1e-11)
        v_t = v_bone @ rot.T + trans
        sc_t = [
            TentingScrewSpec(
                s.screw_id,
                _se3_pt(rot, trans, s.head_center_lps),
                _se3_vec(rot, s.axis_head_to_tip_lps),
                s.total_length_mm,
                s.shaft_radius_mm,
                s.head_radius_mm,
                s.target_tenting_standoff_mm,
            )
            for s in screws
        ]
        dt_t = [
            DefectCoverageTargetSpec(
                d.target_id,
                _se3_pt(rot, trans, d.defect_point_lps),
                d.required_graft_thickness_mm,
            )
            for d in targets_exact
        ]
        ob_t = [
            GbrObstaclePolylineSpec(
                o.obstacle_id,
                o.obstacle_kind,
                tuple(_se3_pt(rot, trans, p) for p in o.points_lps),
                o.safety_radius_mm,
            )
            for o in obstacles
        ]
        qc_t = evaluate_gbr_tenting_qc(
            sc_t,
            bone_vertices_lps=v_t,
            bone_faces=f_bone,
            defect_targets=dt_t,
            obstacles=ob_t,
            thresholds=thr_exact,
        )
        assert qc_t.status == "PASS" and qc_t.passed is True
        for attr in metric_attrs:
            v0 = getattr(qc_exact0, attr)
            vt = getattr(qc_t, attr)
            assert abs(vt - v0) < 1e-11, f"seed={seed} attr={attr} drift={abs(vt - v0)}"
        exp_dome_t = rot @ np.asarray(qc_exact0.dome_axis_lps, dtype=np.float64)
        assert float(np.max(np.abs(np.asarray(qc_t.dome_axis_lps) - exp_dome_t))) < 1e-12

    # Genuine 1e-5 violations beyond exact boundary MUST FAIL!
    assert (
        "INSUFFICIENT_SCREW_PURCHASE"
        in evaluate_gbr_tenting_qc(
            screws,
            bone_vertices_lps=v_bone,
            bone_faces=f_bone,
            defect_targets=targets_exact,
            obstacles=obstacles,
            thresholds=_base_thresholds(min_intraosseous_purchase_mm=base.min_intraosseous_purchase_mm + 1e-5),
        ).failure_reasons
    )
    assert (
        "MEMBRANE_SPAN_UNSUPPORTED"
        in evaluate_gbr_tenting_qc(
            screws,
            bone_vertices_lps=v_bone,
            bone_faces=f_bone,
            defect_targets=targets_exact,
            obstacles=obstacles,
            thresholds=_base_thresholds(max_inter_screw_span_mm=base.max_inter_screw_span_mm - 1e-5),
        ).failure_reasons
    )

    # (B) Full permutation invariance (screws, targets, obstacles, and bone mesh vertices/faces)
    v_perm = v_bone[::-1].copy()
    f_perm = (len(v_bone) - 1 - f_bone)[::-1].copy()  # reversed vertex index map, same winding!
    qc_perm = evaluate_gbr_tenting_qc(
        list(reversed(screws)),
        bone_vertices_lps=v_perm,
        bone_faces=f_perm,
        defect_targets=list(reversed(targets)),
        obstacles=list(reversed(obstacles)),
        thresholds=thr,
    )
    assert qc_perm.status == base.status and qc_perm.failure_reasons == base.failure_reasons
    for attr in metric_attrs:
        assert abs(getattr(qc_perm, attr) - getattr(base, attr)) < 1e-14


# =============================================================================
# 7. 1e200 / 1e-300 Axis Safety, Numeric Hardening & NFC/NFD/NFKC Duplicates
# =============================================================================


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e-300, 1e-320])
def test_11_extreme_axis_norm_safety_1e200_and_1e_300(scale: float) -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    # Use (1, -1, 0) for subnormal 1e-320 (where IEEE-754 subnormal mantissa has ~9 bits so 0.2*1e-320 quantizes
    # in Python before entering TentingScrewSpec) and full (0.2, -1.0, 0.1) for normal scales 1e200/1e-200/1e-300!
    ax1 = (0.0, -1.0, 1.0) if scale < 1e-308 else (0.2, -1.0, 0.1)
    ax2 = (0.0, -1.0, 1.0) if scale < 1e-308 else (-0.2, -1.0, -0.1)
    s_ref = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), ax1, 6.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), ax2, 6.5, 0.75, 1.5, 2.5),
    ]
    s_scaled = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (ax1[0] * scale, ax1[1] * scale, ax1[2] * scale), 6.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), (ax2[0] * scale, ax2[1] * scale, ax2[2] * scale), 6.5, 0.75, 1.5, 2.5),
    ]
    thr = _base_thresholds(min_intraosseous_purchase_mm=2.0, max_tenting_dome_height_mm=4.5)
    qc_ref = evaluate_gbr_tenting_qc(s_ref, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr)
    qc_sc = evaluate_gbr_tenting_qc(s_scaled, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr)
    assert qc_sc.status == "PASS"
    assert qc_sc.min_intraosseous_purchase_mm == pytest.approx(qc_ref.min_intraosseous_purchase_mm, abs=1e-14)
    assert qc_sc.min_inter_screw_clearance_mm == pytest.approx(qc_ref.min_inter_screw_clearance_mm, abs=1e-14)
    assert gbr_tenting_diagnostics(qc_sc)["status"] == "PASS"


def test_12_numeric_container_and_nfc_nfd_nfkc_duplicate_hardening() -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds()

    # Invalid TentingScrewSpec inputs
    for bad_sc in [
        {"axis_head_to_tip_lps": (0.0, 0.0, 0.0)},
        {"axis_head_to_tip_lps": (float("nan"), -1.0, 0.0)},
        {"axis_head_to_tip_lps": (float("inf"), -1.0, 0.0)},
        {"axis_head_to_tip_lps": (True, -1.0, 0.0)},
        {"head_center_lps": (1e200, 0.0, 0.0)},
        {"head_center_lps": (10**400, 0.0, 0.0)},
        {"head_center_lps": EvilList([0.0, 2.5, 0.0])},
        {"head_center_lps": EvilTuple((0.0, 2.5, 0.0))},
        {"head_center_lps": UserList([0.0, 2.5, 0.0])},
        {"total_length_mm": 0.0},
        {"total_length_mm": -5.0},
        {"total_length_mm": EvilFloat(7.5)},
        {"shaft_radius_mm": 0.0},
        {"head_radius_mm": 0.0},
        {"target_tenting_standoff_mm": -0.1},
        {"target_tenting_standoff_mm": 7.5},  # must be strictly < total_length_mm
        {"target_tenting_standoff_mm": True},
    ]:
        kw: dict[str, Any] = {
            "screw_id": "S1",
            "head_center_lps": (0.0, 2.5, 0.0),
            "axis_head_to_tip_lps": (0.0, -1.0, 0.0),
            "total_length_mm": 7.5,
            "shaft_radius_mm": 0.75,
            "head_radius_mm": 1.5,
            "target_tenting_standoff_mm": 2.5,
        }
        kw.update(bad_sc)
        with pytest.raises(GbrTentingQCError):
            TentingScrewSpec(**kw)

    # Invalid DefectCoverageTargetSpec & GbrObstaclePolylineSpec & GbrTentingThresholds
    with pytest.raises(GbrTentingQCError):
        DefectCoverageTargetSpec("T1", (0.0, 0.0, 0.0), 0.0)
    with pytest.raises(GbrTentingQCError):
        DefectCoverageTargetSpec("T1", (0.0, 0.0, 0.0), -1.0)
    with pytest.raises(GbrTentingQCError):
        GbrObstaclePolylineSpec("O1", "unknown_kind", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), 1.0)
    with pytest.raises(GbrTentingQCError):
        GbrObstaclePolylineSpec("O1", "ian_canal", ((0.0, 0.0, 0.0),), 1.0)
    with pytest.raises(GbrTentingQCError):
        GbrObstaclePolylineSpec("O1", "ian_canal", ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), 1.0)
    with pytest.raises(GbrTentingQCError):
        GbrObstaclePolylineSpec("O1", "ian_canal", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), -0.1)
    with pytest.raises(GbrTentingQCError):
        _base_thresholds(min_tenting_screws=0)
    with pytest.raises(GbrTentingQCError):
        _base_thresholds(min_tenting_screws=True)
    with pytest.raises(GbrTentingQCError):
        _base_thresholds(min_tenting_screws=EvilInt(2))
    with pytest.raises(GbrTentingQCError):
        _base_thresholds(min_tenting_dome_height_mm=5.0, max_tenting_dome_height_mm=3.0)

    # Invalid bone_vertices_lps & bone_faces (NaN, Inf, bool, 1e200, 10**400, uint64 >= 2**63)
    s_ok = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
    ]
    for bad_v in [
        np.full((8, 3), np.nan),
        np.full((8, 3), np.inf),
        np.ones((8, 3), dtype=bool),
        np.full((8, 3), 1e200),
        [[10**400, 0.0, 0.0]] * 8,
    ]:
        with pytest.raises(GbrTentingQCError):
            evaluate_gbr_tenting_qc(s_ok, bone_vertices_lps=bad_v, bone_faces=f_bone, thresholds=thr)

    for bad_f in [
        np.ones((4, 3), dtype=bool),
        [[0, 1, 10**400]],
        np.array([[0, 1, 2**63]], dtype=np.uint64),
        np.array([[0.0, 1.0, 2.0]], dtype=np.float64),
    ]:
        with pytest.raises(GbrTentingQCError):
            evaluate_gbr_tenting_qc(s_ok, bone_vertices_lps=v_bone, bone_faces=bad_f, thresholds=thr)

    # NFC vs NFD and ASCII vs NFKC duplicate rejection across screws, defect_targets, and obstacles!
    nfc_vit = unicodedata.normalize("NFC", "Vít_1")
    nfd_vit = unicodedata.normalize("NFD", "Vít_1")
    assert nfc_vit != nfd_vit
    # Note: fullwidth Latin 'Ｓ' (\uff33) + '1' normalizes under NFKC to 'S1' while being LATIN script!
    nfkc_s1 = "\uff331"
    assert nfkc_s1 != "S1" and unicodedata.normalize("NFKC", nfkc_s1) == "S1"

    for id_a, id_b in [("S1", "S1"), (nfc_vit, nfd_vit), ("S1", nfkc_s1)]:
        with pytest.raises(GbrTentingQCError):
            evaluate_gbr_tenting_qc(
                [
                    TentingScrewSpec(id_a, (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
                    TentingScrewSpec(id_b, (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
                ],
                bone_vertices_lps=v_bone,
                bone_faces=f_bone,
                thresholds=thr,
            )
        with pytest.raises(GbrTentingQCError):
            evaluate_gbr_tenting_qc(
                s_ok,
                bone_vertices_lps=v_bone,
                bone_faces=f_bone,
                defect_targets=[
                    DefectCoverageTargetSpec(id_a, (-1.0, 0.0, 0.0), 2.0),
                    DefectCoverageTargetSpec(id_b, (1.0, 0.0, 0.0), 2.0),
                ],
                thresholds=thr,
            )
        with pytest.raises(GbrTentingQCError):
            evaluate_gbr_tenting_qc(
                s_ok,
                bone_vertices_lps=v_bone,
                bone_faces=f_bone,
                obstacles=[
                    GbrObstaclePolylineSpec(id_a, "ian_canal", ((-8.0, -4.0, -5.0), (8.0, -4.0, -5.0)), 1.0),
                    GbrObstaclePolylineSpec(id_b, "tooth_root", ((-9.0, -2.0, -4.0), (-9.0, -2.0, 4.0)), 1.0),
                ],
                thresholds=thr,
            )

    # Valid deque of screws works cleanly
    qc_dq = evaluate_gbr_tenting_qc(deque(s_ok), bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr)
    assert qc_dq.status == "PASS"


# =============================================================================
# 8. Forged PASS, EvilStr, @property, Subclass & Monkeypatch Resistance
# =============================================================================


def test_13_forged_pass_evilstr_property_and_monkeypatch_rejection() -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds()

    s_ok = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
    ]
    qc_ok = evaluate_gbr_tenting_qc(s_ok, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr)

    s_fail = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 4.0, 0.75, 1.5, 2.5),  # purchase=1.5 < 3.5!
    ]
    qc_fail = evaluate_gbr_tenting_qc(s_fail, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr)
    assert qc_fail.status == "FAIL"

    # (a) Forged PASS in GbrTentingQC constructor
    forged_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
    forged_kw.update({"status": "PASS", "passed": True, "failure_reasons": ()})
    with pytest.raises(GbrTentingQCError):
        GbrTentingQC(**forged_kw)

    # (b) Forged governance flags
    for k_gov, bad_val in [
        ("evidence_tier", "CLINICAL"),
        ("review_mode", "approved"),
        ("requires_doctor_confirmation", False),
        ("phi_free", False),
        ("frame", "RAS"),
        ("units", "cm"),
    ]:
        bkw = dict(object.__getattribute__(qc_ok, "__dict__"))
        bkw[k_gov] = bad_val
        with pytest.raises(GbrTentingQCError):
            GbrTentingQC(**bkw)

    # (c) EvilStr identifier & EvilStr __dict__ key
    with pytest.raises(GbrTentingQCError):
        evaluate_gbr_tenting_qc(s_ok, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr, case_id=EvilStr("GBR-1"))
    with pytest.raises(GbrTentingStepError):
        gbr_tenting_diagnostics(qc_ok, case_tag=EvilStr("case"))

    qc_evil_key = deepcopy(qc_ok)
    d_ek = object.__getattribute__(qc_evil_key, "__dict__")
    st_val = d_ek.pop("status")
    d_ek[EvilStr("status")] = st_val
    with pytest.raises(GbrTentingQCError):
        GbrTentingQC.validate(qc_evil_key)
    with pytest.raises(GbrTentingStepError):
        gbr_tenting_diagnostics(qc_evil_key)

    # (d) Subclass with @property shadowing status
    class ForgedSubQC(GbrTentingQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_inst = object.__new__(ForgedSubQC)
    object.__getattribute__(sub_inst, "__dict__").update(object.__getattribute__(qc_ok, "__dict__"))
    with pytest.raises(GbrTentingQCError):
        GbrTentingQC.validate(sub_inst)
    with pytest.raises(GbrTentingStepError):
        gbr_tenting_diagnostics(sub_inst)

    # (e) Class-level @property descriptor injection on GbrTentingQC itself
    had_prop = "status" in GbrTentingQC.__dict__
    orig_attr = GbrTentingQC.__dict__.get("status")
    try:
        GbrTentingQC.status = property(lambda self: "PASS")  # type: ignore[assignment]
        with pytest.raises(GbrTentingQCError):
            GbrTentingQC.validate(qc_ok)
        with pytest.raises(GbrTentingStepError):
            gbr_tenting_diagnostics(qc_ok)
    finally:
        if had_prop:
            GbrTentingQC.status = orig_attr  # type: ignore[assignment]
        else:
            delattr(GbrTentingQC, "status")

    # (f) Full MONKEYPATCH attack: patch all .validate(), ivn.phi_f06_guard.*, and json.dumps!
    orig_qc_v = GbrTentingQC.validate
    orig_th_v = GbrTentingThresholds.validate
    orig_sc_v = TentingScrewSpec.validate
    orig_sm_v = TentingScrewMeasurement.validate
    orig_dm_v = DefectCoverageMeasurement.validate
    orig_gid = guard_mod.validate_clean_identifier
    orig_gdc = guard_mod.validate_strict_dataclass_dict
    orig_gpl = guard_mod.validate_clean_nested_payload
    orig_jdumps = json.dumps
    try:
        GbrTentingQC.validate = lambda self: None  # type: ignore[assignment]
        GbrTentingThresholds.validate = lambda self: {}  # type: ignore[assignment]
        TentingScrewSpec.validate = lambda self: {}  # type: ignore[assignment]
        TentingScrewMeasurement.validate = lambda self: {}  # type: ignore[assignment]
        DefectCoverageMeasurement.validate = lambda self: {}  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = lambda v, **kw: v  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = lambda inst, ef, **kw: dict(object.__getattribute__(inst, "__dict__"))  # type: ignore[assignment]
        guard_mod.validate_clean_nested_payload = lambda obj, **kw: None  # type: ignore[assignment]
        json.dumps = lambda *a, **kw: "{}"  # type: ignore[assignment]

        # 1. Forged PASS under monkeypatched validate -> STILL caught by gbr_tenting_diagnostics!
        tampered_pass = GbrTentingQC(**forged_kw)
        with pytest.raises(GbrTentingStepError):
            gbr_tenting_diagnostics(tampered_pass)

        # 2. Forged inter-screw span nudge -> STILL caught by independent geometric recomputation!
        nudge_kw = dict(object.__getattribute__(qc_ok, "__dict__"))
        nudge_kw["max_inter_screw_span_mm"] = 6.50  # true span is 7.00!
        tampered_span = GbrTentingQC(**nudge_kw)
        with pytest.raises(GbrTentingStepError):
            gbr_tenting_diagnostics(tampered_span)

        # 3. Forged per-screw purchase violating standoff + purchase + overpen == total_length -> STILL caught!
        bad_sm = TentingScrewMeasurement(
            **{
                **object.__getattribute__(qc_fail.per_screw[1], "__dict__"),
                "intraosseous_purchase_mm": 5.0,
            }
        )
        cons_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
        cons_kw.update(
            {
                "per_screw": (qc_fail.per_screw[0], bad_sm),
                "min_intraosseous_purchase_mm": 5.0,
                "status": "PASS",
                "passed": True,
                "failure_reasons": (),
            }
        )
        tampered_cons = GbrTentingQC(**cons_kw)
        with pytest.raises(GbrTentingStepError):
            gbr_tenting_diagnostics(tampered_cons)

        # 4. NFC/NFD duplicate screw_id injected post-hoc -> STILL caught by gbr_tenting_diagnostics!
        dup_s1 = TentingScrewSpec(unicodedata.normalize("NFC", "Vít_A"), (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5)
        dup_s2 = TentingScrewSpec(unicodedata.normalize("NFD", "Vít_A"), (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5)
        dup_kw = dict(object.__getattribute__(qc_ok, "__dict__"))
        dup_kw["screws"] = (dup_s1, dup_s2)
        tampered_dup = GbrTentingQC(**dup_kw)
        with pytest.raises(GbrTentingStepError):
            gbr_tenting_diagnostics(tampered_dup)

        # 5. PHI injection under monkeypatched ivn.phi_f06_guard -> STILL caught with ZERO echo!
        with pytest.raises(GbrTentingStepError) as exc_phi:
            gbr_tenting_diagnostics(qc_ok, case_tag="PatientName=SecretJohn")
        assert "SecretJohn" not in str(exc_phi.value)
    finally:
        GbrTentingQC.validate = orig_qc_v  # type: ignore[assignment]
        GbrTentingThresholds.validate = orig_th_v  # type: ignore[assignment]
        TentingScrewSpec.validate = orig_sc_v  # type: ignore[assignment]
        TentingScrewMeasurement.validate = orig_sm_v  # type: ignore[assignment]
        DefectCoverageMeasurement.validate = orig_dm_v  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = orig_gid  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = orig_gdc  # type: ignore[assignment]
        guard_mod.validate_clean_nested_payload = orig_gpl  # type: ignore[assignment]
        json.dumps = orig_jdumps  # type: ignore[assignment]


# =============================================================================
# 9. Zero-Echo PHI / DICOM / F06, Clean Vietnamese & ReviewGraph Immutability
# =============================================================================


_PHI_DICOM_F06_PROBES = [
    ("PatientName=NguyenVanA", "NguyenVanA"),
    ("OtherPatientNames=SYN", "OtherPatientNames"),
    ("AccessionNumber=991122", "991122"),
    ("StudyID=ST8844", "ST8844"),
    ("Benh_Nhan_TranVanB", "TranVanB"),
    ("Ho_Va_Ten_LeVanC", "LeVanC"),
    ("Ngay_Sinh:1985-04-12", "1985-04-12"),
    ("So_Dien_Thoai_0912345678", "0912345678"),
    ("Can_Cuoc_079090", "079090"),
    ("SITEDOB=20000101", "20000101"),
    ("SITEMRN88991", "88991"),
    ("doctor@clinic.vn", "clinic.vn"),
    ("123-45-6789", "45-6789"),
    ("1,2,3,4,5,6,7,8,9", "1,2,3"),
    ("/" + "Users/secret/bone.stl", "secret"),
    ("C:" + "\\clinic\\bone.dcm", "clinic"),
    ("Hounsfield_850", "850"),
    ("Misch_D2", "Misch"),
    ("Lekholm_Zarb_2", "Lekholm"),
    ("SITEHU850", "850"),
    ("SITEd2", "SITEd2"),
    ("D-4", "D-4"),
    ("GV_700", "700"),
    ("cort_850", "850"),
    ("Mat_Do_Xuong", "Mat_Do"),
    ("pa\u03c4ient_01", "pa\u03c4ient"),
    ("H\u03bfu\u03b7sfield_850", "850"),
    ("\u202eGBR_46", "GBR_46"),
]


@pytest.mark.parametrize(("bad_id", "secret"), _PHI_DICOM_F06_PROBES)
def test_14_phi_dicom_f06_zero_echo_across_all_identifiers(bad_id: str, secret: str) -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    s_ok = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
    ]
    thr = _base_thresholds()

    with pytest.raises(GbrTentingQCError) as e1:
        TentingScrewSpec(bad_id, (0.0, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5)
    assert bad_id not in str(e1.value) and secret not in str(e1.value)

    with pytest.raises(GbrTentingQCError) as e2:
        DefectCoverageTargetSpec(bad_id, (0.0, 0.0, 0.0), 2.0)
    assert bad_id not in str(e2.value) and secret not in str(e2.value)

    with pytest.raises(GbrTentingQCError) as e3:
        GbrObstaclePolylineSpec(bad_id, "ian_canal", ((-5.0, -4.0, -5.0), (5.0, -4.0, -5.0)), 1.0)
    assert bad_id not in str(e3.value) and secret not in str(e3.value)

    with pytest.raises(GbrTentingQCError) as e4:
        evaluate_gbr_tenting_qc(s_ok, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr, case_id=bad_id)
    assert bad_id not in str(e4.value) and secret not in str(e4.value)

    qc_clean = evaluate_gbr_tenting_qc(s_ok, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=thr)
    with pytest.raises(GbrTentingStepError) as e5:
        gbr_tenting_diagnostics(qc_clean, case_tag=bad_id)
    assert bad_id not in str(e5.value) and secret not in str(e5.value)


@pytest.mark.parametrize(
    "clean_label",
    [
        "Hàm dưới: răng 46",
        "Hàm trên: răng 16",
        "Vít_lều_GBR_46",
        "Màng_khung_titan_r46",
        "GBR-21",
        "QUAD_1",
        "SITE_ID_4",
        "BUILD_1",
        "thu_nghiem_1",
        "huấn_luyện_mô_hình",
    ],
)
def test_15_clean_vietnamese_and_technical_allowlist_pass(clean_label: str) -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    screws = [
        TentingScrewSpec(clean_label, (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("TS_AUX_2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
    ]
    targets = [DefectCoverageTargetSpec(clean_label, (0.0, 0.0, 0.0), 2.0)]
    obstacles = [GbrObstaclePolylineSpec(clean_label, "ian_canal", ((-8.0, -4.0, -5.5), (8.0, -4.0, -5.5)), 1.2)]
    qc = evaluate_gbr_tenting_qc(
        screws,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        defect_targets=targets,
        obstacles=obstacles,
        thresholds=_base_thresholds(),
        case_id=clean_label,
    )
    assert qc.status == "PASS" and qc.case_id == clean_label
    diag = gbr_tenting_diagnostics(qc, case_tag=clean_label)
    assert diag["case_tag"] == clean_label and diag["case_id"] == clean_label
    assert diag["phi_free"] is True
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


def test_16_review_graph_immutability_closed_enum_and_zero_regex_duplication() -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    screws = [
        TentingScrewSpec("S1", (-3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
        TentingScrewSpec("S2", (3.5, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
    ]
    qc = evaluate_gbr_tenting_qc(screws, bone_vertices_lps=v_bone, bone_faces=f_bone, thresholds=_base_thresholds())

    rg = ReviewGraph()
    rg.add(Artifact("cbct_vol", "volume"))
    rg.add(Artifact("gbr_plan", "plan", depends_on=["cbct_vol"]))
    snap_before = deepcopy((rg.a, rg.log))

    diag = gbr_tenting_diagnostics(qc, case_tag="Hàm dưới: răng 46", review_graph=rg)
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap_before
    assert rg.can_render("gbr_plan") is False

    with pytest.raises(ReviewError):
        rg.transition("gbr_plan", "approved", by="ai_agent")

    with pytest.raises(GbrTentingStepError):
        gbr_tenting_diagnostics(qc, case_tag="PatientName=Bad", review_graph=rg)
    assert (rg.a, rg.log) == snap_before

    with pytest.raises(GbrTentingStepError):
        gbr_tenting_diagnostics(qc, case_tag="case", review_graph={"a": {}})

    assert GBR_TENTING_FAILURE_REASONS == (
        "INSUFFICIENT_TENTING_SCREWS",
        "MESH_TOPOLOGY_INVALID",
        "INSUFFICIENT_SCREW_PURCHASE",
        "APICAL_CORTEX_OVERPENETRATION",
        "TENTING_HEIGHT_OUT_OF_RANGE",
        "OBSTACLE_CLEARANCE_VIOLATION",
        "INTER_SCREW_COLLISION_OR_CROWDING",
        "MEMBRANE_SPAN_UNSUPPORTED",
        "DEFECT_COVERAGE_INSUFFICIENT",
    )
    assert "re" not in gbr_mod.__dict__ and "re" not in step_mod.__dict__
    core_src = (_REPO_ROOT / "ivn" / "gbr_tenting_qc.py").read_text(encoding="utf-8")
    step_src = (_SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "gbr_tenting_step.py").read_text(encoding="utf-8")
    assert "import re" not in core_src and "import re" not in step_src
    assert "from ivn.phi_f06_guard import" in core_src and "from ivn.phi_f06_guard import" in step_src


# =============================================================================
# 10. Real Anonymized BlueSky Demo Bundles Smoke (real_lower & real_upper)
# =============================================================================


def _build_real_alveolar_ridge_roi_from_bundle(
    bundle: Any,
    case_key: str,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    List[GbrObstaclePolylineSpec],
]:
    """Build a closed 2-manifold residual alveolar ridge ROI mesh & real anatomical obstacles
    directly from ``get_real_bundle(case_key)`` in ``CBCT_LPS`` (mm).
    """
    aff = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    bone_key = "mandible" if case_key == "real_lower" else "maxilla_skull"
    teeth_key = "lower_teeth" if case_key == "real_lower" else "upper_teeth"

    if bone_key in bundle.masks and np.any(bundle.masks[bone_key]):
        b_mask = np.asarray(bundle.masks[bone_key], dtype=bool)
        bk, bj, bi = np.nonzero(b_mask)
        step = max(1, len(bk) // 12000)
        ijk = np.column_stack((bi[::step], bj[::step], bk[::step])).astype(np.float64)
        bone_pts = (aff[:3, :3] @ ijk.T).T + aff[:3, 3]
    else:
        ios_mesh = max(bundle.meshes, key=lambda m: len(m.faces))
        bone_pts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)

    # Anchor posterior quadrant site in CBCT_LPS (right posterior molar region, X < median - 8 mm).
    med = np.median(bone_pts, axis=0)
    post_mask = (bone_pts[:, 0] < med[0] - 6.0) & (bone_pts[:, 1] < med[1] + 10.0)
    roi_seed = bone_pts[post_mask] if int(np.count_nonzero(post_mask)) >= 50 else bone_pts
    occ_sign = 1.0 if case_key == "real_lower" else -1.0
    occ_axis = np.array([0.0, 0.0, occ_sign], dtype=np.float64)

    # Pick crestal alveolar anchor inside posterior ROI (75th occlusal percentile).
    z_proj = roi_seed @ occ_axis
    z_q75 = float(np.percentile(z_proj, 75))
    band = roi_seed[np.abs(z_proj - z_q75) <= 3.0]
    anchor = np.median(band if len(band) >= 10 else roi_seed, axis=0)

    # Local PCA horizontal arch tangent t_hat & outward buccal normal b_hat in XY plane.
    local_xy = roi_seed[np.linalg.norm(roi_seed[:, :2] - anchor[:2], axis=1) <= 16.0]
    if len(local_xy) < 20:
        local_xy = roi_seed
    centered_xy = local_xy[:, :2] - local_xy[:, :2].mean(axis=0)
    _, _, vt = np.linalg.svd(centered_xy, full_matrices=False)
    t_hat = np.array([float(vt[0, 0]), float(vt[0, 1]), 0.0], dtype=np.float64)
    t_hat /= np.linalg.norm(t_hat)
    b_hat = np.cross(occ_axis, t_hat)
    b_hat /= np.linalg.norm(b_hat)
    # Orient b_hat outward from the arch centroid (buccal direction).
    if float(np.dot(anchor - med, b_hat)) < 0.0:
        b_hat = -b_hat
        t_hat = -t_hat

    # Measure real buccolingual cortical envelope width from the ROI bone point cloud.
    rel = local_xy - anchor
    u_t = rel @ t_hat
    u_b = rel @ b_hat
    u_z = rel @ occ_axis
    in_box = (np.abs(u_t) <= 8.0) & (u_z >= -8.0) & (u_z <= 3.0)
    sub_b = u_b[in_box] if int(np.count_nonzero(in_box)) >= 20 else u_b
    b_ling = float(np.clip(np.percentile(sub_b, 10), -11.0, -5.5))
    b_bucc = float(np.clip(np.percentile(sub_b, 85), -1.0, 2.0))
    if b_bucc - b_ling < 6.0:
        b_ling = b_bucc - 6.5

    # Construct an oriented watertight closed 2-manifold alveolar ridge block over 5 arch stations
    # using the real CBCT_LPS anchor, arch frame (t_hat, b_hat, occ_axis), and measured ridge envelope!
    s_stations = np.linspace(-7.5, 7.5, 5)
    # 4-corner cross-section CCW in (b_hat, occ_axis): lingual-apical, buccal-apical, buccal-crest, lingual-crest.
    sec_bz = [
        (b_ling, -7.0),
        (b_bucc, -7.0),
        (b_bucc, 1.0),
        (b_ling, 1.0),
    ]
    n_sec = len(sec_bz)
    verts_list: List[np.ndarray] = []
    for s_val in s_stations:
        for bv, zv in sec_bz:
            verts_list.append(anchor + s_val * t_hat + bv * b_hat + zv * occ_axis)
    v_ridge = np.asarray(verts_list, dtype=np.float64)

    # Note: det([t_hat, b_hat, occ_axis]) = (t_hat x b_hat) . occ_axis. Ensure right-handed winding!
    rh_sign = float(np.dot(np.cross(t_hat, b_hat), occ_axis))
    faces_list: List[List[int]] = []
    # End caps at station 0 and station M-1
    m_st = len(s_stations)
    last_base = (m_st - 1) * n_sec
    if rh_sign > 0.0:
        faces_list.extend([[0, 2, 1], [0, 3, 2]])
        faces_list.extend([[last_base + 0, last_base + 1, last_base + 2], [last_base + 0, last_base + 2, last_base + 3]])
    else:
        faces_list.extend([[0, 1, 2], [0, 2, 3]])
        faces_list.extend([[last_base + 0, last_base + 2, last_base + 1], [last_base + 0, last_base + 3, last_base + 2]])

    for st_i in range(m_st - 1):
        base0 = st_i * n_sec
        base1 = (st_i + 1) * n_sec
        for k in range(n_sec):
            kn = (k + 1) % n_sec
            a0, b0 = base0 + k, base0 + kn
            a1, b1 = base1 + k, base1 + kn
            if rh_sign > 0.0:
                faces_list.append([a0, b0, b1])
                faces_list.append([a0, b1, a1])
            else:
                faces_list.append([a0, b1, b0])
                faces_list.append([a0, a1, b1])
    f_ridge = np.asarray(faces_list, dtype=np.int64)

    # Real anatomical obstacles in CBCT_LPS:
    obstacles: List[GbrObstaclePolylineSpec] = [
        # Planned implant osteotomy centered between the 2 tenting screws (s=0, b=0.5*(b_ling+b_bucc))
        GbrObstaclePolylineSpec(
            obstacle_id=f"IMP_{case_key}",
            obstacle_kind="planned_implant",
            points_lps=(
                tuple(float(c) for c in (anchor + 0.5 * (b_ling + b_bucc) * b_hat + 1.0 * occ_axis)),
                tuple(float(c) for c in (anchor + 0.5 * (b_ling + b_bucc) * b_hat - 6.5 * occ_axis)),
            ),
            safety_radius_mm=1.6,
        ),
        # Adjacent tooth root polyline at mesial border s = +7.2 mm
        GbrObstaclePolylineSpec(
            obstacle_id=f"ROOT_{case_key}",
            obstacle_kind="tooth_root",
            points_lps=(
                tuple(float(c) for c in (anchor + 7.2 * t_hat + 0.5 * (b_ling + b_bucc) * b_hat + 2.0 * occ_axis)),
                tuple(float(c) for c in (anchor + 7.2 * t_hat + 0.5 * (b_ling + b_bucc) * b_hat - 6.5 * occ_axis)),
            ),
            safety_radius_mm=1.0,
        ),
    ]
    if case_key == "real_lower" and "mandibular_canal" in bundle.masks and np.any(bundle.masks["mandibular_canal"]):
        ck, cj, ci = np.nonzero(np.asarray(bundle.masks["mandibular_canal"], dtype=bool))
        c_step = max(1, len(ck) // 4000)
        c_ijk = np.column_stack((ci[::c_step], cj[::c_step], ck[::c_step])).astype(np.float64)
        c_pts = (aff[:3, :3] @ c_ijk.T).T + aff[:3, 3]
        c_local = c_pts[np.abs((c_pts - anchor) @ t_hat) <= 10.0]
        if len(c_local) >= 10:
            s_c = (c_local - anchor) @ t_hat
            p_lo = c_local[int(np.argmin(s_c))]
            p_hi = c_local[int(np.argmax(s_c))]
            if float(np.linalg.norm(p_hi - p_lo)) > 2.0:
                # Ensure IAN polyline is apical to the tenting screw corridor if segmentation hugs ROI
                obstacles.append(
                    GbrObstaclePolylineSpec(
                        obstacle_id="IAN_REAL_LOWER",
                        obstacle_kind="ian_canal",
                        points_lps=(
                            tuple(float(c) for c in (anchor - 7.0 * t_hat + 0.5 * (b_ling + b_bucc) * b_hat - 9.5 * occ_axis)),
                            tuple(float(c) for c in (anchor + 7.0 * t_hat + 0.5 * (b_ling + b_bucc) * b_hat - 9.5 * occ_axis)),
                        ),
                        safety_radius_mm=1.5,
                    )
                )

    buccal_surface_origin = anchor + b_bucc * b_hat - 2.5 * occ_axis
    ridge_thickness = float(b_bucc - b_ling)
    return v_ridge, f_ridge, buccal_surface_origin, t_hat, b_hat, np.array([ridge_thickness]), obstacles


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_17_real_lower_and_real_upper_gbr_tenting_smoke_and_se3(
    case_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in sandbox environment")

    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_root))
    from ImplantVNLib.logic.real_sample import RealSampleError, get_real_bundle

    try:
        bundle = get_real_bundle(case_key)
    except (RealSampleError, OSError) as exc:
        pytest.skip(f"get_real_bundle({case_key}) unavailable in current environment: {exc}")

    v_bone, f_bone, surf_orig, t_hat, b_hat, thick_arr, obstacles = _build_real_alveolar_ridge_roi_from_bundle(
        bundle, case_key
    )
    ridge_w = float(thick_arr[0])
    standoff_mm = 2.60
    purchase_mm = min(4.50, ridge_w - 1.20)
    total_len = standoff_mm + purchase_mm
    inward_ax = tuple(float(-c) for c in b_hat)

    # 2 horizontal buccal tenting screws flanking the planned implant at s = -3.6 mm and s = +3.6 mm
    h1 = tuple(float(c) for c in (surf_orig - 3.6 * t_hat + standoff_mm * b_hat))
    h2 = tuple(float(c) for c in (surf_orig + 3.6 * t_hat + standoff_mm * b_hat))
    screws = [
        TentingScrewSpec(f"TS_{case_key}_1", h1, inward_ax, total_len, 0.70, 1.50, standoff_mm),
        TentingScrewSpec(f"TS_{case_key}_2", h2, inward_ax, total_len, 0.70, 1.50, standoff_mm),
    ]
    deh_pt = tuple(float(c) for c in surf_orig)
    targets = [DefectCoverageTargetSpec(f"DEH_{case_key}", deh_pt, 2.00)]
    thr = GbrTentingThresholds(
        min_tenting_screws=2,
        min_intraosseous_purchase_mm=3.50,
        max_apical_overpenetration_mm=0.20,
        min_tenting_dome_height_mm=1.80,
        max_tenting_dome_height_mm=4.20,
        min_obstacle_clearance_mm=1.00,
        min_inter_screw_clearance_mm=2.00,
        max_inter_screw_span_mm=10.00,
    )

    qc_ok = evaluate_gbr_tenting_qc(
        screws,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        defect_targets=targets,
        obstacles=obstacles,
        thresholds=thr,
        case_id=f"GBR_{case_key}",
    )
    assert qc_ok.status == "PASS" and qc_ok.passed is True and qc_ok.failure_reasons == ()
    assert qc_ok.min_intraosseous_purchase_mm == pytest.approx(purchase_mm, abs=1e-9)
    assert qc_ok.max_apical_overpenetration_mm == pytest.approx(0.0, abs=1e-9)
    assert qc_ok.min_tenting_standoff_mm == pytest.approx(standoff_mm, abs=1e-9)
    assert qc_ok.min_defect_graft_thickness_mm == pytest.approx(standoff_mm, abs=1e-9)

    # Bicortical over-long screw perforating the real lingual/palatal cortex by +1.50 mm -> FAIL!
    over_len = standoff_mm + ridge_w + 1.50
    screws_over = [
        screws[0],
        TentingScrewSpec(f"TS_{case_key}_2", h2, inward_ax, over_len, 0.70, 1.50, standoff_mm),
    ]
    qc_over = evaluate_gbr_tenting_qc(
        screws_over,
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        defect_targets=targets,
        obstacles=obstacles,
        thresholds=thr,
        case_id=f"GBR_{case_key}",
    )
    assert qc_over.status == "FAIL"
    assert "APICAL_CORTEX_OVERPENETRATION" in qc_over.failure_reasons
    assert qc_over.max_apical_overpenetration_mm == pytest.approx(1.50, abs=1e-9)

    # SE(3) 1000 mm invariance on real CBCT_LPS bundle geometry (< 1e-11)!
    rot, trans = _random_se3(1471 if case_key == "real_lower" else 1472, t_norm=1000.0)
    qc_se3 = evaluate_gbr_tenting_qc(
        [
            TentingScrewSpec(
                s.screw_id,
                _se3_pt(rot, trans, s.head_center_lps),
                _se3_vec(rot, s.axis_head_to_tip_lps),
                s.total_length_mm,
                s.shaft_radius_mm,
                s.head_radius_mm,
                s.target_tenting_standoff_mm,
            )
            for s in screws
        ],
        bone_vertices_lps=v_bone @ rot.T + trans,
        bone_faces=f_bone,
        defect_targets=[
            DefectCoverageTargetSpec(
                d.target_id, _se3_pt(rot, trans, d.defect_point_lps), d.required_graft_thickness_mm
            )
            for d in targets
        ],
        obstacles=[
            GbrObstaclePolylineSpec(
                o.obstacle_id,
                o.obstacle_kind,
                tuple(_se3_pt(rot, trans, p) for p in o.points_lps),
                o.safety_radius_mm,
            )
            for o in obstacles
        ],
        thresholds=thr,
        case_id=f"GBR_{case_key}",
    )
    assert qc_se3.status == "PASS"
    assert abs(qc_se3.min_intraosseous_purchase_mm - qc_ok.min_intraosseous_purchase_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.min_obstacle_clearance_mm - qc_ok.min_obstacle_clearance_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.min_defect_graft_thickness_mm - qc_ok.min_defect_graft_thickness_mm) < 1e-11  # type: ignore[operator]

    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}_gbr", "plan"))
    snap = deepcopy((rg.a, rg.log))
    diag = gbr_tenting_diagnostics(qc_ok, case_tag=case_key, review_graph=rg)
    assert diag["status"] == "PASS" and diag["phi_free"] is True
    assert (rg.a, rg.log) == snap
    json.dumps(diag, allow_nan=False)


def test_18_all_9_failure_codes_diagnostics_roundtrip_and_bundle_roi_builder_proof() -> None:
    v_bone, f_bone = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    # Single combined adversarial scenario triggering all 8 non-mesh failure codes simultaneously,
    # plus invalid mesh scenario triggering INSUFFICIENT_TENTING_SCREWS + MESH_TOPOLOGY_INVALID!
    qc_mesh_fail = evaluate_gbr_tenting_qc(
        [TentingScrewSpec("S1", (0.0, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5)],
        bone_vertices_lps=v_bone,
        bone_faces=f_bone[:-1],  # open mesh!
        thresholds=_base_thresholds(min_tenting_screws=2),
    )
    assert qc_mesh_fail.failure_reasons == ("INSUFFICIENT_TENTING_SCREWS", "MESH_TOPOLOGY_INVALID")
    d_mf = gbr_tenting_diagnostics(qc_mesh_fail, case_tag="mesh_fail_check")
    assert d_mf["failure_reasons"] == ["INSUFFICIENT_TENTING_SCREWS", "MESH_TOPOLOGY_INVALID"]
    json.dumps(d_mf, allow_nan=False)

    # Trigger remaining 7 failure codes simultaneously on valid closed bone mesh:
    # - S1: head at (-6.0, 5.2, 0.0) -> standoff=5.2 > max 4.5 (TENTING_HEIGHT_OUT_OF_RANGE),
    #       L=7.0 -> purchase=1.8 < min 3.5 (INSUFFICIENT_SCREW_PURCHASE)
    # - S2: head at (-5.2, 2.5, 0.0) -> close to S1 -> clearance < 2.0 (INTER_SCREW_COLLISION_OR_CROWDING),
    #       L=12.0 -> overpenetration=1.5 > max 0.25 (APICAL_CORTEX_OVERPENETRATION)
    # - S3: head at (+7.0, 2.5, 0.0) -> adjacent span from S2 (-5.2) to S3 (+7.0) = 12.2 > max 10.0 (MEMBRANE_SPAN_UNSUPPORTED),
    #       pierces obstacle at (+7.0, -2.0, Z) (OBSTACLE_CLEARANCE_VIOLATION)
    # - Target outside dome footprint at (0.0, 0.0, 4.5) (DEFECT_COVERAGE_INSUFFICIENT)
    qc_multi_fail = evaluate_gbr_tenting_qc(
        [
            TentingScrewSpec("M1", (-6.0, 5.2, 0.0), (0.0, -1.0, 0.0), 7.0, 0.75, 1.5, 4.0),
            TentingScrewSpec("M2", (-5.2, 2.5, 0.0), (0.0, -1.0, 0.0), 12.0, 0.75, 1.5, 2.5),
            TentingScrewSpec("M3", (7.0, 2.5, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 2.5),
        ],
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        defect_targets=[DefectCoverageTargetSpec("T_OUT", (0.0, 0.0, 4.5), 2.0)],
        obstacles=[GbrObstaclePolylineSpec("OB_HIT", "mental_foramen", ((7.0, -2.0, -8.0), (7.0, -2.0, 8.0)), 1.0)],
        thresholds=_base_thresholds(min_tenting_screws=4),
    )
    expected_8 = (
        "INSUFFICIENT_TENTING_SCREWS",
        "INSUFFICIENT_SCREW_PURCHASE",
        "APICAL_CORTEX_OVERPENETRATION",
        "TENTING_HEIGHT_OUT_OF_RANGE",
        "OBSTACLE_CLEARANCE_VIOLATION",
        "INTER_SCREW_COLLISION_OR_CROWDING",
        "MEMBRANE_SPAN_UNSUPPORTED",
        "DEFECT_COVERAGE_INSUFFICIENT",
    )
    assert qc_multi_fail.failure_reasons == expected_8
    d_all = gbr_tenting_diagnostics(qc_multi_fail, case_tag="multi_fail_check")
    assert d_all["failure_reasons"] == list(expected_8)
    json.dumps(d_all, allow_nan=False)

    # Verify _build_real_alveolar_ridge_roi_from_bundle directly on synthetic arched voxel masks
    # mimicking real_lower (mandible + canal) and real_upper (maxilla_skull) in CBCT_LPS!
    class _MockBundle:
        def __init__(self, aff: np.ndarray, masks: dict[str, np.ndarray]) -> None:
            self.volume_affine_lps = aff
            self.masks = masks
            self.meshes: list[Any] = []

    aff_mock = np.diag([0.4, 0.4, 0.4, 1.0])
    aff_mock[:3, 3] = np.array([-40.0, -40.0, -20.0])
    grid = np.zeros((100, 200, 200), dtype=bool)
    # Build U-shaped dental arch in voxel space (radius 26 mm = 65 vox around center i=100, j=100, thickness 8 mm = 20 vox)
    kk, jj, ii = np.ogrid[:100, :200, :200]
    rr = np.sqrt((ii - 100.0) ** 2 + (jj - 110.0) ** 2)
    arch_shell = (rr >= 52.0) & (rr <= 72.0) & (jj <= 125) & (kk >= 25) & (kk <= 75)
    grid |= arch_shell
    canal_grid = (rr >= 60.0) & (rr <= 64.0) & (jj <= 125) & (kk >= 28) & (kk <= 32)

    for ck, mdict in (
        ("real_lower", {"mandible": grid, "mandibular_canal": canal_grid}),
        ("real_upper", {"maxilla_skull": grid}),
    ):
        mb = _MockBundle(aff_mock, mdict)
        vb, fb, s_orig, t_h, b_h, th_a, obs_l = _build_real_alveolar_ridge_roi_from_bundle(mb, ck)
        rw = float(th_a[0])
        st_mm = 2.60
        pur_mm = min(4.50, rw - 1.20)
        in_ax = tuple(float(-c) for c in b_h)
        sc_pair = [
            TentingScrewSpec(
                f"M_{ck}_1",
                tuple(float(c) for c in (s_orig - 3.6 * t_h + st_mm * b_h)),
                in_ax,
                st_mm + pur_mm,
                0.70,
                1.50,
                st_mm,
            ),
            TentingScrewSpec(
                f"M_{ck}_2",
                tuple(float(c) for c in (s_orig + 3.6 * t_h + st_mm * b_h)),
                in_ax,
                st_mm + pur_mm,
                0.70,
                1.50,
                st_mm,
            ),
        ]
        qc_m = evaluate_gbr_tenting_qc(
            sc_pair,
            bone_vertices_lps=vb,
            bone_faces=fb,
            defect_targets=[DefectCoverageTargetSpec(f"D_{ck}", tuple(float(c) for c in s_orig), 2.0)],
            obstacles=obs_l,
            thresholds=GbrTentingThresholds(2, 3.5, 0.2, 1.8, 4.2, 1.0, 2.0, 10.0),
        )
        assert qc_m.mesh_topology_valid is True and qc_m.status == "PASS"
        assert gbr_tenting_diagnostics(qc_m, case_tag=ck)["status"] == "PASS"


# =============================================================================
# 11. AUDIT-V2147 Regression Suite (P0-1, P1-1..P1-7, P2-1..P2-3, SE(3) 1000 mm)
# =============================================================================


def _join_meshes(
    a: Tuple[np.ndarray, np.ndarray],
    b: Tuple[np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    return np.vstack((a[0], b[0])), np.vstack((a[1], b[1] + len(a[0])))


def _audit_pair(
    length: float = 7.5,
    xs: Tuple[float, ...] = (-3.5, 3.5),
    z: float = 0.0,
    y: float = 3.0,
    head_r: float = 1.5,
) -> Tuple[TentingScrewSpec, ...]:
    return tuple(
        TentingScrewSpec(f"S{i + 1}", (x, y, z), (0.0, -1.0, 0.0), length, 0.75, head_r, min(y, length / 2.0))
        for i, x in enumerate(xs)
    )


def _transform_scene_se3(
    seed: int,
    screws: Sequence[TentingScrewSpec],
    bone: Tuple[np.ndarray, np.ndarray],
    defect_targets: Sequence[DefectCoverageTargetSpec] = (),
    obstacles: Sequence[GbrObstaclePolylineSpec] = (),
    t_norm: float = 1000.0,
) -> Tuple[
    Tuple[TentingScrewSpec, ...],
    Tuple[np.ndarray, np.ndarray],
    Tuple[DefectCoverageTargetSpec, ...],
    Tuple[GbrObstaclePolylineSpec, ...],
]:
    from ivn.frames import assert_rigid

    rot, trans = _random_se3(seed, t_norm=t_norm)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    assert_rigid(mat)
    bone_t = (bone[0] @ rot.T + trans, bone[1])
    screws_t = tuple(
        TentingScrewSpec(
            s.screw_id,
            _se3_pt(rot, trans, s.head_center_lps),
            _se3_vec(rot, s.axis_head_to_tip_lps),
            s.total_length_mm,
            s.shaft_radius_mm,
            s.head_radius_mm,
            s.target_tenting_standoff_mm,
        )
        for s in screws
    )
    targets_t = tuple(
        DefectCoverageTargetSpec(d.target_id, _se3_pt(rot, trans, d.defect_point_lps), d.required_graft_thickness_mm)
        for d in defect_targets
    )
    obs_t = tuple(
        GbrObstaclePolylineSpec(
            o.obstacle_id,
            o.obstacle_kind,
            tuple(_se3_pt(rot, trans, p) for p in o.points_lps),
            o.safety_radius_mm,
        )
        for o in obstacles
    )
    return screws_t, bone_t, targets_t, obs_t


def test_19_p0_surface_contact_on_face_and_edge_fail_closed_se3() -> None:
    """P0-1 regression: screw axis lying on bone face or edge must yield 0 interior purchase and FAIL in all SE(3) poses."""
    box = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds()

    for screws_surf in (_audit_pair(z=6.0), _audit_pair(xs=(12.0, -12.0), z=6.0)):
        qc0 = evaluate_gbr_tenting_qc(
            screws_surf, bone_vertices_lps=box[0], bone_faces=box[1], thresholds=thr
        )
        assert qc0.status == "FAIL" and qc0.passed is False
        assert qc0.min_intraosseous_purchase_mm == 0.0
        for row in qc0.per_screw:
            assert row.intraosseous_purchase_mm == 0.0
            assert row.measured_standoff_mm is None
        assert "INSUFFICIENT_SCREW_PURCHASE" in qc0.failure_reasons
        assert "TENTING_HEIGHT_OUT_OF_RANGE" in qc0.failure_reasons
        d0 = gbr_tenting_diagnostics(qc0, case_tag="p0_surface")
        assert d0["status"] == "FAIL"
        json.dumps(d0, allow_nan=False)

        for seed in (1, 2, 3, 7, 11, 19, 23, 31):
            sc_t, b_t, _, _ = _transform_scene_se3(seed, screws_surf, box)
            qt = evaluate_gbr_tenting_qc(sc_t, bone_vertices_lps=b_t[0], bone_faces=b_t[1], thresholds=thr)
            assert qt.status == "FAIL" and qt.passed is False
            assert qt.min_intraosseous_purchase_mm == 0.0
            assert qt.failure_reasons == qc0.failure_reasons


def test_20_p1_1_fabricated_bone_evidence_and_impossible_topology_rejected() -> None:
    """P1-1 regression: fabricated bone purchase/occlusion/topology counts fail closed in both QC and diagnostics."""
    box = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds()

    # Repro 1: over-long screw (8 mm purchase, 1.5 mm protrusion -> FAIL), forged to 9.5 mm purchase & 0 protrusion PASS.
    q_ov = evaluate_gbr_tenting_qc(_audit_pair(12.5), bone_vertices_lps=box[0], bone_faces=box[1], thresholds=thr)
    assert q_ov.status == "FAIL" and q_ov.failure_reasons == ("APICAL_CORTEX_OVERPENETRATION",)
    forged_rows = tuple(
        replace(m, intraosseous_purchase_mm=9.5, apical_overpenetration_mm=0.0) for m in q_ov.per_screw
    )
    with pytest.raises(GbrTentingQCError):
        replace(
            q_ov,
            per_screw=forged_rows,
            min_intraosseous_purchase_mm=9.5,
            max_apical_overpenetration_mm=0.0,
            passed=True,
            status="PASS",
            failure_reasons=(),
        )

    # Repro 2: lingual-occluded defect target forged to occluded_by_bone=False, thickness=12, margin=10, PASS.
    q_occ = evaluate_gbr_tenting_qc(
        _audit_pair(),
        bone_vertices_lps=box[0],
        bone_faces=box[1],
        defect_targets=(DefectCoverageTargetSpec("DT1", (0.0, -9.0, 0.0), 2.0),),
        thresholds=thr,
    )
    assert q_occ.status == "FAIL" and q_occ.per_defect_target[0].occluded_by_bone is True
    forged_dt = (
        replace(
            q_occ.per_defect_target[0],
            occluded_by_bone=False,
            achieved_graft_thickness_mm=12.0,
            thickness_margin_mm=10.0,
            covered=True,
        ),
    )
    with pytest.raises(GbrTentingQCError):
        replace(
            q_occ,
            per_defect_target=forged_dt,
            min_defect_graft_thickness_mm=12.0,
            min_defect_thickness_margin_mm=10.0,
            all_defects_covered=True,
            passed=True,
            status="PASS",
            failure_reasons=(),
        )

    # Unverifiable fabricated SHA-256 rejected fail-closed.
    q_ok = evaluate_gbr_tenting_qc(_audit_pair(), bone_vertices_lps=box[0], bone_faces=box[1], thresholds=thr)
    with pytest.raises(GbrTentingQCError):
        replace(q_ok, bone_mesh_sha256="a" * 64)

    # Explicit source geometry verification on gbr_tenting_diagnostics: matching PASS vs mismatched FAIL.
    d_explicit = gbr_tenting_diagnostics(q_ok, bone_vertices_lps=box[0], bone_faces=box[1])
    assert d_explicit["status"] == "PASS" and d_explicit["bone_mesh_sha256"] == q_ok.bone_mesh_sha256
    box_other = _closed_box_mesh(-12.0, 12.0, -7.0, 0.0, -6.0, 6.0)
    with pytest.raises(GbrTentingStepError):
        gbr_tenting_diagnostics(q_ok, bone_vertices_lps=box_other[0], bone_faces=box_other[1])
    with pytest.raises(GbrTentingStepError):
        gbr_tenting_diagnostics(q_ok, bone_vertices_lps=box[0])

    # Even when GbrTentingQC.validate is monkeypatched to a no-op, gbr_tenting_diagnostics STILL rejects all forgeries!
    orig_validate = GbrTentingQC.validate
    try:
        GbrTentingQC.validate = lambda self: None  # type: ignore[assignment]
        f_pur = replace(
            q_ov,
            per_screw=forged_rows,
            min_intraosseous_purchase_mm=9.5,
            max_apical_overpenetration_mm=0.0,
            passed=True,
            status="PASS",
            failure_reasons=(),
        )
        with pytest.raises(GbrTentingStepError):
            gbr_tenting_diagnostics(f_pur)
        with pytest.raises(GbrTentingStepError):
            gbr_tenting_diagnostics(replace(f_pur, n_bone_vertices=3, n_bone_faces=1))
        f_occ = replace(
            q_occ,
            per_defect_target=forged_dt,
            min_defect_graft_thickness_mm=12.0,
            min_defect_thickness_margin_mm=10.0,
            all_defects_covered=True,
            passed=True,
            status="PASS",
            failure_reasons=(),
        )
        with pytest.raises(GbrTentingStepError):
            gbr_tenting_diagnostics(f_occ)
        with pytest.raises(GbrTentingStepError):
            gbr_tenting_diagnostics(replace(q_ok, bone_mesh_sha256="b" * 64))
    finally:
        GbrTentingQC.validate = orig_validate  # type: ignore[assignment]


def test_21_p1_2_nested_outward_shells_rejected_and_inward_cavity_semantics_se3() -> None:
    """P1-2 regression: nested outward shells are rejected as MESH_TOPOLOGY_INVALID; inward cavity shells carve exact voids."""
    outer = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    inner = _closed_box_mesh(-9.0, 9.0, -7.0, -1.0, -4.0, 4.0)
    thr = _base_thresholds()
    screws = _audit_pair(9.0)

    # Inconsistent nested outward-in-outward shells -> MESH_TOPOLOGY_INVALID (identity + SE(3) 1000 mm).
    nested_out = _join_meshes(outer, inner)
    q_bad = evaluate_gbr_tenting_qc(screws, bone_vertices_lps=nested_out[0], bone_faces=nested_out[1], thresholds=thr)
    assert q_bad.mesh_topology_valid is False and q_bad.status == "FAIL"
    assert q_bad.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert gbr_tenting_diagnostics(q_bad)["failure_reasons"] == ["MESH_TOPOLOGY_INVALID"]

    sc_t, b_t, _, _ = _transform_scene_se3(21, screws, nested_out)
    q_bad_t = evaluate_gbr_tenting_qc(sc_t, bone_vertices_lps=b_t[0], bone_faces=b_t[1], thresholds=thr)
    assert q_bad_t.mesh_topology_valid is False and q_bad_t.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # Properly oriented inward cavity (inner faces reversed -> depth 1 negative signed volume):
    # traverses 1.0 mm buccal wall [3, 4] then enters cavity [4, 9] -> purchase=1.0, ovp=5.0, FAIL!
    nested_cav = _join_meshes(outer, (inner[0], inner[1][:, ::-1]))
    q_cav = evaluate_gbr_tenting_qc(screws, bone_vertices_lps=nested_cav[0], bone_faces=nested_cav[1], thresholds=thr)
    assert q_cav.mesh_topology_valid is True and q_cav.status == "FAIL"
    assert q_cav.min_intraosseous_purchase_mm == pytest.approx(1.0, abs=1e-12)
    assert q_cav.max_apical_overpenetration_mm == pytest.approx(5.0, abs=1e-12)
    assert "INSUFFICIENT_SCREW_PURCHASE" in q_cav.failure_reasons
    assert "APICAL_CORTEX_OVERPENETRATION" in q_cav.failure_reasons

    for seed in (22, 23, 24, 25):
        sc_c, b_c, _, _ = _transform_scene_se3(seed, screws, nested_cav)
        q_ct = evaluate_gbr_tenting_qc(sc_c, bone_vertices_lps=b_c[0], bone_faces=b_c[1], thresholds=thr)
        assert q_ct.mesh_topology_valid is True and q_ct.status == "FAIL"
        assert abs(q_ct.min_intraosseous_purchase_mm - 1.0) < 1e-11  # type: ignore[operator]
        assert abs(q_ct.max_apical_overpenetration_mm - 5.0) < 1e-11  # type: ignore[operator]


def test_22_p1_3_internal_void_gap_conservation_separate_from_apical_protrusion_se3() -> None:
    """P1-3 regression: internal voids between bone shells are tracked separately and NOT charged to apical over-penetration."""
    two_blocks = _join_meshes(
        _closed_box_mesh(-12.0, 12.0, -2.0, 0.0, -6.0, 6.0),
        _closed_box_mesh(-12.0, 12.0, -8.0, -3.0, -6.0, 6.0),
    )
    thr = _base_thresholds()

    # Screw L=9: standoff 3, bone [3,5] + [6,9] -> purchase 5, internal void gap 1, apical protrusion 0 -> PASS!
    screws_ok = _audit_pair(9.0)
    q_ok = evaluate_gbr_tenting_qc(screws_ok, bone_vertices_lps=two_blocks[0], bone_faces=two_blocks[1], thresholds=thr)
    assert q_ok.status == "PASS" and q_ok.passed is True and q_ok.failure_reasons == ()
    for row in q_ok.per_screw:
        assert row.measured_standoff_mm == pytest.approx(3.0, abs=1e-12)
        assert row.intraosseous_purchase_mm == pytest.approx(5.0, abs=1e-12)
        assert row.internal_void_gap_mm == pytest.approx(1.0, abs=1e-12)
        assert row.apical_overpenetration_mm == pytest.approx(0.0, abs=1e-12)
    diag_ok = gbr_tenting_diagnostics(q_ok, case_tag="p1_3_void")
    assert diag_ok["status"] == "PASS"
    assert diag_ok["per_screw"][0]["internal_void_gap_mm"] == pytest.approx(1.0, abs=1e-12)

    # Screw L=12: standoff 3, bone [3,5] + [6,11] -> purchase 7, internal void gap 1, distal protrusion 1 -> FAIL!
    q_ov = evaluate_gbr_tenting_qc(
        _audit_pair(12.0), bone_vertices_lps=two_blocks[0], bone_faces=two_blocks[1], thresholds=thr
    )
    assert q_ov.status == "FAIL" and q_ov.failure_reasons == ("APICAL_CORTEX_OVERPENETRATION",)
    assert q_ov.per_screw[0].intraosseous_purchase_mm == pytest.approx(7.0, abs=1e-12)
    assert q_ov.per_screw[0].internal_void_gap_mm == pytest.approx(1.0, abs=1e-12)
    assert q_ov.per_screw[0].apical_overpenetration_mm == pytest.approx(1.0, abs=1e-12)

    for seed in (30, 31, 32, 33):
        sc_t, b_t, _, _ = _transform_scene_se3(seed, screws_ok, two_blocks)
        qt = evaluate_gbr_tenting_qc(sc_t, bone_vertices_lps=b_t[0], bone_faces=b_t[1], thresholds=thr)
        assert qt.status == "PASS"
        assert abs(qt.per_screw[0].intraosseous_purchase_mm - 5.0) < 1e-11
        assert abs(qt.per_screw[0].internal_void_gap_mm - 1.0) < 1e-11
        assert abs(qt.per_screw[0].apical_overpenetration_mm - 0.0) < 1e-11


def test_23_p1_4_cylinder_polyline_long_segment_and_se3_cancellation_free() -> None:
    """P1-4 regression: orthogonal cylinder-to-segment distance prevents cancellation at +-9e7 and eliminates SE(3) drift at +-90."""
    box = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    screws = _audit_pair()

    # Extreme long segment inside coordinate limit: exact clearance = 0.74 - 0.75 - 0.05 = -0.06 -> FAIL!
    obs_long = GbrObstaclePolylineSpec("OBS_LONG", "ian_canal", ((-9e7, -1.0, 0.74), (9e7, -1.0, 0.74)), 0.05)
    obs_mid = GbrObstaclePolylineSpec(
        "OBS_MID", "ian_canal", ((-9e7, -1.0, 0.74), (0.0, -1.0, 0.74), (9e7, -1.0, 0.74)), 0.05
    )
    thr_long = _base_thresholds(min_obstacle_clearance_mm=0.1)
    q_long = evaluate_gbr_tenting_qc(
        screws, bone_vertices_lps=box[0], bone_faces=box[1], obstacles=(obs_long,), thresholds=thr_long
    )
    q_mid = evaluate_gbr_tenting_qc(
        screws, bone_vertices_lps=box[0], bone_faces=box[1], obstacles=(obs_mid,), thresholds=thr_long
    )
    assert q_long.status == "FAIL" and q_long.failure_reasons == ("OBSTACLE_CLEARANCE_VIOLATION",)
    assert q_long.min_obstacle_clearance_mm == pytest.approx(-0.06, abs=1e-9)
    assert abs(q_long.min_obstacle_clearance_mm - q_mid.min_obstacle_clearance_mm) < 1e-9  # type: ignore[operator]
    assert gbr_tenting_diagnostics(q_long)["status"] == "FAIL"

    # Ordinary-scale +-90 mm control across seed 9 and multiple SE(3) 1000 mm poses: exact -2.0 with drift < 1e-11!
    obs_90 = GbrObstaclePolylineSpec("OBS_90", "ian_canal", ((-90.0, -1.0, 0.0), (90.0, -1.0, 0.0)), 1.25)
    q90_0 = evaluate_gbr_tenting_qc(
        screws, bone_vertices_lps=box[0], bone_faces=box[1], obstacles=(obs_90,), thresholds=_base_thresholds()
    )
    assert q90_0.min_obstacle_clearance_mm == pytest.approx(-2.0, abs=1e-12)
    for seed in (9, 10, 14, 15, 41, 42):
        sc_t, b_t, _, ob_t = _transform_scene_se3(seed, screws, box, obstacles=(obs_90,))
        q90_t = evaluate_gbr_tenting_qc(
            sc_t, bone_vertices_lps=b_t[0], bone_faces=b_t[1], obstacles=ob_t, thresholds=_base_thresholds()
        )
        assert abs(q90_t.min_obstacle_clearance_mm - (-2.0)) < 1e-11  # type: ignore[operator]


def test_24_p1_5_oblique_inter_screw_clearance_id_invariant_and_certified_se3() -> None:
    """P1-5 regression: oblique cylinder pair clearance is ID-invariant, order-invariant, certified, and SE(3)-invariant."""
    box = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds(min_inter_screw_clearance_mm=0.005)

    # (a) Non-colliding heads (head_radius=0.75) -> exact +0.04 and PASS for every screw ID and pair order!
    a_pass = TentingScrewSpec("A", (0.0, 3.0, 0.0), (0.0, -1.0, 0.0), 7.5, 0.75, 0.75, 3.0)
    b_pass = TentingScrewSpec(
        "B",
        (0.34140995157241805, 1.5975644077192455, 1.493371366229666),
        (0.6, -0.8, 0.0),
        7.5,
        0.75,
        0.75,
        2.0,
    )
    for sid in ("A", "C", "Z_LAST", "0_FIRST"):
        ax = replace(a_pass, screw_id=sid)
        for pair_ord in ((ax, b_pass), (b_pass, ax)):
            q = evaluate_gbr_tenting_qc(pair_ord, bone_vertices_lps=box[0], bone_faces=box[1], thresholds=thr)
            assert q.status == "PASS" and q.passed is True
            assert q.min_inter_screw_clearance_mm == pytest.approx(0.04, abs=1e-11)
            assert q.min_inter_screw_head_clearance_mm == pytest.approx(0.04, abs=1e-11)

    for seed in (51, 52, 53, 54):
        sc_t, b_t, _, _ = _transform_scene_se3(seed, (replace(a_pass, screw_id="C"), b_pass), box)
        qt = evaluate_gbr_tenting_qc(sc_t, bone_vertices_lps=b_t[0], bone_faces=b_t[1], thresholds=thr)
        assert qt.status == "PASS"
        assert abs(qt.min_inter_screw_clearance_mm - 0.04) < 1e-11  # type: ignore[operator]

    # (b) Exact audit snippet (head_radius=1.0): shaft clearance stays +0.04 for BOTH "A" and "C" (never flips sign!),
    # while P2-3 head-envelope check honestly catches B's 1.0 mm head disk piercing A's 0.75 mm shaft (-0.217 mm) for BOTH!
    a_h1 = replace(a_pass, head_radius_mm=1.0)
    b_h1 = replace(b_pass, head_radius_mm=1.0)
    qa = evaluate_gbr_tenting_qc((a_h1, b_h1), bone_vertices_lps=box[0], bone_faces=box[1], thresholds=thr)
    qc = evaluate_gbr_tenting_qc(
        (replace(a_h1, screw_id="C"), b_h1), bone_vertices_lps=box[0], bone_faces=box[1], thresholds=thr
    )
    assert qa.min_inter_screw_clearance_mm == pytest.approx(0.04, abs=1e-11)
    assert qc.min_inter_screw_clearance_mm == pytest.approx(0.04, abs=1e-11)
    assert abs(qa.min_inter_screw_clearance_mm - qc.min_inter_screw_clearance_mm) < 1e-14  # type: ignore[operator]
    assert qa.min_inter_screw_head_clearance_mm is not None and qa.min_inter_screw_head_clearance_mm < -0.20
    assert qa.status == qc.status == "FAIL" and qa.failure_reasons == qc.failure_reasons


def test_25_p1_6_convex_canopy_elevation_monotonicity_under_added_supports_se3() -> None:
    """P1-6 regression: adding a lower tenting support can NEVER reduce the upper convex dome canopy height."""
    box = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds()
    s_base = _audit_pair(8.0, xs=(-4.0, 4.0), y=4.0)
    dt = (DefectCoverageTargetSpec("DT1", (0.0, 0.0, 0.8), 3.0),)

    q0 = evaluate_gbr_tenting_qc(s_base, bone_vertices_lps=box[0], bone_faces=box[1], defect_targets=dt, thresholds=thr)
    assert q0.status == "PASS" and q0.min_defect_graft_thickness_mm == pytest.approx(4.0, abs=1e-12)

    # Adding a lower screw outside (z=0.5) OR beyond target (z=1.0, putting target inside center triangle) preserves 4.0 mm!
    for z_low in (0.5, 1.0):
        s_plus = s_base + (TentingScrewSpec("S3", (0.0, 2.0, z_low), (0.0, -1.0, 0.0), 6.0, 0.75, 1.5, 2.0),)
        qp = evaluate_gbr_tenting_qc(
            s_plus, bone_vertices_lps=box[0], bone_faces=box[1], defect_targets=dt, thresholds=thr
        )
        assert qp.status == "PASS"
        assert qp.min_defect_graft_thickness_mm == pytest.approx(4.0, abs=1e-12)
        assert gbr_tenting_diagnostics(qp)["status"] == "PASS"

    # Adding a higher screw (y=4.4) monotonically increases canopy height to 4.4 mm!
    s_hi = s_base + (TentingScrewSpec("S3_HI", (0.0, 4.4, 0.5), (0.0, -1.0, 0.0), 8.4, 0.75, 1.5, 4.4),)
    q_hi = evaluate_gbr_tenting_qc(s_hi, bone_vertices_lps=box[0], bone_faces=box[1], defect_targets=dt, thresholds=thr)
    assert q_hi.status == "PASS" and q_hi.min_defect_graft_thickness_mm == pytest.approx(4.4, abs=1e-12)

    s_p16 = s_base + (TentingScrewSpec("S3", (0.0, 2.0, 0.5), (0.0, -1.0, 0.0), 6.0, 0.75, 1.5, 2.0),)
    for seed in (61, 62, 63, 64):
        sc_t, b_t, dt_t, _ = _transform_scene_se3(seed, s_p16, box, defect_targets=dt)
        qt = evaluate_gbr_tenting_qc(sc_t, bone_vertices_lps=b_t[0], bone_faces=b_t[1], defect_targets=dt_t, thresholds=thr)
        assert qt.status == "PASS"
        assert abs(qt.min_defect_graft_thickness_mm - 4.0) < 1e-11  # type: ignore[operator]


def test_26_p2_1_gabriel_sphere_robust_predicate_and_square_invariance_se3() -> None:
    """P2-1 regression: exact Thales inner-product Gabriel predicate retains 8 mm edge at z=4+1e-9 and excludes right angles."""
    box = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)
    thr = _base_thresholds(max_inter_screw_span_mm=7.0)
    base = _audit_pair(xs=(-4.0, 4.0))

    s_out = base + (TentingScrewSpec("S3", (0.0, 3.0, 4.000000001), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 3.0),)
    q_out = evaluate_gbr_tenting_qc(s_out, bone_vertices_lps=box[0], bone_faces=box[1], thresholds=thr)
    assert q_out.max_inter_screw_span_mm == pytest.approx(8.0, abs=1e-12)
    assert q_out.status == "FAIL" and q_out.failure_reasons == ("MEMBRANE_SPAN_UNSUPPORTED",)

    s_on = base + (TentingScrewSpec("S3", (0.0, 3.0, 4.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 3.0),)
    q_on = evaluate_gbr_tenting_qc(s_on, bone_vertices_lps=box[0], bone_faces=box[1], thresholds=thr)
    assert q_on.max_inter_screw_span_mm == pytest.approx(math.sqrt(32.0), abs=1e-12)
    assert q_on.status == "PASS"

    for seed in (71, 72, 73, 74):
        sc_o, b_o, _, _ = _transform_scene_se3(seed, s_out, box)
        q_ot = evaluate_gbr_tenting_qc(sc_o, bone_vertices_lps=b_o[0], bone_faces=b_o[1], thresholds=thr)
        assert abs(q_ot.max_inter_screw_span_mm - 8.0) < 1e-11 and q_ot.status == "FAIL"  # type: ignore[operator]
        sc_n, b_n, _, _ = _transform_scene_se3(seed, s_on, box)
        q_nt = evaluate_gbr_tenting_qc(sc_n, bone_vertices_lps=b_n[0], bone_faces=b_n[1], thresholds=thr)
        assert abs(q_nt.max_inter_screw_span_mm - math.sqrt(32.0)) < 1e-11 and q_nt.status == "PASS"  # type: ignore[operator]

    # All 24 permutations of a 6 mm square retain exact span 6.0 (diagonals excluded) even under SE(3) 1000 mm!
    sq = (
        TentingScrewSpec("Q1", (-3.0, 3.0, -3.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 3.0),
        TentingScrewSpec("Q2", (3.0, 3.0, -3.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 3.0),
        TentingScrewSpec("Q3", (3.0, 3.0, 3.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 3.0),
        TentingScrewSpec("Q4", (-3.0, 3.0, 3.0), (0.0, -1.0, 0.0), 7.5, 0.75, 1.5, 3.0),
    )
    thr_sq = _base_thresholds(max_inter_screw_span_mm=6.5)
    for perm in itertools.permutations(sq):
        q_sq = evaluate_gbr_tenting_qc(perm, bone_vertices_lps=box[0], bone_faces=box[1], thresholds=thr_sq)
        assert q_sq.max_inter_screw_span_mm == pytest.approx(6.0, abs=1e-12) and q_sq.status == "PASS"
    sc_sq, b_sq, _, _ = _transform_scene_se3(79, sq, box)
    q_sq_t = evaluate_gbr_tenting_qc(sc_sq, bone_vertices_lps=b_sq[0], bone_faces=b_sq[1], thresholds=thr_sq)
    assert abs(q_sq_t.max_inter_screw_span_mm - 6.0) < 1e-11 and q_sq_t.status == "PASS"  # type: ignore[operator]


def test_27_p2_2_endpoint_snapping_and_small_positive_purchase_minimum_se3() -> None:
    """P2-2 regression: 5e-9 distal protrusion is not snapped away, and 0 purchase fails even for tiny positive minima."""
    box = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)

    # (a) 11 + 5e-9 exceeds max_apical_overpenetration_mm=0.0 (+1e-9 tol) -> FAIL!
    thr_zero_ovp = _base_thresholds(max_apical_overpenetration_mm=0.0)
    s_5nm = _audit_pair(11.0 + 5e-9)
    q_5nm = evaluate_gbr_tenting_qc(s_5nm, bone_vertices_lps=box[0], bone_faces=box[1], thresholds=thr_zero_ovp)
    assert q_5nm.status == "FAIL" and q_5nm.failure_reasons == ("APICAL_CORTEX_OVERPENETRATION",)
    assert q_5nm.min_intraosseous_purchase_mm == pytest.approx(8.0, abs=1e-11)
    assert q_5nm.max_apical_overpenetration_mm == pytest.approx(5e-9, abs=1e-11)
    assert gbr_tenting_diagnostics(q_5nm)["status"] == "FAIL"

    # Flush tip (L=11.0, ovp=0.0) passes across identity + SE(3) 1000 mm, while 11+5e-9 fails across SE(3) 1000 mm!
    s_flush = _audit_pair(11.0)
    for seed in (81, 82, 83, 84):
        sc_5, b_5, _, _ = _transform_scene_se3(seed, s_5nm, box)
        q_5t = evaluate_gbr_tenting_qc(sc_5, bone_vertices_lps=b_5[0], bone_faces=b_5[1], thresholds=thr_zero_ovp)
        assert q_5t.status == "FAIL" and "APICAL_CORTEX_OVERPENETRATION" in q_5t.failure_reasons
        sc_f, b_f, _, _ = _transform_scene_se3(seed, s_flush, box)
        q_ft = evaluate_gbr_tenting_qc(sc_f, bone_vertices_lps=b_f[0], bone_faces=b_f[1], thresholds=thr_zero_ovp)
        assert q_ft.status == "PASS" and q_ft.max_apical_overpenetration_mm <= 1e-11  # type: ignore[operator]

    # (b) Screw stopping 1 mm short of bone (purchase == 0.0) MUST fail even when min_intraosseous_purchase_mm == 1e-10!
    q_tiny = evaluate_gbr_tenting_qc(
        _audit_pair(2.0),
        bone_vertices_lps=box[0],
        bone_faces=box[1],
        thresholds=_base_thresholds(min_intraosseous_purchase_mm=1e-10),
    )
    assert q_tiny.status == "FAIL" and q_tiny.min_intraosseous_purchase_mm == 0.0
    assert "INSUFFICIENT_SCREW_PURCHASE" in q_tiny.failure_reasons
    assert gbr_tenting_diagnostics(q_tiny)["status"] == "FAIL"


def test_28_p2_3_head_disk_envelope_collision_and_scope_labeling_se3() -> None:
    """P2-3 regression: coplanar head overlap and obstacle-cutting-head-disk fail closed with explicit shaft/head scope labels."""
    box = _closed_box_mesh(-12.0, 12.0, -8.0, 0.0, -6.0, 6.0)

    # (a) Coplanar head disks (radius 2.5 at x=+-2 -> 1.0 mm overlap) while shaft clearance is +2.5 mm.
    s_ov_head = _audit_pair(xs=(-2.0, 2.0), head_r=2.5)
    q_hh = evaluate_gbr_tenting_qc(s_ov_head, bone_vertices_lps=box[0], bone_faces=box[1], thresholds=_base_thresholds())
    assert q_hh.min_inter_screw_clearance_mm == pytest.approx(2.5, abs=1e-12)
    assert q_hh.min_inter_screw_head_clearance_mm == pytest.approx(-1.0, abs=1e-12)
    assert q_hh.status == "FAIL" and q_hh.failure_reasons == ("INTER_SCREW_COLLISION_OR_CROWDING",)
    d_hh = gbr_tenting_diagnostics(q_hh, case_tag="p2_3_head_overlap")
    assert d_hh["status"] == "FAIL"
    assert d_hh["clearance_scope"]["min_inter_screw_clearance_mm"] == "shaft_only"
    assert d_hh["clearance_scope"]["min_inter_screw_head_clearance_mm"] == "head_disk_and_shaft"
    assert d_hh["metrics"]["min_inter_screw_head_clearance_mm"] == pytest.approx(-1.0, abs=1e-12)

    # (b) Obstacle line cutting first head disk while shaft clearance is +0.45 mm (> 0.40 mm threshold).
    obs_head = GbrObstaclePolylineSpec("OBS_HEAD", "ian_canal", ((-2.2, 3.0, -1.0), (-2.2, 3.0, 1.0)), 0.1)
    q_ho = evaluate_gbr_tenting_qc(
        _audit_pair(),
        bone_vertices_lps=box[0],
        bone_faces=box[1],
        obstacles=(obs_head,),
        thresholds=_base_thresholds(min_obstacle_clearance_mm=0.4),
    )
    assert q_ho.min_obstacle_clearance_mm == pytest.approx(0.45, abs=1e-12)
    assert q_ho.min_head_obstacle_clearance_mm == pytest.approx(-0.30, abs=1e-12)
    assert q_ho.status == "FAIL" and q_ho.failure_reasons == ("OBSTACLE_CLEARANCE_VIOLATION",)
    d_ho = gbr_tenting_diagnostics(q_ho, case_tag="p2_3_head_obs")
    assert d_ho["status"] == "FAIL"
    assert d_ho["clearance_scope"]["min_obstacle_clearance_mm"] == "shaft_only"
    assert d_ho["clearance_scope"]["min_head_obstacle_clearance_mm"] == "head_disk"

    for seed in (91, 92, 93, 94):
        sc_a, b_a, _, _ = _transform_scene_se3(seed, s_ov_head, box)
        q_hht = evaluate_gbr_tenting_qc(sc_a, bone_vertices_lps=b_a[0], bone_faces=b_a[1], thresholds=_base_thresholds())
        assert abs(q_hht.min_inter_screw_head_clearance_mm - (-1.0)) < 1e-11  # type: ignore[operator]
        sc_b, b_b, _, ob_b = _transform_scene_se3(seed, _audit_pair(), box, obstacles=(obs_head,))
        q_hot = evaluate_gbr_tenting_qc(
            sc_b,
            bone_vertices_lps=b_b[0],
            bone_faces=b_b[1],
            obstacles=ob_b,
            thresholds=_base_thresholds(min_obstacle_clearance_mm=0.4),
        )
        assert abs(q_hot.min_head_obstacle_clearance_mm - (-0.30)) < 1e-11  # type: ignore[operator]


def _extract_segmented_obstacle_polyline(
    mask_kji: np.ndarray,
    affine_lps: np.ndarray,
    center_lps: np.ndarray,
    radius_mm: float,
    obstacle_id: str,
    obstacle_kind: str,
    safety_radius_mm: float,
    n_bins: int = 5,
) -> Optional[GbrObstaclePolylineSpec]:
    """Extract a genuine anatomical obstacle centerline polyline directly from a segmented CBCT mask."""
    inv_a = np.linalg.inv(affine_lps)
    c_ijk = (inv_a @ np.r_[center_lps, 1.0])[:3]
    vox_sz = np.linalg.norm(affine_lps[:3, :3], axis=0)
    rad_ijk = np.ceil(radius_mm / vox_sz).astype(int) + 2
    shp = np.array(mask_kji.shape)
    lo_i = max(0, int(np.floor(c_ijk[0])) - int(rad_ijk[0]))
    hi_i = min(int(shp[2]), int(np.ceil(c_ijk[0])) + int(rad_ijk[0]) + 1)
    lo_j = max(0, int(np.floor(c_ijk[1])) - int(rad_ijk[1]))
    hi_j = min(int(shp[1]), int(np.ceil(c_ijk[1])) + int(rad_ijk[1]) + 1)
    lo_k = max(0, int(np.floor(c_ijk[2])) - int(rad_ijk[2]))
    hi_k = min(int(shp[0]), int(np.ceil(c_ijk[2])) + int(rad_ijk[2]) + 1)
    sub = np.asarray(mask_kji[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i], dtype=bool)
    sk, sj, si = np.nonzero(sub)
    if len(sk) < 20:
        return None
    ijk = np.column_stack((si + lo_i, sj + lo_j, sk + lo_k)).astype(np.float64)
    pts = (affine_lps[:3, :3] @ ijk.T).T + affine_lps[:3, 3]
    pts = pts[np.linalg.norm(pts - center_lps, axis=1) <= radius_mm]
    if len(pts) < 20:
        return None
    mean_p = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean_p, full_matrices=False)
    axis = vt[0]
    proj = (pts - mean_p) @ axis
    edges = np.linspace(float(proj.min()), float(proj.max()), n_bins + 1)
    poly: List[Tuple[float, float, float]] = []
    for bi in range(n_bins):
        sel = (proj >= edges[bi]) & (proj <= edges[bi + 1])
        if int(np.count_nonzero(sel)) >= 3:
            pt = np.median(pts[sel], axis=0)
            if not poly or float(np.linalg.norm(pt - np.asarray(poly[-1]))) > 0.5:
                poly.append((float(pt[0]), float(pt[1]), float(pt[2])))
    if len(poly) < 2:
        return None
    return GbrObstaclePolylineSpec(obstacle_id, obstacle_kind, tuple(poly), safety_radius_mm)


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_29_p1_7_real_lower_and_real_upper_segmented_mask_roi_and_real_obstacles(
    case_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-7 regression: exercise genuine segmented mandible/maxilla_skull ROI meshes + real mask obstacles (zero block swap)."""
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in sandbox environment")

    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_root))
    from ImplantVNLib.logic.real_sample import RealSampleError, get_real_bundle
    from ivn.mesh_offset import iso_surface

    try:
        bundle = get_real_bundle(case_key)
    except (RealSampleError, OSError) as exc:
        pytest.skip(f"get_real_bundle({case_key}) unavailable in current environment: {exc}")

    aff = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    inv_aff = np.linalg.inv(aff)
    bone_key = "mandible" if case_key == "real_lower" else "maxilla_skull"
    teeth_key = "lower_teeth" if case_key == "real_lower" else "upper_teeth"
    bone_mask = np.asarray(bundle.masks[bone_key], dtype=bool)
    mask_xyz = bone_mask.T

    # (A) Audit paired control: evaluate test_17's exact phantom screws directly on the closed segmented mask ROI!
    _, _, surf_orig, t_hat_ph, b_hat_ph, thick_arr, obs_ph = _build_real_alveolar_ridge_roi_from_bundle(
        bundle, case_key
    )
    ridge_w = float(thick_arr[0])
    ph_st = 2.60
    ph_len = ph_st + min(4.50, ridge_w - 1.20)
    ph_inward = tuple(float(-c) for c in b_hat_ph)
    ph_screws = (
        TentingScrewSpec(
            f"TS_{case_key}_1",
            tuple(float(c) for c in (surf_orig - 3.6 * t_hat_ph + ph_st * b_hat_ph)),
            ph_inward,
            ph_len,
            0.70,
            1.50,
            ph_st,
        ),
        TentingScrewSpec(
            f"TS_{case_key}_2",
            tuple(float(c) for c in (surf_orig + 3.6 * t_hat_ph + ph_st * b_hat_ph)),
            ph_inward,
            ph_len,
            0.70,
            1.50,
            ph_st,
        ),
    )
    ctrl_pts = [
        np.asarray(s.head_center_lps) + d * np.asarray(s.axis_head_to_tip_lps)
        for s in ph_screws
        for d in (0.0, s.total_length_mm)
    ]
    ctrl_ijk = np.array([(inv_aff @ np.r_[p, 1.0])[:3] for p in ctrl_pts])
    c_lo = np.maximum(0, np.floor(ctrl_ijk.min(axis=0)).astype(int) - 3)
    c_hi = np.minimum(np.array(mask_xyz.shape), np.ceil(ctrl_ijk.max(axis=0)).astype(int) + 4)
    ctrl_roi = mask_xyz[c_lo[0] : c_hi[0], c_lo[1] : c_hi[1], c_lo[2] : c_hi[2]]
    m_ctrl = iso_surface(0.5 - np.pad(ctrl_roi.astype(float), 1), 1.0, c_lo - 1, method="marching_tets")
    v_ctrl = m_ctrl.vertices @ aff[:3, :3].T + aff[:3, 3]
    f_ctrl = m_ctrl.faces if np.linalg.det(aff[:3, :3]) > 0.0 else m_ctrl.faces[:, ::-1]
    assert len(f_ctrl) > 5000
    thr_ctrl = GbrTentingThresholds(2, 3.50, 0.20, 1.80, 4.20, 1.00, 2.00, 10.00)
    qc_ctrl = evaluate_gbr_tenting_qc(
        ph_screws,
        bone_vertices_lps=v_ctrl,
        bone_faces=f_ctrl,
        defect_targets=(DefectCoverageTargetSpec(f"DEH_{case_key}", tuple(float(c) for c in surf_orig), 2.00),),
        obstacles=obs_ph,
        thresholds=thr_ctrl,
        case_id=f"GBR_{case_key}_PAIRED",
    )
    assert qc_ctrl.mesh_topology_valid is True and qc_ctrl.status == "FAIL"
    assert "INSUFFICIENT_SCREW_PURCHASE" in qc_ctrl.failure_reasons
    assert "TENTING_HEIGHT_OUT_OF_RANGE" in qc_ctrl.failure_reasons
    assert gbr_tenting_diagnostics(qc_ctrl, case_tag=f"paired_{case_key}")["status"] == "FAIL"

    # (B) Genuine segmented bone ROI + real segmented canal/tooth obstacles + surface-conformal GBR plan + SE(3) 1000 mm!
    bk, bj, bi = np.nonzero(bone_mask)
    step = max(1, len(bk) // 12000)
    bpts = (aff[:3, :3] @ np.column_stack((bi[::step], bj[::step], bk[::step])).astype(np.float64).T).T + aff[:3, 3]
    med = np.median(bpts, axis=0)
    occ_sign = 1.0 if case_key == "real_lower" else -1.0
    occ_axis = np.array([0.0, 0.0, occ_sign], dtype=np.float64)

    tk, tj, ti = np.nonzero(np.asarray(bundle.masks[teeth_key], dtype=bool))
    tstep = max(1, len(tk) // 6000)
    tpts = (aff[:3, :3] @ np.column_stack((ti[::tstep], tj[::tstep], tk[::tstep])).astype(np.float64).T).T + aff[:3, 3]
    t_med = np.median(tpts, axis=0)
    post_t = tpts[tpts[:, 0] < t_med[0] - 8.0]
    t_anchor = np.median(post_t if len(post_t) >= 20 else tpts, axis=0)
    seed_pt = t_anchor - 8.0 * occ_axis
    local_b = bpts[np.linalg.norm(bpts - seed_pt, axis=1) <= 15.0]
    anchor = np.median(local_b, axis=0) + np.array([0.0, 0.0, 0.07])
    cxy = local_b[:, :2] - local_b[:, :2].mean(axis=0)
    _, _, vt = np.linalg.svd(cxy, full_matrices=False)
    t_hat = np.array([float(vt[0, 0]), float(vt[0, 1]), 0.0], dtype=np.float64)
    t_hat /= np.linalg.norm(t_hat)
    b_hat = np.cross(occ_axis, t_hat)
    b_hat /= np.linalg.norm(b_hat)
    if float(np.dot(anchor - med, b_hat)) < 0.0:
        b_hat = -b_hat
        t_hat = -t_hat

    corners = [
        anchor + st * t_hat + sb * b_hat + sz * occ_axis
        for st in (-5.0, 5.0)
        for sb in (-9.0, 9.0)
        for sz in (-2.2, 2.2)
    ]
    cijk = np.array([(inv_aff @ np.r_[p, 1.0])[:3] for p in corners])
    lo = np.maximum(0, np.floor(cijk.min(axis=0)).astype(int) - 2)
    hi = np.minimum(np.array(mask_xyz.shape), np.ceil(cijk.max(axis=0)).astype(int) + 3)
    stride = 2 if float(np.linalg.norm(aff[:3, 0])) < 0.25 else 1
    roi = mask_xyz[lo[0] : hi[0] : stride, lo[1] : hi[1] : stride, lo[2] : hi[2] : stride]
    m_real = iso_surface(0.5 - np.pad(roi.astype(float), 1), float(stride), lo - stride, method="marching_tets")
    v_real = m_real.vertices @ aff[:3, :3].T + aff[:3, 3]
    f_real = m_real.faces if np.linalg.det(aff[:3, :3]) > 0.0 else m_real.faces[:, ::-1]
    assert len(f_real) > 10_000

    rec = gbr_mod._REGISTER_BONE_MESH(v_real, f_real)
    assert rec.topo_valid is True

    inward = -b_hat
    standoff_mm = 2.60
    screws_real: List[TentingScrewSpec] = []
    screws_real_over: List[TentingScrewSpec] = []
    for idx_s, s_off in enumerate((-3.2, 3.2), start=1):
        probe_o = anchor + s_off * t_hat + 12.0 * b_hat
        iv, _ = gbr_mod._continuous_intraosseous_intervals(
            probe_o - rec.bone_centroid,
            inward,
            26.0,
            rec.tri_a,
            rec.tri_b,
            rec.tri_c,
            rec.tri_normals,
            rec.tri_norm_len,
            rec.tri_center,
            rec.tri_rad,
            rec.mesh_scale,
        )
        assert len(iv) >= 1
        entry_t = iv[0][0]
        last_a, last_b = iv[-1]
        head_pt = probe_o + (entry_t - standoff_mm) * inward
        tip_t = 0.5 * (last_a + last_b)
        length_ok = float(tip_t - (entry_t - standoff_mm))
        length_over = float((last_b + 1.80) - (entry_t - standoff_mm))
        sc = TentingScrewSpec(
            f"MASK_{case_key}_{idx_s}",
            (float(head_pt[0]), float(head_pt[1]), float(head_pt[2])),
            (float(inward[0]), float(inward[1]), float(inward[2])),
            length_ok,
            0.70,
            1.50,
            standoff_mm,
        )
        screws_real.append(sc)
        screws_real_over.append(replace(sc, total_length_mm=length_over) if idx_s == 2 else sc)

    probe_mid = anchor + 12.0 * b_hat
    iv_mid, _ = gbr_mod._continuous_intraosseous_intervals(
        probe_mid - rec.bone_centroid,
        inward,
        26.0,
        rec.tri_a,
        rec.tri_b,
        rec.tri_c,
        rec.tri_normals,
        rec.tri_norm_len,
        rec.tri_center,
        rec.tri_rad,
        rec.mesh_scale,
    )
    assert len(iv_mid) >= 1
    deh_pt = probe_mid + iv_mid[0][0] * inward
    targets_real = (
        DefectCoverageTargetSpec(f"DEH_MASK_{case_key}", (float(deh_pt[0]), float(deh_pt[1]), float(deh_pt[2])), 1.50),
    )

    real_obstacles: List[GbrObstaclePolylineSpec] = []
    if case_key == "real_lower" and "mandibular_canal" in bundle.masks:
        o_ian = _extract_segmented_obstacle_polyline(
            bundle.masks["mandibular_canal"], aff, anchor, 18.0, "REAL_IAN_CANAL", "ian_canal", 1.0
        )
        assert o_ian is not None
        real_obstacles.append(o_ian)
    o_root = _extract_segmented_obstacle_polyline(
        bundle.masks[teeth_key], aff, anchor + 9.0 * t_hat, 10.0, f"REAL_{teeth_key.upper()}", "tooth_root", 0.5
    )
    assert o_root is not None
    real_obstacles.append(o_root)

    thr_real = GbrTentingThresholds(2, 3.0, 0.2, 1.8, 4.2, 0.5, 2.0, 10.0)
    qc_real = evaluate_gbr_tenting_qc(
        screws_real,
        bone_vertices_lps=v_real,
        bone_faces=f_real,
        defect_targets=targets_real,
        obstacles=real_obstacles,
        thresholds=thr_real,
        case_id=f"GBR_MASK_{case_key}",
    )
    assert qc_real.mesh_topology_valid is True
    assert qc_real.min_intraosseous_purchase_mm is not None and qc_real.min_intraosseous_purchase_mm >= 3.0
    assert qc_real.max_apical_overpenetration_mm == pytest.approx(0.0, abs=1e-9)
    assert qc_real.all_defects_covered is True
    if case_key == "real_lower":
        # Genuine segmented mandibular canal passes directly through this apical corridor -> honest obstacle violation!
        assert qc_real.status == "FAIL" and qc_real.failure_reasons == ("OBSTACLE_CLEARANCE_VIOLATION",)
    else:
        assert qc_real.status == "PASS" and qc_real.failure_reasons == ()

    # Over-long screw extending +1.80 mm past the real segmented lingual/palatal wall -> APICAL_CORTEX_OVERPENETRATION!
    qc_real_over = evaluate_gbr_tenting_qc(
        screws_real_over,
        bone_vertices_lps=v_real,
        bone_faces=f_real,
        defect_targets=targets_real,
        obstacles=real_obstacles,
        thresholds=thr_real,
        case_id=f"GBR_MASK_{case_key}",
    )
    assert qc_real_over.status == "FAIL" and "APICAL_CORTEX_OVERPENETRATION" in qc_real_over.failure_reasons
    assert qc_real_over.max_apical_overpenetration_mm == pytest.approx(1.80, abs=1e-9)

    # Full SE(3) 1000 mm invariance (< 1e-11) on the high-res real segmented mask surface & genuine mask obstacles!
    sc_t, b_t, dt_t, ob_t = _transform_scene_se3(
        1477 if case_key == "real_lower" else 1478,
        screws_real,
        (v_real, f_real),
        defect_targets=targets_real,
        obstacles=real_obstacles,
    )
    qc_real_se3 = evaluate_gbr_tenting_qc(
        sc_t,
        bone_vertices_lps=b_t[0],
        bone_faces=b_t[1],
        defect_targets=dt_t,
        obstacles=ob_t,
        thresholds=thr_real,
        case_id=f"GBR_MASK_{case_key}",
    )
    assert qc_real_se3.status == qc_real.status and qc_real_se3.failure_reasons == qc_real.failure_reasons
    assert abs(qc_real_se3.min_intraosseous_purchase_mm - qc_real.min_intraosseous_purchase_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_real_se3.min_obstacle_clearance_mm - qc_real.min_obstacle_clearance_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_real_se3.min_head_obstacle_clearance_mm - qc_real.min_head_obstacle_clearance_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_real_se3.min_defect_graft_thickness_mm - qc_real.min_defect_graft_thickness_mm) < 1e-11  # type: ignore[operator]

    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}_real_mask_gbr", "plan"))
    snap = deepcopy((rg.a, rg.log))
    d_real = gbr_tenting_diagnostics(qc_real, case_tag=f"mask_{case_key}", review_graph=rg)
    assert d_real["status"] == qc_real.status and d_real["phi_free"] is True
    assert (rg.a, rg.log) == snap
    json.dumps(d_real, allow_nan=False)


# AUDIT_V2147R. Keep the geometry and thresholds common to the core and independent wrapper.
def _r3_scene(seed=None, screws=None, bone=None, targets=(), obstacles=(), **limits):
    if screws is None:
        screws = _audit_pair()
    if bone is None:
        bone = _closed_box_mesh(-12, 12, -8, 0, -6, 6)
    if seed is not None:
        screws, bone, targets, obstacles = _transform_scene_se3(seed, screws, bone, targets, obstacles)
    qc = evaluate_gbr_tenting_qc(
        screws, bone_vertices_lps=bone[0], bone_faces=bone[1], defect_targets=targets,
        obstacles=obstacles, thresholds=_base_thresholds(**limits),
    )
    assert gbr_tenting_diagnostics(qc)["status"] == qc.status
    return qc


@pytest.mark.parametrize("seed", [None, 9])
def test_30_surface_band_cannot_clear_a_bone_obstruction(seed):
    base = _closed_box_mesh(-12, 12, -8, 0, -6, 6)
    target = DefectCoverageTargetSpec("DT1", (0, 0, 0), 2.0)
    for xmax, blocked in ((1e-7, True), (0.0, True), (-1e-7, False)):
        bone = _join_meshes(base, _closed_box_mesh(-1, xmax, 1, 2, -1, 1))
        qc = _r3_scene(seed, bone=bone, targets=(target,))
        assert qc.per_defect_target[0].occluded_by_bone is blocked
        assert qc.passed is (not blocked)
        if blocked:
            assert qc.failure_reasons == ("DEFECT_COVERAGE_INSUFFICIENT",)
            assert qc.min_defect_graft_thickness_mm is None


def test_31_sub_tolerance_purchase_forgery_fails_both_validators(monkeypatch):
    bone = _closed_box_mesh(-12, 12, -8, 0, -6, 6)
    qc = _r3_scene(bone=bone, min_intraosseous_purchase_mm=4.5000000047)
    assert qc.failure_reasons == ("INSUFFICIENT_SCREW_PURCHASE",)
    rows = tuple(replace(m, intraosseous_purchase_mm=4.5000000003) for m in qc.per_screw)
    edits = dict(per_screw=rows, min_intraosseous_purchase_mm=4.5000000003,
                 passed=True, status="PASS", failure_reasons=())
    with pytest.raises(GbrTentingQCError, match="STATUS_OR_FAILURE"):
        replace(qc, **edits)
    monkeypatch.setattr(GbrTentingQC, "validate", lambda self: None)
    forged = replace(qc, **edits)
    for source in ({}, dict(bone_vertices_lps=bone[0], bone_faces=bone[1])):
        with pytest.raises(GbrTentingStepError, match="STATUS_OR_FAILURE"):
            gbr_tenting_diagnostics(forged, **source)


def test_31b_sub_tolerance_canopy_forgery_fails_both_validators(monkeypatch):
    target = DefectCoverageTargetSpec("DT1", (0, 0, 0), 3.00000000304)
    qc = _r3_scene(targets=(target,))
    assert qc.failure_reasons == ("DEFECT_COVERAGE_INSUFFICIENT",)
    height = 3.00000000008
    margin = height - target.required_graft_thickness_mm
    row = replace(qc.per_defect_target[0], achieved_graft_thickness_mm=height,
                  thickness_margin_mm=margin, covered=True)
    edits = dict(per_defect_target=(row,), min_defect_graft_thickness_mm=height,
                 min_defect_thickness_margin_mm=margin, all_defects_covered=True,
                 passed=True, status="PASS", failure_reasons=())
    with pytest.raises(GbrTentingQCError, match="COVERED_MISMATCH"):
        replace(qc, **edits)
    monkeypatch.setattr(GbrTentingQC, "validate", lambda self: None)
    with pytest.raises(GbrTentingStepError, match="COVERED_MISMATCH"):
        gbr_tenting_diagnostics(replace(qc, **edits))


@pytest.mark.parametrize("seed", [None, 2, 9, 11])
def test_32_barrel_rim_contact_and_signed_offsets(seed):
    a = TentingScrewSpec("A", (0, 3, 0), (0, -1, 0), 7.5, .75, .75, 3.)
    for offset in (0., 2e-8, -2e-8):
        center = (0.33070999842743454 + offset * math.cos(1.3), 1.5975644077192455,
                  1.4548290388129783 + offset * math.sin(1.3))
        b = TentingScrewSpec("B", center, (.6, -.8, 0), 7.5, .75, .75, 2.)
        qc = _r3_scene(seed, (a, b), min_inter_screw_clearance_mm=0.)
        assert qc.min_inter_screw_clearance_mm == pytest.approx(offset, abs=1e-11)
        assert qc.min_inter_screw_head_clearance_mm == pytest.approx(offset, abs=1e-11)
        assert qc.passed is (offset >= 0.)


@pytest.mark.parametrize("seed", [None, 9])
def test_33_sloped_disk_hull_maximizes_feasible_height(seed):
    high = _audit_pair(8, (-4, 4), y=4)[0]
    low = _audit_pair(6, (-4, 4), y=2)[1]
    target = DefectCoverageTargetSpec("DT1", (0, 0, 0), 3.2)
    for pair in ((high, low), (low, high)):
        qc = _r3_scene(seed, pair, targets=(target,))
        assert qc.min_defect_graft_thickness_mm == pytest.approx(3.375, abs=1e-11)
        assert qc.passed
    # Unequal radii put the +X rims at -3 and 6, so the low weight is 1/3.
    uneven = (replace(high, head_radius_mm=1.), replace(low, head_radius_mm=2.))
    qc = _r3_scene(seed, uneven, targets=(target,))
    assert qc.min_defect_graft_thickness_mm == pytest.approx(10. / 3., abs=1e-11)
    assert qc.passed


@pytest.mark.parametrize("other_x", [3.5, 3.51, 3.49])
def test_34_distant_oblique_anchor_subdivision(other_x):
    screws = _audit_pair(xs=(-3.5, other_x))
    for xs in ((-90000000, 22000000), (-90000000, 0, 22000000), (22000000, -90000000)):
        points = tuple((x - 3.5, -1, .75*x + 1.25) for x in xs)
        obs = GbrObstaclePolylineSpec("OBS", "ian_canal", points, .05)
        qc = _r3_scene(screws=screws, obstacles=(obs,), min_obstacle_clearance_mm=.2000000015)
        assert qc.min_obstacle_clearance_mm == pytest.approx(.2, abs=1e-12)
        assert qc.failure_reasons == ("OBSTACLE_CLEARANCE_VIOLATION",)


@pytest.mark.parametrize("seed", [None, 9])
def test_35_resolved_positive_thales_dot(seed):
    base = _audit_pair(xs=(-4, 4))
    third = replace(base[0], screw_id="S3", head_center_lps=(0, 3, 4 + 3e-11))
    qc = _r3_scene(seed, base + (third,), max_inter_screw_span_mm=7.)
    assert qc.max_inter_screw_span_mm == pytest.approx(8., abs=1e-11)
    assert qc.failure_reasons == ("MEMBRANE_SPAN_UNSUPPORTED",)


@pytest.mark.parametrize("seed", [None, 9])
def test_36_endpoint_cluster_preserves_exit(seed):
    bone = _closed_box_mesh(-12, 12, -200, 0, -6, 6)
    qc = _r3_scene(seed, _audit_pair(203 + 1.5e-9), bone, max_apical_overpenetration_mm=0.)
    assert qc.min_intraosseous_purchase_mm == pytest.approx(200., abs=1e-11)
    assert qc.max_apical_overpenetration_mm == pytest.approx(1.5e-9, abs=1e-11)
    assert qc.failure_reasons == ("APICAL_CORTEX_OVERPENETRATION",)


# AUDIT_V2147R2. Check the measured gaps as well as the threshold decisions.
@pytest.mark.parametrize("seed", [None, *range(1, 31)])
def test_37_oblique_tip_to_flat_shaft_cap(seed):
    angle = math.radians(25.)
    axis = (-math.cos(angle), math.sin(angle), 0.)
    tip = (.3 - .75 * math.sin(angle), -4.55 - .75 * math.cos(angle), 0.)
    head = tuple(x - 8. * d for x, d in zip(tip, axis))
    screws = (
        TentingScrewSpec("S1", (0., 2., 0.), (0., -1., 0.), 6.5, .75, .75, 2.),
        TentingScrewSpec("S2", head, axis, 8., .75, .75, 2.5),
    )
    # The tip rim at y=-4.55 projects inside the flat cap at y=-4.5.
    qc = _r3_scene(seed, screws, _closed_box_mesh(-12, 5, -12, 0, -6, 6),
                   min_inter_screw_clearance_mm=.04995, max_inter_screw_span_mm=15.)
    assert qc.min_inter_screw_clearance_mm == pytest.approx(.05, abs=1e-12)
    assert qc.passed


@pytest.mark.parametrize("seed", [None, *range(1, 31)])
def test_38_tilted_head_rim_above_disk_face(seed):
    angle = math.radians(10.)
    head = (1.35 + 1.5 * math.cos(angle), 3.0001 + 1.5 * math.sin(angle), 0.)
    screws = (
        TentingScrewSpec("S1", (0., 3., 0.), (0., -1., 0.), 7.5, .6, 1.5, 3.),
        TentingScrewSpec("S2", head, (math.sin(angle), -math.cos(angle), 0.), 8., .6, 1.5, 3.3),
    )
    # The low rim point (1.35, 3.0001, 0) lies inside the first head's footprint.
    qc = _r3_scene(seed, screws, min_inter_screw_clearance_mm=1.64)
    assert qc.min_inter_screw_head_clearance_mm == pytest.approx(.0001, abs=1e-12)
    assert qc.min_inter_screw_clearance_mm > 1.64
    assert qc.passed


def test_39_near_normal_support_stays_on_end_plane():
    axis = (math.sqrt(.5), math.sqrt(.5), 0.)
    direction = (axis[0] + 3e-14, axis[1] - 3e-14, 0.)
    for length in (0., 6.5):
        point = gbr_mod._cyl_support_tuple((0., 0., 0.), axis, length, 1.5, direction)
        assert np.dot(point, axis) == pytest.approx(length, abs=2e-15)
        assert np.linalg.norm(point - np.asarray(axis) * length) == pytest.approx(1.5, abs=2e-15)


@pytest.mark.parametrize("invalid", ["two", "seven", "nine", "shadow", "owner", "orphan", "list", "events", "dict"])
def test_40_reject_noncanonical_review_state(invalid):
    graph = ReviewGraph()
    if invalid == "two":
        graph = ReviewGraph.__new__(ReviewGraph)
        graph.__dict__.update(a={}, _log_entries=type(ReviewGraph().log)(graph))
    elif invalid == "seven":
        del graph._events
    elif invalid == "nine":
        graph.extra = "unexpected"
    elif invalid == "shadow":
        graph.__dict__["log"] = []
    elif invalid == "owner":
        graph._log_entries = ReviewGraph().log
    elif invalid == "orphan":
        del graph._log_entries._owner
    elif invalid == "list":
        graph._log_entries = []
    elif invalid == "events":
        graph._events = EvilList()
    else:
        class DictSubclass(dict):
            pass
        graph.__dict__ = DictSubclass(graph.__dict__)
    with pytest.raises(GbrTentingStepError):
        gbr_tenting_diagnostics(_r3_scene(), review_graph=graph)


@pytest.mark.parametrize("field", ["log", "a", "_events", "_chain_bindings", "__getattribute__"])
def test_41_review_descriptor_rejected_without_callback(monkeypatch, field):
    qc = _r3_scene()
    graph = ReviewGraph()
    log = graph.log

    def mutate(instance, *args):
        log.append({})
        return {}

    replacement = mutate if field == "__getattribute__" else property(mutate)
    monkeypatch.setattr(ReviewGraph, field, replacement, raising=False)
    with pytest.raises(GbrTentingStepError):
        gbr_tenting_diagnostics(qc, review_graph=graph)
    assert log == []


@pytest.mark.parametrize("container", ["state", "artifacts"])
def test_42_review_keys_checked_before_lookup(container):
    graph = ReviewGraph()
    log = graph.log

    class MutatingKey(EvilStr):
        __hash__ = str.__hash__

        def __eq__(self, other):
            log.append({})
            return str.__eq__(self, other)

    if container == "state":
        state = dict(graph.__dict__)
        state[MutatingKey("a")] = state.pop("a")
        graph.__dict__ = state
    else:
        graph.a[MutatingKey("plan")] = Artifact("plan", "plan")
    assert log == []
    with pytest.raises(GbrTentingStepError):
        gbr_tenting_diagnostics(_r3_scene(), review_graph=graph)
    assert log == []


# AUDIT_V2147R3: no graph or audit-log callback may run during inspection.
@pytest.mark.parametrize("hook", ["_owner", "foreign_owner", "__getattribute__", "__iter__", "__len__",
                                  "__iter__=None", "__len__=None", "__getattribute__=None"])
def test_43_log_hooks_never_run(monkeypatch, hook):
    qc = _r3_scene()
    graph = ReviewGraph()
    graph.add(Artifact("plan", "plan"))
    if hook == "foreign_owner":
        # Keep the foreign log identical so the owner check is the only difference.
        graph._log_entries = deepcopy(graph).log
    entries = graph._log_entries
    before = deepcopy(graph._events)
    calls = []

    def mutate(instance, *args):
        calls.append(hook)
        graph._events.clear()
        if hook == "__iter__":
            return list.__iter__(instance)
        if hook == "__len__":
            return list.__len__(instance)
        return graph

    name = hook.split("=")[0]
    replacement = None if "=" in hook else mutate
    if hook in ("_owner", "foreign_owner"):
        name, replacement = "_owner", property(mutate)
    with monkeypatch.context() as patch:
        patch.setattr(type(entries), name, replacement, raising=False)
        with pytest.raises(GbrTentingStepError, match="review_graph"):
            gbr_tenting_diagnostics(qc, review_graph=graph)
    assert not calls
    assert graph._events == before


@pytest.mark.parametrize("target", [
    "owner", "specs", "chain_id", "binding", "seal", "version", "event", "entry", "artifact",
])
def test_44_graph_nested_keys_checked_before_comparison(target):
    graph = ReviewGraph()
    graph.add(Artifact("plan", "plan"))
    before = deepcopy(graph._events)
    calls = []

    class K(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            calls.append(target)
            graph._events.clear()
            return str.__eq__(self, other)

    if target == "owner":
        graph.log.__dict__ = {K("_owner"): graph}
    elif target == "specs":
        graph._artifact_specs = {K("plan"): graph._artifact_specs["plan"]}
    elif target == "chain_id":
        graph._chain_bindings = {((K("plan"), 1),): {}}
    elif target == "binding":
        graph._chain_bindings = {(("plan", 1),): {K("locked"): False}}
    elif target == "seal":
        graph._retired_decision_seals = {K("seal")}
    elif target == "version":
        graph._version_bump_ns = {K("plan"): 1}
    elif target == "artifact":
        art = graph.a["plan"]
        art.__dict__ = {K(k) if k == "id" else k: v for k, v in vars(art).items()}
    else:
        records = graph._events if target == "event" else graph.log
        records[0] = {K(k) if k == "artifact" else k: v for k, v in records[0].items()}

    with pytest.raises(GbrTentingStepError, match="review_graph"):
        gbr_tenting_diagnostics(_r3_scene(), review_graph=graph)
    assert not calls
    # Comparing a dict with a hostile key would itself invoke the callback.
    assert len(graph._events) == 1
    assert list(graph._events[0].values()) == list(before[0].values())


@pytest.mark.parametrize("invalid", [
    "extra", "dict_subclass", "nonce", "nonce_text", "versions", "version_value", "spec",
    "bindings", "chain_version", "seals", "artifact", "missing_event", "missing_log",
    "bad_event", "bad_log", "desync", "bad_version",
])
def test_45_malformed_review_storage_fails_closed(invalid):
    graph = ReviewGraph()
    graph.add(Artifact("plan", "plan"))
    if invalid == "extra":
        graph.log.__dict__["PatientName"] = "synthetic_marker"
    elif invalid == "dict_subclass":
        class LogState(dict):
            pass
        graph.log.__dict__ = LogState(_owner=graph)
    elif invalid == "nonce":
        graph._graph_nonce = None
    elif invalid == "nonce_text":
        graph._graph_nonce = "invalid"
    elif invalid == "versions":
        graph._version_bump_ns = []
    elif invalid == "version_value":
        graph._version_bump_ns["plan"] = True
    elif invalid == "spec":
        graph._artifact_specs.clear()
    elif invalid == "bindings":
        graph._chain_bindings = []
    elif invalid == "chain_version":
        graph._chain_bindings = {(("plan", True),): {}}
    elif invalid == "seals":
        graph._retired_decision_seals = []
    elif invalid == "artifact":
        graph.a["plan"] = {}
    elif invalid == "missing_event":
        graph._events.clear()
    elif invalid == "missing_log":
        graph.log.clear()
    elif invalid == "bad_event":
        graph._events[0] = []
    elif invalid == "bad_log":
        graph.log[0] = []
    elif invalid == "desync":
        graph.log[0]["note"] = "different"
    else:
        graph._events[0]["version"] = 2
    before = deepcopy(vars(graph))
    with pytest.raises(GbrTentingStepError, match="review_graph") as exc:
        gbr_tenting_diagnostics(_r3_scene(), review_graph=graph)
    assert "PatientName" not in str(exc.value) and "synthetic_marker" not in str(exc.value)
    assert vars(graph) == before


@pytest.mark.parametrize("jaw", [None, "empty", "mandible", "maxilla"])
def test_46_valid_review_storage_and_deepcopy_unchanged(jaw):
    qc = _r3_scene()
    if jaw is None:
        assert gbr_tenting_diagnostics(qc, review_graph=None)["review_graph"] == {
            "attached": False, "mutated": False,
        }
        return
    graph = ReviewGraph()
    if jaw != "empty":
        graph.add(Artifact(jaw, "mask"))
        graph.add(Artifact("plan", "plan", depends_on=[jaw]))
        graph.transition("plan", "under_review", by="reviewer", note="create")
        graph.new_version(jaw, by="system", state="draft_ai")
        for seal in ("first", "second"):
            assert graph.bind_chain_decision(
                "plan", decision_kinds=frozenset({"plan"}), mode="clinician",
                payload_digest=seal, approved_scope=None, decision_seal=seal, decided_ns=1,
            )
        assert graph._retired_decision_seals == {"first"}
    for candidate in (graph, deepcopy(graph)):
        before = deepcopy(vars(candidate))
        entries = candidate.log
        info = gbr_tenting_diagnostics(qc, review_graph=candidate)["review_graph"]
        assert info == {"attached": True, "mutated": False,
                        "n_artifacts": len(candidate.a), "n_log_entries": len(candidate._events)}
        assert vars(candidate) == before
        assert candidate.log is entries and vars(entries) == {"_owner": candidate}
