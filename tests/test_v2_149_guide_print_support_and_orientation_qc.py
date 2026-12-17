"""V2-149 (BSP-M6-10) — Comprehensive analytic, adversarial, SE(3)-1000mm, governance,
and real-case tests for surgical guide 3D-printing build-orientation & support-pin QC.

Covers ``ivn/guide_print_support_qc.py`` and
``slicer/ImplantVN/ImplantVNLib/logic/guide_print_support_step.py``.
"""
from __future__ import annotations

from collections import UserList, deque
import copy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, List, Tuple, get_type_hints

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SLICER_ROOT = ROOT / "slicer" / "ImplantVN"
if str(SLICER_ROOT) not in sys.path:
    sys.path.insert(0, str(SLICER_ROOT))

import ivn.guide_print_support_qc as qc_mod  # noqa: E402
from ivn.guide_print_support_qc import (  # noqa: E402
    BuildOrientationSpec,
    GUIDE_PRINT_SUPPORT_FAILURE_REASONS,
    GuidePrintSupportQC,
    GuidePrintSupportQCError,
    GuidePrintSupportThresholds,
    SleeveKeepoutSpec,
    SupportPinSpec,
    evaluate_guide_print_support_qc,
)
import ivn.phi_f06_guard as phi_guard_mod  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic.guide_print_support_step import (  # noqa: E402
    GuidePrintSupportStepError,
    guide_print_support_diagnostics,
)


# ---------------------------------------------------------------------------
# Geometry & SE(3) helpers
# ---------------------------------------------------------------------------


def _make_box(lo: Tuple[float, float, float], hi: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward box: faces 0-1 bottom (-Z), 2-3 top (+Z), 4-5 (-Y), 6-7 (+Y), 8-9 (-X), 10-11 (+X)."""
    x0, y0, z0 = map(float, lo)
    x1, y1, z1 = map(float, hi)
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
            [0, 3, 2], [0, 2, 1],  # bottom (-Z)
            [4, 5, 6], [4, 6, 7],  # top (+Z, intaglio)
            [0, 1, 5], [0, 5, 4],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        dtype=np.int64,
    )
    return v, f


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _se3_1000(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    rot = q * d[None, :]
    if float(np.linalg.det(rot)) < 0.0:
        rot[:, 0] *= -1.0
    t = rng.normal(size=3)
    t = t / float(np.linalg.norm(t)) * 1000.0
    return rot, t


def _xf_pt(rot: np.ndarray, t: np.ndarray, p: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(p, dtype=np.float64) + t
    return (float(out[0]), float(out[1]), float(out[2]))


def _xf_dir(rot: np.ndarray, d: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(d, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _make_tilted_45_passing_fixture() -> dict[str, Any]:
    """Analytical 45-deg tilted guide box with clean cameo supports avoiding top intaglio & sleeve bore."""
    # Local box [0, 12] x [0, 8] x [0, 4]; intaglio = top (+Z) faces 2, 3.
    v_loc, f = _make_box((0.0, 0.0, 0.0), (12.0, 8.0, 4.0))
    rx45 = _rot_x(45.0)
    # After 45 deg around X: y' = y*c - z*s, z' = y*s + z*c.
    # Lowest edge is (x in [0,12], y=0, z=0) -> z'=0; shift +5 mm in Z so standoff = 5.0 mm!
    v = (rx45 @ v_loc.T).T + np.array([0.0, 0.0, 5.0], dtype=np.float64)
    intaglio = [2, 3]
    # Sleeve bore at x = 9.0, local y = 4.0, passing through box from local z = 0 to 4
    en_loc = np.array([9.0, 4.0, 0.0])
    ex_loc = np.array([9.0, 4.0, 4.0])
    en_w = tuple((rx45 @ en_loc + np.array([0.0, 0.0, 5.0])).tolist())
    ex_w = tuple((rx45 @ ex_loc + np.array([0.0, 0.0, 5.0])).tolist())
    sleeves = [
        SleeveKeepoutSpec(
            sleeve_id="SLV-46",
            entry_lps=en_w,
            exit_lps=ex_w,
            bore_radius_mm=1.2,
            keepout_radial_margin_mm=0.3,
        )
    ]
    # Cameo-side vertical supports along the lowest ridge x = 2.0, 6.0 (far from sleeve at x=9 and top intaglio)
    supports = [
        SupportPinSpec(support_id="SUP-01", tip_lps=(2.0, 0.0, 5.0), base_lps=(2.0, 0.0, 0.0), tip_radius_mm=0.3),
        SupportPinSpec(support_id="SUP-02", tip_lps=(6.0, 0.0, 5.0), base_lps=(6.0, 0.0, 0.0), tip_radius_mm=0.3),
    ]
    orientation = BuildOrientationSpec(
        build_origin_lps=(0.0, 0.0, 0.0),
        build_up_dir_lps=(0.0, 0.0, 1.0),
        build_volume_xyz_mm=(100.0, 80.0, 120.0),
    )
    thresholds = GuidePrintSupportThresholds(
        max_unsupported_overhang_deg=45.0,
        min_support_spacing_for_overhang_mm=4.0,
        min_intaglio_support_clearance_mm=1.5,
        min_sleeve_bore_support_clearance_mm=1.0,
        min_build_plate_standoff_mm=3.0,
        max_unsupported_island_area_mm2=0.0,
        max_support_tip_angle_from_vertical_deg=30.0,
    )
    return {
        "v": v,
        "f": f,
        "intaglio": intaglio,
        "orientation": orientation,
        "sleeves": sleeves,
        "supports": supports,
        "thresholds": thresholds,
    }


def _make_two_prong_arch_mesh() -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Single closed outward manifold inverted-U bridge with two hanging prongs (two local minima at z=5)."""
    # Bridge x in [0, 20], y in [0, 4]:
    # Prong L: x in [0, 4], z in [5, 14]
    # Prong R: x in [16, 20], z in [5, 14]
    # Top span: x in [0, 20], z in [10, 14]
    # Construct as clean 8-vertex 2D polygon in XZ extruded along Y in [0, 4]:
    poly_xz = [
        (0.0, 5.0),   # 0
        (4.0, 5.0),   # 1
        (4.0, 10.0),  # 2
        (16.0, 10.0), # 3
        (16.0, 5.0),  # 4
        (20.0, 5.0),  # 5
        (20.0, 14.0), # 6
        (0.0, 14.0),  # 7
    ]
    n_p = len(poly_xz)
    verts = [[x, 0.0, z] for (x, z) in poly_xz] + [[x, 4.0, z] for (x, z) in poly_xz]
    v = np.array(verts, dtype=np.float64)
    faces: List[List[int]] = []
    # Front cap (y=0, outward -Y): split into 3 quads: L-leg (0,1,2,7)? Use clean rectangles:
    # Add two interior split points? Even simpler: triangulate the U polygon directly with 6 CCW triangles in XZ!
    # For y=0 outward normal is (0, -1, 0): (x1-x0, z1-z0) CCW in XZ has cross = (0, -(dx1*dz2-dz1*dx2), 0) -> -Y!
    front_tris = [
        (0, 1, 2), (0, 2, 7),
        (2, 3, 6), (2, 6, 7),
        (3, 4, 5), (3, 5, 6),
    ]
    for a, b, c in front_tris:
        faces.append([a, b, c])           # y=0, -Y outward
        faces.append([a + n_p, c + n_p, b + n_p])  # y=4, +Y outward
    intaglio_faces: List[int] = []
    # Perimeter walls
    for k in range(n_p):
        kn = (k + 1) % n_p
        # Outward along perimeter: as k->kn goes CCW in XZ, (k, k+n_p, kn+n_p) & (k, kn+n_p, kn)
        f_idx0 = len(faces)
        faces.append([k, k + n_p, kn + n_p])
        faces.append([k, kn + n_p, kn])
        if k == 6:  # top face (6->7) at z=14 is intaglio
            intaglio_faces.extend([f_idx0, f_idx0 + 1])
    return v, np.array(faces, dtype=np.int64), intaglio_faces


def _real_bundles_available() -> bool:
    root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not root:
        default_dir = ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"
        if all((default_dir / k / "manifest.json").is_file() for k in ("real_lower", "real_upper")):
            os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = str(default_dir)
            return True
        return False
    return all((Path(root) / k / "manifest.json").is_file() for k in ("real_lower", "real_upper"))


# ===========================================================================
# 1. Analytical 45-deg tilted guide PASS & chairside diagnostics
# ===========================================================================


def test_01_analytical_45deg_tilted_guide_pass_and_chairside_payload() -> None:
    fx = _make_tilted_45_passing_fixture()
    res = evaluate_guide_print_support_qc(
        fx["v"],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"],
        support_pins=fx["supports"],
        thresholds=fx["thresholds"],
        case_id="PRT-46",
    )
    assert res.status == "PASS"
    assert res.passed is True
    assert res.failure_reasons == ()
    assert res.mesh_topology_valid is True
    assert res.n_vertices_welded == 8
    assert res.n_faces == 12
    assert res.n_overhang_faces == 0
    assert res.overhang_area_mm2 == 0.0
    assert res.n_print_islands == 1
    assert res.n_unsupported_islands == 0
    assert res.unsupported_island_area_mm2 == 0.0
    assert res.guide_min_height_mm == pytest.approx(5.0, abs=1e-12)
    assert res.guide_max_height_mm == pytest.approx(5.0 + 12.0 / math.sqrt(2.0), abs=1e-12)
    assert res.fits_build_envelope is True
    # Top intaglio is local z=4 -> exact distance from lowest ridge (local y=0,z=0) to top face is 4.0 mm, minus r=0.3 = 3.7 mm
    assert res.min_intaglio_support_clearance_mm == pytest.approx(3.7, abs=1e-12)
    assert res.min_sleeve_bore_support_clearance_mm is not None and res.min_sleeve_bore_support_clearance_mm > 1.0
    assert res.max_support_strut_angle_deg == pytest.approx(0.0, abs=1e-12)
    assert res.evidence_tier == "ESTIMATED"
    assert res.review_mode == "draft_ai"
    assert res.requires_doctor_confirmation is True
    assert res.printer_calibration_verified is False
    assert res.phi_free is True

    diag = guide_print_support_diagnostics(res, case_tag="Hàm dưới: răng 46")
    assert diag["status"] == "PASS"
    assert diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["printer_calibration_verified"] is False
    assert diag["phi_free"] is True
    encoded = json.dumps(diag, allow_nan=False)
    assert "PRT-46" in encoded


# ===========================================================================
# 2. Failure mode coverage (all 8 closed failure codes)
# ===========================================================================


def test_02_support_intrudes_intaglio_tip_and_shaft_piercing() -> None:
    fx = _make_tilted_45_passing_fixture()
    # (a) Tip landing directly on top intaglio face (local (4, 4, 4))
    rx45 = _rot_x(45.0)
    int_pt = tuple((rx45 @ np.array([4.0, 4.0, 4.0]) + np.array([0.0, 0.0, 5.0])).tolist())
    bad_tip = SupportPinSpec(
        support_id="SUP-BAD-TIP", tip_lps=int_pt, base_lps=(int_pt[0], int_pt[1], 0.0), tip_radius_mm=0.3
    )
    res_tip = evaluate_guide_print_support_qc(
        fx["v"],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"],
        support_pins=fx["supports"] + [bad_tip],
        thresholds=fx["thresholds"],
    )
    assert res_tip.status == "FAIL"
    assert "SUPPORT_INTRUDES_INTAGLIO" in res_tip.failure_reasons
    assert res_tip.min_intaglio_support_clearance_mm == pytest.approx(-0.3, abs=1e-12)

    # (b) Shaft passing through an intaglio triangle while BOTH tip & base are outside!
    above_pt = tuple((rx45 @ np.array([4.0, 4.0, 7.0]) + np.array([0.0, 0.0, 5.0])).tolist())
    shaft_pin = SupportPinSpec(
        support_id="SUP-PIERCE", tip_lps=above_pt, base_lps=(above_pt[0], above_pt[1], 0.0), tip_radius_mm=0.3
    )
    res_shaft = evaluate_guide_print_support_qc(
        fx["v"],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"],
        support_pins=fx["supports"] + [shaft_pin],
        thresholds=fx["thresholds"],
    )
    assert res_shaft.status == "FAIL"
    assert "SUPPORT_INTRUDES_INTAGLIO" in res_shaft.failure_reasons
    assert res_shaft.min_intaglio_support_clearance_mm == pytest.approx(-0.3, abs=1e-12)


def test_03_support_intrudes_sleeve_bore_and_flat_cap_exactness() -> None:
    fx = _make_tilted_45_passing_fixture()
    slv = fx["sleeves"][0]
    mid = tuple((0.5 * (np.array(slv.entry_lps) + np.array(slv.exit_lps))).tolist())
    # Shaft goes vertically through the sleeve bore center!
    pierce_slv = SupportPinSpec(
        support_id="SUP-SLV-HIT",
        tip_lps=(mid[0], mid[1], mid[2] + 0.5),
        base_lps=(mid[0], mid[1], 0.0),
        tip_radius_mm=0.3,
    )
    res = evaluate_guide_print_support_qc(
        fx["v"],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"],
        support_pins=fx["supports"] + [pierce_slv],
        thresholds=fx["thresholds"],
    )
    assert res.status == "FAIL"
    assert "SUPPORT_INTRUDES_SLEEVE_BORE" in res.failure_reasons
    assert res.min_sleeve_bore_support_clearance_mm is not None and res.min_sleeve_bore_support_clearance_mm < -1.0

    # Exact flat-cap check on vertical sleeve [z=5..9], R_eff = 2.5, support passing at z = 1.0..3.5 (1.5 mm below entry cap)
    v_box, f_box = _make_box((0.0, 0.0, 5.0), (10.0, 10.0, 9.0))
    slv_v = SleeveKeepoutSpec(
        sleeve_id="SLV-CAP",
        entry_lps=(5.0, 5.0, 5.0),
        exit_lps=(5.0, 5.0, 9.0),
        bore_radius_mm=2.0,
        keepout_radial_margin_mm=0.5,
    )
    # Pin runs vertically from (5,5,0) to (5,5,3.5), r=0.3 -> flat-cap distance is 5.0 - 3.5 = 1.5 mm, clr = 1.2 mm!
    pin_below = SupportPinSpec(support_id="SUP-BELOW", tip_lps=(5.0, 5.0, 3.5), base_lps=(5.0, 5.0, 0.0), tip_radius_mm=0.3)
    res_cap = evaluate_guide_print_support_qc(
        v_box,
        f_box,
        intaglio_face_indices=[2, 3],
        orientation=fx["orientation"],
        sleeve_keepouts=[slv_v],
        support_pins=[pin_below],
        thresholds=fx["thresholds"],
    )
    assert res_cap.min_sleeve_bore_support_clearance_mm == pytest.approx(1.2, abs=1e-12)


def test_04_unsupported_print_island_two_prong_bridge() -> None:
    v, f, intaglio = _make_two_prong_arch_mesh()
    orient = BuildOrientationSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (100.0, 100.0, 100.0))
    thr = GuidePrintSupportThresholds(
        max_unsupported_overhang_deg=45.0,
        min_support_spacing_for_overhang_mm=3.0,
        min_intaglio_support_clearance_mm=1.0,
        min_sleeve_bore_support_clearance_mm=1.0,
        min_build_plate_standoff_mm=2.0,
        max_unsupported_island_area_mm2=0.0,
        max_support_tip_angle_from_vertical_deg=35.0,
    )
    # Support ONLY prong L (x in [0,4], z=5); leave prong R (x in [16,20], z=5) completely unsupported!
    pins = [
        SupportPinSpec("SUP-L1", tip_lps=(2.0, 2.0, 5.0), base_lps=(2.0, 2.0, 0.0), tip_radius_mm=0.3),
    ]
    res = evaluate_guide_print_support_qc(
        v, f, intaglio_face_indices=intaglio, orientation=orient, sleeve_keepouts=[], support_pins=pins, thresholds=thr
    )
    assert res.status == "FAIL"
    assert res.n_print_islands == 2
    assert res.n_unsupported_islands == 1
    assert res.unsupported_island_area_mm2 == pytest.approx(16.0, abs=1e-9)  # 4x4 mm^2 bottom of prong R
    assert "UNSUPPORTED_PRINT_ISLAND" in res.failure_reasons
    assert "OVERHANG_SUPPORT_SPACING_EXCEEDED" in res.failure_reasons

    # Now add support to prong R and across bridge ceiling (z=10, x in [4,16]) -> PASS!
    pins_full = [
        SupportPinSpec("SUP-L1", tip_lps=(2.0, 2.0, 5.0), base_lps=(2.0, 2.0, 0.0), tip_radius_mm=0.3),
        SupportPinSpec("SUP-R1", tip_lps=(18.0, 2.0, 5.0), base_lps=(18.0, 2.0, 0.0), tip_radius_mm=0.3),
        SupportPinSpec("SUP-B1", tip_lps=(6.0, 2.0, 10.0), base_lps=(6.0, 2.0, 0.0), tip_radius_mm=0.3),
        SupportPinSpec("SUP-B2", tip_lps=(10.0, 2.0, 10.0), base_lps=(10.0, 2.0, 0.0), tip_radius_mm=0.3),
        SupportPinSpec("SUP-B3", tip_lps=(14.0, 2.0, 10.0), base_lps=(14.0, 2.0, 0.0), tip_radius_mm=0.3),
    ]
    res_ok = evaluate_guide_print_support_qc(
        v, f, intaglio_face_indices=intaglio, orientation=orient, sleeve_keepouts=[], support_pins=pins_full, thresholds=thr
    )
    assert res_ok.n_unsupported_islands == 0
    assert res_ok.unsupported_island_area_mm2 == 0.0
    assert res_ok.status == "PASS"


def test_05_overhang_spacing_exceeded_interior_voronoi_and_zero_supports() -> None:
    # Horizontal box [0, 20] x [0, 4] x [5, 10]: flat bottom z=5 is 90-deg overhang (area=80 mm^2)
    v, f = _make_box((0.0, 0.0, 5.0), (20.0, 4.0, 10.0))
    orient = BuildOrientationSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (100.0, 100.0, 100.0))
    thr = GuidePrintSupportThresholds(
        max_unsupported_overhang_deg=45.0,
        min_support_spacing_for_overhang_mm=4.0,
        min_intaglio_support_clearance_mm=1.0,
        min_sleeve_bore_support_clearance_mm=1.0,
        min_build_plate_standoff_mm=2.0,
        max_unsupported_island_area_mm2=0.0,
        max_support_tip_angle_from_vertical_deg=35.0,
    )
    # Supports only at x=2 and x=18 -> Voronoi midpoint x=10 is 8.0 mm away (> 4.0 mm) even though island is supported!
    pins = [
        SupportPinSpec("SUP-1", tip_lps=(2.0, 2.0, 5.0), base_lps=(2.0, 2.0, 0.0), tip_radius_mm=0.3),
        SupportPinSpec("SUP-2", tip_lps=(18.0, 2.0, 5.0), base_lps=(18.0, 2.0, 0.0), tip_radius_mm=0.3),
    ]
    res = evaluate_guide_print_support_qc(
        v, f, intaglio_face_indices=[2, 3], orientation=orient, sleeve_keepouts=[], support_pins=pins, thresholds=thr
    )
    assert res.status == "FAIL"
    assert res.n_overhang_faces == 2
    assert res.overhang_area_mm2 == pytest.approx(80.0, abs=1e-9)
    assert res.n_unsupported_islands == 0
    assert res.max_overhang_to_support_mm is not None and res.max_overhang_to_support_mm >= 8.0
    assert res.failure_reasons == ("OVERHANG_SUPPORT_SPACING_EXCEEDED",)

    # Zero supports on overhang -> BOTH UNSUPPORTED_PRINT_ISLAND and OVERHANG_SUPPORT_SPACING_EXCEEDED
    res0 = evaluate_guide_print_support_qc(
        v, f, intaglio_face_indices=[2, 3], orientation=orient, sleeve_keepouts=[], support_pins=[], thresholds=thr
    )
    assert res0.status == "FAIL"
    assert "UNSUPPORTED_PRINT_ISLAND" in res0.failure_reasons
    assert "OVERHANG_SUPPORT_SPACING_EXCEEDED" in res0.failure_reasons
    assert res0.max_overhang_to_support_mm is None


def test_06_support_strut_angle_exceeded_tilted_and_inverted() -> None:
    fx = _make_tilted_45_passing_fixture()
    # Strut tilted 45 deg from vertical (> 30 deg threshold)
    tilted = SupportPinSpec("SUP-TILT", tip_lps=(2.0, 0.0, 5.0), base_lps=(2.0, -5.0, 0.0), tip_radius_mm=0.3)
    res = evaluate_guide_print_support_qc(
        fx["v"],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"],
        support_pins=[tilted, fx["supports"][1]],
        thresholds=fx["thresholds"],
    )
    assert res.status == "FAIL"
    assert res.max_support_strut_angle_deg == pytest.approx(45.0, abs=1e-12)
    assert res.failure_reasons == ("SUPPORT_STRUT_ANGLE_EXCEEDED",)

    # Inverted strut pointing straight down (180 deg)
    inv_pin = SupportPinSpec("SUP-INV", tip_lps=(2.0, 0.0, 5.0), base_lps=(2.0, 0.0, 6.0), tip_radius_mm=0.3)
    res_inv = evaluate_guide_print_support_qc(
        fx["v"],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"],
        support_pins=[inv_pin, fx["supports"][1]],
        thresholds=fx["thresholds"],
    )
    assert res_inv.status == "FAIL"
    assert res_inv.max_support_strut_angle_deg == pytest.approx(180.0, abs=1e-12)
    assert "SUPPORT_STRUT_ANGLE_EXCEEDED" in res_inv.failure_reasons


def test_07_build_plate_standoff_and_build_envelope_violations() -> None:
    fx = _make_tilted_45_passing_fixture()

    # (a) Clipping below build plate (min_z = -1.0 < 3.0)
    orient_clip = BuildOrientationSpec((0.0, 0.0, 6.0), (0.0, 0.0, 1.0), (100.0, 80.0, 120.0))
    res_clip = evaluate_guide_print_support_qc(
        fx["v"],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=orient_clip,
        sleeve_keepouts=fx["sleeves"],
        support_pins=fx["supports"],
        thresholds=fx["thresholds"],
    )
    assert res_clip.status == "FAIL"
    assert res_clip.guide_min_height_mm == pytest.approx(-1.0, abs=1e-12)
    assert "BUILD_PLATE_STANDOFF_VIOLATION" in res_clip.failure_reasons

    # (b) Exceeding XY build plate envelope (guide is 12.0 x 8.485 mm; set plate 10 x 10 mm)
    orient_small_xy = BuildOrientationSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (10.0, 10.0, 120.0))
    res_xy = evaluate_guide_print_support_qc(
        fx["v"],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=orient_small_xy,
        sleeve_keepouts=fx["sleeves"],
        support_pins=fx["supports"],
        thresholds=fx["thresholds"],
    )
    assert res_xy.status == "FAIL"
    assert res_xy.fits_build_envelope is False
    assert res_xy.failure_reasons == ("BUILD_ENVELOPE_EXCEEDED",)

    # (c) Exceeding Z height (guide_max_height ~ 13.485 > 12.0)
    orient_small_z = BuildOrientationSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (100.0, 80.0, 12.0))
    res_z = evaluate_guide_print_support_qc(
        fx["v"],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=orient_small_z,
        sleeve_keepouts=fx["sleeves"],
        support_pins=fx["supports"],
        thresholds=fx["thresholds"],
    )
    assert res_z.status == "FAIL"
    assert res_z.fits_build_envelope is False
    assert res_z.failure_reasons == ("BUILD_ENVELOPE_EXCEEDED",)


def test_08_unwelded_stl_soup_pass_orphan_ignored_and_bad_topology_fail() -> None:
    fx = _make_tilted_45_passing_fixture()
    ref = evaluate_guide_print_support_qc(
        fx["v"],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"],
        support_pins=fx["supports"],
        thresholds=fx["thresholds"],
    )

    # (a) Unwelded STL soup (36 duplicate vertices, 12 faces) + orphan vertex at (1e5, 0, 0) -> identical PASS!
    v_soup = fx["v"][fx["f"].ravel()]
    v_soup_orphan = np.vstack((v_soup, np.array([[1e5, 0.0, 0.0]], dtype=np.float64)))
    f_soup = np.arange(len(v_soup), dtype=np.int64).reshape(-1, 3)
    res_soup = evaluate_guide_print_support_qc(
        v_soup_orphan,
        f_soup,
        intaglio_face_indices=fx["intaglio"],
        orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"],
        support_pins=fx["supports"],
        thresholds=fx["thresholds"],
    )
    assert res_soup.status == "PASS"
    assert res_soup.n_vertices_welded == 8
    assert res_soup.min_intaglio_support_clearance_mm == pytest.approx(ref.min_intaglio_support_clearance_mm, abs=1e-12)
    assert res_soup.guide_horizontal_extents_mm == pytest.approx(ref.guide_horizontal_extents_mm, abs=1e-12)

    # (b) Inverted normals (negative signed volume) -> MESH_TOPOLOGY_INVALID
    f_inv = fx["f"][:, [0, 2, 1]]
    res_inv = evaluate_guide_print_support_qc(
        fx["v"], f_inv, intaglio_face_indices=fx["intaglio"], orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"], support_pins=fx["supports"], thresholds=fx["thresholds"],
    )
    assert res_inv.status == "FAIL" and res_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (c) Open mesh (drop 1 face) -> MESH_TOPOLOGY_INVALID
    res_open = evaluate_guide_print_support_qc(
        fx["v"], fx["f"][:-1], intaglio_face_indices=fx["intaglio"], orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"], support_pins=fx["supports"], thresholds=fx["thresholds"],
    )
    assert res_open.status == "FAIL" and res_open.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (d) Folded self-intersecting box -> MESH_TOPOLOGY_INVALID
    v_fold, f_fold = _make_box((0.0, 0.0, 5.0), (10.0, 10.0, 9.0))
    v_fold[6] = [5.1, 5.2, 2.0]
    res_fold = evaluate_guide_print_support_qc(
        v_fold, f_fold, intaglio_face_indices=[2, 3], orientation=fx["orientation"],
        sleeve_keepouts=[], support_pins=fx["supports"], thresholds=fx["thresholds"],
    )
    assert res_fold.status == "FAIL" and res_fold.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (e) Strictly nested outward shells -> MESH_TOPOLOGY_INVALID
    v_o, f_o = _make_box((0.0, 0.0, 5.0), (10.0, 10.0, 15.0))
    v_i, f_i = _make_box((3.0, 3.0, 8.0), (7.0, 7.0, 12.0))
    v_nest = np.vstack((v_o, v_i))
    f_nest = np.vstack((f_o, f_i + len(v_o)))
    res_nest = evaluate_guide_print_support_qc(
        v_nest, f_nest, intaglio_face_indices=[2, 3], orientation=fx["orientation"],
        sleeve_keepouts=[], support_pins=fx["supports"], thresholds=fx["thresholds"],
    )
    assert res_nest.status == "FAIL" and res_nest.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (f) Two boxes sharing a single pinched/non-manifold corner vertex -> MESH_TOPOLOGY_INVALID
    v_p1, f_p1 = _make_box((0.0, 0.0, 5.0), (4.0, 4.0, 9.0))
    v_p2, f_p2 = _make_box((4.0, 4.0, 9.0), (8.0, 8.0, 13.0))
    v_pinch = np.vstack((v_p1, v_p2))
    f_pinch = np.vstack((f_p1, f_p2 + len(v_p1)))
    res_pinch = evaluate_guide_print_support_qc(
        v_pinch, f_pinch, intaglio_face_indices=[2, 3], orientation=fx["orientation"],
        sleeve_keepouts=[], support_pins=fx["supports"], thresholds=fx["thresholds"],
    )
    assert res_pinch.status == "FAIL" and res_pinch.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # Chairside wrapper accepts valid MESH_TOPOLOGY_INVALID FAIL result cleanly
    diag_bad = guide_print_support_diagnostics(res_inv)
    assert diag_bad["status"] == "FAIL" and diag_bad["failure_reasons"] == ["MESH_TOPOLOGY_INVALID"]


# ===========================================================================
# 3. 16x SE(3) 1000 mm invariance, permutation invariance, ULP boundary & 1e200
# ===========================================================================


def test_09_16x_se3_1000mm_and_permutation_invariance_and_ulp_boundary() -> None:
    fx = _make_tilted_45_passing_fixture()
    ref = evaluate_guide_print_support_qc(
        fx["v"],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"],
        support_pins=fx["supports"],
        thresholds=fx["thresholds"],
    )
    assert ref.status == "PASS"

    for seed in range(16):
        rot, t = _se3_1000(1490 + seed)
        # Also permute vertex, face, and support order on odd seeds!
        v_xf = (rot @ fx["v"].T).T + t[None, :]
        f_xf = fx["f"].copy()
        int_xf = list(fx["intaglio"])
        sup_xf = [
            SupportPinSpec(
                support_id=p.support_id,
                tip_lps=_xf_pt(rot, t, p.tip_lps),
                base_lps=_xf_pt(rot, t, p.base_lps),
                tip_radius_mm=p.tip_radius_mm,
            )
            for p in fx["supports"]
        ]
        if seed % 2 == 1:
            rng = np.random.default_rng(9000 + seed)
            v_perm = rng.permutation(len(v_xf))
            v_inv = np.empty_like(v_perm)
            v_inv[v_perm] = np.arange(len(v_perm))
            v_xf = v_xf[v_perm]
            f_xf = v_inv[f_xf]
            f_perm = rng.permutation(len(f_xf))
            f_inv = np.empty_like(f_perm)
            f_inv[f_perm] = np.arange(len(f_perm))
            f_xf = f_xf[f_perm]
            int_xf = [int(f_inv[i]) for i in int_xf]
            sup_xf = list(reversed(sup_xf))

        orient_xf = BuildOrientationSpec(
            build_origin_lps=_xf_pt(rot, t, fx["orientation"].build_origin_lps),
            build_up_dir_lps=_xf_dir(rot, fx["orientation"].build_up_dir_lps),
            build_volume_xyz_mm=fx["orientation"].build_volume_xyz_mm,
        )
        slv_xf = [
            SleeveKeepoutSpec(
                sleeve_id=s.sleeve_id,
                entry_lps=_xf_pt(rot, t, s.entry_lps),
                exit_lps=_xf_pt(rot, t, s.exit_lps),
                bore_radius_mm=s.bore_radius_mm,
                keepout_radial_margin_mm=s.keepout_radial_margin_mm,
            )
            for s in fx["sleeves"]
        ]
        got = evaluate_guide_print_support_qc(
            v_xf,
            f_xf,
            intaglio_face_indices=int_xf,
            orientation=orient_xf,
            sleeve_keepouts=slv_xf,
            support_pins=sup_xf,
            thresholds=fx["thresholds"],
        )
        assert got.status == ref.status
        assert got.failure_reasons == ref.failure_reasons
        assert got.n_overhang_faces == ref.n_overhang_faces
        assert got.n_print_islands == ref.n_print_islands
        assert got.n_unsupported_islands == ref.n_unsupported_islands
        assert got.guide_min_height_mm == pytest.approx(ref.guide_min_height_mm, abs=1e-11)
        assert got.guide_max_height_mm == pytest.approx(ref.guide_max_height_mm, abs=1e-11)
        assert got.guide_horizontal_extents_mm == pytest.approx(ref.guide_horizontal_extents_mm, abs=1e-11)
        assert got.min_intaglio_support_clearance_mm == pytest.approx(ref.min_intaglio_support_clearance_mm, abs=1e-11)
        assert got.min_sleeve_bore_support_clearance_mm == pytest.approx(
            ref.min_sleeve_bore_support_clearance_mm, abs=1e-11
        )
        assert got.max_support_strut_angle_deg == pytest.approx(ref.max_support_strut_angle_deg, abs=1e-11)

    # Exact ULP boundary consistency under SE(3) 1000 mm (standoff == exact 5.0 mm)
    thr_exact = GuidePrintSupportThresholds(
        max_unsupported_overhang_deg=45.0,
        min_support_spacing_for_overhang_mm=4.0,
        min_intaglio_support_clearance_mm=3.6,
        min_sleeve_bore_support_clearance_mm=1.0,
        min_build_plate_standoff_mm=5.0,
        max_unsupported_island_area_mm2=0.0,
        max_support_tip_angle_from_vertical_deg=0.0,
    )
    rot, t = _se3_1000(14999)
    res_b = evaluate_guide_print_support_qc(
        (rot @ fx["v"].T).T + t[None, :],
        fx["f"],
        intaglio_face_indices=fx["intaglio"],
        orientation=BuildOrientationSpec(
            _xf_pt(rot, t, (0.0, 0.0, 0.0)),
            _xf_dir(rot, (0.0, 0.0, 1.0)),
            (100.0, 80.0, 120.0),
        ),
        sleeve_keepouts=[
            SleeveKeepoutSpec(
                "SLV-46",
                _xf_pt(rot, t, fx["sleeves"][0].entry_lps),
                _xf_pt(rot, t, fx["sleeves"][0].exit_lps),
                1.2,
                0.3,
            )
        ],
        support_pins=[
            SupportPinSpec(p.support_id, _xf_pt(rot, t, p.tip_lps), _xf_pt(rot, t, p.base_lps), p.tip_radius_mm)
            for p in fx["supports"]
        ],
        thresholds=thr_exact,
    )
    assert res_b.status == "PASS"


def test_10_direction_1e200_1e320_and_strict_input_and_duplicate_id_guards() -> None:
    # Extreme direction normalization safety (1e200, 1e308, 1e-320)
    for raw_up in ((0.0, 0.0, 1e200), (0.0, 0.0, 1e308), (0.0, 0.0, 1e-320)):
        o = BuildOrientationSpec((0.0, 0.0, 0.0), raw_up, (100.0, 100.0, 100.0))
        assert o.build_up_dir_lps == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)

    class EvilFloat(float):
        pass

    class EvilInt(int):
        pass

    class EvilStr(str):
        pass

    # Reject bool/np.bool_/NaN/Inf/10**400/EvilFloat/EvilInt/EvilStr/zero-dir
    for bad_dir in ((0.0, 0.0, 0.0), (0.0, 0.0, math.nan), (0.0, 0.0, math.inf), (True, 0.0, 1.0), (0.0, 0.0, 10**400), (EvilFloat(1.0), 0.0, 0.0)):
        with pytest.raises(GuidePrintSupportQCError):
            BuildOrientationSpec((0.0, 0.0, 0.0), bad_dir, (100.0, 100.0, 100.0))  # type: ignore[arg-type]

    with pytest.raises(GuidePrintSupportQCError):
        SupportPinSpec(EvilStr("SUP-1"), (0.0, 0.0, 5.0), (0.0, 0.0, 0.0), 0.3)

    # Nested UserList / deque bools & uint64 overflow in mesh inputs
    fx = _make_tilted_45_passing_fixture()
    v_bad = UserList([deque([True, 0.0, 0.0])] + fx["v"][1:].tolist())
    with pytest.raises(GuidePrintSupportQCError):
        evaluate_guide_print_support_qc(
            v_bad, fx["f"], intaglio_face_indices=fx["intaglio"], orientation=fx["orientation"],
            sleeve_keepouts=[], support_pins=[], thresholds=fx["thresholds"],
        )
    f_u64 = fx["f"].astype(np.uint64)
    f_u64[0, 0] = np.uint64(1 << 62)
    with pytest.raises(GuidePrintSupportQCError):
        evaluate_guide_print_support_qc(
            fx["v"], f_u64, intaglio_face_indices=fx["intaglio"], orientation=fx["orientation"],
            sleeve_keepouts=[], support_pins=[], thresholds=fx["thresholds"],
        )

    # Bad intaglio_face_indices: empty, bool, duplicate, out-of-range, EvilInt
    for bad_int in ([], [True, 2], [2, 2], [-1], [12], [EvilInt(2)]):
        with pytest.raises(GuidePrintSupportQCError):
            evaluate_guide_print_support_qc(
                fx["v"], fx["f"], intaglio_face_indices=bad_int, orientation=fx["orientation"],
                sleeve_keepouts=[], support_pins=[], thresholds=fx["thresholds"],
            )

    # NFC vs NFD vs NFKC duplicate sleeve_id & support_id rejection
    s_nfc = SleeveKeepoutSpec("Ống-1", (0.0, 0.0, 5.0), (0.0, 0.0, 9.0), 1.0, 0.2)
    s_nfd = SleeveKeepoutSpec("O\u0302\u0301ng-1", (5.0, 0.0, 5.0), (5.0, 0.0, 9.0), 1.0, 0.2)
    with pytest.raises(GuidePrintSupportQCError, match="DUPLICATE_SLEEVE_ID"):
        evaluate_guide_print_support_qc(
            fx["v"], fx["f"], intaglio_face_indices=fx["intaglio"], orientation=fx["orientation"],
            sleeve_keepouts=[s_nfc, s_nfd], support_pins=fx["supports"], thresholds=fx["thresholds"],
        )

    p_ascii = SupportPinSpec("SUP-1", (2.0, 0.0, 5.0), (2.0, 0.0, 0.0), 0.3)
    with pytest.raises(GuidePrintSupportQCError, match="FORBIDDEN_UNICODE_CATEGORY"):
        SupportPinSpec("SUP-\uff11", (6.0, 0.0, 5.0), (6.0, 0.0, 0.0), 0.3)
    p_folded = SupportPinSpec("sup-1", (6.0, 0.0, 5.0), (6.0, 0.0, 0.0), 0.3)
    with pytest.raises(GuidePrintSupportQCError, match="DUPLICATE_SUPPORT_ID"):
        evaluate_guide_print_support_qc(
            fx["v"], fx["f"], intaglio_face_indices=fx["intaglio"], orientation=fx["orientation"],
            sleeve_keepouts=[], support_pins=[p_ascii, p_folded], thresholds=fx["thresholds"],
        )


# ===========================================================================
# 4. Tamper-proofing, monkeypatch resilience, PHI/F06 zero-echo & ReviewGraph
# ===========================================================================


def test_11_forged_pass_evil_dict_property_shadow_and_monkeypatch_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _make_tilted_45_passing_fixture()
    res = evaluate_guide_print_support_qc(
        fx["v"], fx["f"], intaglio_face_indices=fx["intaglio"], orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"], support_pins=fx["supports"], thresholds=fx["thresholds"],
    )

    # (a) Forged PASS when min_intaglio_support_clearance_mm < threshold
    forged = object.__new__(GuidePrintSupportQC)
    d = dict(object.__getattribute__(res, "__dict__"))
    d["min_intaglio_support_clearance_mm"] = -0.5
    object.__getattribute__(forged, "__dict__").update(d)
    with pytest.raises(GuidePrintSupportQCError):
        GuidePrintSupportQC.validate(forged)
    with pytest.raises(GuidePrintSupportStepError):
        guide_print_support_diagnostics(forged)

    # (b) EvilStr __dict__ key spoof
    class EvilStr(str):
        pass

    evil_inst = object.__new__(GuidePrintSupportQC)
    d_evil = dict(object.__getattribute__(res, "__dict__"))
    val = d_evil.pop("status")
    d_evil[EvilStr("status")] = val
    object.__getattribute__(evil_inst, "__dict__").update(d_evil)
    with pytest.raises(GuidePrintSupportStepError):
        guide_print_support_diagnostics(evil_inst)

    # (c) @property field shadowing on subclass
    class ShadowQC(GuidePrintSupportQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    shad = object.__new__(ShadowQC)
    object.__getattribute__(shad, "__dict__").update(object.__getattribute__(res, "__dict__"))
    with pytest.raises(GuidePrintSupportStepError):
        guide_print_support_diagnostics(shad)

    # (d) Monkeypatching .validate() AND ivn.phi_f06_guard.validate_clean_identifier cannot bypass step wrapper!
    monkeypatch.setattr(GuidePrintSupportQC, "validate", lambda self: None)
    monkeypatch.setattr(phi_guard_mod, "validate_clean_identifier", lambda v, **kw: v)
    monkeypatch.setattr(qc_mod, "validate_clean_identifier", lambda v, **kw: v)
    with pytest.raises(GuidePrintSupportStepError):
        guide_print_support_diagnostics(forged)
    with pytest.raises(GuidePrintSupportStepError):
        guide_print_support_diagnostics(res, case_tag="PatientName=NguyenVanA")


def test_12_phi_dicom_f06_zero_echo_and_clean_vietnamese_and_review_graph_immutable() -> None:
    fx = _make_tilted_45_passing_fixture()
    res = evaluate_guide_print_support_qc(
        fx["v"], fx["f"], intaglio_face_indices=fx["intaglio"], orientation=fx["orientation"],
        sleeve_keepouts=fx["sleeves"], support_pins=fx["supports"], thresholds=fx["thresholds"],
        case_id="Hàm dưới: răng 46",
    )
    assert res.status == "PASS"

    # PHI / DICOM / F06 / homoglyph / long-digit payloads MUST fail with ZERO echo of the secret token
    forbidden_payloads = [
        ("PatientName=NguyenVanA", "NguyenVanA"),
        ("MRN-88991", "88991"),
        ("CCCD-079090", "079090"),
        ("DOB:1985-04-12", "1985"),
        ("Hounsfield_850", "Hounsfield"),
        ("SITE_HU_850", "850"),
        ("D2_bone", "D2"),
        ("Misch_class", "Misch"),
        ("GV_900", "900"),
        ("0123456789", "0123456789"),
        ("Рatient_cyrillic", "cyrillic"),  # Cyrillic Р (\u0420)
        ("/Users/secret/case.stl", "secret"),
    ]
    for payload, secret in forbidden_payloads:
        with pytest.raises(GuidePrintSupportQCError) as exc_qc:
            evaluate_guide_print_support_qc(
                fx["v"], fx["f"], intaglio_face_indices=fx["intaglio"], orientation=fx["orientation"],
                sleeve_keepouts=[], support_pins=[], thresholds=fx["thresholds"], case_id=payload,
            )
        assert secret not in str(exc_qc.value)

        with pytest.raises(GuidePrintSupportStepError) as exc_st:
            guide_print_support_diagnostics(res, case_tag=payload)
        assert secret not in str(exc_st.value)

    # ReviewGraph 100% immutability
    rg = ReviewGraph()
    rg_a_before = copy.deepcopy(rg.a)
    rg_log_before = copy.deepcopy(rg.log)
    diag = guide_print_support_diagnostics(res, case_tag="Hàm dưới: răng 46", review_graph=rg)
    assert diag["review_graph"]["attached"] is True
    assert diag["review_graph"]["mutated"] is False
    assert rg.a == rg_a_before
    assert rg.log == rg_log_before

    class SubRG(ReviewGraph):
        pass

    with pytest.raises(GuidePrintSupportStepError):
        guide_print_support_diagnostics(res, review_graph=SubRG())

    # Closed failure enum matches exact specification
    assert GUIDE_PRINT_SUPPORT_FAILURE_REASONS == (
        "MESH_TOPOLOGY_INVALID",
        "BUILD_ENVELOPE_EXCEEDED",
        "SUPPORT_CONTACT_INVALID",
        "SUCTION_CUP_CAVITY_DETECTED",
        "BUILD_PLATE_STANDOFF_VIOLATION",
        "SUPPORT_INTRUDES_INTAGLIO",
        "SUPPORT_INTRUDES_SLEEVE_BORE",
        "UNSUPPORTED_PRINT_ISLAND",
        "OVERHANG_SUPPORT_SPACING_EXCEEDED",
        "SUPPORT_STRUT_ANGLE_EXCEEDED",
    )


# ===========================================================================
# 5. Real Demo Bundles (real_lower & real_upper)
# ===========================================================================


@pytest.mark.skipif(not _real_bundles_available(), reason="real_lower/real_upper demo bundles not present")
@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_13_real_lower_and_real_upper_guide_print_support_smoke_and_se3(case_key: str) -> None:
    from ImplantVNLib.logic import real_sample, reg_step  # noqa: PLC0415

    bundle = real_sample.get_real_bundle(case_key)
    preset = reg_step.load_registration_preset()
    teeth, _, _ = reg_step.teeth_target_from_bundle(bundle, preset)
    ctr = np.median(teeth, axis=0)

    # Anchor a 45-deg tilted surgical guide slab in the real patient LPS frame
    v_loc, f = _make_box((-10.0, -4.0, 0.0), (10.0, 4.0, 4.0))
    rx45 = _rot_x(45.0)
    v_rel = (rx45 @ v_loc.T).T
    z_min_rel = float(np.min(v_rel[:, 2]))
    plate_origin = np.array([float(ctr[0]), float(ctr[1]), float(ctr[2]) - 10.0], dtype=np.float64)
    shift = plate_origin + np.array([0.0, 0.0, 5.0 - z_min_rel], dtype=np.float64)
    v_world = v_rel + shift[None, :]

    # Find lowest ridge midpoint & endpoints for cameo supports
    z_w = v_world[:, 2]
    low_mask = z_w <= float(np.min(z_w)) + 1e-6
    low_pts = v_world[low_mask]
    y_low = float(np.mean(low_pts[:, 1]))
    z_low = float(np.min(z_w))
    x_lo = float(np.min(low_pts[:, 0]))
    x_hi = float(np.max(low_pts[:, 0]))
    supports = [
        SupportPinSpec(
            f"SUP-{idx}",
            tip_lps=(x_p, y_low, z_low),
            base_lps=(x_p, y_low, float(plate_origin[2])),
            tip_radius_mm=0.35,
        )
        for idx, x_p in enumerate(np.linspace(x_lo + 2.0, x_hi - 2.0, 4).tolist(), start=1)
    ]
    slv_en = tuple((rx45 @ np.array([0.0, 0.0, 0.0]) + shift).tolist())
    slv_ex = tuple((rx45 @ np.array([0.0, 0.0, 4.0]) + shift).tolist())
    sleeves = [SleeveKeepoutSpec(f"SLV-{case_key}", slv_en, slv_ex, 1.1, 0.25)]
    orient = BuildOrientationSpec(tuple(plate_origin.tolist()), (0.0, 0.0, 1.0), (120.0, 90.0, 150.0))
    thr = GuidePrintSupportThresholds(
        max_unsupported_overhang_deg=45.0,
        min_support_spacing_for_overhang_mm=6.0,
        min_intaglio_support_clearance_mm=1.0,
        min_sleeve_bore_support_clearance_mm=0.8,
        min_build_plate_standoff_mm=3.0,
        max_unsupported_island_area_mm2=0.0,
        max_support_tip_angle_from_vertical_deg=30.0,
    )

    res = evaluate_guide_print_support_qc(
        v_world,
        f,
        intaglio_face_indices=[2, 3],
        orientation=orient,
        sleeve_keepouts=sleeves,
        support_pins=supports,
        thresholds=thr,
        case_id=f"GUIDE-{case_key}",
    )
    assert res.status == "PASS"
    assert res.guide_min_height_mm == pytest.approx(5.0, abs=1e-11)
    graph = ReviewGraph()
    before = copy.deepcopy(vars(graph))
    diag = guide_print_support_diagnostics(res, case_tag=f"guide_{case_key}", review_graph=graph)
    assert diag["review_graph"]["attached"] and not diag["review_graph"]["mutated"]
    assert vars(graph) == before and graph.log._owner is graph
    assert diag["status"] == "PASS" and diag["phi_free"] is True

    # Co-transform by SE(3) + 1000 mm -> exact invariance
    rot, t = _se3_1000(14910 if case_key == "real_lower" else 14911)
    res_se3 = evaluate_guide_print_support_qc(
        (rot @ v_world.T).T + t[None, :],
        f,
        intaglio_face_indices=[2, 3],
        orientation=BuildOrientationSpec(_xf_pt(rot, t, orient.build_origin_lps), _xf_dir(rot, orient.build_up_dir_lps), orient.build_volume_xyz_mm),
        sleeve_keepouts=[SleeveKeepoutSpec(s.sleeve_id, _xf_pt(rot, t, s.entry_lps), _xf_pt(rot, t, s.exit_lps), s.bore_radius_mm, s.keepout_radial_margin_mm) for s in sleeves],
        support_pins=[SupportPinSpec(p.support_id, _xf_pt(rot, t, p.tip_lps), _xf_pt(rot, t, p.base_lps), p.tip_radius_mm) for p in supports],
        thresholds=thr,
        case_id=f"GUIDE-{case_key}",
    )
    assert res_se3.status == "PASS"
    assert res_se3.min_intaglio_support_clearance_mm == pytest.approx(res.min_intaglio_support_clearance_mm, abs=1e-11)
    assert res_se3.min_sleeve_bore_support_clearance_mm == pytest.approx(res.min_sleeve_bore_support_clearance_mm, abs=1e-11)
    assert res_se3.guide_horizontal_extents_mm == pytest.approx(res.guide_horizontal_extents_mm, abs=1e-11)


# AUDIT-V2149 regressions. All box coordinates and thresholds are in mm.
def _evaluate(fx, **overrides):
    kwargs = dict(intaglio_face_indices=fx["intaglio"], orientation=fx["orientation"],
                  sleeve_keepouts=fx["sleeves"], support_pins=fx["supports"], thresholds=fx["thresholds"])
    kwargs.update(overrides)
    return evaluate_guide_print_support_qc(fx["v"], fx["f"], **kwargs)


def _box_fixture(x=10, y=2, spacing=5):
    fx = _make_tilted_45_passing_fixture()
    fx["v"], fx["f"] = _make_box((0, 0, 5), (x, y, 9))
    fx["sleeves"] = []
    fx["supports"] = [_pin(0, 0), _pin(9, 0)]
    fx["thresholds"] = GuidePrintSupportThresholds(45, spacing, 0, 0, 3, 0, 30)
    return fx


def _pin(x, y, tip=5, base=0, radius=0.3):
    return SupportPinSpec(f"Pin-{x}", (x, y, tip), (x, y, base), radius)


def test_review_graph_raw_state_no_descriptor_or_key_callbacks(monkeypatch):
    result = _evaluate(_make_tilted_45_passing_fixture())
    assert guide_print_support_diagnostics(result)["review_graph"] == {"attached": False, "mutated": False}
    graph = ReviewGraph()
    graph.add(Artifact("guide", "mesh"))
    get_type_hints(type(graph))
    get_type_hints(type(graph.log))
    before = copy.deepcopy(vars(graph))
    counts = guide_print_support_diagnostics(result, review_graph=graph)["review_graph"]
    assert counts["n_artifacts"] == 1 and counts["n_log_entries"] == len(graph.log)
    assert vars(graph) == before
    log_cls = type(graph.log)
    calls = []

    def trap(*args):
        calls.append(True)
        return []

    class Key(str):
        __hash__ = str.__hash__
        __eq__ = trap

    def reject(g):
        with pytest.raises(GuidePrintSupportStepError):
            guide_print_support_diagnostics(result, review_graph=g)
        assert not calls

    for cls, key in [(ReviewGraph, "log"), (ReviewGraph, "a"), (ReviewGraph, "_events"),
                     (log_cls, "_owner"), (log_cls, "injected")]:
        with monkeypatch.context() as patch:
            patch.setattr(cls, key, property(trap), raising=False)
            reject(graph)
    with monkeypatch.context() as patch:
        patch.setattr(ReviewGraph, "log", property(lambda g: vars(g)["_log_entries"]))
        reject(graph)
    for key, value in [("_log_entries", []), ("_log_entries", ReviewGraph().log), ("_events", ())]:
        g = ReviewGraph()
        vars(g)[key] = value
        reject(g)
    g = ReviewGraph()
    g.a[Key("foo")] = object()
    reject(g)
    g = ReviewGraph()
    g.__dict__ = {Key(k): v for k, v in vars(g).items()}
    reject(g)
    legacy = ReviewGraph.__new__(ReviewGraph)
    vars(legacy).update(a={}, log=[])
    reject(legacy)
    with monkeypatch.context() as patch:
        patch.delattr(ReviewGraph, "log")
        reject(legacy)
        reject(graph)


@pytest.mark.parametrize("tip,base", [(3, 0), (5, 3), (5, -100)])
def test_disconnected_pin_does_not_anchor_ridge(tip, base):
    result = _evaluate(_make_tilted_45_passing_fixture(), support_pins=[_pin(2, 0, tip, base)])
    assert result.n_contacting_supports == 0
    assert result.n_unsupported_islands == 1
    assert not result.fits_build_envelope
    assert {"SUPPORT_CONTACT_INVALID", "UNSUPPORTED_PRINT_ISLAND"} <= set(result.failure_reasons)
    assert guide_print_support_diagnostics(result)["status"] == "FAIL"


def test_pin_endpoints_and_radii_in_envelope_and_only_contacting_tips_in_spacing():
    fx = _box_fixture()
    ref = _evaluate(fx)
    far = _evaluate(fx, support_pins=fx["supports"] + [_pin(300, 300)])
    assert not far.fits_build_envelope and "BUILD_ENVELOPE_EXCEEDED" in far.failure_reasons
    assert far.n_contacting_supports == len(fx["supports"])
    disconnected = _evaluate(fx, support_pins=fx["supports"] + [_pin(4, 1, tip=4)])
    assert disconnected.max_overhang_to_support_mm == ref.max_overhang_to_support_mm
    assert disconnected.status == "FAIL"
    narrow = replace(fx["orientation"], build_volume_xyz_mm=(10, 2, 12))
    assert not _evaluate(fx, orientation=narrow).fits_build_envelope
    assert _evaluate(fx, orientation=narrow, support_pins=[_pin(1, 1), _pin(9, 1)]).passed
    tall = _evaluate(fx, support_pins=fx["supports"] + [_pin(4, 1, tip=200)])
    assert tall.build_max_height_mm == pytest.approx(200.3)
    assert "BUILD_ENVELOPE_EXCEEDED" in tall.failure_reasons


def test_interior_voronoi_vertex_maximum():
    # The largest empty circle is centered at (4, 3) inside a bottom triangle.
    fx = _box_fixture(10, 6, 4.99)
    fx["supports"] = [SupportPinSpec(f"Pin-{i}", (x, y, 5), (x, y, 0), 0.25)
                      for i, (x, y) in enumerate([(0, 0), (0, 6), (8, 0), (8, 6)])]
    result = _evaluate(fx)
    assert result.max_overhang_to_support_mm == pytest.approx(5.0, abs=1e-12)
    assert result.failure_reasons == ("OVERHANG_SUPPORT_SPACING_EXCEEDED",)


def test_exact_voronoi_edge_maximum_no_se3_verdict_flips():
    fx = _box_fixture(9.6, 7.2, 4.8)
    fx["supports"] = [_pin(x, 3.6) for x in (0, 6.5, 9.6)]
    ref = _evaluate(fx)
    assert ref.failure_reasons == ("OVERHANG_SUPPORT_SPACING_EXCEEDED",)
    assert ref.max_overhang_to_support_mm == pytest.approx(math.hypot(3.25, 3.6), abs=1e-12)
    for seed in range(16):
        rot, translation = _se3_1000(seed)
        for t in (translation, 5 * translation):
            moved = dict(fx, v=fx["v"] @ rot.T + t, f=np.roll(fx["f"], seed % 3, axis=1))
            pins = [replace(p, tip_lps=_xf_pt(rot, t, p.tip_lps), base_lps=_xf_pt(rot, t, p.base_lps))
                    for p in reversed(fx["supports"])]
            orientation = BuildOrientationSpec(tuple(t), tuple(rot[:, 2]), (100, 80, 120))
            result = _evaluate(moved, support_pins=pins, orientation=orientation)
            assert result.failure_reasons == ref.failure_reasons
            assert result.max_overhang_to_support_mm == pytest.approx(4.85, abs=1e-11)


@pytest.mark.parametrize("z,margin", [(4.75, 0), (4.7500000005, 0), (4.5, 0.25)])
def test_keepout_strict_at_contact_and_penetration(z, margin):
    fx = _box_fixture()
    thresholds = GuidePrintSupportThresholds(45, 5, margin, margin, 3, 0, 30)
    result = _evaluate(fx, intaglio_face_indices=[0, 1], thresholds=thresholds,
                       sleeve_keepouts=[SleeveKeepoutSpec("s", (0, 0, 5), (0, 0, 9), 1, 0)],
                       support_pins=[_pin(x, 0, tip=z, radius=0.25) for x in (0, 9)])
    assert result.min_intaglio_support_clearance_mm == pytest.approx(4.75 - z, abs=1e-12)
    assert result.min_sleeve_bore_support_clearance_mm == pytest.approx(4.75 - z, abs=1e-12)
    reasons = guide_print_support_diagnostics(result)["failure_reasons"]
    assert {"SUPPORT_INTRUDES_INTAGLIO", "SUPPORT_INTRUDES_SLEEVE_BORE"} <= set(reasons)


def test_snapshot_single_pass_pin_and_sleeve_iterables():
    fx = _box_fixture()

    def pins():
        for p in fx["supports"]:
            yield p
            object.__setattr__(p, "tip_radius_mm", -2.0)

    def sleeves():
        sleeve = SleeveKeepoutSpec("s", (0, 0, 4), (0, 0, 9), 1, 0)
        yield sleeve
        object.__setattr__(sleeve, "entry_lps", (100.0, 100.0, 4.0))
        object.__setattr__(sleeve, "exit_lps", (100.0, 100.0, 9.0))

    result = _evaluate(fx, intaglio_face_indices=[0, 1], support_pins=pins(), sleeve_keepouts=sleeves())
    assert result.min_intaglio_support_clearance_mm == pytest.approx(-0.3)
    assert result.min_sleeve_bore_support_clearance_mm == pytest.approx(-1.3)
    assert result.status == "FAIL"


def test_upward_open_unvented_cup_and_drainage_control():
    fx = _box_fixture(10, 10, 8)
    rings = [(0, 10, 5), (0, 10, 10), (2, 8, 10), (2, 8, 6)]
    fx["v"] = np.array([(x, y, z) for lo, hi, z in rings
                        for x, y in [(lo, lo), (hi, lo), (hi, hi), (lo, hi)]], dtype=float)
    faces = [(0, 3, 2), (0, 2, 1)]
    for start in (0, 4, 8):
        for i in range(4):
            a, b = start + i, start + (i + 1) % 4
            faces.extend([(a, b, b + 4), (a, b + 4, a + 4)])
    fx["f"] = np.array(faces + [(12, 13, 14), (12, 14, 15)])
    fx["supports"] = [_pin(5, 5)]
    fx["intaglio"] = [len(faces), len(faces) + 1]
    fx["thresholds"] = replace(fx["thresholds"], min_intaglio_support_clearance_mm=0.5)
    result = _evaluate(fx)
    assert result.suction_cup_detected is True
    assert result.failure_reasons == ("SUCTION_CUP_CAVITY_DETECTED",)
    assert guide_print_support_diagnostics(result)["status"] == "FAIL"
    # Lower one side of the rim to the floor, opening a path to the outer edge.
    fx["v"][[4, 5, 8, 9], 2] = 6
    # Avoid a degenerate inner wall by moving the outlet edge away from the floor.
    fx["v"][[8, 9], :2] = [(1, 1), (9, 1)]
    drained = _evaluate(fx)
    assert drained.suction_cup_detected is False and drained.passed


def test_consistency_and_provenance_survive_disabled_validate(monkeypatch):
    q = _evaluate(_make_tilted_45_passing_fixture())
    impossible = dict(n_support_pins=0, n_contacting_supports=0, build_min_height_mm=q.guide_min_height_mm,
                      min_intaglio_support_clearance_mm=None, min_sleeve_bore_support_clearance_mm=None,
                      max_support_strut_angle_deg=None)
    for changes in (impossible, {"case_id": "Other"}, {"n_support_pins": 3, "n_contacting_supports": 3},
                    {"thresholds": replace(q.thresholds, min_build_plate_standoff_mm=2)}):
        with pytest.raises(GuidePrintSupportQCError):
            replace(q, **changes)
        forged = copy.copy(q)
        vars(forged).update(changes)
        with monkeypatch.context() as patch:
            patch.setattr(GuidePrintSupportQC, "validate", lambda self: None)
            with pytest.raises(GuidePrintSupportStepError):
                guide_print_support_diagnostics(forged)
            assert guide_print_support_diagnostics(q)["passed"]


@pytest.mark.parametrize("key", ["v", "f", "intaglio"])
def test_reject_masked_mesh_before_conversion(key):
    fx = _make_tilted_45_passing_fixture()
    fx[key] = np.ma.array(fx[key], mask=True)
    with pytest.raises(GuidePrintSupportQCError, match="MASKED_ARRAY_FORBIDDEN"):
        _evaluate(fx)


def test_local_glued_f06_guards_all_identifiers():
    fx = _make_tilted_45_passing_fixture()
    pin = replace(fx["supports"][0], support_id="Chốt dưới")
    sleeve = replace(fx["sleeves"][0], sleeve_id="Ống trên")
    q = _evaluate(fx, case_id="Hàm dưới: răng 46", support_pins=[pin], sleeve_keepouts=[sleeve])
    assert guide_print_support_diagnostics(q, case_tag="Hàm trên")["passed"]
    labels = ["sitehu", "sitehu850", "sitehu_850", "R46sitehu850", "x.a.m_850", "R46Xam850", "0x0010|0x0020"]
    for label in labels + [f"d{i}bone" for i in range(1, 6)]:
        for check in (lambda: _evaluate(fx, case_id=label), lambda: replace(pin, support_id=label),
                      lambda: replace(sleeve, sleeve_id=label), lambda: guide_print_support_diagnostics(q, case_tag=label)):
            with pytest.raises((GuidePrintSupportQCError, GuidePrintSupportStepError)) as exc:
                check()
            assert label not in str(exc.value)


def test_governance_strings_and_validator_errors_zero_echo(monkeypatch):
    token = "x.a.m_850"
    calls = []

    class Hostile(str):
        def __ne__(self, other):
            calls.append(True)
            raise ValueError(str(self))

        __eq__ = __ne__

    q = _evaluate(_make_tilted_45_passing_fixture())
    for field_name in ("evidence_tier", "review_mode", "status"):
        bad = copy.copy(q)
        object.__setattr__(bad, field_name, Hostile(token))
        with pytest.raises(GuidePrintSupportQCError) as error:
            bad.validate()
        assert token not in str(error.value)
        with pytest.raises(GuidePrintSupportStepError) as error:
            guide_print_support_diagnostics(bad)
        assert token not in str(error.value) and not calls

    def leaking_validator(self):
        raise ValueError(token)

    monkeypatch.setattr(GuidePrintSupportQC, "validate", leaking_validator)
    with pytest.raises(GuidePrintSupportStepError) as error:
        guide_print_support_diagnostics(q)
    assert token not in str(error.value)


def test_free_yaw_plate_fit_uses_normalized_width_crossing():
    fx = _box_fixture(10, 1)
    fx["supports"] = [_pin(x, 0.5, radius=0.25) for x in (1, 5, 9)]
    fx["orientation"] = replace(fx["orientation"], build_volume_xyz_mm=(8, 8, 20))
    result = _evaluate(fx)
    assert result.guide_horizontal_extents_mm == pytest.approx((11 / math.sqrt(2),) * 2, abs=1e-11)
    assert result.fits_build_envelope and guide_print_support_diagnostics(result)["passed"]
    smaller = replace(fx["orientation"], build_volume_xyz_mm=(7.77, 7.77, 20))
    assert _evaluate(fx, orientation=smaller).failure_reasons == ("BUILD_ENVELOPE_EXCEEDED",)


def test_r3_review_graph_pinned_layouts_and_deepcopy(monkeypatch):
    result = _evaluate(_make_tilted_45_passing_fixture())
    graph = ReviewGraph()
    graph.add(Artifact("guide", "mesh"))
    graph.add(Artifact("support_qc", "qc", depends_on=["guide"]))
    # Double deepcopy on populated graph must never trip pinned class layouts.
    copy1 = copy.deepcopy(graph)
    copy2 = copy.deepcopy(copy1)
    for g in (graph, copy1, copy2):
        before = copy.deepcopy(vars(g))
        rg = guide_print_support_diagnostics(result, review_graph=g)["review_graph"]
        assert rg == {"attached": True, "mutated": False, "n_artifacts": 2, "n_log_entries": len(g.log)}
        assert vars(g) == before

    log_cls = type(graph.log)
    calls = []

    class CallableNoDesc:
        def __call__(self, *args, **kwargs):
            calls.append(True)
            return None

    for cls, attr in ((log_cls, "__delitem__"), (ReviewGraph, "add"), (ReviewGraph, "__deepcopy__")):
        with monkeypatch.context() as patch:
            patch.delattr(cls, attr)
            with pytest.raises(GuidePrintSupportStepError):
                guide_print_support_diagnostics(result, review_graph=graph)

    overrides = (
        (log_cls, "__delitem__", None),
        (ReviewGraph, "add", CallableNoDesc()),
        (log_cls, "__len__", CallableNoDesc()),
        (log_cls, "__iter__", CallableNoDesc()),
        (ReviewGraph, "__getattribute__", CallableNoDesc()),
        (Artifact, "injected_non_desc", CallableNoDesc()),
    )
    for cls, attr, val in overrides:
        with monkeypatch.context() as patch:
            patch.setattr(cls, attr, val, raising=False)
            with pytest.raises(GuidePrintSupportStepError):
                guide_print_support_diagnostics(result, review_graph=graph)
    assert not calls


def test_r3_review_graph_strict_entries_and_auxiliary_fields():
    result = _evaluate(_make_tilted_45_passing_fixture())
    calls = []

    class EvilKey(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            calls.append(True)
            return str.__eq__(self, other)

    def _populated():
        g = ReviewGraph()
        g.add(Artifact("guide", "mesh"))
        return g

    def _assert_rejected(g):
        with pytest.raises(GuidePrintSupportStepError):
            guide_print_support_diagnostics(result, review_graph=g)

    # Non-dict log entry, mismatched _events length, and matched non-dict entries.
    g = _populated()
    list.append(g._log_entries, "NOT_A_DICT")
    _assert_rejected(g)

    g = _populated()
    g._events.append(object())
    _assert_rejected(g)

    g = _populated()
    list.append(g._log_entries, "NOT_A_DICT")
    g._events.append("NOT_A_DICT")
    _assert_rejected(g)

    g = _populated()
    list.append(g._log_entries, {EvilKey("k"): 1})
    g._events.append({"k": 1})
    _assert_rejected(g)

    # Malformed _graph_nonce (empty, non-hex, uppercase hex).
    for bad_nonce in ("", "sitehu850", "A" * 32):
        g = _populated()
        g._graph_nonce = bad_nonce
        _assert_rejected(g)

    # Auxiliary container tampering: _version_bump_ns, _artifact_specs, _chain_bindings, _retired_decision_seals.
    for mutator in (
        lambda g: g._version_bump_ns.__setitem__(EvilKey("guide"), 1),
        lambda g: g._version_bump_ns.__setitem__("guide", -1),
        lambda g: g._version_bump_ns.__setitem__("guide", True),
        lambda g: g._artifact_specs.__setitem__(EvilKey("extra"), ("mesh", ())),
        lambda g: g._artifact_specs.__setitem__("guide", ("wrong", ())),
        lambda g: g._chain_bindings.__setitem__(EvilKey("bad"), {}),
        lambda g: g._chain_bindings.__setitem__((("guide", 1),), {EvilKey("k"): "v"}),
        lambda g: g._chain_bindings.__setitem__((("guide", 0),), {"k": "v"}),
        lambda g: g._retired_decision_seals.add(123),
        lambda g: g._retired_decision_seals.add(EvilKey("seal")),
        lambda g: vars(g._log_entries).__setitem__("extra", 1),
    ):
        g = _populated()
        mutator(g)
        _assert_rejected(g)

    # Key != Artifact.id (both alone and with matching _artifact_specs key).
    g = _populated()
    g.a["k1"] = Artifact("k2", "guide")
    _assert_rejected(g)
    g._artifact_specs["k1"] = ("guide", ())
    _assert_rejected(g)

    assert not calls


def test_r3_dicom_tags_glued_hu_and_clean_vietnamese_controls():
    fx = _make_tilted_45_passing_fixture()
    pin = fx["supports"][0]
    sleeve = fx["sleeves"][0]
    q = _evaluate(fx)

    blocked = [
        # DICOM group tags across all required groups
        "(0002,0010)", "0008_0020", "0010_0020", "0x0010|0x0020", "0012-0020",
        "0016_0010", "0018_0050", "0020_000D", "0028-0100", "0032_1060",
        "0038_0010", "0040:0244", "0042_0011", "3006_0020",
        # Glued English/anatomical HU/GV/bone compounds
        "localhu", "Localhu_850", "LOCALHU_850", "sitehu", "sitehu850", "sitehu_850",
        "jawhu_850", "Jawhu_850", "bonehu", "meanhu", "cbcthu", "localgv_850",
        "d1bone", "d2bone", "d3bone", "d4bone", "d5bone",
    ]
    for token in blocked:
        for check in (
            lambda t=token: _evaluate(fx, case_id=t),
            lambda t=token: replace(pin, support_id=t),
            lambda t=token: replace(sleeve, sleeve_id=t),
            lambda t=token: guide_print_support_diagnostics(q, case_tag=t),
        ):
            with pytest.raises((GuidePrintSupportQCError, GuidePrintSupportStepError)) as exc:
                check()
            assert token not in str(exc.value)

    clean_controls = [
        "khu_1", "thu_2", "phu_1", "nhu_1", "chu_1",
        "khu_vuc_46", "thu_nghiem_1", "phu_hinh_46", "nhu_cau_1",
        "ARCH-U1", "exam_123",
    ]
    for ctrl in clean_controls:
        qc_ok = _evaluate(
            fx,
            case_id=ctrl,
            support_pins=[replace(pin, support_id=ctrl)],
            sleeve_keepouts=[replace(sleeve, sleeve_id=ctrl)],
        )
        diag = guide_print_support_diagnostics(qc_ok, case_tag=ctrl)
        assert diag["passed"] is True
        assert diag["case_id"] == ctrl and diag["case_tag"] == ctrl
        assert diag["phi_free"] is True
    # Local glued-HU regex also preserves capitalized Vietnamese "Khu_1"
    # (canonical shared ivn.phi_f06_guard.py:592 independently blocks [A-Z]hu_1).
    from ivn.guide_print_support_qc import _GLUED_HU_PATTERN
    assert _GLUED_HU_PATTERN.search("Khu_1") is None
    assert _GLUED_HU_PATTERN.search("Khu_1".casefold()) is None


def _make_recessed_block(z_bot=5.0, z_floor=6.0, z_top=10.0, floor_lo=2.0, floor_hi=8.0, rim_lo=2.5, rim_hi=7.5):
    rings = [
        (0.0, 10.0, z_bot),
        (0.0, 10.0, z_top),
        (rim_lo, rim_hi, z_top),
        (floor_lo, floor_hi, z_floor),
    ]
    verts = np.array(
        [(x, y, z) for lo, hi, z in rings for x, y in ((lo, lo), (hi, lo), (hi, hi), (lo, hi))],
        dtype=float,
    )
    faces = [(0, 3, 2), (0, 2, 1)]
    for start in (0, 4, 8):
        for i in range(4):
            a, b = start + i, start + (i + 1) % 4
            faces.extend([(a, b, b + 4), (a, b + 4, a + 4)])
    faces.extend([(12, 13, 14), (12, 14, 15)])
    return verts, np.array(faces, dtype=np.int64)


def test_r3_undercut_bottleneck_suction_cup_and_solid_se3_controls():
    # 1. Raised inward-tapered bottleneck cup: floor [2,8]^2 @ z=6 -> rim [2.5,7.5]^2 @ z=10
    fx = _box_fixture(10, 10, 8)
    fx["v"], fx["f"] = _make_recessed_block(5.0, 6.0, 10.0, 2.0, 8.0, 2.5, 7.5)
    fx["supports"] = [_pin(5, 5)]
    fx["intaglio"] = [len(fx["f"]) - 2, len(fx["f"]) - 1]
    fx["thresholds"] = replace(fx["thresholds"], min_intaglio_support_clearance_mm=0.5)
    res = _evaluate(fx)
    assert res.mesh_topology_valid is True
    assert res.suction_cup_detected is True
    assert res.n_print_islands == 1 and res.n_unsupported_islands == 0
    assert res.failure_reasons == ("SUCTION_CUP_CAVITY_DETECTED",)
    assert guide_print_support_diagnostics(res)["status"] == "FAIL"

    # SE(3) invariance at 1000 mm on the bottleneck cup
    for seed in range(4):
        rot, trans = _se3_1000(seed)
        moved = dict(fx, v=fx["v"] @ rot.T + trans, f=np.roll(fx["f"], seed % 3, axis=1))
        pins = [replace(p, tip_lps=_xf_pt(rot, trans, p.tip_lps), base_lps=_xf_pt(rot, trans, p.base_lps))
                for p in fx["supports"]]
        ori = BuildOrientationSpec(tuple(trans), tuple(rot[:, 2]), (100, 80, 120))
        res_se3 = _evaluate(moved, support_pins=pins, orientation=ori)
        assert res_se3.suction_cup_detected is True
        assert res_se3.failure_reasons == ("SUCTION_CUP_CAVITY_DETECTED",)

    # 2. Plate-seated bottleneck cup: z_bot=0, z_floor=0.5, z_top=5
    fx_plate = dict(fx)
    fx_plate["v"], fx_plate["f"] = _make_recessed_block(0.0, 0.5, 5.0, 2.0, 8.0, 2.5, 7.5)
    fx_plate["supports"] = []
    fx_plate["thresholds"] = replace(fx["thresholds"], min_build_plate_standoff_mm=0.0)
    res_plate = _evaluate(fx_plate)
    assert res_plate.mesh_topology_valid is True
    assert res_plate.suction_cup_detected is True
    assert "SUCTION_CUP_CAVITY_DETECTED" in res_plate.failure_reasons

    # 3. Drained/vented bottleneck cup -> suction_cup_detected=False
    v_drain = fx["v"].copy()
    v_drain[[4, 5, 8, 9], 2] = 6.0
    v_drain[[8, 9], :2] = [(1.0, 1.0), (9.0, 1.0)]
    res_drain = _evaluate(dict(fx, v=v_drain))
    assert res_drain.mesh_topology_valid is True
    assert res_drain.suction_cup_detected is False

    # 4. Solid inward-tapered frustum (flat bottom + upward-facing sloped outer walls) -> NOT a cup
    rings_frustum = [(0.0, 10.0, 5.0), (2.0, 8.0, 10.0)]
    v_frustum = np.array(
        [(x, y, z) for lo, hi, z in rings_frustum for x, y in ((lo, lo), (hi, lo), (hi, hi), (lo, hi))],
        dtype=float,
    )
    f_frustum = [(0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7)]
    for i in range(4):
        a, b = i, (i + 1) % 4
        f_frustum.extend([(a, b, b + 4), (a, b + 4, a + 4)])
    fx_frustum = dict(fx, v=v_frustum, f=np.array(f_frustum, dtype=np.int64), intaglio=[2, 3])
    res_frustum = _evaluate(fx_frustum)
    assert res_frustum.mesh_topology_valid is True
    assert res_frustum.suction_cup_detected is False
    assert res_frustum.passed is True
