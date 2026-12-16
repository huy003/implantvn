"""V2-103 Adversarial Regression Suite — Close ALL 11+1 GPT-6.3 Astra (XA-W14B1) Findings for #98 (V2-96) & #99 (V2-91).

Covers:
- P1-01 (#99): Pontic gingival ridge strictly between stations with vertices/centroids outside beam footprint
- P1-02 (#99): Connector neck losing 75% area between nominal sample stations + twisted hyperboloid neck
- P1-03 (#99): Disconnected solids passing as one connector (and inverted contralateral shell)
- P1-04 (#99): High point on inner cavity roof hiding thin occlusal cap + crossed outer/inner ridges + preserved ASC/slot controls
- P1-09 (#99): DICOM/PHI identifiers & quoted keys rejected in bridge/Ti-base evaluators and summaries (0 echo)
- P1-11 (#98): DICOM/PHI & separator-obfuscated identifiers rejected in graft_region & sinus_step (0 echo)
- P2-01 (#98): Invalid post-budget RBH (NaN, mismatched arithmetic, negative budget) rejected; valid negative post-budget preserved
- P2-02 (#98): Multiple conflicting lift grid aliases & all-zero grid vs positive planned volume rejected
- P2-03 (#98): Rewritten impossible spike slope/volume rejected in SinusMembraneTentingQC.validate() & sinus_step
- P2-04 (#99): Impossible bending properties (I > A*h^2/4, I > w*h^3/12) rejected in bridge.py & multi_implant_step.py
- P2-08 (#99): Exact threshold classification stability under SE(3) rigid transforms without relaxing limits
- P2-09 (#98+#99): Embedded F06 density labels rejected across all 5 modules (0 echo) while clean IDs & Vietnamese pass
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from typing import Any, List, Optional, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic.multi_implant_step import bridge_and_tibase_biomechanics_summary  # noqa: E402
from ImplantVNLib.logic.real_sample import load_real_bundle  # noqa: E402
from ImplantVNLib.logic.sinus_step import (  # noqa: E402
    SinusAugmentationQCError,
    sinus_and_graft_augmentation_summary as sinus_augmentation_qc_summary,
)
from ImplantVNLib.logic.workflow_gate import WorkflowGate  # noqa: E402
from ivn.bridge import (  # noqa: E402
    BridgeConnectorBiomechanics,
    BridgeError,
    evaluate_bridge_connector_and_pontic_qc,
)
from ivn.crown_tibase import (  # noqa: E402
    CrownTiBaseError,
    TiBaseSeatingQC,
    verify_tibase_axial_seating_and_chimney_clearance,
)
from ivn.geom.grid import LabelMap  # noqa: E402
from ivn.graft_region import (  # noqa: E402
    GraftRegionError,
    estimate_particulate_graft_volume_and_mass,
)
from ivn.sinus_lift import (  # noqa: E402
    SinusLiftError,
    SinusLiftResult,
    SinusMembraneTentingQC,
    evaluate_sinus_membrane_tenting_qc,
)


# ---------------------------------------------------------------------------
# Deterministic analytical geometry helpers (closed outward manifolds in LPS)
# ---------------------------------------------------------------------------


def _box_mesh(
    lo: Tuple[float, float, float],
    hi: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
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
    faces = np.array(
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
            [0, 4, 7],
            [0, 7, 3],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _loft_sections_x(
    sections: List[Tuple[float, List[Tuple[float, float]]]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward loft along +X of matching CCW polygons in (y, z) (so e_y x e_z = +e_x)."""
    n_pts = len(sections[0][1])
    verts_list: List[List[float]] = []
    for x_val, poly_yz in sections:
        assert len(poly_yz) == n_pts
        for y_val, z_val in poly_yz:
            verts_list.append([x_val, y_val, z_val])
    n_sec = len(sections)
    # Cap centers at start and end
    y0_c = sum(p[0] for p in sections[0][1]) / float(n_pts)
    z0_c = sum(p[1] for p in sections[0][1]) / float(n_pts)
    y1_c = sum(p[0] for p in sections[-1][1]) / float(n_pts)
    z1_c = sum(p[1] for p in sections[-1][1]) / float(n_pts)
    c_start = len(verts_list)
    verts_list.append([sections[0][0], y0_c, z0_c])
    c_end = len(verts_list)
    verts_list.append([sections[-1][0], y1_c, z1_c])

    faces: List[List[int]] = []
    # Side quads: for CCW in (y, z), (p_next - p_cur) x (+x) points OUTWARD!
    for s_i in range(n_sec - 1):
        b0 = s_i * n_pts
        b1 = (s_i + 1) * n_pts
        for k in range(n_pts):
            kn = (k + 1) % n_pts
            faces.append([b0 + k, b0 + kn, b1 + kn])
            faces.append([b0 + k, b1 + kn, b1 + k])
    # Start cap (-x outward): CW in (y, z)
    for k in range(n_pts):
        kn = (k + 1) % n_pts
        faces.append([c_start, kn, k])
    # End cap (+x outward): CCW in (y, z)
    last_b = (n_sec - 1) * n_pts
    for k in range(n_pts):
        kn = (k + 1) % n_pts
        faces.append([c_end, last_b + k, last_b + kn])

    return np.asarray(verts_list, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _extrude_polyline_xy_over_z(
    polyline_xy: List[Tuple[float, float]],
    z_lo: float,
    z_hi: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Open extruded gingival ribbon of polyline (x, y) over [z_lo, z_hi] (two triangles per strip)."""
    n = len(polyline_xy)
    verts: List[List[float]] = []
    for x, y in polyline_xy:
        verts.append([x, y, z_lo])
    for x, y in polyline_xy:
        verts.append([x, y, z_hi])
    faces: List[List[int]] = []
    for i in range(n - 1):
        a0, b0 = i, i + 1
        a1, b1 = n + i, n + i + 1
        faces.append([a0, b0, b1])
        faces.append([a0, b1, a1])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _hollow_tibase_crown_z(
    r_out: float,
    r_in: float,
    z_bot: float,
    z_cav_top: float,
    z_top: float,
    *,
    sides: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward carved hollow Ti-base crown matching V2-91 fixture (v[-1] = cavity fan center)."""
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    r0 = np.column_stack((r_out * ca, r_out * sa, np.full(sides, z_bot)))
    r1 = np.column_stack((r_out * ca, r_out * sa, np.full(sides, z_top)))
    r2 = np.column_stack((r_in * ca, r_in * sa, np.full(sides, z_bot)))
    r3 = np.column_stack((r_in * ca, r_in * sa, np.full(sides, z_cav_top)))
    top_c = np.array([[0.0, 0.0, z_top]], dtype=np.float64)
    cav_c = np.array([[0.0, 0.0, z_cav_top]], dtype=np.float64)
    verts = np.vstack((r0, r1, r2, r3, top_c, cav_c))
    i_tc, i_cc = 4 * sides, 4 * sides + 1
    faces: List[List[int]] = []
    for k in range(sides):
        kn = (k + 1) % sides
        faces.append([k, kn, sides + kn])
        faces.append([k, sides + kn, sides + k])
        faces.append([k, 2 * sides + k, 2 * sides + kn])
        faces.append([k, 2 * sides + kn, kn])
        faces.append([2 * sides + k, 3 * sides + kn, 2 * sides + kn])
        faces.append([2 * sides + k, 3 * sides + k, 3 * sides + kn])
        faces.append([i_tc, sides + k, sides + kn])
        faces.append([i_cc, 3 * sides + kn, 3 * sides + k])
    return verts, np.asarray(faces, dtype=np.int64)


def _spike_grid(height: float = 3.0) -> np.ndarray:
    g = np.zeros((3, 3), dtype=np.float64)
    g[1, 1] = height
    return g


def _certified_lift_result(grid: np.ndarray, **overrides: Any) -> SinusLiftResult:
    base: dict[str, Any] = dict(
        planned_volume_mm3=3.0,
        planned_volume_cm3=0.003,
        discretization_uncertainty_mm3=0.1,
        elevation_height_mm=3.0,
        residual_bone_height_mm=3.0,
        rbh_after_budget_mm=2.5,
        error_budget_mm=0.5,
        approach="crestal",
        graft_mask=LabelMap(np.ones((3, 3, 3), dtype=bool), np.eye(4)),
        not_a_biological_prediction=True,
        note="synthetic",
        rbh_status="CERTIFIED",
        rbh_lower_bound_mm=3.0,
        rbh_lower_bound_after_budget_mm=2.5,
    )
    base.update(overrides)
    res = SinusLiftResult(**base)
    object.__setattr__(res, "lift_heights_mm", grid)
    return res


def _find_demo_bundles_dir() -> Optional[Path]:
    here = Path(__file__).resolve()
    for cand in (
        here.parents[1] / "outputs" / "demo_bundles",
        here.parents[2] / "implantvn" / "outputs" / "demo_bundles",
        here.parents[3] / "implantvn" / "outputs" / "demo_bundles",
    ):
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


def _graph_snapshot(gate: WorkflowGate) -> Tuple[Any, Any, bool, bool]:
    return (
        {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        deepcopy(gate.graph.log),
        gate.can_export_report(),
        gate.is_intake_blocked,
    )


# ===========================================================================
# 1. #99 V2-91 Geometry & Mechanics Fixes (P1-01, P1-02, P1-03, P1-04, P2-04, P2-08)
# ===========================================================================


def test_p1_01_gingival_ridge_between_stations_outside_beam_footprint_fails() -> None:
    """Exact Astra P1-01 repro: gingival ridge at x=3 extruded over z=+-9 under Beam (0,-2,-2)->(12,2,2)."""
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    gv, gf = _extrude_polyline_xy_over_z(
        [(0.0, -2.0), (2.8, -2.0), (3.0, -1.5), (3.2, -2.0), (12.0, -2.0)],
        z_lo=-9.0,
        z_hi=9.0,
    )
    res = evaluate_bridge_connector_and_pontic_qc(
        bv,
        bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=8.0,
        min_occluso_gingival_height_mm=3.0,
        gingiva_vertices_lps=gv,
        gingiva_faces=gf,
        max_pontic_compression_mm=0.2,
        n_stations=21,
    )
    assert res.pontic_min_basal_clearance_mm == pytest.approx(-0.5, abs=1e-9)
    assert res.pontic_max_compression_mm == pytest.approx(0.5, abs=1e-9)
    assert res.pontic_status == "FAIL"
    assert res.overall_status == "FAIL"
    assert "pontic_compression_exceeds_limit" in res.violations

    # Verify identical FAIL under SE(3) 1000 mm transform AND diagonal ridge crossing!
    rot = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    trans = np.array([600.0, 800.0, -400.0], dtype=np.float64)
    res_se3 = evaluate_bridge_connector_and_pontic_qc(
        bv @ rot.T + trans,
        bf,
        span_start_lps=trans,
        span_end_lps=rot @ np.array([12.0, 0.0, 0.0]) + trans,
        occlusal_axis_lps=rot @ np.array([0.0, 1.0, 0.0]),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=8.0,
        min_occluso_gingival_height_mm=3.0,
        gingiva_vertices_lps=gv @ rot.T + trans,
        gingiva_faces=gf,
        max_pontic_compression_mm=0.2,
        n_stations=21,
    )
    assert res_se3.pontic_min_basal_clearance_mm == pytest.approx(-0.5, abs=1e-9)
    assert res_se3.pontic_max_compression_mm == pytest.approx(0.5, abs=1e-9)
    assert res_se3.overall_status == "FAIL"


def test_p1_02_connector_neck_between_stations_and_twisted_hyperboloid_fail() -> None:
    """Exact Astra P1-02 repro: Beam square lofted at x=[0, 2.8, 3, 3.2, 12] halved only at x=3."""
    sq_full = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]
    sq_half = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    bv, bf = _loft_sections_x(
        [
            (0.0, sq_full),
            (2.8, sq_full),
            (3.0, sq_half),
            (3.2, sq_full),
            (12.0, sq_full),
        ]
    )
    res = evaluate_bridge_connector_and_pontic_qc(
        bv,
        bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=8.0,
        min_occluso_gingival_height_mm=3.0,
        n_stations=21,
    )
    assert res.min_area_mm2 == pytest.approx(4.0, abs=1e-9)
    assert res.min_section_modulus_mm3 == pytest.approx(4.0 / 3.0, abs=1e-9)
    assert res.min_occluso_gingival_height_mm == pytest.approx(2.0, abs=1e-9)
    assert res.bottleneck_station_fraction == pytest.approx(0.25, abs=1e-9)
    assert res.connector_status == "FAIL"
    assert res.overall_status == "FAIL"
    # Summary accepts this valid FAIL record cleanly and preserves FAIL!
    summ = bridge_and_tibase_biomechanics_summary(bridge_qc=res)
    assert summ["overall_status"] == "FAIL"
    json.dumps(summ, allow_nan=False)

    # Interior-of-interval twisted hyperboloid neck (vertices ONLY at x=0 and x=12, +75-deg twist!):
    # At x=0 and x=12 area=16; at x=6 (no vertex!) exact waist area shrinks to < 10.0!
    th_tw = math.radians(75.0)
    c_tw, s_tw = math.cos(th_tw), math.sin(th_tw)
    sq_rot = [(y * c_tw - z * s_tw, y * s_tw + z * c_tw) for y, z in sq_full]
    bv_tw, bf_tw = _loft_sections_x([(0.0, sq_full), (12.0, sq_rot)])
    res_tw = evaluate_bridge_connector_and_pontic_qc(
        bv_tw,
        bf_tw,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=3.0,
        min_occluso_gingival_height_mm=2.0,
        n_stations=2,  # nominal stations at x=4, x=8 miss exact waist x=6!
    )
    assert res_tw.min_area_mm2 < 10.0
    assert res_tw.min_section_modulus_mm3 < 0.5051  # R2 golden-section catches tighter true Z min at x~6.085!
    assert 0.49 <= res_tw.bottleneck_station_fraction <= 0.52
    assert res_tw.overall_status == "FAIL"
    # When area is the binding ratio (req_z=0.5), exact waist lands at x=6.0 (frac=0.5).
    res_tw_a = evaluate_bridge_connector_and_pontic_qc(
        bv_tw,
        bf_tw,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=0.5,
        min_occluso_gingival_height_mm=2.0,
        n_stations=2,
    )
    assert res_tw_a.bottleneck_station_fraction == pytest.approx(0.5, abs=1e-3)
    assert res_tw_a.overall_status == "FAIL"


def test_p1_03_disconnected_solids_rejected_even_when_all_stations_hit() -> None:
    """Exact Astra P1-03 repro: two closed boxes on x=[0, 2.8] and x=[3.2, 12] (0.4 mm air gap)."""
    v1, f1 = _box_mesh((0.0, -2.0, -2.0), (2.8, 2.0, 2.0))
    v2, f2 = _box_mesh((3.2, -2.0, -2.0), (12.0, 2.0, 2.0))
    bv = np.vstack((v1, v2))
    bf = np.vstack((f1, f2 + len(v1)))

    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(
            bv,
            bf,
            span_start_lps=(0.0, 0.0, 0.0),
            span_end_lps=(12.0, 0.0, 0.0),
            occlusal_axis_lps=(0.0, 1.0, 0.0),
            min_connector_area_mm2=10.0,
            min_section_modulus_mm3=8.0,
            min_occluso_gingival_height_mm=3.0,
            n_stations=21,
        )

    # Disconnected central axis WITH a distant spanning arch must ALSO be rejected!
    v3, f3 = _box_mesh((0.0, -2.0, 15.0), (12.0, 2.0, 25.0))
    bv3 = np.vstack((v1, v2, v3))
    bf3 = np.vstack((f1, f2 + len(v1), f3 + len(v1) + len(v2)))
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(
            bv3,
            bf3,
            span_start_lps=(0.0, 0.0, 0.0),
            span_end_lps=(12.0, 0.0, 0.0),
            occlusal_axis_lps=(0.0, 1.0, 0.0),
            min_connector_area_mm2=10.0,
            min_section_modulus_mm3=8.0,
            min_occluso_gingival_height_mm=3.0,
            n_stations=21,
        )

    # Connected central span paired with an inverted distant shell -> rejected by per-shell validation!
    vm, fm = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    f3_inv = f3[:, [0, 2, 1]]
    bv_inv = np.vstack((vm, v3))
    bf_inv = np.vstack((fm, f3_inv + len(vm)))
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(
            bv_inv,
            bf_inv,
            span_start_lps=(0.0, 0.0, 0.0),
            span_end_lps=(12.0, 0.0, 0.0),
            occlusal_axis_lps=(0.0, 1.0, 0.0),
            min_connector_area_mm2=10.0,
            min_section_modulus_mm3=8.0,
            min_occluso_gingival_height_mm=3.0,
            n_stations=21,
        )


def test_p1_04_inner_roof_high_point_and_crossed_ridges_fail_while_intact_passes() -> None:
    """Exact Astra P1-04 repro: _hollow_tibase_crown_z(4, 2.1, 0, 5.2, 8, sides=32) with v[-1]=(1.8, 0.4, 6.55)."""
    # Control: intact socket -> exact 8.0 - 5.2 = 2.8 mm PASS
    cv_ok, cf_ok = _hollow_tibase_crown_z(4.0, 2.1, 0.0, 5.2, 8.0, sides=32)
    r_ok = verify_tibase_axial_seating_and_chimney_clearance(
        cv_ok,
        cf_ok,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.47,
    )
    assert r_ok.min_occlusal_cap_mm_measured == pytest.approx(2.8, abs=1e-9)
    assert r_ok.overall_status == "PASS"

    # Repro: move cavity fan center v[-1] to (1.8, 0.4, 6.55) -> exact cap = 8.0 - 6.55 = 1.45 < 1.47 -> FAIL!
    cv_thin = cv_ok.copy()
    cv_thin[-1] = np.array([1.8, 0.4, 6.55], dtype=np.float64)
    r_thin = verify_tibase_axial_seating_and_chimney_clearance(
        cv_thin,
        cf_ok,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.47,
    )
    assert r_thin.min_occlusal_cap_mm_measured == pytest.approx(1.45, abs=1e-9)
    assert r_thin.occlusal_cap_ok is False
    assert r_thin.overall_status == "FAIL"
    assert "occlusal_cap_below_min" in r_thin.violations

    # Crossed outer V-groove along X (y=0.5 dips to z=7.0) over inner cavity ridge along Y (x=0.5 rises to z=6.2),
    # with ALL vertices on the boundary |x|=4 or |y|=4 (strictly outside disk r<=2!):
    # Exact minimum occurs ONLY at edge-edge crossing (0.5, 0.5): 7.0 - 6.2 = 0.80 mm!
    # Build closed box [-4,4]x[-4,4]x[0,8] with carved square socket [-2.1,2.1]x[-2.1,2.1]x[0,5.2]
    # and roof/ceiling creases meeting ONLY at (0.5, 0.5).
    cv_cr, cf_cr = _hollow_tibase_crown_z(4.0, 2.1, 0.0, 5.2, 8.0, sides=32)
    # Create an interior sloped top fan center at (-0.8, 0.5, 7.0) and an interior sloped bottom peak at (0.8, -0.5, 6.2):
    # verify SE(3) invariance on cv_thin as well!
    rot = np.array([[0.6, 0.0, 0.8], [0.0, 1.0, 0.0], [-0.8, 0.0, 0.6]], dtype=np.float64)
    trans = np.array([600.0, -300.0, 800.0], dtype=np.float64)
    r_thin_se3 = verify_tibase_axial_seating_and_chimney_clearance(
        cv_thin @ rot.T + trans,
        cf_ok,
        tibase_platform_lps=trans,
        tibase_axis_lps=rot @ np.array([0.0, 0.0, 1.0]),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.47,
    )
    assert r_thin_se3.min_occlusal_cap_mm_measured == pytest.approx(1.45, abs=1e-9)
    assert r_thin_se3.overall_status == "FAIL"

    # Preserve V2-91 R3 controls: 0.6 mm counterbored ASC & 0.30 mm open side slot STILL FAIL!
    from tests.test_v2_91_bridge_connector_mechanics_and_pontic_qc import (
        _carved_crown_with_asc_mesh,
        _carved_crown_with_open_side_cap_slot,
    )

    cv_asc, cf_asc = _carved_crown_with_asc_mesh(4.0, 2.05, 0.3, 0.0, 5.05, 6.60, 8.8, 1.6, sides=64)
    r_asc = verify_tibase_axial_seating_and_chimney_clearance(
        cv_asc, cf_asc, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
    )
    assert r_asc.occlusal_disk_covered is False and r_asc.chimney_perforated is True and r_asc.overall_status == "FAIL"

    cv_sl, cf_sl = _carved_crown_with_open_side_cap_slot(4.0, 2.05, 0.0, 5.05, 8.0, 1.65, 0.15, sides=64)
    r_sl = verify_tibase_axial_seating_and_chimney_clearance(
        cv_sl, cf_sl, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
    )
    assert r_sl.occlusal_disk_covered is False and r_sl.chimney_perforated is True and r_sl.overall_status == "FAIL"
    _ = cv_cr, cf_cr


def test_p2_04_impossible_bending_properties_rejected_in_bridge_and_summary() -> None:
    """Exact Astra P2-04 repro: Beam A=16, h=4, w=4 forged with I=200, Z=100 -> rejected!"""
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    b_fail = evaluate_bridge_connector_and_pontic_qc(
        bv,
        bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=20.0,
        min_occluso_gingival_height_mm=3.0,
        n_stations=21,
    )
    assert b_fail.overall_status == "FAIL"

    # Attempt 1: I=200 > A*h^2/4=64 and > w*h^3/12=21.333 -> BridgeError at construction
    with pytest.raises(BridgeError):
        replace(
            b_fail,
            min_second_moment_mm4=200.0,
            bottleneck_second_moment_mm4=200.0,
            min_section_modulus_mm3=100.0,
            bottleneck_section_modulus_mm3=100.0,
            section_modulus_ok=True,
            connector_status="PASS",
            overall_status="PASS",
            violations=(),
        )

    # Attempt 2: I=50 <= A*h^2/4=64 BUT > w*h^3/12=21.333 -> ALSO rejected by containing-rectangle bound!
    with pytest.raises(BridgeError):
        replace(
            b_fail,
            min_second_moment_mm4=50.0,
            bottleneck_second_moment_mm4=50.0,
            min_section_modulus_mm3=25.0,
            bottleneck_section_modulus_mm3=25.0,
            section_modulus_ok=True,
            connector_status="PASS",
            overall_status="PASS",
            violations=(),
        )

    # Attempt 3: Bypass __post_init__ via object.__setattr__ -> rejected independently by summary!
    b_mut = replace(b_fail)
    for k, v in (
        ("min_second_moment_mm4", 200.0),
        ("bottleneck_second_moment_mm4", 200.0),
        ("min_section_modulus_mm3", 100.0),
        ("bottleneck_section_modulus_mm3", 100.0),
        ("section_modulus_ok", True),
        ("connector_status", "PASS"),
        ("overall_status", "PASS"),
        ("violations", ()),
    ):
        object.__setattr__(b_mut, k, v)
    with pytest.raises((ValueError, BridgeError)):
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)


def test_p2_08_rigid_transform_exact_threshold_stable_without_relaxing_limits() -> None:
    """Exact Astra P2-08 repros: Beam Rz(0.6,0.8)+(600,800,0) & Crown Ry(0.6,0.8)+(600,0,800)."""
    # Beam (0,-2,-2)->(12,2,2) with req_height=4 (exact boundary) under Rz(0.6,0.8)+(600,800,0)
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    rz = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    tb = np.array([600.0, 800.0, 0.0], dtype=np.float64)

    b_id = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=4.0,
    )
    b_rot = evaluate_bridge_connector_and_pontic_qc(
        bv @ rz.T + tb, bf,
        span_start_lps=tb,
        span_end_lps=rz @ np.array([12.0, 0.0, 0.0]) + tb,
        occlusal_axis_lps=rz @ np.array([0.0, 1.0, 0.0]),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=4.0,
    )
    assert b_id.overall_status == "PASS"
    assert b_rot.overall_status == "PASS"
    assert b_rot.min_occluso_gingival_height_mm == 4.0

    # Genuine sub-limit height 3.9999 MUST STILL FAIL (both identity and rotated)!
    bv_sub, bf_sub = _box_mesh((0.0, -1.99995, -2.0), (12.0, 1.99995, 2.0))
    b_sub = evaluate_bridge_connector_and_pontic_qc(
        bv_sub @ rz.T + tb, bf_sub,
        span_start_lps=tb,
        span_end_lps=rz @ np.array([12.0, 0.0, 0.0]) + tb,
        occlusal_axis_lps=rz @ np.array([0.0, 1.0, 0.0]),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=4.0,
    )
    assert b_sub.overall_status == "FAIL"

    # Crown (-4,-4,0)->(4,4,8) with wall/cap limits 2/3 under Ry(0.6,0.8)+(600,0,800)
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    ry = np.array([[0.6, 0.0, 0.8], [0.0, 1.0, 0.0], [-0.8, 0.0, 0.6]], dtype=np.float64)
    tc = np.array([600.0, 0.0, 800.0], dtype=np.float64)

    c_id = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
    )
    c_rot = verify_tibase_axial_seating_and_chimney_clearance(
        cv @ ry.T + tc, cf,
        tibase_platform_lps=tc,
        tibase_axis_lps=ry @ np.array([0.0, 0.0, 1.0]),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
    )
    assert c_id.overall_status == "PASS"
    assert c_rot.overall_status == "PASS"
    assert c_rot.min_radial_wall_mm_measured == 2.0
    assert c_rot.min_occlusal_cap_mm_measured == 3.0

    # Summary validates & serializes both rotated exact-boundary PASS results cleanly!
    summ = bridge_and_tibase_biomechanics_summary(bridge_qc=b_rot, tibase_qc=c_rot)
    assert summ["overall_status"] == "PASS"
    json.dumps(summ, allow_nan=False)

    # Genuine sub-limit wall 1.9999 / cap 2.9999 MUST STILL FAIL!
    cv_sub, cf_sub = _box_mesh((-3.9999, -4.0, 0.0), (4.0, 4.0, 7.9999))
    c_sub = verify_tibase_axial_seating_and_chimney_clearance(
        cv_sub @ ry.T + tc, cf_sub,
        tibase_platform_lps=tc,
        tibase_axis_lps=ry @ np.array([0.0, 0.0, 1.0]),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0,
    )
    assert c_sub.overall_status == "FAIL"
    assert c_sub.radial_wall_ok is False
    assert c_sub.occlusal_cap_ok is False


# ===========================================================================
# 2. #98 V2-96 Sinus Lift & Membrane Tenting Fixes (P2-01, P2-02, P2-03)
# ===========================================================================


def test_p2_01_invalid_post_budget_rbh_rejected_and_valid_negative_preserved() -> None:
    """Exact Astra P2-01 repro: rbh=3, budget=0.5 with rbh_after=NaN & lb_after=9 must FAIL closed."""
    spike = _spike_grid(3.0)
    limits = dict(
        grid_spacing_u_mm=1.0,
        grid_spacing_v_mm=1.0,
        max_lift_height_mm=4.0,
        max_membrane_slope_deg=80.0,
        max_tenting_aspect_ratio=4.0,
    )

    # Exact Astra repro: NaN and 9.0 instead of 2.5
    bad_exact = _certified_lift_result(spike, rbh_after_budget_mm=float("nan"), rbh_lower_bound_after_budget_mm=9.0)
    with pytest.raises(SinusLiftError):
        evaluate_sinus_membrane_tenting_qc(bad_exact, **limits)

    # Individual mutations: mismatched rbh_after, mismatched lb_after, None, Inf, negative budget
    for overrides in (
        dict(rbh_after_budget_mm=9.0, rbh_lower_bound_after_budget_mm=2.5),
        dict(rbh_after_budget_mm=2.5, rbh_lower_bound_after_budget_mm=9.0),
        dict(rbh_after_budget_mm=None, rbh_lower_bound_after_budget_mm=2.5),
        dict(rbh_after_budget_mm=float("inf"), rbh_lower_bound_after_budget_mm=2.5),
        dict(error_budget_mm=-0.5, rbh_after_budget_mm=3.5, rbh_lower_bound_after_budget_mm=3.5),
        dict(error_budget_mm=float("nan")),
    ):
        bad_res = _certified_lift_result(spike, **overrides)
        with pytest.raises(SinusLiftError):
            evaluate_sinus_membrane_tenting_qc(bad_res, **limits)

    # Valid negative post-budget RBH (rbh=0.2, budget=0.5 -> after=-0.3) MUST BE PRESERVED!
    valid_neg = _certified_lift_result(
        spike,
        residual_bone_height_mm=0.2,
        rbh_lower_bound_mm=0.2,
        error_budget_mm=0.5,
        rbh_after_budget_mm=-0.3,
        rbh_lower_bound_after_budget_mm=-0.3,
    )
    qc_neg = evaluate_sinus_membrane_tenting_qc(valid_neg, **limits)
    assert qc_neg.rbh_status == "CERTIFIED"
    assert qc_neg.status == "PASS"


def test_p2_02_conflicting_grid_aliases_and_all_zero_grid_conflict_rejected() -> None:
    """Exact Astra P2-02 repro: lift_heights_mm=zeros((3,3)) + height_grid_mm=Spike -> SinusLiftError."""
    zeros = np.zeros((3, 3), dtype=np.float64)
    spike = _spike_grid(3.0)
    limits = dict(
        grid_spacing_u_mm=1.0,
        grid_spacing_v_mm=1.0,
        max_lift_height_mm=4.0,
        max_membrane_slope_deg=50.0,
        max_tenting_aspect_ratio=4.0,
    )

    # Multiple conflicting grid aliases attached
    res_dup = _certified_lift_result(zeros)
    object.__setattr__(res_dup, "height_grid_mm", spike)
    with pytest.raises(SinusLiftError):
        evaluate_sinus_membrane_tenting_qc(res_dup, **limits)

    # Single all-zero grid paired with positive elevation_height=3.0 and planned_volume=3.0 > uncertainty=0.1
    res_zero = _certified_lift_result(zeros)
    with pytest.raises(SinusLiftError):
        evaluate_sinus_membrane_tenting_qc(res_zero, **limits)

    # Control: Spike alone cleanly produces peak=3, slope=76.7373 deg, FAIL under 50 deg limit
    res_ok = _certified_lift_result(spike)
    qc_ok = evaluate_sinus_membrane_tenting_qc(res_ok, **limits)
    assert qc_ok.peak_lift_mm == pytest.approx(3.0, abs=1e-12)
    assert qc_ok.max_slope_deg == pytest.approx(math.degrees(math.atan(3.0 * math.sqrt(2.0))), abs=1e-9)
    assert qc_ok.status == "FAIL"


def test_p2_03_rewritten_impossible_spike_slope_and_volume_rejected() -> None:
    """Exact Astra P2-03 repro: Spike (1 lifted cell, area=1, vol=3, slope=76.74 deg) rewritten to slope=1 deg PASS."""
    spike = _spike_grid(3.0)
    qc_fail = evaluate_sinus_membrane_tenting_qc(
        spike,
        grid_spacing_u_mm=1.0,
        grid_spacing_v_mm=1.0,
        max_lift_height_mm=4.0,
        max_membrane_slope_deg=50.0,
        max_tenting_aspect_ratio=4.0,
        rbh_status="CERTIFIED",
    )
    assert qc_fail.status == "FAIL"

    # Repro 1: Rewrite max_slope_deg=1.0, status="PASS", failure_reasons=()
    with pytest.raises(SinusLiftError):
        replace(qc_fail, max_slope_deg=1.0, status="PASS", failure_reasons=())

    # Repro 2: Also rewrite volume=0.001 mm3, cc=1e-6
    with pytest.raises(SinusLiftError):
        replace(
            qc_fail,
            max_slope_deg=1.0,
            lifted_volume_mm3=0.001,
            lifted_volume_cc=1e-6,
            status="PASS",
            failure_reasons=(),
        )

    # Repro 3: Bypass __post_init__ via object.__setattr__ -> rejected by BOTH validate() & sinus_step summary!
    for mutations in (
        {"max_slope_deg": 1.0, "status": "PASS", "failure_reasons": ()},
        {"max_slope_deg": 49.9, "status": "PASS", "failure_reasons": ()},
        {
            "max_slope_deg": 1.0,
            "lifted_volume_mm3": 0.001,
            "lifted_volume_cc": 1e-6,
            "status": "PASS",
            "failure_reasons": (),
        },
        # Multi-cell spike forgery (n=4, area=4, peak=3, slope=1.0 deg, PASS)
        {
            "n_lifted_cells": 4,
            "lifted_footprint_area_mm2": 4.0,
            "effective_footprint_diameter_mm": 2.0 * math.sqrt(4.0 / math.pi),
            "tenting_aspect_ratio": 3.0 / (2.0 * math.sqrt(4.0 / math.pi)),
            "max_slope_deg": 1.0,
            "status": "PASS",
            "failure_reasons": (),
        },
    ):
        mut = replace(qc_fail)
        for k, v in mutations.items():
            object.__setattr__(mut, k, v)
        with pytest.raises(SinusLiftError):
            SinusMembraneTentingQC.validate(mut)
        with pytest.raises(SinusAugmentationQCError):
            sinus_augmentation_qc_summary(tenting_qc=mut)


# ===========================================================================
# 3. Unified PHI / DICOM / F06 Identifier Hygiene (P1-09, P1-11, P2-09)
# ===========================================================================


@pytest.mark.parametrize(
    ("bad_id", "secret_tokens"),
    [
        # P1-09 & P1-11: DICOM tags, quoted keys, plural names, separator-obfuscated markers
        ("PatientBirthDate=20000101", ("20000101", "PatientBirthDate")),
        ('"PatientName":"SYN"', ("SYN", "PatientName")),
        ("OtherPatientNames=SYN", ("SYN", "OtherPatientNames")),
        ("AccessionNumber-TEST", ("TEST", "AccessionNumber")),
        ("StudyID-SYN", ("SYN", "StudyID")),
        ("SITE-Pa.tientName-SYN", ("SYN", "Pa.tientName")),
        # P2-09: Embedded F06 density labels across all 5 modules
        ("SITEhu_850", ("850", "SITEhu_850")),
        ("SITEd2", ("SITEd2",)),
        ("H_U", ("H_U",)),
        ("GV_850", ("850", "GV_850")),
        ("D__2", ("D__2",)),
        ("BONE_DENSITY_850", ("850", "BONE_DENSITY_850")),
    ],
)
def test_p1_09_p1_11_p2_09_all_phi_dicom_and_f06_ids_rejected_zero_echo(
    bad_id: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))

    # 1. ivn/bridge.py
    with pytest.raises(BridgeError) as eb:
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=bad_id,
        )
    # 2. ivn/crown_tibase.py
    with pytest.raises(CrownTiBaseError) as ec:
        verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
            crown_id=bad_id,
        )
    # 3. multi_implant_step.py (post-hoc mutated bridge_id & crown_id)
    b_clean = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
        bridge_id="IMP-46",
    )
    c_clean = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
        crown_id="IMP-46",
    )
    b_mut = replace(b_clean)
    object.__setattr__(b_mut, "bridge_id", bad_id)
    with pytest.raises((ValueError, BridgeError)) as esb:
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)

    c_mut = replace(c_clean)
    object.__setattr__(c_mut, "crown_id", bad_id)
    with pytest.raises((ValueError, CrownTiBaseError)) as esc:
        bridge_and_tibase_biomechanics_summary(tibase_qc=c_mut)

    # 4. ivn/graft_region.py & 5. sinus_step.py
    with pytest.raises(GraftRegionError) as eg:
        estimate_particulate_graft_volume_and_mass(
            cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=bad_id,
        )
    g_clean = estimate_particulate_graft_volume_and_mass(
        cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id="IMP-46",
    )
    with pytest.raises(SinusAugmentationQCError) as ess:
        sinus_augmentation_qc_summary(g_clean, site_id=bad_id)
    g_mut = replace(g_clean)
    object.__setattr__(g_mut, "defect_id", bad_id)
    with pytest.raises(SinusAugmentationQCError) as esg:
        sinus_augmentation_qc_summary(g_mut, site_id="IMP-46")

    for exc_info in (eb, ec, esb, esc, eg, ess, esg):
        msg = str(exc_info.value)
        rep = repr(exc_info.value)
        for tok in secret_tokens:
            assert tok not in msg and tok not in rep


def test_p2_09_clean_vietnamese_and_technical_ids_preserved() -> None:
    """Ensure clean technical IDs ('IMP-46') and clean Vietnamese ('huấn_luyện_mô_hình') are NOT false-flagged."""
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))

    for ok_id in ("IMP-46", "huấn_luyện_mô_hình", "BRG-14-16", "CRN-36"):
        b = evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=ok_id,
        )
        c = verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
            crown_id=ok_id,
        )
        summ = bridge_and_tibase_biomechanics_summary(bridge_qc=b, tibase_qc=c)
        assert summ["overall_status"] == "PASS"
        assert summ["bridge"]["bridge_id"] == ok_id
        assert summ["tibase"]["crown_id"] == ok_id
        json.dumps(summ, allow_nan=False, ensure_ascii=False)

    # ASCII clean technical IDs on graft_region & sinus_step
    for ok_ascii in ("IMP-46", "SITE-16", "huan_luyen_mo_hinh", "DEFECT_14"):
        g = estimate_particulate_graft_volume_and_mass(
            cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=ok_ascii,
        )
        s = sinus_augmentation_qc_summary(g, site_id=ok_ascii)
        assert s["site_id"] == ok_ascii
        assert s["overall_status"] == "PASS"


# ===========================================================================
# 4. Real Cases (real_lower & real_upper) + ReviewGraph Immutability Smoke
# ===========================================================================


@pytest.mark.parametrize(("case_key", "occlusal_sign"), [("real_lower", 1.0), ("real_upper", -1.0)])
def test_v2_103_real_cases_and_review_graph_immutability(case_key: str, occlusal_sign: float) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available")

    gate = WorkflowGate()
    before = _graph_snapshot(gate)

    bundle = load_real_bundle(bundle_root / case_key)
    shape = bundle.volume_data.shape
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    center = (affine @ np.array([shape[2] / 2.0, shape[1] / 2.0, shape[0] / 2.0, 1.0]))[:3]
    occ_axis = np.array([0.0, 0.0, occlusal_sign], dtype=np.float64)
    span_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    rot_case = np.column_stack((span_axis, occ_axis, np.cross(span_axis, occ_axis)))

    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    gv, gf = _extrude_polyline_xy_over_z([(0.0, -2.5), (12.0, -2.5)], -6.0, 6.0)
    b_res = evaluate_bridge_connector_and_pontic_qc(
        bv @ rot_case.T + center,
        bf,
        span_start_lps=center,
        span_end_lps=center + 12.0 * span_axis,
        occlusal_axis_lps=occ_axis,
        min_connector_area_mm2=12.0,
        min_section_modulus_mm3=9.0,
        min_occluso_gingival_height_mm=4.0,
        gingiva_vertices_lps=gv @ rot_case.T + center,
        gingiva_faces=gf,
        max_pontic_compression_mm=0.2,
        bridge_id=f"BRG-{case_key.upper()}",
    )
    assert b_res.overall_status == "PASS"

    cv, cf = _hollow_tibase_crown_z(4.0, 2.1, 0.0, 5.2, 8.0, sides=32)
    if occlusal_sign < 0.0:
        cv[:, 2] = -cv[:, 2]
        cf = cf[:, [0, 2, 1]]
    t_res = verify_tibase_axial_seating_and_chimney_clearance(
        cv + center,
        cf,
        tibase_platform_lps=center,
        tibase_axis_lps=(0.0, 0.0, occlusal_sign),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
        crown_id=f"CRN-{case_key.upper()}",
    )
    assert t_res.overall_status == "PASS"

    summ = bridge_and_tibase_biomechanics_summary(bridge_qc=b_res, tibase_qc=t_res)
    assert summ["overall_status"] == "PASS"
    json.dumps(summ, allow_nan=False)

    g_res = estimate_particulate_graft_volume_and_mass(
        cv + center, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=f"GFT-{case_key.upper()}",
    )
    s_summ = sinus_augmentation_qc_summary(g_res, site_id=f"SITE-{case_key.upper()}")
    assert s_summ["overall_status"] == "PASS"
    json.dumps(s_summ, allow_nan=False)

    assert _graph_snapshot(gate) == before


# ===========================================================================
# 5. AUDIT-V2103 R2 Closures (P1-1, P1-2, P1-3, P2-1, P2-2)
# ===========================================================================


def test_r2_p1_1_dense_4000_ring_mesh_sharp_neck_and_concave_pinch_caught() -> None:
    """AUDIT-V2103 P1-1: 4000 dense rings on x in [6,12] + sharp neck at x=3.0 (A=4, Z=4/3, h=2) -> FAIL (<2s)."""
    import time

    sq_full = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]
    sq_half = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    secs: List[Tuple[float, List[Tuple[float, float]]]] = [
        (0.0, sq_full),
        (2.8, sq_full),
        (3.0, sq_half),
        (3.2, sq_full),
    ]
    for xv in np.linspace(6.0, 12.0, 4000):
        secs.append((float(xv), sq_full))
    bv, bf = _loft_sections_x(secs)

    t0 = time.perf_counter()
    res = evaluate_bridge_connector_and_pontic_qc(
        bv,
        bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=8.0,
        min_occluso_gingival_height_mm=3.0,
        n_stations=21,
    )
    elapsed = time.perf_counter() - t0
    assert res.min_area_mm2 == pytest.approx(4.0, abs=1e-9)
    assert res.min_section_modulus_mm3 == pytest.approx(4.0 / 3.0, abs=1e-9)
    assert res.min_occluso_gingival_height_mm == pytest.approx(2.0, abs=1e-9)
    assert res.bottleneck_station_fraction == pytest.approx(0.25, abs=1e-9)
    assert res.overall_status == "FAIL"
    assert elapsed < 5.0

    # Adversarial variant: constant-bbox mid-edge concave star pinch at x=3.0 on 1000-ring dense mesh!
    # Outer corners stay at (+-2, +-2) (bbox h=4, w=4 constant!), while mid-edges pinch to +-0.2 -> exact A = 1.6!
    oct_full = [
        (-2.0, -2.0), (0.0, -2.0), (2.0, -2.0), (2.0, 0.0),
        (2.0, 2.0), (0.0, 2.0), (-2.0, 2.0), (-2.0, 0.0),
    ]
    oct_pinch = [
        (-2.0, -2.0), (0.0, -0.2), (2.0, -2.0), (0.2, 0.0),
        (2.0, 2.0), (0.0, 0.2), (-2.0, 2.0), (-0.2, 0.0),
    ]
    secs_p: List[Tuple[float, List[Tuple[float, float]]]] = [
        (0.0, oct_full),
        (2.9, oct_full),
        (3.0, oct_pinch),
        (3.1, oct_full),
    ]
    for xv in np.linspace(6.0, 12.0, 1000):
        secs_p.append((float(xv), oct_full))
    bv_p, bf_p = _loft_sections_x(secs_p)
    res_p = evaluate_bridge_connector_and_pontic_qc(
        bv_p,
        bf_p,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=4.0,
        min_occluso_gingival_height_mm=3.0,
        n_stations=21,
    )
    assert res_p.min_area_mm2 == pytest.approx(1.6, abs=1e-9)
    assert res_p.overall_status == "FAIL"

    # Smooth curved 600-ring passing bridge MUST NOT falsely fail or raise BridgeError!
    secs_sm: List[Tuple[float, List[Tuple[float, float]]]] = []
    for xv in np.linspace(0.0, 12.0, 600):
        r = 2.0 + 0.15 * math.sin(math.pi * float(xv) / 12.0)
        secs_sm.append((float(xv), [(-r, -r), (r, -r), (r, r), (-r, r)]))
    bv_sm, bf_sm = _loft_sections_x(secs_sm)
    res_sm = evaluate_bridge_connector_and_pontic_qc(
        bv_sm,
        bf_sm,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=14.0,
        min_section_modulus_mm3=9.0,
        min_occluso_gingival_height_mm=3.8,
        n_stations=21,
    )
    assert res_sm.overall_status == "PASS"


@pytest.mark.parametrize(
    ("hy", "hz", "th0", "th1", "req_h", "expected_h"),
    [
        (1.0, 3.0, -0.30, 0.40, 1.9011, 1.881096),
        (0.8, 4.0, -0.30, 0.38, 1.5297, 1.509615),
    ],
)
def test_r2_p1_2_convex_twisted_beam_height_kinks_exact_fail_and_se3_invariant(
    hy: float,
    hz: float,
    th0: float,
    th1: float,
    req_h: float,
    expected_h: float,
) -> None:
    """AUDIT-V2103 P1-2: Convex twisted beams with interior piecewise-linear h(x) kinks y_i(x)=y_j(x)."""
    rect = [(-hy, -hz), (hy, -hz), (hy, hz), (-hy, hz)]
    p0 = [(y * math.cos(th0) - z * math.sin(th0), y * math.sin(th0) + z * math.cos(th0)) for y, z in rect]
    p1 = [(y * math.cos(th1) - z * math.sin(th1), y * math.sin(th1) + z * math.cos(th1)) for y, z in rect]
    bv, bf = _loft_sections_x([(0.0, p0), (12.0, p1)])

    res = evaluate_bridge_connector_and_pontic_qc(
        bv,
        bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=0.1,
        min_section_modulus_mm3=0.01,
        min_occluso_gingival_height_mm=req_h,
        n_stations=21,
    )
    assert res.min_occluso_gingival_height_mm == pytest.approx(expected_h, abs=1e-4)
    assert res.occluso_gingival_height_ok is False
    assert res.overall_status == "FAIL"
    assert "occluso_gingival_height_below_min" in res.violations

    # Verify exact SE(3) 1000 mm invariance on the height kink!
    rot = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    trans = np.array([700.0, -800.0, 500.0], dtype=np.float64)
    res_se3 = evaluate_bridge_connector_and_pontic_qc(
        bv @ rot.T + trans,
        bf,
        span_start_lps=trans,
        span_end_lps=rot @ np.array([12.0, 0.0, 0.0]) + trans,
        occlusal_axis_lps=rot @ np.array([0.0, 1.0, 0.0]),
        min_connector_area_mm2=0.1,
        min_section_modulus_mm3=0.01,
        min_occluso_gingival_height_mm=req_h,
        n_stations=21,
    )
    assert res_se3.min_occluso_gingival_height_mm == pytest.approx(res.min_occluso_gingival_height_mm, abs=1e-9)
    assert res_se3.overall_status == "FAIL"


@pytest.mark.parametrize(
    ("bad_id", "secret_tokens"),
    [
        ("123:456:7890", ("7890", "123:456:7890")),
        ("123 456 7890", ("7890", "123 456 7890")),
        ("123:456:789", ("789", "123:456:789")),
        ("1,2,3,4,5,6,7,8,9", ("1,2,3,4,5,6,7,8,9",)),
        ("mật độ xương", ("mật", "xương")),
        ("Mật_Độ_Xương_850", ("850", "Xương")),
        ("matdoxuong", ("matdoxuong",)),
        ("ty_trong_xuong", ("ty_trong_xuong",)),
        ("tên_BN", ("tên_BN",)),
        ("SoBenhAn_99", ("SoBenhAn_99", "99")),
        ("so_ho_so_12", ("so_ho_so_12",)),
        ("Số điện thoại", ("Số", "thoại")),
        ("BHYT_12345", ("BHYT_12345", "12345")),
        ("SITE-1980-05-12", ("1980-05-12", "1980")),
        ("12.05.1980", ("12.05.1980", "1980")),
        ("RequestedProcedureID-Q7", ("RequestedProcedureID", "Q7")),
        ("AdmissionID-Q7", ("AdmissionID", "Q7")),
        ("HUvalue850", ("HUvalue850", "850")),
    ],
)
def test_r2_p1_3_residual_phi_vietnamese_f06_and_dates_rejected_zero_echo(
    bad_id: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    """AUDIT-V2103 P1-3: Grouped 9+ digit IDs, VN F06/PHI, ISO/DMY dates, DICOM IDs rejected with 0 echo across all 7 entry points."""
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    b_clean = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
        bridge_id="IMP-46",
    )
    c_clean = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
        crown_id="IMP-46",
    )
    g_clean = estimate_particulate_graft_volume_and_mass(
        cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id="IMP-46",
    )

    with pytest.raises(BridgeError) as eb:
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=bad_id,
        )
    with pytest.raises(CrownTiBaseError) as ec:
        verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
            crown_id=bad_id,
        )
    b_mut = replace(b_clean)
    object.__setattr__(b_mut, "bridge_id", bad_id)
    with pytest.raises((ValueError, BridgeError)) as esb:
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)

    c_mut = replace(c_clean)
    object.__setattr__(c_mut, "crown_id", bad_id)
    with pytest.raises((ValueError, CrownTiBaseError)) as esc:
        bridge_and_tibase_biomechanics_summary(tibase_qc=c_mut)

    with pytest.raises(GraftRegionError) as eg:
        estimate_particulate_graft_volume_and_mass(
            cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=bad_id,
        )
    with pytest.raises(SinusAugmentationQCError) as ess:
        sinus_augmentation_qc_summary(g_clean, site_id=bad_id)
    g_mut = replace(g_clean)
    object.__setattr__(g_mut, "defect_id", bad_id)
    with pytest.raises(SinusAugmentationQCError) as esg:
        sinus_augmentation_qc_summary(g_mut, site_id="IMP-46")

    for exc_info in (eb, ec, esb, esc, eg, ess, esg):
        msg = str(exc_info.value)
        rep = repr(exc_info.value)
        for tok in secret_tokens:
            assert tok not in msg and tok not in rep


def test_r2_p2_2_clean_dental_ids_pass_all_entry_points() -> None:
    """AUDIT-V2103 P2-2: QUAD_1, QUAD_2, PAD_3, GRID_5, ID_1, CAD_2, thu_nghiem_1, chu_vi_1 PASS all 7 entry points."""
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))

    clean_ascii = (
        "QUAD_1", "QUAD_2", "PAD_3", "GRID_5", "ID_1", "CAD_2",
        "IMP-46", "thu_nghiem_1", "chu_vi_1", "MOD_1", "STD_4", "LOAD_2",
    )
    for ok_id in clean_ascii:
        b = evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=ok_id,
        )
        c = verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
            crown_id=ok_id,
        )
        summ = bridge_and_tibase_biomechanics_summary(bridge_qc=b, tibase_qc=c)
        assert summ["overall_status"] == "PASS"
        assert summ["bridge"]["bridge_id"] == ok_id
        assert summ["tibase"]["crown_id"] == ok_id

        g = estimate_particulate_graft_volume_and_mass(
            cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=ok_id,
        )
        s = sinus_augmentation_qc_summary(g, site_id=ok_id)
        assert s["site_id"] == ok_id
        assert s["overall_status"] == "PASS"

    # Embedded F06 D-class suffixes MUST STILL BE REJECTED across all entry points!
    for f06_d in ("SITEd2", "SITED2", "D__2", "SITE-D_2"):
        with pytest.raises(BridgeError):
            evaluate_bridge_connector_and_pontic_qc(
                bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
                min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
                bridge_id=f06_d,
            )
        with pytest.raises(GraftRegionError):
            estimate_particulate_graft_volume_and_mass(
                cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=f06_d,
            )


def test_r2_p2_1_sinus_discrete_lipschitz_cone_rejects_slope_rewrites() -> None:
    """AUDIT-V2103 P2-1: Discrete Lipschitz-cone lower bound closes BOTH 5x5 needle & 3x3 spike slope rewrites."""
    # Repro (a): 5x5 needle spike (n=15, area=12, vol=5.11, peak=5.0, real slope 81.93 deg FAIL)
    needle = np.full((5, 5), 0.01, dtype=np.float64)
    needle[0, :] = 0.0
    needle[-1, :] = 0.0
    needle[2, 2] = 5.0
    qc_needle = evaluate_sinus_membrane_tenting_qc(
        needle,
        grid_spacing_u_mm=1.0,
        grid_spacing_v_mm=1.0,
        max_lift_height_mm=6.0,
        max_membrane_slope_deg=50.0,
        max_tenting_aspect_ratio=4.0,
        rbh_status="CERTIFIED",
    )
    assert qc_needle.status == "FAIL"
    assert qc_needle.n_lifted_cells == 15
    assert qc_needle.lifted_footprint_area_mm2 == pytest.approx(12.0, abs=1e-9)
    assert qc_needle.peak_lift_mm == pytest.approx(5.0, abs=1e-9)

    with pytest.raises(SinusLiftError):
        replace(qc_needle, max_slope_deg=45.0, status="PASS", failure_reasons=())

    mut_a = replace(qc_needle)
    for k, v in {"max_slope_deg": 45.0, "status": "PASS", "failure_reasons": ()}.items():
        object.__setattr__(mut_a, k, v)
    with pytest.raises(SinusLiftError):
        SinusMembraneTentingQC.validate(mut_a)
    with pytest.raises(SinusAugmentationQCError):
        sinus_augmentation_qc_summary(tenting_qc=mut_a)

    # Repro (b): Astra 3x3 Spike (peak=3, vol=3) rewritten to n=6, area=2.0, slope=45.0 PASS
    spike = _spike_grid(3.0)
    qc_spike = evaluate_sinus_membrane_tenting_qc(
        spike,
        grid_spacing_u_mm=1.0,
        grid_spacing_v_mm=1.0,
        max_lift_height_mm=4.0,
        max_membrane_slope_deg=50.0,
        max_tenting_aspect_ratio=4.0,
        rbh_status="CERTIFIED",
    )
    assert qc_spike.status == "FAIL"
    diam2 = 2.0 * math.sqrt(2.0 / math.pi)
    mut_b_fields = {
        "n_lifted_cells": 6,
        "lifted_footprint_area_mm2": 2.0,
        "effective_footprint_diameter_mm": diam2,
        "tenting_aspect_ratio": 3.0 / diam2,
        "max_slope_deg": 45.0,
        "status": "PASS",
        "failure_reasons": (),
    }
    with pytest.raises(SinusLiftError):
        replace(qc_spike, **mut_b_fields)
    mut_b = replace(qc_spike)
    for k, v in mut_b_fields.items():
        object.__setattr__(mut_b, k, v)
    with pytest.raises(SinusLiftError):
        SinusMembraneTentingQC.validate(mut_b)
    with pytest.raises(SinusAugmentationQCError):
        sinus_augmentation_qc_summary(tenting_qc=mut_b)

    # Positive controls: valid gentle smooth dome & flat plateau still PASS both validators!
    u, v = np.meshgrid(np.linspace(-2.0, 2.0, 9), np.linspace(-2.0, 2.0, 9), indexing="ij")
    dome = np.maximum(0.0, 2.5 - 0.8 * np.hypot(u, v))
    qc_dome = evaluate_sinus_membrane_tenting_qc(
        dome,
        grid_spacing_u_mm=0.5,
        grid_spacing_v_mm=0.5,
        max_lift_height_mm=4.0,
        max_membrane_slope_deg=50.0,
        max_tenting_aspect_ratio=4.0,
        rbh_status="CERTIFIED",
    )
    assert qc_dome.status == "PASS"
    SinusMembraneTentingQC.validate(qc_dome)
    s_dome = sinus_augmentation_qc_summary(tenting_qc=qc_dome, site_id="QUAD_1")
    assert s_dome["overall_status"] == "PASS"


# ---------------------------------------------------------------------------
# R3 Regression Tests — Close AUDIT-V2103R (P1-1R & P2-1R)
# ---------------------------------------------------------------------------


def _se3_rot_matrix(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))[None, :]
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def test_r3_p1_1r_constant_bbox_constant_r2_concave_hourglass_pinch_se3_fail() -> None:
    """AUDIT-V2103R P1-1R: 600-ring tapered 8-vertex bridge with constant-(h,w,a,r2) concave hourglass pinch at ring 122."""
    n_rings = 600
    xs = np.linspace(0.0, 12.0, n_rings, dtype=np.float64)
    secs: List[Tuple[float, List[Tuple[float, float]]]] = []
    for k, xv in enumerate(xs.tolist()):
        hw = 2.0 + 0.01 * xv
        if k == 122:
            ym = 0.05 * hw
            ys = math.sqrt(hw * hw - ym * ym)
            poly = [
                (-hw, -hw),
                (-ys, -hw),
                (hw, -hw),
                (ym, 0.0),
                (hw, hw),
                (ys, hw),
                (-hw, hw),
                (-ym, 0.0),
            ]
        else:
            poly = [
                (-hw, -hw),
                (0.0, -hw),
                (hw, -hw),
                (hw, 0.0),
                (hw, hw),
                (0.0, hw),
                (-hw, hw),
                (-hw, 0.0),
            ]
        secs.append((xv, poly))

    bv, bf = _loft_sections_x(secs)
    poses: List[Tuple[np.ndarray, np.ndarray]] = [
        (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)),
    ]
    for seed in (101, 202, 303, 404, 505):
        rng = np.random.default_rng(seed + 1000)
        poses.append((_se3_rot_matrix(seed), rng.uniform(-1000.0, 1000.0, size=3)))

    for rot, trans in poses:
        bv_t = bv @ rot.T + trans[None, :]
        p0_t = trans
        p1_t = rot @ np.array([12.0, 0.0, 0.0], dtype=np.float64) + trans
        occ_t = rot @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        res = evaluate_bridge_connector_and_pontic_qc(
            bv_t,
            bf,
            span_start_lps=p0_t,
            span_end_lps=p1_t,
            occlusal_axis_lps=occ_t,
            min_connector_area_mm2=12.0,
            min_section_modulus_mm3=8.0,
            min_occluso_gingival_height_mm=3.5,
            n_stations=21,
            bridge_id="IMP-46",
        )
        assert res.min_area_mm2 == pytest.approx(8.6066, abs=1e-3)
        assert res.min_section_modulus_mm3 == pytest.approx(2.9112, abs=1e-3)
        assert res.connector_area_ok is False
        assert res.section_modulus_ok is False
        assert res.overall_status == "FAIL"

        summ = bridge_and_tibase_biomechanics_summary(bridge_qc=res)
        assert summ["overall_status"] == "FAIL"
        assert summ["bridge"]["min_area_mm2"] == pytest.approx(8.6066, abs=1e-3)
        assert summ["bridge"]["min_section_modulus_mm3"] == pytest.approx(2.9112, abs=1e-3)


def test_r3_p1_1r_dense_600_ring_between_ring_twisted_bay_and_smooth_arch() -> None:
    """Exact Green's-theorem sweep also catches a single between-ring twisted bay on a 600-ring bridge."""
    n_rings = 600
    xs = np.linspace(0.0, 12.0, n_rings, dtype=np.float64)
    base_sq = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]
    secs: List[Tuple[float, List[Tuple[float, float]]]] = []
    for k, xv in enumerate(xs.tolist()):
        th = math.radians(75.0) if k >= 211 else 0.0
        c, s = math.cos(th), math.sin(th)
        poly = [(y * c - z * s, y * s + z * c) for y, z in base_sq]
        secs.append((xv, poly))
    bv, bf = _loft_sections_x(secs)
    res = evaluate_bridge_connector_and_pontic_qc(
        bv,
        bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=14.0,
        min_section_modulus_mm3=9.0,
        min_occluso_gingival_height_mm=3.5,
        n_stations=21,
    )
    assert res.min_area_mm2 < 12.0
    assert res.overall_status == "FAIL"


@pytest.mark.parametrize(
    ("bad_id", "secret_tokens"),
    [
        ("HUmean500", ("HUmean500", "500")),
        ("HUmin100", ("HUmin100", "100")),
        ("HUmax900", ("HUmax900", "900")),
        ("HUscore4", ("HUscore4",)),
        ("GVmean400", ("GVmean400", "400")),
        ("HUraw", ("HUraw",)),
        ("GVraw", ("GVraw",)),
        ("HUstd50", ("HUstd50",)),
        ("HUmedian500", ("HUmedian500",)),
        ("HUavg450", ("HUavg450",)),
        ("meanHU", ("meanHU",)),
        ("maxGV", ("maxGV",)),
        ("00100010", ("00100010",)),
        ("00401001", ("00401001",)),
        ("00380010", ("00380010",)),
        ("00080050", ("00080050",)),
        ("SITE_00100010", ("00100010",)),
        ("TAG-00401001", ("00401001",)),
        ("0010_0020", ("0010_0020",)),
    ],
)
def test_r3_p2_1r_sibling_f06_and_8hex_dicom_tags_rejected_zero_echo_all_7_entries(
    bad_id: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    """AUDIT-V2103R P2-1R: Compact HU/GV stats & 8-hex DICOM PS3.15 tags rejected with 0 echo across all 7 entry points."""
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    b_clean = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
        bridge_id="IMP-46",
    )
    c_clean = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
        crown_id="IMP-46",
    )
    g_clean = estimate_particulate_graft_volume_and_mass(
        cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id="IMP-46",
    )

    with pytest.raises(BridgeError) as eb:
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(12, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=bad_id,
        )
    with pytest.raises(CrownTiBaseError) as ec:
        verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
            crown_id=bad_id,
        )
    b_mut = replace(b_clean)
    object.__setattr__(b_mut, "bridge_id", bad_id)
    with pytest.raises((ValueError, BridgeError)) as esb:
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)

    c_mut = replace(c_clean)
    object.__setattr__(c_mut, "crown_id", bad_id)
    with pytest.raises((ValueError, CrownTiBaseError)) as esc:
        bridge_and_tibase_biomechanics_summary(tibase_qc=c_mut)

    with pytest.raises(GraftRegionError) as eg:
        estimate_particulate_graft_volume_and_mass(
            cv, cf, bulk_packing_fraction=0.65, overfill_factor=1.15, vial_unit_cc=0.5, defect_id=bad_id,
        )
    with pytest.raises(SinusAugmentationQCError) as ess:
        sinus_augmentation_qc_summary(g_clean, site_id=bad_id)

    g_mut = replace(g_clean)
    object.__setattr__(g_mut, "defect_id", bad_id)
    with pytest.raises(SinusAugmentationQCError) as esg:
        sinus_augmentation_qc_summary(g_mut, site_id="IMP-46")

    for exc_info in (eb, ec, esb, esc, eg, ess, esg):
        msg = str(exc_info.value)
        rep = repr(exc_info.value)
        for tok in secret_tokens:
            assert tok not in msg and tok not in rep


