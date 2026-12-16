"""Wave 13 — V2-91 tests: BSP-M7-04/05 Bridge Connector Biomechanics, Pontic Saddle Relief & Ti-Base Axial Seating QC."""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic.multi_implant_step import bridge_and_tibase_biomechanics_summary  # noqa: E402
from ImplantVNLib.logic.real_sample import load_real_bundle  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate  # noqa: E402
from ivn import frames  # noqa: E402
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


# ---------------------------------------------------------------------------
# Synthetic exact analytical mesh builders (closed outward manifolds in LPS)
# ---------------------------------------------------------------------------


def _box_mesh(
    lo: Tuple[float, float, float],
    hi: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
            [4, 5, 6], [4, 6, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _extrude_polygon_along_x(
    poly_zy: Sequence[Tuple[float, float]],
    x_stations: Sequence[float],
    scales: Optional[Sequence[Tuple[float, float]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a closed outward-oriented prism/loft along +X from a CCW polygon in (z, y)."""
    n_p = len(poly_zy)
    n_x = len(x_stations)
    assert n_p >= 3 and n_x >= 2
    if scales is None:
        scales = [(1.0, 1.0)] * n_x
    verts_list: List[List[float]] = []
    for x_val, (sz, sy) in zip(x_stations, scales):
        for z_val, y_val in poly_zy:
            verts_list.append([float(x_val), float(y_val * sy), float(z_val * sz)])
    faces_list: List[List[int]] = []
    # Side quads between consecutive rings
    for r in range(n_x - 1):
        b0 = r * n_p
        b1 = (r + 1) * n_p
        for j in range(n_p):
            jn = (j + 1) % n_p
            # Outward normal for CCW polygon in (u=z, v=y): (x1-x0) x (p_next - p) points outward.
            faces_list.append([b0 + j, b1 + j, b1 + jn])
            faces_list.append([b0 + j, b1 + jn, b0 + jn])
    # End caps (fan from ear-clipped / convex centroid or simple triangulation for star-shaped/concave polygons)
    verts = np.asarray(verts_list, dtype=np.float64)
    # Triangulate simple 2D polygon in (z, y) using deterministic ear clipping.
    cap_tris = _ear_clip_2d(poly_zy)
    for a, b, c in cap_tris:
        # (a, b, c) is CCW in (z, y), so its 3D normal in (x, y, z) points along -X.
        faces_list.append([a, b, c])
        # End cap at x_max: outward normal is +X -> reverse (a, c, b).
        off = (n_x - 1) * n_p
        faces_list.append([off + a, off + c, off + b])
    faces = np.asarray(faces_list, dtype=np.int64)
    return verts, faces


def _ear_clip_2d(poly: Sequence[Tuple[float, float]]) -> List[Tuple[int, int, int]]:
    """Deterministic ear-clipping triangulation of a simple CCW 2D polygon."""
    pts = [(float(u), float(v)) for u, v in poly]
    idx = list(range(len(pts)))
    tris: List[Tuple[int, int, int]] = []

    def _cross(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _in_tri(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> bool:
        c1 = _cross(a, b, p)
        c2 = _cross(b, c, p)
        c3 = _cross(c, a, p)
        return c1 >= -1e-12 and c2 >= -1e-12 and c3 >= -1e-12

    guard = 0
    while len(idx) > 3 and guard < 1000:
        guard += 1
        found = False
        m = len(idx)
        for k in range(m):
            i_prev = idx[(k - 1) % m]
            i_curr = idx[k]
            i_next = idx[(k + 1) % m]
            a, b, c = pts[i_prev], pts[i_curr], pts[i_next]
            if _cross(a, b, c) <= 1e-12:
                continue
            blocked = False
            for j in idx:
                if j in (i_prev, i_curr, i_next):
                    continue
                if _in_tri(pts[j], a, b, c):
                    blocked = True
                    break
            if not blocked:
                tris.append((i_prev, i_curr, i_next))
                idx.pop(k)
                found = True
                break
        if not found:
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def _cylinder_z_mesh(
    radius: float,
    z_lo: float,
    z_hi: float,
    *,
    sides: int = 96,
    center_xy: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented cylinder aligned with +Z."""
    cx, cy = center_xy
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)
    bot_ring = np.column_stack((xs, ys, np.full(sides, z_lo)))
    top_ring = np.column_stack((xs, ys, np.full(sides, z_hi)))
    bot_center = np.array([[cx, cy, z_lo]], dtype=np.float64)
    top_center = np.array([[cx, cy, z_hi]], dtype=np.float64)
    verts = np.vstack((bot_ring, top_ring, bot_center, top_center))
    i_bc = 2 * sides
    i_tc = 2 * sides + 1
    faces: List[List[int]] = []
    for k in range(sides):
        kn = (k + 1) % sides
        # Side wall (outward)
        faces.append([k, kn, sides + kn])
        faces.append([k, sides + kn, sides + k])
        # Bottom cap (-Z outward)
        faces.append([i_bc, kn, k])
        # Top cap (+Z outward)
        faces.append([i_tc, sides + k, sides + kn])
    return verts, np.asarray(faces, dtype=np.int64)


def _hollow_tube_along_x(
    w_out: float,
    h_out: float,
    w_in: float,
    h_in: float,
    length: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented hollow rectangular beam along X in [0, length]."""
    out_zy = [(-w_out / 2, -h_out / 2), (w_out / 2, -h_out / 2), (w_out / 2, h_out / 2), (-w_out / 2, h_out / 2)]
    in_zy = [(-w_in / 2, -h_in / 2), (w_in / 2, -h_in / 2), (w_in / 2, h_in / 2), (-w_in / 2, h_in / 2)]
    verts: List[List[float]] = []
    for x in (0.0, length):
        for z, y in out_zy:
            verts.append([x, y, z])
        for z, y in in_zy:
            verts.append([x, y, z])
    # Indices: x=0 outer 0..3, x=0 inner 4..7; x=L outer 8..11, x=L inner 12..15
    faces: List[List[int]] = []
    for j in range(4):
        jn = (j + 1) % 4
        # Outer shell (outward)
        faces.append([j, 8 + j, 8 + jn])
        faces.append([j, 8 + jn, jn])
        # Inner cavity wall (pointing INWARD into cavity -> reversed winding)
        faces.append([4 + j, 12 + jn, 12 + j])
        faces.append([4 + j, 4 + jn, 12 + jn])
        # Start annulus at x=0 (normal -X)
        faces.append([j, jn, 4 + jn])
        faces.append([j, 4 + jn, 4 + j])
        # End annulus at x=L (normal +X)
        faces.append([8 + j, 12 + jn, 8 + jn])
        faces.append([8 + j, 12 + j, 12 + jn])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _hollow_tibase_crown_z(
    r_out: float,
    r_in: float,
    z_bot: float,
    z_cavity_top: float,
    z_crown_top: float,
    *,
    sides: int = 64,
    through_hole: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented crown shell with an internal cylindrical Ti-base socket cavity."""
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    cx = np.cos(angles)
    sy = np.sin(angles)
    # Rings: 0=outer_bot, 1=outer_top, 2=inner_bot, 3=inner_top
    r0 = np.column_stack((r_out * cx, r_out * sy, np.full(sides, z_bot)))
    r1 = np.column_stack((r_out * cx, r_out * sy, np.full(sides, z_crown_top)))
    r2 = np.column_stack((r_in * cx, r_in * sy, np.full(sides, z_bot)))
    z_it = z_crown_top if through_hole else z_cavity_top
    r3 = np.column_stack((r_in * cx, r_in * sy, np.full(sides, z_it)))

    verts_list = [r0, r1, r2, r3]
    faces: List[List[int]] = []
    for k in range(sides):
        kn = (k + 1) % sides
        # Outer wall (+r outward)
        faces.append([k, kn, sides + kn])
        faces.append([k, sides + kn, sides + k])
        # Inner cavity wall (-r into void)
        faces.append([2 * sides + k, 3 * sides + kn, 2 * sides + kn])
        faces.append([2 * sides + k, 3 * sides + k, 3 * sides + kn])
        # Bottom cervical annulus (-Z outward)
        faces.append([k, 2 * sides + k, 2 * sides + kn])
        faces.append([k, 2 * sides + kn, kn])

    if through_hole:
        # Top occlusal annulus (+Z outward) leaving an open through-hole of radius r_in!
        for k in range(sides):
            kn = (k + 1) % sides
            faces.append([sides + k, sides + kn, 3 * sides + kn])
            faces.append([sides + k, 3 * sides + kn, 3 * sides + k])
    else:
        # Closed outer occlusal top disk (+Z outward) + closed inner cavity ceiling (-Z into void)
        top_c = np.array([[0.0, 0.0, z_crown_top]], dtype=np.float64)
        cav_c = np.array([[0.0, 0.0, z_cavity_top]], dtype=np.float64)
        verts_list.extend([top_c, cav_c])
        i_tc = 4 * sides
        i_cc = 4 * sides + 1
        for k in range(sides):
            kn = (k + 1) % sides
            faces.append([i_tc, sides + k, sides + kn])
            faces.append([i_cc, 3 * sides + kn, 3 * sides + k])

    return np.vstack(verts_list), np.asarray(faces, dtype=np.int64)


def _se3_transform(seed: int, translation_mm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=seed).as_matrix()
    direction = rng.normal(size=3)
    direction = direction / np.linalg.norm(direction)
    trans = direction * translation_mm
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rot
    pose[:3, 3] = trans
    frames.assert_rigid(pose)
    return rot, trans


def _apply_rt(pts: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    return pts @ rot.T + trans[None, :]


def _find_demo_bundles_dir() -> Optional[Path]:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / "outputs" / "demo_bundles",
        here.parents[2] / "implantvn" / "outputs" / "demo_bundles",
        here.parents[3] / "implantvn" / "outputs" / "demo_bundles",
    ]
    for cand in candidates:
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


class _BenignSubStr(str):
    pass


class _EvilStr(str):
    def __new__(cls, benign: str, payload: str) -> "_EvilStr":
        obj = super().__new__(cls, benign)
        obj._payload = payload
        return obj

    def __str__(self) -> str:
        return self._payload


# ===========================================================================
# 1. Analytical Bridge Connector Mechanics
# ===========================================================================


def test_01_rectangular_beam_exact_area_I_Z_to_1e_6() -> None:
    w, h, length = 3.2, 4.5, 12.0
    bv, bf = _box_mesh((0.0, -h / 2.0, -w / 2.0), (length, h / 2.0, w / 2.0))
    res = evaluate_bridge_connector_and_pontic_qc(
        bv,
        bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(length, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=9.0,
        min_section_modulus_mm3=6.0,
        min_occluso_gingival_height_mm=3.5,
        n_stations=21,
        bridge_id="BRG-14-16",
    )
    exp_a = w * h
    exp_i = w * (h ** 3) / 12.0
    exp_z = w * (h ** 2) / 6.0

    assert res.min_area_mm2 == pytest.approx(exp_a, rel=0.0, abs=1e-6)
    assert res.min_second_moment_mm4 == pytest.approx(exp_i, rel=0.0, abs=1e-6)
    assert res.min_section_modulus_mm3 == pytest.approx(exp_z, rel=0.0, abs=1e-6)
    assert res.min_occluso_gingival_height_mm == pytest.approx(h, rel=0.0, abs=1e-6)
    assert res.min_bucco_lingual_width_mm == pytest.approx(w, rel=0.0, abs=1e-6)
    assert res.bottleneck_area_mm2 == pytest.approx(exp_a, rel=0.0, abs=1e-12)
    assert res.bottleneck_second_moment_mm4 == pytest.approx(exp_i, rel=0.0, abs=1e-12)
    assert res.bottleneck_section_modulus_mm3 == pytest.approx(exp_z, rel=0.0, abs=1e-12)
    assert res.connector_status == "PASS"
    assert res.pontic_status == "NOT_EVALUATED"
    assert res.overall_status == "PASS"
    assert res.violations == ()
    assert res.status == "ESTIMATED"
    assert res.review_status == "draft_ai"
    assert res.requires_doctor_confirmation is True


def test_02_eccentric_asymmetric_t_beam_exact_centroid_I_Z() -> None:
    # T-section in (z, y): web [-1, 1] x [0, 3], flange [-3, 3] x [3, 4]
    poly_zy = [
        (-1.0, 0.0), (1.0, 0.0), (1.0, 3.0), (3.0, 3.0),
        (3.0, 4.0), (-3.0, 4.0), (-3.0, 3.0), (-1.0, 3.0),
    ]
    bv, bf = _extrude_polygon_along_x(poly_zy, [0.0, 10.0])
    # Exact analytical properties
    a_web, y_web = 2.0 * 3.0, 1.5
    a_flg, y_flg = 6.0 * 1.0, 3.5
    a_tot = a_web + a_flg  # 12.0
    y_c = (a_web * y_web + a_flg * y_flg) / a_tot  # 2.5
    i_web = 2.0 * (3.0 ** 3) / 12.0 + a_web * ((y_web - y_c) ** 2)
    i_flg = 6.0 * (1.0 ** 3) / 12.0 + a_flg * ((y_flg - y_c) ** 2)
    i_tot = i_web + i_flg  # 17.0
    y_max = max(abs(0.0 - y_c), abs(4.0 - y_c))  # 2.5
    z_exp = i_tot / y_max  # 6.8

    res = evaluate_bridge_connector_and_pontic_qc(
        bv,
        bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(10.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=6.0,
        min_occluso_gingival_height_mm=3.5,
        n_stations=9,
    )
    assert res.min_area_mm2 == pytest.approx(a_tot, abs=1e-9)
    assert res.min_second_moment_mm4 == pytest.approx(i_tot, abs=1e-9)
    assert res.min_section_modulus_mm3 == pytest.approx(z_exp, abs=1e-9)
    assert res.min_occluso_gingival_height_mm == pytest.approx(4.0, abs=1e-9)
    assert res.min_bucco_lingual_width_mm == pytest.approx(6.0, abs=1e-9)
    assert res.bottleneck_centroid_lps[1] == pytest.approx(y_c, abs=1e-9)
    assert res.bottleneck_centroid_lps[2] == pytest.approx(0.0, abs=1e-9)


def test_03_circular_beam_exact_pi_r2_and_pi_r3_over_4() -> None:
    radius = 2.1
    sides = 512
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    poly_zy = [(float(radius * math.cos(t)), float(radius * math.sin(t))) for t in angles]
    bv, bf = _extrude_polygon_along_x(poly_zy, [0.0, 10.0])

    res = evaluate_bridge_connector_and_pontic_qc(
        bv,
        bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(10.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=12.0,
        min_section_modulus_mm3=6.0,
        min_occluso_gingival_height_mm=4.0,
        n_stations=11,
    )
    a_circle = math.pi * (radius ** 2)
    i_circle = math.pi * (radius ** 4) / 4.0
    z_circle = math.pi * (radius ** 3) / 4.0
    # Regular N-gon exact analytic check + circle convergence
    a_ngon = 0.5 * sides * (radius ** 2) * math.sin(2.0 * math.pi / sides)
    assert res.min_area_mm2 == pytest.approx(a_ngon, rel=1e-12, abs=1e-12)
    assert res.min_area_mm2 == pytest.approx(a_circle, rel=1e-4)
    assert res.min_second_moment_mm4 == pytest.approx(i_circle, rel=2e-4)
    assert res.min_section_modulus_mm3 == pytest.approx(z_circle, rel=2e-4)
    assert res.overall_status == "PASS"


def test_04_pinched_hourglass_connector_bottleneck_detection() -> None:
    # Rectangular cross section (w0=5.0, h0=5.0) pinched smoothly to neck (2.0 x 2.5) at x = 6.0 (midpoint).
    base_zy = [(-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)]
    xs = np.linspace(0.0, 12.0, 25)
    scales: List[Tuple[float, float]] = []
    for x in xs:
        u = abs(x - 6.0) / 6.0  # 0 at midpoint, 1 at ends
        sz = 0.4 + 0.6 * (u ** 2)   # width 2.0 at midpoint, 5.0 at ends
        sy = 0.5 + 0.5 * (u ** 2)   # height 2.5 at midpoint, 5.0 at ends
        scales.append((float(sz), float(sy)))
    bv, bf = _extrude_polygon_along_x(base_zy, xs.tolist(), scales)

    # At midpoint station (index 10 of 21, fraction = 11/22 = 0.5): w=2.0, h=2.5 -> A=5.0, Z=2.0*6.25/6=2.083333
    res_fail = evaluate_bridge_connector_and_pontic_qc(
        bv,
        bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=9.0,
        min_section_modulus_mm3=4.0,
        min_occluso_gingival_height_mm=3.0,
        n_stations=21,
    )
    assert res_fail.bottleneck_station_index == 10
    assert res_fail.bottleneck_station_fraction == pytest.approx(0.5, abs=1e-12)
    assert res_fail.min_area_mm2 == pytest.approx(5.0, abs=1e-6)
    assert res_fail.min_second_moment_mm4 == pytest.approx(2.0 * (2.5 ** 3) / 12.0, abs=1e-6)
    assert res_fail.min_section_modulus_mm3 == pytest.approx(2.0 * (2.5 ** 2) / 6.0, abs=1e-6)
    assert res_fail.min_occluso_gingival_height_mm == pytest.approx(2.5, abs=1e-6)
    assert res_fail.min_bucco_lingual_width_mm == pytest.approx(2.0, abs=1e-6)
    assert res_fail.overall_status == "FAIL"
    assert res_fail.violations == (
        "connector_area_below_min",
        "section_modulus_below_min",
        "occluso_gingival_height_below_min",
    )

    # Relax caller thresholds below neck -> PASS (proves zero hardcoded clinical thresholds!)
    res_pass = evaluate_bridge_connector_and_pontic_qc(
        bv,
        bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=4.5,
        min_section_modulus_mm3=2.0,
        min_occluso_gingival_height_mm=2.4,
        n_stations=21,
    )
    assert res_pass.overall_status == "PASS"
    assert res_pass.violations == ()


def test_05_connector_individual_threshold_failures_area_modulus_height() -> None:
    # Beam w=3.0, h=4.0 -> A=12.0, Z=8.0, h=4.0
    bv, bf = _box_mesh((0.0, -2.0, -1.5), (10.0, 2.0, 1.5))

    r_area = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=12.1, min_section_modulus_mm3=7.0, min_occluso_gingival_height_mm=3.0,
    )
    assert r_area.violations == ("connector_area_below_min",)
    assert r_area.overall_status == "FAIL"

    r_mod = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.1, min_occluso_gingival_height_mm=3.0,
    )
    assert r_mod.violations == ("section_modulus_below_min",)
    assert r_mod.overall_status == "FAIL"

    r_height = evaluate_bridge_connector_and_pontic_qc(
        bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=7.0, min_occluso_gingival_height_mm=4.1,
    )
    assert r_height.violations == ("occluso_gingival_height_below_min",)
    assert r_height.overall_status == "FAIL"


def test_06_hollow_tube_beam_exact_annular_area_I_Z() -> None:
    w_out, h_out, w_in, h_in = 4.0, 5.0, 2.0, 3.0
    bv, bf = _hollow_tube_along_x(w_out, h_out, w_in, h_in, 10.0)
    res = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(10.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=10.0,
        min_occluso_gingival_height_mm=4.0,
        n_stations=7,
    )
    exp_a = w_out * h_out - w_in * h_in  # 20 - 6 = 14
    exp_i = (w_out * h_out ** 3 - w_in * h_in ** 3) / 12.0  # (500 - 54) / 12 = 446 / 12
    exp_z = exp_i / (h_out / 2.0)
    assert res.min_area_mm2 == pytest.approx(exp_a, abs=1e-9)
    assert res.min_second_moment_mm4 == pytest.approx(exp_i, abs=1e-9)
    assert res.min_section_modulus_mm3 == pytest.approx(exp_z, abs=1e-9)
    assert res.overall_status == "PASS"


def test_07_tilted_occlusal_axis_orthogonalizes_and_collinear_rejected() -> None:
    bv, bf = _box_mesh((0.0, -2.0, -1.5), (10.0, 2.0, 1.5))
    # Tilted 30 deg toward +X projects cleanly back to (0, 1, 0) in slice plane!
    res = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(10.0, 0.0, 0.0),
        occlusal_axis_lps=(0.5, math.sqrt(3.0) / 2.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=7.0,
        min_occluso_gingival_height_mm=3.5,
    )
    assert res.min_area_mm2 == pytest.approx(12.0, abs=1e-9)
    assert res.min_occluso_gingival_height_mm == pytest.approx(4.0, abs=1e-9)

    for bad_axis in ((1.0, 0.0, 0.0), (-5.0, 0.0, 0.0), (1.0, 1e-6, 0.0), (0.0, 0.0, 0.0)):
        with pytest.raises(BridgeError):
            evaluate_bridge_connector_and_pontic_qc(
                bv, bf,
                span_start_lps=(0.0, 0.0, 0.0),
                span_end_lps=(10.0, 0.0, 0.0),
                occlusal_axis_lps=bad_axis,
                min_connector_area_mm2=10.0,
                min_section_modulus_mm3=7.0,
                min_occluso_gingival_height_mm=3.5,
            )


# ===========================================================================
# 2. Pontic Saddle Relief, Soft-Tissue Compression & Ridge-Lap Overhang QC
# ===========================================================================


def test_08_pontic_hygienic_clearance_pass() -> None:
    # Bridge bottom at y = -1.0; gingiva top at y = -2.2 -> hygienic clearance +1.2 mm, compression 0.0
    bv, bf = _box_mesh((0.0, -1.0, -2.0), (12.0, 3.0, 2.0))
    gv, gf = _box_mesh((-2.0, -6.0, -5.0), (14.0, -2.2, 5.0))
    res = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=8.0,
        min_occluso_gingival_height_mm=3.0,
        gingiva_vertices_lps=gv,
        gingiva_faces=gf,
        max_pontic_compression_mm=0.0,
    )
    assert res.pontic_gingiva_checked is True
    assert res.pontic_min_basal_clearance_mm == pytest.approx(1.2, abs=1e-9)
    assert res.pontic_max_compression_mm == pytest.approx(0.0, abs=1e-12)
    assert res.pontic_ridge_lap_overhang is False
    assert res.pontic_status == "PASS"
    assert res.overall_status == "PASS"


def test_09_pontic_ovate_light_compression_pass_and_threshold_boundary() -> None:
    # Convex circular ovate pontic centered at y = 2.0, r = 2.25 -> lowest point y = -0.25
    # Gingiva flat top at y = 0.0 -> compression = 0.25 mm, convex basal profile (concavity = 0)
    angles = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    poly_zy = [(float(2.25 * math.cos(t)), float(2.0 + 2.25 * math.sin(t))) for t in angles]
    bv, bf = _extrude_polygon_along_x(poly_zy, [0.0, 10.0])
    # Open 2-triangle gingiva surface sheet at y = 0.0
    gv = np.array([[-2.0, 0.0, -5.0], [12.0, 0.0, -5.0], [12.0, 0.0, 5.0], [-2.0, 0.0, 5.0]], dtype=np.float64)
    gf = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)

    res_pass = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 2.0, 0.0),
        span_end_lps=(10.0, 2.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=5.0,
        min_occluso_gingival_height_mm=3.5,
        gingiva_vertices_lps=gv,
        gingiva_faces=gf,
        max_pontic_compression_mm=0.30,
    )
    assert res_pass.pontic_min_basal_clearance_mm == pytest.approx(-0.25, abs=1e-6)
    assert res_pass.pontic_max_compression_mm == pytest.approx(0.25, abs=1e-6)
    assert res_pass.pontic_ridge_lap_overhang is False
    assert res_pass.pontic_status == "PASS"
    assert res_pass.overall_status == "PASS"

    res_fail = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 2.0, 0.0),
        span_end_lps=(10.0, 2.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=5.0,
        min_occluso_gingival_height_mm=3.5,
        gingiva_vertices_lps=gv,
        gingiva_faces=gf,
        max_pontic_compression_mm=0.20,
    )
    assert res_fail.pontic_status == "FAIL"
    assert res_fail.overall_status == "FAIL"
    assert "pontic_compression_exceeds_limit" in res_fail.violations


def test_10_pontic_excessive_gingiva_compression_fail() -> None:
    # Bridge bottom at y = -1.6; gingiva crest at y = -0.5 -> compression = 1.1 mm > 0.3 mm -> FAIL
    bv, bf = _box_mesh((0.0, -1.6, -2.0), (12.0, 3.0, 2.0))
    gv, gf = _box_mesh((-2.0, -5.0, -5.0), (14.0, -0.5, 5.0))
    res = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=8.0,
        min_occluso_gingival_height_mm=3.0,
        gingiva_vertices_lps=gv,
        gingiva_faces=gf,
        max_pontic_compression_mm=0.3,
    )
    assert res.pontic_min_basal_clearance_mm == pytest.approx(-1.1, abs=1e-9)
    assert res.pontic_max_compression_mm == pytest.approx(1.1, abs=1e-9)
    assert res.pontic_status == "FAIL"
    assert res.overall_status == "FAIL"
    assert res.violations == ("pontic_compression_exceeds_limit",)


def test_11_pontic_sharp_gingiva_peak_between_stations_caught() -> None:
    # Flat bridge bottom at y = 0.0; n_stations = 5 -> stations at x = 2, 4, 6, 8, 10.
    # Place sharp gingival pyramid peaking to y = +0.75 at x = 5.0 (midway between stations 4 and 6!).
    bv, bf = _box_mesh((0.0, 0.0, -2.0), (12.0, 4.0, 2.0))
    gv = np.array(
        [
            [4.5, -1.0, -1.0],
            [5.5, -1.0, -1.0],
            [5.5, -1.0, 1.0],
            [4.5, -1.0, 1.0],
            [5.0, 0.75, 0.0],
        ],
        dtype=np.float64,
    )
    gf = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int64)
    res = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 2.0, 0.0),
        span_end_lps=(12.0, 2.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=8.0,
        min_occluso_gingival_height_mm=3.0,
        gingiva_vertices_lps=gv,
        gingiva_faces=gf,
        max_pontic_compression_mm=0.2,
        n_stations=5,
    )
    assert res.pontic_max_compression_mm == pytest.approx(0.75, abs=1e-9)
    assert res.pontic_status == "FAIL"


def test_12_pontic_ridge_lap_saddle_overhang_flagged_even_with_zero_compression() -> None:
    # Concave inverted-U full ridge-lap pontic in (z, y):
    # Buccal skirt [-3, -1.5] drops to y = -1.0, lingual skirt [1.5, 3] drops to y = -1.0,
    # central recess [-1.5, 1.5] arches up to y = +0.4, top at y = 4.4.
    saddle_zy = [
        (-3.0, -1.0), (-1.5, -1.0), (-1.5, 0.4), (1.5, 0.4),
        (1.5, -1.0), (3.0, -1.0), (3.0, 4.4), (-3.0, 4.4),
    ]
    bv, bf = _extrude_polygon_along_x(saddle_zy, [0.0, 12.0])
    # Triangular gingival ridge crest sitting strictly BELOW the pontic (0.2 mm hygienic gap everywhere!)
    # Crest at z=0, y=+0.2; slopes down to y=-2.0 at z=+-1.4 -> zero contact/compression, yet full ridge-lap wrap!
    ridge_zy = [(-1.4, -2.0), (1.4, -2.0), (0.0, 0.2)]
    gv, gf = _extrude_polygon_along_x(ridge_zy, [-1.0, 13.0])

    res = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 2.0, 0.0),
        span_end_lps=(12.0, 2.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=8.0,
        min_occluso_gingival_height_mm=3.0,
        gingiva_vertices_lps=gv,
        gingiva_faces=gf,
        max_pontic_compression_mm=0.3,
        n_stations=11,
    )
    assert res.pontic_min_basal_clearance_mm is not None and res.pontic_min_basal_clearance_mm > 0.0
    assert res.pontic_max_compression_mm == pytest.approx(0.0, abs=1e-12)
    assert res.pontic_basal_concavity_mm == pytest.approx(1.4, abs=1e-6)
    assert res.pontic_ridge_lap_overhang is True
    assert res.pontic_status == "FAIL"
    assert res.overall_status == "FAIL"
    assert res.violations == ("pontic_ridge_lap_overhang",)


def test_13_pontic_partial_args_and_disjoint_gingiva_fail_closed() -> None:
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (10.0, 2.0, 2.0))
    gv, gf = _box_mesh((-1.0, -5.0, -3.0), (11.0, -3.0, 3.0))

    # Gingiva mesh without max_pontic_compression_mm -> fail closed
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
            gingiva_vertices_lps=gv, gingiva_faces=gf, max_pontic_compression_mm=None,
        )
    # max_pontic_compression_mm without gingiva mesh -> fail closed
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
            max_pontic_compression_mm=0.3,
        )
    # Disjoint gingiva off at z in [20, 30] -> zero footprint overlap -> fail closed!
    gv_far, gf_far = _box_mesh((0.0, -5.0, 20.0), (10.0, -3.0, 30.0))
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
            gingiva_vertices_lps=gv_far, gingiva_faces=gf_far, max_pontic_compression_mm=0.3,
        )


# ===========================================================================
# 3. Ti-Base Axial Seating & Chimney Wall / Occlusal Cap Clearance QC
# ===========================================================================


def test_14_tibase_thick_cylinder_crown_pass_exact() -> None:
    cv, cf = _cylinder_z_mesh(radius=4.0, z_lo=0.0, z_hi=8.0, sides=256)
    res = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
        crown_id="CRN-46",
    )
    expected_r = 4.0 * math.cos(math.pi / 256)
    assert res.min_radial_distance_mm == pytest.approx(expected_r, abs=1e-9)
    assert res.min_radial_wall_mm_measured == pytest.approx(expected_r - 2.0, abs=1e-9)
    assert res.min_occlusal_cap_mm_measured == pytest.approx(3.0, abs=1e-9)
    assert res.axial_seating_gap_mm == pytest.approx(0.0, abs=1e-12)
    assert res.axial_seated is True
    assert res.occlusal_disk_covered is True
    assert res.chimney_perforated is False
    assert res.radial_wall_ok is True
    assert res.occlusal_cap_ok is True
    assert res.overall_status == "PASS"
    assert res.violations == ()


def test_15_tibase_box_crown_exact_edge_midpoint_radial_wall() -> None:
    # Box [-3.5, 3.5] x [-3.5, 3.5] x [0, 7.5]: vertices at r = 3.5*sqrt(2) = 4.95,
    # but exact wall thickness at face midpoint is 3.5 - 2.0 = 1.5 mm!
    cv, cf = _box_mesh((-3.5, -3.5, 0.0), (3.5, 3.5, 7.5))
    res = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.5,
        min_occlusal_cap_mm=2.5,
    )
    assert res.min_radial_distance_mm == pytest.approx(3.5, abs=1e-12)
    assert res.min_radial_wall_mm_measured == pytest.approx(1.5, abs=1e-12)
    assert res.min_occlusal_cap_mm_measured == pytest.approx(2.5, abs=1e-12)
    assert res.overall_status == "PASS"


def test_16_tibase_chimney_radial_perforation_narrow_and_shifted_fail() -> None:
    # Case A: narrow crown R = 1.6 < chimney_radius = 2.0 -> radial wall = -0.4 mm (PERFORATION!)
    cv_narrow, cf_narrow = _cylinder_z_mesh(radius=1.6, z_lo=0.0, z_hi=8.0, sides=128)
    r_a = verify_tibase_axial_seating_and_chimney_clearance(
        cv_narrow, cf_narrow,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=0.8,
        min_occlusal_cap_mm=1.0,
    )
    assert r_a.min_radial_wall_mm_measured < 0.0
    assert r_a.min_radial_wall_mm_measured == pytest.approx(1.6 * math.cos(math.pi / 128) - 2.0, abs=1e-6)
    assert r_a.chimney_perforated is True
    assert r_a.radial_wall_ok is False
    assert r_a.overall_status == "FAIL"
    assert "chimney_radial_perforation" in r_a.violations

    # Case B: eccentric shifted crown (center=(1.5, 0), R=3.2 -> near wall at x=-1.7 -> -0.3 mm perforation)
    cv_shift, cf_shift = _cylinder_z_mesh(radius=3.2, z_lo=0.0, z_hi=8.0, sides=256, center_xy=(1.5, 0.0))
    r_b = verify_tibase_axial_seating_and_chimney_clearance(
        cv_shift, cf_shift,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=0.8,
        min_occlusal_cap_mm=1.0,
    )
    assert r_b.min_radial_wall_mm_measured == pytest.approx(-0.3, abs=2e-3)
    assert r_b.chimney_perforated is True
    assert r_b.overall_status == "FAIL"


def test_17_tibase_thin_non_perforated_radial_wall_fail() -> None:
    cv, cf = _box_mesh((-2.4, -2.4, 0.0), (2.4, 2.4, 8.0))
    res = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=0.8,
        min_occlusal_cap_mm=1.5,
    )
    assert res.min_radial_wall_mm_measured == pytest.approx(0.4, abs=1e-12)
    assert res.chimney_perforated is False
    assert res.radial_wall_ok is False
    assert res.occlusal_cap_ok is True
    assert res.overall_status == "FAIL"
    assert res.violations == ("radial_wall_below_min",)


def test_18_tibase_occlusal_perforation_short_crown_and_deep_fossa() -> None:
    # A: short crown stopping at z = 4.4 < chimney_height = 5.0 -> occlusal perforation (-0.6 mm)
    cv_short, cf_short = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 4.4))
    r_short = verify_tibase_axial_seating_and_chimney_clearance(
        cv_short, cf_short,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.0,
    )
    assert r_short.min_occlusal_cap_mm_measured == pytest.approx(-0.6, abs=1e-9)
    assert r_short.chimney_perforated is True
    assert r_short.overall_status == "FAIL"
    assert "chimney_occlusal_perforation" in r_short.violations

    # B: tall outer walls (z = 8.0) with deep central occlusal fossa dipping to z = 4.6 < 5.0!
    cv_fossa, cf_fossa = _cylinder_z_mesh(radius=4.0, z_lo=0.0, z_hi=8.0, sides=64)
    cv_fossa[-1, 2] = 4.6  # top center vertex dips into chimney top!
    r_fossa = verify_tibase_axial_seating_and_chimney_clearance(
        cv_fossa, cf_fossa,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.0,
    )
    assert r_fossa.min_occlusal_cap_mm_measured == pytest.approx(-0.4, abs=1e-9)
    assert r_fossa.chimney_perforated is True
    assert r_fossa.overall_status == "FAIL"

    # C: shallow fossa at z = 5.5 -> cap = 0.5 mm (non-perforated, below 1.2 mm limit)
    cv_shallow, cf_shallow = _cylinder_z_mesh(radius=4.0, z_lo=0.0, z_hi=8.0, sides=64)
    cv_shallow[-1, 2] = 5.5
    r_shallow = verify_tibase_axial_seating_and_chimney_clearance(
        cv_shallow, cf_shallow,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.2,
    )
    assert r_shallow.min_occlusal_cap_mm_measured == pytest.approx(0.5, abs=1e-9)
    assert r_shallow.chimney_perforated is False
    assert r_shallow.occlusal_cap_ok is False
    assert r_shallow.overall_status == "FAIL"
    assert r_shallow.violations == ("occlusal_cap_below_min",)


def test_19_tibase_sloped_occlusal_table_exact_circle_boundary_minimum() -> None:
    # Box [-4, 4] x [-4, 4] whose top plane is tilted: z_top(x) = 7.0 + 0.5 * x.
    # Over chimney top disk r <= 2.0, exact minimum occurs at (-2.0, 0.0) -> z = 6.0 -> cap = 1.000000 mm!
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 7.0))
    for i in range(4, 8):
        cv[i, 2] = 7.0 + 0.5 * cv[i, 0]
    res = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.0,
    )
    assert res.min_occlusal_cap_mm_measured == pytest.approx(1.0, abs=1e-12)
    assert res.overall_status == "PASS"


def test_20_tibase_unseated_floating_crown_and_disjoint_crown_fail() -> None:
    # Floating crown starting at z = 0.8 above Ti-base platform z = 0
    cv_float, cf_float = _box_mesh((-4.0, -4.0, 0.8), (4.0, 4.0, 9.0))
    r_float = verify_tibase_axial_seating_and_chimney_clearance(
        cv_float, cf_float,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_float.axial_seating_gap_mm == pytest.approx(0.8, abs=1e-12)
    assert r_float.axial_seated is False
    assert r_float.chimney_perforated is True
    assert r_float.overall_status == "FAIL"
    assert "axial_seating_gap" in r_float.violations

    # Completely displaced crown off at x in [6, 12]
    cv_far, cf_far = _box_mesh((6.0, -3.0, 0.0), (12.0, 3.0, 8.0))
    r_far = verify_tibase_axial_seating_and_chimney_clearance(
        cv_far, cf_far,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_far.min_radial_distance_mm == pytest.approx(-6.0, abs=1e-9)
    assert r_far.min_radial_wall_mm_measured == pytest.approx(-8.0, abs=1e-9)
    assert r_far.chimney_perforated is True
    assert r_far.occlusal_disk_covered is False
    assert r_far.overall_status == "FAIL"


def test_21_tibase_carved_hollow_crown_pass_and_open_screw_hole_fail() -> None:
    # Hollow carved crown with internal socket cavity R_in=2.05, outer wall R_out=4.0, closed roof z=8.0
    cv_hol, cf_hol = _hollow_tibase_crown_z(4.0, 2.05, 0.0, 5.05, 8.0, sides=128, through_hole=False)
    r_hol = verify_tibase_axial_seating_and_chimney_clearance(
        cv_hol, cf_hol,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.5,
        min_occlusal_cap_mm=2.5,
    )
    expected_r = 4.0 * math.cos(math.pi / 128)
    assert r_hol.min_radial_distance_mm == pytest.approx(expected_r, abs=1e-9)
    assert r_hol.min_occlusal_cap_mm_measured == pytest.approx(8.0 - 5.05, abs=1e-9)
    assert r_hol.occlusal_disk_covered is True
    assert r_hol.chimney_perforated is False
    assert r_hol.overall_status == "PASS"

    # Open screw channel through-hole piercing occlusal cap -> occlusal perforation FAIL!
    cv_hole, cf_hole = _hollow_tibase_crown_z(4.0, 1.2, 0.0, 5.0, 8.0, sides=64, through_hole=True)
    r_hole = verify_tibase_axial_seating_and_chimney_clearance(
        cv_hole, cf_hole,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.5,
        min_occlusal_cap_mm=1.0,
    )
    assert r_hole.occlusal_disk_covered is False
    assert r_hole.chimney_perforated is True
    assert r_hole.overall_status == "FAIL"
    assert "chimney_occlusal_perforation" in r_hole.violations


def test_22_tibase_localized_dent_between_slices_caught_by_3d_triangle_check() -> None:
    # Build a box crown with a single vertex poked inward on the +X face at z = 2.63 (between 21-slice levels!)
    # Box [-4, 4] x [-4, 4] x [0, 8] with +X face subdivided around an inward dent vertex at (2.2, 0.0, 2.63).
    cv_base, cf_base = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    # Replace the two +X faces ([1, 2, 6], [1, 6, 5]) with 4 triangles meeting at dent vertex idx 8 = (2.2, 0, 2.63)
    dent_v = np.array([[2.2, 0.0, 2.63]], dtype=np.float64)
    cv = np.vstack((cv_base, dent_v))
    kept_faces = [f.tolist() for f in cf_base if set(f.tolist()) not in ({1, 2, 6}, {1, 6, 5})]
    kept_faces.extend([[1, 2, 8], [2, 6, 8], [6, 5, 8], [5, 1, 8]])
    cf = np.asarray(kept_faces, dtype=np.int64)

    res = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=0.5,
        min_occlusal_cap_mm=1.0,
    )
    assert res.min_radial_distance_mm == pytest.approx(2.2, abs=1e-9)
    assert res.min_radial_wall_mm_measured == pytest.approx(0.2, abs=1e-9)
    assert res.radial_wall_ok is False
    assert res.overall_status == "FAIL"


# ===========================================================================
# 4. SE(3) 1000 mm Invariance
# ===========================================================================


@pytest.mark.parametrize("seed", [11, 29, 47, 91, 137, 251])
def test_23_bridge_connector_and_pontic_se3_1000mm_invariance(seed: int) -> None:
    # Pinched hourglass bridge + compressing gingiva
    base_zy = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.5), (-2.0, 2.5)]
    xs = np.linspace(0.0, 12.0, 13)
    scales = [(float(0.6 + 0.4 * ((x - 6.0) / 6.0) ** 2), float(0.7 + 0.3 * ((x - 6.0) / 6.0) ** 2)) for x in xs]
    bv, bf = _extrude_polygon_along_x(base_zy, xs.tolist(), scales)
    gv, gf = _box_mesh((-1.0, -5.0, -4.0), (13.0, -1.2, 4.0))

    span_a = np.array([0.0, 0.0, 0.0])
    span_b = np.array([12.0, 0.0, 0.0])
    occ = np.array([0.0, 1.0, 0.0])

    ref = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=span_a, span_end_lps=span_b, occlusal_axis_lps=occ,
        min_connector_area_mm2=8.0, min_section_modulus_mm3=4.0, min_occluso_gingival_height_mm=2.5,
        gingiva_vertices_lps=gv, gingiva_faces=gf, max_pontic_compression_mm=0.1, n_stations=15,
    )

    rot, trans = _se3_transform(seed, translation_mm=1000.0)
    bv_t = _apply_rt(bv, rot, trans)
    gv_t = _apply_rt(gv, rot, trans)
    span_a_t = rot @ span_a + trans
    span_b_t = rot @ span_b + trans
    occ_t = rot @ occ

    got = evaluate_bridge_connector_and_pontic_qc(
        bv_t, bf,
        span_start_lps=span_a_t, span_end_lps=span_b_t, occlusal_axis_lps=occ_t,
        min_connector_area_mm2=8.0, min_section_modulus_mm3=4.0, min_occluso_gingival_height_mm=2.5,
        gingiva_vertices_lps=gv_t, gingiva_faces=gf, max_pontic_compression_mm=0.1, n_stations=15,
    )

    assert got.min_area_mm2 == pytest.approx(ref.min_area_mm2, abs=1e-9)
    assert got.min_second_moment_mm4 == pytest.approx(ref.min_second_moment_mm4, abs=1e-9)
    assert got.min_section_modulus_mm3 == pytest.approx(ref.min_section_modulus_mm3, abs=1e-9)
    assert got.min_occluso_gingival_height_mm == pytest.approx(ref.min_occluso_gingival_height_mm, abs=1e-9)
    assert got.min_bucco_lingual_width_mm == pytest.approx(ref.min_bucco_lingual_width_mm, abs=1e-9)
    assert got.pontic_min_basal_clearance_mm == pytest.approx(ref.pontic_min_basal_clearance_mm, abs=1e-9)
    assert got.pontic_max_compression_mm == pytest.approx(ref.pontic_max_compression_mm, abs=1e-9)
    assert got.bottleneck_station_index == ref.bottleneck_station_index
    assert got.overall_status == ref.overall_status
    expected_centroid_t = rot @ np.asarray(ref.bottleneck_centroid_lps) + trans
    assert np.allclose(got.bottleneck_centroid_lps, expected_centroid_t, atol=1e-9)


@pytest.mark.parametrize("seed", [13, 31, 59, 97, 151, 263])
def test_24_tibase_seating_se3_1000mm_invariance(seed: int) -> None:
    cv, cf = _box_mesh((-3.8, -3.4, 0.0), (3.8, 3.4, 7.2))
    for i in range(4, 8):
        cv[i, 2] = 7.2 + 0.4 * cv[i, 0]
    plat = np.array([0.0, 0.0, 0.0])
    axis = np.array([0.0, 0.0, 1.0])

    ref = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf,
        tibase_platform_lps=plat, tibase_axis_lps=axis,
        chimney_radius_mm=2.0, chimney_height_mm=5.0,
        min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.2,
    )

    rot, trans = _se3_transform(seed, translation_mm=1000.0)
    cv_t = _apply_rt(cv, rot, trans)
    plat_t = rot @ plat + trans
    axis_t = rot @ axis

    got = verify_tibase_axial_seating_and_chimney_clearance(
        cv_t, cf,
        tibase_platform_lps=plat_t, tibase_axis_lps=axis_t,
        chimney_radius_mm=2.0, chimney_height_mm=5.0,
        min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.2,
    )

    assert got.min_radial_distance_mm == pytest.approx(ref.min_radial_distance_mm, abs=1e-9)
    assert got.min_radial_wall_mm_measured == pytest.approx(ref.min_radial_wall_mm_measured, abs=1e-9)
    assert got.min_occlusal_cap_mm_measured == pytest.approx(ref.min_occlusal_cap_mm_measured, abs=1e-9)
    assert got.axial_seating_gap_mm == pytest.approx(ref.axial_seating_gap_mm, abs=1e-9)
    assert got.overall_status == ref.overall_status
    assert got.violations == ref.violations


# ===========================================================================
# 5. Adversarial Validation (bool/np.bool_, UserList/deque, 10**400, 1e200, NaN/Inf, degenerate)
# ===========================================================================


def test_25_reject_bool_np_bool_userlist_deque_in_bridge_qc() -> None:
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (10.0, 2.0, 2.0))
    base = dict(
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(10.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=5.0,
        min_occluso_gingival_height_mm=3.0,
    )

    # Scalar bool / np.bool_
    for k in ("min_connector_area_mm2", "min_section_modulus_mm3", "min_occluso_gingival_height_mm", "n_stations"):
        for bad in (True, False, np.bool_(True), np.bool_(False)):
            kw = dict(base)
            kw[k] = bad
            with pytest.raises(BridgeError):
                evaluate_bridge_connector_and_pontic_qc(bv, bf, **kw)

    # UserList & deque with bool / np.bool_ inside vec3
    for k in ("span_start_lps", "span_end_lps", "occlusal_axis_lps"):
        for bad_vec in (
            UserList([True, 0.0, 0.0]),
            deque([0.0, np.bool_(True), 0.0]),
            np.array([False, 1.0, 0.0], dtype=object),
            np.array([True, False, False], dtype=bool),
        ):
            kw = dict(base)
            kw[k] = bad_vec
            with pytest.raises(BridgeError):
                evaluate_bridge_connector_and_pontic_qc(bv, bf, **kw)

    # UserList & deque containing bool inside vertices & faces
    bad_verts_ul = UserList([deque([True if i == 0 else float(x) for i, x in enumerate(row)]) for row in bv.tolist()])
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(bad_verts_ul, bf, **base)

    bad_faces_dq = deque([UserList([np.bool_(True), int(r[1]), int(r[2])]) if i == 0 else list(r) for i, r in enumerate(bf.tolist())])
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(bv, bad_faces_dq, **base)

    # Valid UserList/deque without bools must still succeed!
    ok_verts = UserList([deque(row) for row in bv.tolist()])
    ok_faces = deque([UserList(row) for row in bf.tolist()])
    ok_res = evaluate_bridge_connector_and_pontic_qc(
        ok_verts,
        ok_faces,
        span_start_lps=UserList([0.0, 0.0, 0.0]),
        span_end_lps=deque([10.0, 0.0, 0.0]),
        occlusal_axis_lps=UserList([0.0, 1.0, 0.0]),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=5.0,
        min_occluso_gingival_height_mm=3.0,
    )
    assert ok_res.overall_status == "PASS"


def test_26_reject_bool_np_bool_userlist_deque_in_tibase_qc() -> None:
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    base = dict(
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.0,
    )

    for k in ("chimney_radius_mm", "chimney_height_mm", "min_radial_wall_mm", "min_occlusal_cap_mm"):
        for bad in (True, False, np.bool_(True)):
            kw = dict(base)
            kw[k] = bad
            with pytest.raises(CrownTiBaseError):
                verify_tibase_axial_seating_and_chimney_clearance(cv, cf, **kw)

    for k in ("tibase_platform_lps", "tibase_axis_lps"):
        for bad_vec in (UserList([0.0, 0.0, True]), deque([0.0, np.bool_(False), 1.0])):
            kw = dict(base)
            kw[k] = bad_vec
            with pytest.raises(CrownTiBaseError):
                verify_tibase_axial_seating_and_chimney_clearance(cv, cf, **kw)

    bad_cv = UserList([deque([np.bool_(False) if (i == 0 and j == 0) else float(x) for j, x in enumerate(row)]) for i, row in enumerate(cv.tolist())])
    with pytest.raises(CrownTiBaseError):
        verify_tibase_axial_seating_and_chimney_clearance(bad_cv, cf, **base)

    bad_cf = deque([UserList([True, int(r[1]), int(r[2])]) if i == 0 else list(r) for i, r in enumerate(cf.tolist())])
    with pytest.raises(CrownTiBaseError):
        verify_tibase_axial_seating_and_chimney_clearance(cv, bad_cf, **base)


def test_27_reject_nan_inf_overflow_10_400_1e200_and_loop_caps() -> None:
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (10.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))

    for bad_num in (float("nan"), float("inf"), float("-inf"), 10 ** 400, -1.0, 0.0):
        with pytest.raises(BridgeError):
            evaluate_bridge_connector_and_pontic_qc(
                bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
                min_connector_area_mm2=bad_num, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
            )
        with pytest.raises(CrownTiBaseError):
            verify_tibase_axial_seating_and_chimney_clearance(
                cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
                chimney_radius_mm=bad_num, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.0,
            )

    # 10**400 and 1e200 inside vertex coordinates and vectors
    for bad_coord in (10 ** 400, 1e200, float("nan"), float("inf")):
        bad_bv = bv.tolist()
        bad_bv[0][0] = bad_coord
        with pytest.raises(BridgeError):
            evaluate_bridge_connector_and_pontic_qc(
                bad_bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
                min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
            )
        bad_cv = cv.tolist()
        bad_cv[0][0] = bad_coord
        with pytest.raises(CrownTiBaseError):
            verify_tibase_axial_seating_and_chimney_clearance(
                bad_cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
                chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.0,
            )

    # Scale 1e100 beam overflows second moment I_occ ~ 1e400 -> cleanly rejected (BridgeError, not inf PASS)
    bv_huge = bv * 1e100
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(
            bv_huge, bf, span_start_lps=(0, 0, 0), span_end_lps=(1e101, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=1.0, min_section_modulus_mm3=1.0, min_occluso_gingival_height_mm=1.0,
        )

    # n_stations loop cap <= 1024
    for bad_n in (0, -1, 1025, 10 ** 6, 5.0, True):
        with pytest.raises(BridgeError):
            evaluate_bridge_connector_and_pontic_qc(
                bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
                min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
                n_stations=bad_n,  # type: ignore[arg-type]
            )


def test_28_reject_open_inverted_empty_and_nonmanifold_meshes() -> None:
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (10.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))

    # Open mesh (drop 1 triangle)
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf[:-1], span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
        )
    with pytest.raises(CrownTiBaseError):
        verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf[:-1], tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.0,
        )

    # Inverted normals (negative signed volume)
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf[:, ::-1], span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
        )
    with pytest.raises(CrownTiBaseError):
        verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf[:, ::-1], tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.0,
        )

    # Empty slice along span (beam ends at x = 5 while span_end = 10)
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(20, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
        )

    # Float faces rejected
    with pytest.raises(BridgeError):
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf.astype(np.float64), span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
        )


# ===========================================================================
# 6. Tamper-Proof, PHI-Free Summary & ReviewGraph Immutability
# ===========================================================================


def _valid_bridge_and_tibase_pair() -> Tuple[BridgeConnectorBiomechanics, TiBaseSeatingQC]:
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    gv, gf = _box_mesh((-1.0, -6.0, -4.0), (13.0, -3.0, 4.0))
    b_qc = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 0.0, 0.0), span_end_lps=(12.0, 0.0, 0.0), occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0,
        gingiva_vertices_lps=gv, gingiva_faces=gf, max_pontic_compression_mm=0.2,
        bridge_id="BRG-34-36",
    )
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    t_qc = verify_tibase_axial_seating_and_chimney_clearance(
        cv, cf,
        tibase_platform_lps=(0.0, 0.0, 0.0), tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0, chimney_height_mm=5.0,
        min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
        crown_id="CRN-34",
    )
    return b_qc, t_qc


def test_29_summary_valid_combinations_and_allow_nan_false() -> None:
    b_pass, t_pass = _valid_bridge_and_tibase_pair()

    # Neither evaluated -> UNKNOWN (never PASS!)
    s_none = bridge_and_tibase_biomechanics_summary()
    assert s_none["overall_status"] == "UNKNOWN"
    assert s_none["bridge_status"] == "NOT_EVALUATED"
    assert s_none["tibase_status"] == "NOT_EVALUATED"
    assert s_none["status"] == "ESTIMATED"
    assert s_none["review_status"] == "draft_ai"
    assert s_none["requires_doctor_confirmation"] is True
    assert s_none["phi_free"] is True
    json.dumps(s_none, allow_nan=False)

    # Both pass
    s_both = bridge_and_tibase_biomechanics_summary(bridge_qc=b_pass, tibase_qc=t_pass)
    assert s_both["overall_status"] == "PASS"
    assert s_both["bridge_status"] == "PASS"
    assert s_both["tibase_status"] == "PASS"
    assert s_both["bridge_count"] == 1
    assert s_both["tibase_count"] == 1
    assert s_both["violations"] == []
    assert s_both["any_chimney_perforated"] is False
    assert s_both["any_ridge_lap_overhang"] is False
    json.dumps(s_both, allow_nan=False)

    # Multi-item list with one failing Ti-base -> overall FAIL
    cv_perf, cf_perf = _box_mesh((-1.5, -1.5, 0.0), (1.5, 1.5, 8.0))
    t_fail = verify_tibase_axial_seating_and_chimney_clearance(
        cv_perf, cf_perf,
        tibase_platform_lps=(0.0, 0.0, 0.0), tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0, chimney_height_mm=5.0,
        min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.5,
        crown_id="CRN-36",
    )
    s_mix = bridge_and_tibase_biomechanics_summary(bridge_qc=[b_pass], tibase_qc=[t_pass, t_fail])
    assert s_mix["overall_status"] == "FAIL"
    assert s_mix["bridge_status"] == "PASS"
    assert s_mix["tibase_status"] == "FAIL"
    assert s_mix["tibase_count"] == 2
    assert s_mix["any_chimney_perforated"] is True
    assert any("CRN-36" in v for v in s_mix["violations"])
    json.dumps(s_mix, allow_nan=False)


def test_30_summary_rejects_forged_subclasses_extra_attrs_and_mutated_fields() -> None:
    b_pass, t_pass = _valid_bridge_and_tibase_pair()

    # 1. Subclass overriding only validate() is blocked at construction;
    #    subclass overriding BOTH __post_init__() and validate() is blocked by summary!
    class _NaiveFakeBridge(BridgeConnectorBiomechanics):
        def validate(self) -> None:
            pass

    class _FakeBridge(BridgeConnectorBiomechanics):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    class _FakeTiBase(TiBaseSeatingQC):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    with pytest.raises(BridgeError):
        _NaiveFakeBridge(**{k: getattr(b_pass, k) for k in b_pass.__dataclass_fields__})

    fb = _FakeBridge(**{k: getattr(b_pass, k) for k in b_pass.__dataclass_fields__})
    ft = _FakeTiBase(**{k: getattr(t_pass, k) for k in t_pass.__dataclass_fields__})
    with pytest.raises(ValueError):
        bridge_and_tibase_biomechanics_summary(bridge_qc=fb)
    with pytest.raises(ValueError):
        bridge_and_tibase_biomechanics_summary(tibase_qc=ft)

    # 2. Instance-shadowed validate + forged PASS on a FAIL bridge (AUDIT-V289 P1-2 attack!)
    bv_small, bf_small = _box_mesh((0.0, -1.0, -1.0), (10.0, 1.0, 1.0))
    b_fail = evaluate_bridge_connector_and_pontic_qc(
        bv_small, bf_small,
        span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
        min_connector_area_mm2=12.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=4.0,
    )
    assert b_fail.overall_status == "FAIL"
    b_forged = replace(b_fail)
    object.__setattr__(b_forged, "validate", lambda: None)
    object.__setattr__(b_forged, "overall_status", "PASS")
    object.__setattr__(b_forged, "connector_status", "PASS")
    object.__setattr__(b_forged, "violations", ())
    with pytest.raises(ValueError):
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_forged)

    # 3. Extra attribute injected via object.__setattr__ on an otherwise valid PASS object
    b_extra = replace(b_pass)
    object.__setattr__(b_extra, "sneaky_flag", True)
    with pytest.raises(ValueError):
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_extra)

    t_extra = replace(t_pass)
    object.__setattr__(t_extra, "validate", lambda: None)
    with pytest.raises(ValueError):
        bridge_and_tibase_biomechanics_summary(tibase_qc=t_extra)

    # 4. Direct field mutations on real dataclass (status, metadata, NaN, bool, arithmetic)
    for attr, bad_val in (
        ("overall_status", "FAIL"),
        ("review_status", "approved"),
        ("status", "CLINICAL_FINAL"),
        ("requires_doctor_confirmation", False),
        ("min_area_mm2", float("nan")),
        ("min_area_mm2", True),
        ("bottleneck_section_modulus_mm3", 9999.0),
        ("pontic_max_compression_mm", 0.5),
    ):
        mut = replace(b_pass)
        object.__setattr__(mut, attr, bad_val)
        with pytest.raises((ValueError, BridgeError)):
            bridge_and_tibase_biomechanics_summary(bridge_qc=mut)

    for attr, bad_val in (
        ("overall_status", "FAIL"),
        ("review_status", "approved"),
        ("requires_doctor_confirmation", False),
        ("min_radial_wall_mm_measured", 99.0),
        ("min_occlusal_cap_mm_measured", float("nan")),
        ("chimney_perforated", True),
        ("axial_seating_gap_mm", 2.0),
    ):
        mut_t = replace(t_pass)
        object.__setattr__(mut_t, attr, bad_val)
        with pytest.raises((ValueError, CrownTiBaseError)):
            bridge_and_tibase_biomechanics_summary(tibase_qc=mut_t)

    # 5. Invalid container types & empty sequence & > 1024 cap
    for bad_arg in ([], (), UserList([b_pass]), deque([b_pass]), {"overall_status": "PASS"}, True, 123):
        with pytest.raises(ValueError):
            bridge_and_tibase_biomechanics_summary(bridge_qc=bad_arg)
    with pytest.raises(ValueError):
        bridge_and_tibase_biomechanics_summary(bridge_qc=[b_pass] * 1025)


@pytest.mark.parametrize(
    ("bad_id", "secret_tokens"),
    [
        ("PatientName: Nguyen Van A", ("Nguyen", "Van A")),
        ("PatientName=Nguyen^Van^A", ("Nguyen", "Van")),
        ("PatientID: PT-12345", ("PT-12345",)),
        ("Bệnh nhân: Trần Văn B", ("Trần", "Văn B")),
        ("Họ tên: Lê Thị C", ("Lê", "Thị C")),
        ("MRN: 88991", ("88991",)),
        ("C:" + "\\Patients\\NguyenVanA\\cbct.dcm", ("NguyenVanA", "Patients")),
        ("D:" + "\\Desktop\\NguyenVanA\\scan.nrrd", ("NguyenVanA", "Desktop")),
        ("~" + "/Desktop/NguyenVanA/cbct.dcm", ("NguyenVanA", "Desktop")),
        ("\\\\clinic-nas\\patients\\NguyenVanA\\cbct.dcm", ("clinic-nas", "NguyenVanA")),
        ("file:" + "///tmp/NguyenVanA/cbct.dcm", ("NguyenVanA", "cbct.dcm")),
        ("/" + "Volumes/ClinicUSB/NguyenVanA.dcm", ("ClinicUSB", "NguyenVanA")),
        ("/" + "var/patients/NguyenVanA/scan.dcm", ("NguyenVanA", "scan.dcm")),
        ("IMP/46-secret", ("46-secret",)),
        ("IMP\\46-secret", ("46-secret",)),
        ("Patient\u200bName: Nguyen Van A", ("Nguyen",)),
        ("IMP\uFF0F46-fullwidth", ("46-fullwidth",)),
        ("0912345678", ("0912345678",)),
        ("patient@clinic.vn", ("patient@clinic.vn",)),
        ("123456789012", ("123456789012",)),
        ("850 HU", ("850 HU",)),
        ("NaN", ()),
    ],
)
def test_31_reject_phi_paths_f06_and_evilstr_zero_echo(
    bad_id: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (10.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    b_pass, t_pass = _valid_bridge_and_tibase_pair()

    with pytest.raises(BridgeError) as exc_b:
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=bad_id,
        )
    for tok in secret_tokens:
        assert tok not in str(exc_b.value)

    with pytest.raises(CrownTiBaseError) as exc_t:
        verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.0,
            crown_id=bad_id,
        )
    for tok in secret_tokens:
        assert tok not in str(exc_t.value)

    # Also test post-hoc mutated ID reaching summary -> rejected with 0 PHI echo!
    b_mut = replace(b_pass)
    object.__setattr__(b_mut, "bridge_id", bad_id)
    with pytest.raises((ValueError, BridgeError)) as exc_sb:
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)
    for tok in secret_tokens:
        assert tok not in str(exc_sb.value)

    t_mut = replace(t_pass)
    object.__setattr__(t_mut, "crown_id", bad_id)
    with pytest.raises((ValueError, CrownTiBaseError)) as exc_st:
        bridge_and_tibase_biomechanics_summary(tibase_qc=t_mut)
    for tok in secret_tokens:
        assert tok not in str(exc_st.value)


def test_32_reject_evilstr_subclasses_and_keep_review_graph_immutable() -> None:
    b_pass, t_pass = _valid_bridge_and_tibase_pair()
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (10.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))

    for bad_str in (_BenignSubStr("BRG-14"), _EvilStr("BRG-14", "PatientName: Secret")):
        with pytest.raises(BridgeError):
            evaluate_bridge_connector_and_pontic_qc(
                bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
                min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
                bridge_id=bad_str,
            )
        with pytest.raises(CrownTiBaseError):
            verify_tibase_axial_seating_and_chimney_clearance(
                cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
                chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.0,
                crown_id=bad_str,
            )
        b_mut = replace(b_pass)
        object.__setattr__(b_mut, "bridge_id", bad_str)
        with pytest.raises((ValueError, BridgeError)):
            bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)

    # ReviewGraph / WorkflowGate 100% immutable across valid and hostile calls
    gate = WorkflowGate()
    before = _graph_snapshot(gate)
    _ = bridge_and_tibase_biomechanics_summary(bridge_qc=b_pass, tibase_qc=t_pass)
    _ = bridge_and_tibase_biomechanics_summary()
    with pytest.raises(ValueError):
        bridge_and_tibase_biomechanics_summary(bridge_qc="invalid")
    assert _graph_snapshot(gate) == before


# ===========================================================================
# 7. Real Cases (real_lower & real_upper) Integration Smoke
# ===========================================================================


@pytest.mark.parametrize(
    ("case_key", "occlusal_sign"),
    [
        ("real_lower", 1.0),
        ("real_upper", -1.0),
    ],
)
def test_33_real_lower_and_real_upper_bridge_and_tibase_qc_smoke(
    case_key: str,
    occlusal_sign: float,
) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in environment")

    bundle = load_real_bundle(bundle_root / case_key)
    assert bundle.case_key == case_key
    shape = bundle.volume_data.shape
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    center_ijk = np.array([shape[2] / 2.0, shape[1] / 2.0, shape[0] / 2.0, 1.0], dtype=np.float64)
    center_lps = (affine @ center_ijk)[:3]

    # Build arch-aligned rigid frame centered at the real CBCT FOV center
    occ_axis = np.array([0.0, 0.0, occlusal_sign], dtype=np.float64)
    span_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    bl_axis = np.cross(span_axis, occ_axis)
    rot_case = np.column_stack((span_axis, occ_axis, bl_axis))
    pose_case = np.eye(4, dtype=np.float64)
    pose_case[:3, :3] = rot_case
    pose_case[:3, 3] = center_lps
    frames.assert_rigid(pose_case)

    # Bridge connector (3.5 mm BL x 4.2 mm OG x 14 mm span) + gingiva 0.5 mm below basal surface
    bv_loc, bf = _box_mesh((0.0, -2.1, -1.75), (14.0, 2.1, 1.75))
    gv_loc, gf = _box_mesh((-1.0, -5.6, -4.0), (15.0, -2.6, 4.0))
    bv_lps = _apply_rt(bv_loc, rot_case, center_lps)
    gv_lps = _apply_rt(gv_loc, rot_case, center_lps)
    span_start = center_lps
    span_end = center_lps + 14.0 * span_axis

    b_qc = evaluate_bridge_connector_and_pontic_qc(
        bv_lps, bf,
        span_start_lps=span_start,
        span_end_lps=span_end,
        occlusal_axis_lps=occ_axis,
        min_connector_area_mm2=12.0,
        min_section_modulus_mm3=9.0,
        min_occluso_gingival_height_mm=3.5,
        gingiva_vertices_lps=gv_lps,
        gingiva_faces=gf,
        max_pontic_compression_mm=0.2,
        n_stations=21,
        bridge_id=f"{case_key.upper()}-BRG",
    )
    assert b_qc.min_area_mm2 == pytest.approx(3.5 * 4.2, abs=1e-6)
    assert b_qc.min_section_modulus_mm3 == pytest.approx(3.5 * (4.2 ** 2) / 6.0, abs=1e-6)
    assert b_qc.pontic_min_basal_clearance_mm == pytest.approx(0.5, abs=1e-6)
    assert b_qc.overall_status == "PASS"

    # Ti-base crown at center_lps aligned along occ_axis
    rot_tb = np.column_stack((span_axis, bl_axis, occ_axis))
    if np.linalg.det(rot_tb) < 0:
        rot_tb[:, 1] *= -1.0
    cv_loc, cf = _cylinder_z_mesh(radius=3.8, z_lo=0.0, z_hi=8.0, sides=128)
    cv_lps = _apply_rt(cv_loc, rot_tb, center_lps)
    t_qc = verify_tibase_axial_seating_and_chimney_clearance(
        cv_lps, cf,
        tibase_platform_lps=center_lps,
        tibase_axis_lps=occ_axis,
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
        crown_id=f"{case_key.upper()}-CRN",
    )
    assert t_qc.overall_status == "PASS"
    assert t_qc.chimney_perforated is False

    # Verify summary & ReviewGraph immutability
    gate = WorkflowGate()
    before = _graph_snapshot(gate)
    summary = bridge_and_tibase_biomechanics_summary(bridge_qc=b_qc, tibase_qc=t_qc)
    assert summary["overall_status"] == "PASS"
    assert summary["status"] == "ESTIMATED"
    assert summary["review_status"] == "draft_ai"
    assert summary["requires_doctor_confirmation"] is True
    assert summary["phi_free"] is True
    json.dumps(summary, allow_nan=False)
    assert _graph_snapshot(gate) == before


def test_34_exact_boundaries_single_station_zero_thresholds_and_tangent_touch() -> None:
    # Single station (n_stations=1) at exact midpoint, tangent pontic touch (clearance=0, max_comp=0) -> PASS
    bv, bf = _box_mesh((0.0, 0.0, -2.0), (10.0, 4.0, 2.0))
    gv, gf = _box_mesh((-1.0, -3.0, -4.0), (11.0, 0.0, 4.0))
    b_tan = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 2.0, 0.0), span_end_lps=(10.0, 2.0, 0.0), occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=16.0, min_section_modulus_mm3=4.0 * 16.0 / 6.0, min_occluso_gingival_height_mm=4.0,
        gingiva_vertices_lps=gv, gingiva_faces=gf, max_pontic_compression_mm=0.0, n_stations=1,
    )
    assert b_tan.n_stations == 1
    assert b_tan.bottleneck_station_index == 0
    assert b_tan.bottleneck_station_fraction == pytest.approx(0.5, abs=1e-12)
    assert b_tan.pontic_min_basal_clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert b_tan.pontic_max_compression_mm == pytest.approx(0.0, abs=1e-12)
    assert b_tan.overall_status == "PASS"

    # Mutating single-station bottleneck != min rejected by summary
    b_bad = replace(b_tan)
    object.__setattr__(b_bad, "bottleneck_area_mm2", 20.0)
    with pytest.raises((ValueError, BridgeError)):
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_bad)

    # Ti-base exact zero wall (r == chimney_radius, min_radial_wall_mm=0.0) -> PASS,
    # whereas 1e-4 mm perforation -> FAIL (chimney_perforated=True)
    cv_zero, cf_zero = _box_mesh((-2.0, -2.0, 0.0), (2.0, 2.0, 5.0))
    t_zero = verify_tibase_axial_seating_and_chimney_clearance(
        cv_zero, cf_zero,
        tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=0.0, min_occlusal_cap_mm=0.0,
    )
    assert t_zero.chimney_perforated is False
    assert t_zero.overall_status == "PASS"

    cv_perf, cf_perf = _box_mesh((-1.9999, -2.0, 0.0), (2.0, 2.0, 5.0))
    t_perf = verify_tibase_axial_seating_and_chimney_clearance(
        cv_perf, cf_perf,
        tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
        chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=0.0, min_occlusal_cap_mm=0.0,
    )
    assert t_perf.chimney_perforated is True
    assert t_perf.overall_status == "FAIL"


def test_35_multi_loop_curved_arch_slice_selects_central_connector() -> None:
    # Two disjoint parallel closed beams in the same mesh: central connector around (y=0, z=0)
    # of size 3.0 x 4.0 (A=12), plus a distant contralateral arch segment at z in [15, 25] (A=40).
    v1, f1 = _box_mesh((0.0, -2.0, -1.5), (10.0, 2.0, 1.5))
    v2, f2 = _box_mesh((0.0, -2.0, 15.0), (10.0, 2.0, 25.0))
    bv = np.vstack((v1, v2))
    bf = np.vstack((f1, f2 + len(v1)))

    res = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(10.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=7.0,
        min_occluso_gingival_height_mm=3.5,
        n_stations=7,
    )
    # Must measure ONLY the central connector around the span axis (A=12.0), NOT the distant arch (A=40.0)!
    assert res.min_area_mm2 == pytest.approx(12.0, abs=1e-9)
    assert res.min_section_modulus_mm3 == pytest.approx(3.0 * 16.0 / 6.0, abs=1e-9)
    assert res.min_bucco_lingual_width_mm == pytest.approx(3.0, abs=1e-9)
    assert res.overall_status == "PASS"


# ===========================================================================
# 8. AUDIT-V291 R2 Regression Suite (P1-1..P1-3, P2-1..P2-4, P3-1..P3-2)
# ===========================================================================


def _asc_crown_mesh(
    r_out: float,
    r_ch: float,
    z_bot: float,
    z_top: float,
    x_bot: float,
    x_top: float,
    *,
    sides: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward cylinder crown pierced by an Angled Screw Channel (ASC) from (x_bot,0,z_bot) to (x_top,0,z_top)."""
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    # 0=outer_bot, 1=outer_top, 2=inner_bot (at x_bot), 3=inner_top (at x_top)
    r0 = np.column_stack((r_out * ca, r_out * sa, np.full(sides, z_bot)))
    r1 = np.column_stack((r_out * ca, r_out * sa, np.full(sides, z_top)))
    r2 = np.column_stack((x_bot + r_ch * ca, r_ch * sa, np.full(sides, z_bot)))
    r3 = np.column_stack((x_top + r_ch * ca, r_ch * sa, np.full(sides, z_top)))
    verts = np.vstack((r0, r1, r2, r3))
    faces: List[List[int]] = []
    for k in range(sides):
        kn = (k + 1) % sides
        # Outer wall (+r outward)
        faces.append([k, kn, sides + kn])
        faces.append([k, sides + kn, sides + k])
        # Tilted inner ASC wall (normal pointing into bore)
        faces.append([2 * sides + k, 3 * sides + kn, 2 * sides + kn])
        faces.append([2 * sides + k, 3 * sides + k, 3 * sides + kn])
        # Bottom annulus (-Z outward)
        faces.append([k, 2 * sides + k, 2 * sides + kn])
        faces.append([k, 2 * sides + kn, kn])
        # Top annulus (+Z outward)
        faces.append([sides + k, sides + kn, 3 * sides + kn])
        faces.append([sides + k, 3 * sides + kn, 3 * sides + k])
    return verts, np.asarray(faces, dtype=np.int64)


def _stepped_overhang_crown(z_exposed: float, z_overhang: float = 8.0, x_split: float = -0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Closed manifold crown spanning [-4,4]x[-4,4] with exposed cap at z_exposed on x in [-4, x_split]
    and tall cusp at z_overhang on x in [x_split, 4], with a single triangle on the lower step."""
    # Extrude L-shaped profile in (x, z) along Y in [-4, 4].
    # CCW profile in (x, z): (-4,0)->(4,0)->(4,z_overhang)->(x_split,z_overhang)->(x_split,z_exposed)->(-4,z_exposed)
    prof_xz = [
        (-4.0, 0.0),
        (4.0, 0.0),
        (4.0, z_overhang),
        (x_split, z_overhang),
        (x_split, z_exposed),
        (-4.0, z_exposed),
    ]
    n_p = len(prof_xz)
    verts_list: List[List[float]] = []
    for y_val in (-4.0, 4.0):
        for x_val, z_val in prof_xz:
            verts_list.append([x_val, y_val, z_val])
    verts = np.asarray(verts_list, dtype=np.float64)
    faces: List[List[int]] = []
    # Side quads between y=-4 (0..n-1) and y=+4 (n..2n-1):
    # At bottom edge (-4,0)->(4,0) (+x), +y x +x = -z (outward!).
    for j in range(n_p):
        jn = (j + 1) % n_p
        faces.append([j, n_p + j, n_p + jn])
        faces.append([j, n_p + jn, jn])
    cap_tris = _ear_clip_2d(prof_xz)
    for a, b, c in cap_tris:
        # CCW in (x, z) has 3D normal +x x +z = -y -> outward on y=-4!
        faces.append([a, b, c])
        # Reverse on y=+4 (+y outward)
        faces.append([n_p + a, n_p + c, n_p + b])
    return verts, np.asarray(faces, dtype=np.int64)


def _cantilever_overhang_crown(z_lower: float, z_gap_top: float = 7.0, z_overhang: float = 8.0, x_split: float = -0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Closed manifold C-shaped crown: solid base [-4,4]x[-4,4]x[0, z_lower], column on x in [2.5, 4] up to z_overhang,
    and cantilevered cusp overhang spanning x in [x_split, 4] at z in [z_gap_top, z_overhang] over an air gap!"""
    # CCW profile in (x, z)
    prof_xz = [
        (-4.0, 0.0),
        (4.0, 0.0),
        (4.0, z_overhang),
        (x_split, z_overhang),
        (x_split, z_gap_top),
        (2.5, z_gap_top),
        (2.5, z_lower),
        (-4.0, z_lower),
    ]
    n_p = len(prof_xz)
    verts = np.asarray([[x, y, z] for y in (-4.0, 4.0) for x, z in prof_xz], dtype=np.float64)
    faces: List[List[int]] = []
    for j in range(n_p):
        jn = (j + 1) % n_p
        faces.append([j, n_p + j, n_p + jn])
        faces.append([j, n_p + jn, jn])
    for a, b, c in _ear_clip_2d(prof_xz):
        faces.append([a, b, c])
        faces.append([n_p + a, n_p + c, n_p + b])
    return verts, np.asarray(faces, dtype=np.int64)


def test_36_p1_1_carved_crown_axial_hangup_and_radial_socket_interference_fail() -> None:
    # Exact AUDIT-V291 P1-1 repro (a): r_out=4.0, r_in=2.05, z_cav_top=3.0 < ch_h=5.0 -> 2.0 mm axial hangup FAIL!
    cv_hang, cf_hang = _hollow_tibase_crown_z(4.0, 2.05, 0.0, 3.0, 8.0, sides=96, through_hole=False)
    r_hang = verify_tibase_axial_seating_and_chimney_clearance(
        cv_hang, cf_hang,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_hang.axial_seating_gap_mm == pytest.approx(2.0, abs=1e-6)
    assert r_hang.axial_seated is False
    assert "axial_seating_gap" in r_hang.violations
    assert r_hang.overall_status == "FAIL"

    # Exact AUDIT-V291 P1-1 repro (b): r_out=4.0, r_in=1.0 < ch_rad=2.0, z_cav_top=5.05 -> 1.0 mm radial collision FAIL!
    cv_col, cf_col = _hollow_tibase_crown_z(4.0, 1.0, 0.0, 5.05, 8.0, sides=96, through_hole=False)
    r_col = verify_tibase_axial_seating_and_chimney_clearance(
        cv_col, cf_col,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_col.socket_radial_interference_mm == pytest.approx(1.0, abs=2e-3)
    assert r_col.axial_seated is False
    assert "socket_radial_interference" in r_col.violations
    assert r_col.overall_status == "FAIL"

    # Both fail cleanly in summary as well!
    summ = bridge_and_tibase_biomechanics_summary(tibase_qc=[r_hang, r_col])
    assert summ["overall_status"] == "FAIL"
    assert summ["tibase_status"] == "FAIL"
    json.dumps(summ, allow_nan=False)


def test_37_p1_2_asc_offcenter_cap_hole_and_overhanging_cusp_fail() -> None:
    # Repro (a): 1.4 mm (r=0.7) Angled Screw Channel starting (0,0,0) exiting (1.6,0,8.0) -> leaves r=0 covered at top!
    cv_asc, cf_asc = _asc_crown_mesh(4.0, 0.7, 0.0, 8.0, 0.0, 1.6, sides=64)
    r_asc = verify_tibase_axial_seating_and_chimney_clearance(
        cv_asc, cf_asc,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_asc.occlusal_disk_covered is False
    assert r_asc.chimney_perforated is True
    assert r_asc.overall_status == "FAIL"

    # Repro (b): Off-center vertical cap through-hole at cx=2.05, r=0.85 (centroid outside ch_rad=2.0,
    # but cuts 0.80 mm into disk r <= 2.0 on x in [1.20, 2.00]!).
    cv_off, cf_off = _asc_crown_mesh(4.0, 0.85, 0.0, 8.0, 2.05, 2.05, sides=64)
    r_off = verify_tibase_axial_seating_and_chimney_clearance(
        cv_off, cf_off,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_off.occlusal_disk_covered is False
    assert r_off.chimney_perforated is True
    assert r_off.overall_status == "FAIL"

    # Repro (c-1): Stepped overhang at z=8 over x>=-0.5 masking exposed 0.21 mm thin cap on x in [-2, -0.5]
    cv_thin, cf_thin = _stepped_overhang_crown(z_exposed=5.21, z_overhang=8.0, x_split=-0.5)
    r_thin = verify_tibase_axial_seating_and_chimney_clearance(
        cv_thin, cf_thin,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_thin.min_occlusal_cap_mm_measured == pytest.approx(0.21, abs=1e-6)
    assert r_thin.occlusal_cap_ok is False
    assert r_thin.overall_status == "FAIL"

    # Repro (c-2): Cantilever overhang at z in [7, 8] over air gap above exposed perforated roof z=4.66!
    cv_cant, cf_cant = _cantilever_overhang_crown(z_lower=4.66, z_gap_top=7.0, z_overhang=8.0, x_split=-0.5)
    r_cant = verify_tibase_axial_seating_and_chimney_clearance(
        cv_cant, cf_cant,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_cant.min_occlusal_cap_mm_measured == pytest.approx(-0.34, abs=1e-6)
    assert r_cant.chimney_perforated is True
    assert r_cant.overall_status == "FAIL"


def test_38_p1_3_between_station_pontic_protrusion_and_6000_vert_sloped_gingiva() -> None:
    # Repro (a): 14 mm span, n_stations=21 -> stations at k*(14/22); x=3.5 sits strictly between stations 5 & 6!
    # Add a downward basal protrusion vertex at (x=3.5, y=-3.0, z=0.0) stabbing 2.0 mm INTO flat gingiva at y=-1.0.
    bv_base, bf_base = _box_mesh((0.0, 0.0, -2.0), (14.0, 4.0, 2.0))
    # Replace bottom face ([0, 1, 5], [0, 5, 4]) with 4 triangles meeting at protrusion vertex idx 8 = (3.5, -3.0, 0.0)
    bv = np.vstack((bv_base, np.array([[3.5, -3.0, 0.0]], dtype=np.float64)))
    kept_f = [f.tolist() for f in bf_base if set(f.tolist()) not in ({0, 1, 5}, {0, 5, 4})]
    kept_f.extend([[0, 1, 8], [1, 5, 8], [5, 4, 8], [4, 0, 8]])
    bf = np.asarray(kept_f, dtype=np.int64)
    # Flat gingiva surface at y = -1.0 (coarse 2-triangle quad)
    gv_flat = np.array([[-1.0, -1.0, -4.0], [15.0, -1.0, -4.0], [15.0, -1.0, 4.0], [-1.0, -1.0, 4.0]], dtype=np.float64)
    gf_flat = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)

    r_prot = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 2.0, 0.0),
        span_end_lps=(14.0, 2.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=5.0,
        min_occluso_gingival_height_mm=3.0,
        gingiva_vertices_lps=gv_flat,
        gingiva_faces=gf_flat,
        max_pontic_compression_mm=0.2,
        n_stations=21,
    )
    assert r_prot.pontic_max_compression_mm == pytest.approx(2.0, abs=1e-6)
    assert r_prot.pontic_status == "FAIL"
    assert r_prot.overall_status == "FAIL"

    # Repro (b): Dense 6000-vertex sloped gingiva where distal side has higher global y,
    # while a mesial spike penetrates 2.0 mm into a sloped bridge basal surface (old argpartition dropped it!).
    # Sloped bridge: bottom y_bridge(x) = -2.0 + 0.5 * x (mesial x=0 -> y=-2.0, distal x=12 -> y=+4.0)
    bv_slp, bf_slp = _box_mesh((0.0, -2.0, -2.0), (12.0, 2.0, 2.0))
    for idx_v in range(len(bv_slp)):
        bv_slp[idx_v, 1] += 0.5 * bv_slp[idx_v, 0]
    # 120 x 50 = 6000 vertices on sloped gingiva y_g(x) = y_bridge(x) - 0.5 (0.5 mm clearance everywhere)
    # EXCEPT a sharp mesial peak at x=1.5, z=0 rising +2.0 mm ABOVE y_bridge(1.5)!
    nx_g, nz_g = 120, 50
    gx = np.linspace(0.2, 11.8, nx_g)
    gz = np.linspace(-1.8, 1.8, nz_g)
    gxx, gzz = np.meshgrid(gx, gz, indexing="ij")
    gyy = (-2.0 + 0.5 * gxx) - 0.5
    # Inject 2.0 mm mesial penetration at one mesial grid vertex (low global y ~ -2.0 + 0.75 + 2.0 = 0.75,
    # strictly lower than distal >4096 vertices at y in [1.0, 3.5]!)
    i_peak, j_peak = 13, 25
    gyy[i_peak, j_peak] = (-2.0 + 0.5 * gxx[i_peak, j_peak]) + 2.0
    gv_dense = np.column_stack((gxx.ravel(), gyy.ravel(), gzz.ravel()))
    gf_list: List[List[int]] = []
    for ix in range(nx_g - 1):
        for iz in range(nz_g - 1):
            a = ix * nz_g + iz
            b = (ix + 1) * nz_g + iz
            c = (ix + 1) * nz_g + (iz + 1)
            d = ix * nz_g + (iz + 1)
            gf_list.append([a, c, b])
            gf_list.append([a, d, c])
    gf_dense = np.asarray(gf_list, dtype=np.int64)

    r_dense = evaluate_bridge_connector_and_pontic_qc(
        bv_slp, bf_slp,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(12.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=5.0,
        min_occluso_gingival_height_mm=3.0,
        gingiva_vertices_lps=gv_dense,
        gingiva_faces=gf_dense,
        max_pontic_compression_mm=0.2,
        n_stations=11,
    )
    assert r_dense.pontic_max_compression_mm == pytest.approx(2.0, abs=1e-6)
    assert r_dense.pontic_status == "FAIL"
    assert r_dense.overall_status == "FAIL"


def test_39_p2_1_tangent_cusp_vertex_at_exact_station_x_succeeds() -> None:
    # Single-component closed beam from x=0 to x=10 with a raised cusp pyramid on its top face
    # whose apex sits at exact midpoint station x = 5.0 (n_stations=9 -> station index 4 is x=5.0!).
    bv_base, bf_base = _box_mesh((0.0, -2.0, -2.0), (10.0, 2.0, 2.0))
    # Replace top face ([2, 3, 7], [2, 7, 6]) with a pyramid peaking at (5.0, 3.0, 0.0)
    bv = np.vstack((bv_base, np.array([[5.0, 3.0, 0.0]], dtype=np.float64)))
    kept = [f.tolist() for f in bf_base if set(f.tolist()) not in ({2, 3, 7}, {2, 7, 6})]
    kept.extend([[2, 3, 8], [3, 7, 8], [7, 6, 8], [6, 2, 8]])
    bf = np.asarray(kept, dtype=np.int64)

    res = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(10.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=12.0,
        min_section_modulus_mm3=8.0,
        min_occluso_gingival_height_mm=3.5,
        n_stations=9,
    )
    assert res.min_area_mm2 >= 16.0 - 1e-6
    assert res.overall_status == "PASS"


def test_40_p2_2_inner_antirotation_keyway_passes_and_huge_magnitudes_fail_closed() -> None:
    # Part (a): Carved crown with r_out=4.5 and inner socket r_in>=2.15 having an anti-rotation
    # keyway notch protruding outward to r=2.7 with beveled flanks (so dot(n, r_mid) > 0 on a flank!).
    sides = 64
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    # Modulate inner radius with an outward anti-rotation keyway groove: r_in in [2.15, 2.75]
    r_in_arr = np.full(sides, 2.15, dtype=np.float64)
    r_in_arr[0:5] = np.array([2.45, 2.75, 2.75, 2.75, 2.45])
    r0 = np.column_stack((4.5 * ca, 4.5 * sa, np.full(sides, 0.0)))
    r1 = np.column_stack((4.5 * ca, 4.5 * sa, np.full(sides, 8.0)))
    r2 = np.column_stack((r_in_arr * ca, r_in_arr * sa, np.full(sides, 0.0)))
    r3 = np.column_stack((r_in_arr * ca, r_in_arr * sa, np.full(sides, 5.05)))
    top_c = np.array([[0.0, 0.0, 8.0]], dtype=np.float64)
    cav_c = np.array([[0.0, 0.0, 5.05]], dtype=np.float64)
    cv_kw = np.vstack((r0, r1, r2, r3, top_c, cav_c))
    i_tc, i_cc = 4 * sides, 4 * sides + 1
    faces_kw: List[List[int]] = []
    for k in range(sides):
        kn = (k + 1) % sides
        faces_kw.append([k, kn, sides + kn])
        faces_kw.append([k, sides + kn, sides + k])
        faces_kw.append([2 * sides + k, 3 * sides + kn, 2 * sides + kn])
        faces_kw.append([2 * sides + k, 3 * sides + k, 3 * sides + kn])
        faces_kw.append([k, 2 * sides + k, 2 * sides + kn])
        faces_kw.append([k, 2 * sides + kn, kn])
        faces_kw.append([i_tc, sides + k, sides + kn])
        faces_kw.append([i_cc, 3 * sides + kn, 3 * sides + k])
    cf_kw = np.asarray(faces_kw, dtype=np.int64)

    r_kw = verify_tibase_axial_seating_and_chimney_clearance(
        cv_kw, cf_kw,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.5,
        min_occlusal_cap_mm=2.0,
    )
    assert r_kw.min_radial_wall_mm_measured == pytest.approx(4.5 * math.cos(math.pi / sides) - 2.0, abs=1e-6)
    assert r_kw.socket_radial_interference_mm == pytest.approx(0.0, abs=1e-12)
    assert r_kw.axial_seated is True
    assert r_kw.overall_status == "PASS"

    # Part (b): Huge finite chimney_radius_mm (1e155, 1e200) & platform (1e155, 0, 0) raise CrownTiBaseError (never OverflowError!)
    cv_box, cf_box = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    for huge_r in (1e155, 1e200):
        with pytest.raises(CrownTiBaseError):
            verify_tibase_axial_seating_and_chimney_clearance(
                cv_box, cf_box,
                tibase_platform_lps=(0.0, 0.0, 0.0),
                tibase_axis_lps=(0.0, 0.0, 1.0),
                chimney_radius_mm=huge_r,
                chimney_height_mm=5.0,
                min_radial_wall_mm=1.0,
                min_occlusal_cap_mm=1.0,
            )
    with pytest.raises(CrownTiBaseError):
        verify_tibase_axial_seating_and_chimney_clearance(
            cv_box, cf_box,
            tibase_platform_lps=(1e155, 0.0, 0.0),
            tibase_axis_lps=(0.0, 0.0, 1.0),
            chimney_radius_mm=2.0,
            chimney_height_mm=5.0,
            min_radial_wall_mm=1.0,
            min_occlusal_cap_mm=1.0,
        )


def test_41_p2_3_tilted_concave_ridge_lap_saddle_over_sloped_ridge_flagged() -> None:
    # Tilted concave ridge-lap saddle in (z, y):
    # Buccal rim at (-3.0, -1.5), lingual rim at (+3.0, -0.3) -> supporting chord at z=0 is y=-0.9.
    # Central arch recess rises +0.4 mm ABOVE chord to y=-0.5 (horizontal max(left, right)=-0.3 > -0.5!).
    tilted_saddle_zy = [
        (-3.0, -1.5),
        (0.0, -0.5),
        (3.0, -0.3),
        (3.0, 4.0),
        (-3.0, 4.0),
    ]
    bv, bf = _extrude_polygon_along_x(tilted_saddle_zy, [0.0, 12.0])
    # Sloped gingival ridge crest sitting strictly BELOW pontic (0.2 mm clearance -> ZERO compression!),
    # yet protruding above the buccal-lingual rim chord (-0.9) to y = -0.7 at z = 0!
    ridge_zy = [(-3.0, -2.5), (3.0, -2.5), (3.0, -0.5), (0.0, -0.7), (-3.0, -1.7)]
    gv, gf = _extrude_polygon_along_x(ridge_zy, [-1.0, 13.0])

    res = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=(0.0, 2.0, 0.0),
        span_end_lps=(12.0, 2.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=10.0,
        min_section_modulus_mm3=8.0,
        min_occluso_gingival_height_mm=3.0,
        gingiva_vertices_lps=gv,
        gingiva_faces=gf,
        max_pontic_compression_mm=0.3,
        n_stations=11,
    )
    assert res.pontic_min_basal_clearance_mm is not None and res.pontic_min_basal_clearance_mm > 0.0
    assert res.pontic_max_compression_mm == pytest.approx(0.0, abs=1e-12)
    assert res.pontic_basal_concavity_mm == pytest.approx(0.4 * 6.0 / math.hypot(6.0, 1.2), abs=1e-6)
    assert res.pontic_ridge_lap_overhang is True
    assert res.pontic_status == "FAIL"
    assert res.overall_status == "FAIL"
    assert res.violations == ("pontic_ridge_lap_overhang",)


@pytest.mark.parametrize(
    ("phi_id", "secret_tokens"),
    [
        ("BRG-PatientName: Nguyen Van A", ("Nguyen", "Van A")),
        ("BRG_PatientName=NguyenVanA", ("NguyenVanA",)),
        ("CASE-MRN:88991", ("88991",)),
        ("ID-BN:TranVanB", ("TranVanB",)),
        ("Benh_Nhan: Tran Van B", ("Tran", "Van B")),
        ("Ho_Ten: Le Thi C", ("Le Thi C",)),
        ("BRG:PatientName:Nguyen", ("Nguyen",)),
        ("Ngay_Sinh: 1985-04-12", ("1985",)),
        ("CASE-DOB=1990-01-01", ("1990",)),
    ],
)
def test_42_p2_4_prefixed_and_underscored_phi_markers_blocked_zero_echo(
    phi_id: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    bv, bf = _box_mesh((0.0, -2.0, -2.0), (10.0, 2.0, 2.0))
    cv, cf = _box_mesh((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    b_pass, t_pass = _valid_bridge_and_tibase_pair()

    with pytest.raises(BridgeError) as eb:
        evaluate_bridge_connector_and_pontic_qc(
            bv, bf, span_start_lps=(0, 0, 0), span_end_lps=(10, 0, 0), occlusal_axis_lps=(0, 1, 0),
            min_connector_area_mm2=10.0, min_section_modulus_mm3=5.0, min_occluso_gingival_height_mm=3.0,
            bridge_id=phi_id,
        )
    for tok in secret_tokens:
        assert tok not in str(eb.value)

    with pytest.raises(CrownTiBaseError) as et:
        verify_tibase_axial_seating_and_chimney_clearance(
            cv, cf, tibase_platform_lps=(0, 0, 0), tibase_axis_lps=(0, 0, 1),
            chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=1.0, min_occlusal_cap_mm=1.0,
            crown_id=phi_id,
        )
    for tok in secret_tokens:
        assert tok not in str(et.value)

    b_mut = replace(b_pass)
    object.__setattr__(b_mut, "bridge_id", phi_id)
    with pytest.raises((ValueError, BridgeError)) as esb:
        bridge_and_tibase_biomechanics_summary(bridge_qc=b_mut)
    for tok in secret_tokens:
        assert tok not in str(esb.value)

    t_mut = replace(t_pass)
    object.__setattr__(t_mut, "crown_id", phi_id)
    with pytest.raises((ValueError, CrownTiBaseError)) as est:
        bridge_and_tibase_biomechanics_summary(tibase_qc=t_mut)
    for tok in secret_tokens:
        assert tok not in str(est.value)


def test_43_p3_1_contradictory_structs_rejected_across_validate_and_summary() -> None:
    b_pass, t_pass = _valid_bridge_and_tibase_pair()

    # 1. Bridge concavity == 0.0 with ridge_lap_overhang == True -> rejected
    with pytest.raises(BridgeError):
        replace(
            b_pass,
            pontic_basal_concavity_mm=0.0,
            pontic_ridge_lap_overhang=True,
            pontic_status="FAIL",
            overall_status="FAIL",
            violations=("pontic_ridge_lap_overhang",),
        )

    # 2. Bridge A = 1000 > h * w = 16 -> rejected
    with pytest.raises(BridgeError):
        replace(b_pass, bottleneck_area_mm2=1000.0)

    # 3. Failing global min_area (9.0 < req 10.0) with passing bottleneck (16.0 >= 10.0) -> rejected
    with pytest.raises(BridgeError):
        replace(
            b_pass,
            min_area_mm2=9.0,
            connector_area_ok=False,
            connector_status="FAIL",
            overall_status="FAIL",
            violations=("connector_area_below_min",),
        )

    # 4. Overflow bypass of Z <= 2*I/h at 1e308 -> rejected by Fraction check
    with pytest.raises(BridgeError):
        replace(
            b_pass,
            min_second_moment_mm4=1e308,
            bottleneck_second_moment_mm4=1e308,
            min_section_modulus_mm3=3e308,
            bottleneck_section_modulus_mm3=3e308,
            min_occluso_gingival_height_mm=1.0,
            bottleneck_height_mm=1.0,
            required_occluso_gingival_height_mm=1.0,
        )

    # 5. Ti-base abs_tol=1e-12 sign-flip PASS forgery (min_r - ch_rad = -4e-13 < 0, wall = 0.0) -> rejected
    with pytest.raises(CrownTiBaseError):
        replace(
            t_pass,
            chimney_radius_mm=2.0,
            min_radial_distance_mm=2.0 - 4e-13,
            min_radial_wall_mm_measured=0.0,
            required_radial_wall_mm=0.0,
            chimney_perforated=False,
            radial_wall_ok=True,
            overall_status="PASS",
            violations=(),
        )

    # 6. Ti-base axial_seating_gap = 10 > ch_h = 5 with chimney_perforated = False -> rejected
    with pytest.raises(CrownTiBaseError):
        replace(
            t_pass,
            axial_seating_gap_mm=10.0,
            axial_seated=False,
            chimney_perforated=False,
            overall_status="FAIL",
            violations=("axial_seating_gap",),
        )

    # 7. Post-hoc mutated socket_radial_interference_mm bypasses validate? Rejected by summary!
    t_mut = replace(t_pass)
    object.__setattr__(t_mut, "socket_radial_interference_mm", 0.5)
    with pytest.raises((ValueError, CrownTiBaseError)):
        bridge_and_tibase_biomechanics_summary(tibase_qc=t_mut)


def test_44_p3_2_uniform_prism_se3_1000mm_bottleneck_station_stable() -> None:
    bv, bf = _box_mesh((0.0, -2.0, -1.5), (12.0, 2.0, 1.5))
    span_a = np.array([0.0, 0.0, 0.0])
    span_b = np.array([12.0, 0.0, 0.0])
    occ = np.array([0.0, 1.0, 0.0])

    ref = evaluate_bridge_connector_and_pontic_qc(
        bv, bf,
        span_start_lps=span_a, span_end_lps=span_b, occlusal_axis_lps=occ,
        min_connector_area_mm2=10.0, min_section_modulus_mm3=6.0, min_occluso_gingival_height_mm=3.0,
        n_stations=21,
    )
    assert ref.bottleneck_station_index == 0

    for seed in range(1, 16):
        rot, trans = _se3_transform(seed + 900, translation_mm=1000.0)
        got = evaluate_bridge_connector_and_pontic_qc(
            _apply_rt(bv, rot, trans), bf,
            span_start_lps=rot @ span_a + trans,
            span_end_lps=rot @ span_b + trans,
            occlusal_axis_lps=rot @ occ,
            min_connector_area_mm2=10.0, min_section_modulus_mm3=6.0, min_occluso_gingival_height_mm=3.0,
            n_stations=21,
        )
        assert got.bottleneck_station_index == ref.bottleneck_station_index == 0
        expected_c = rot @ np.asarray(ref.bottleneck_centroid_lps) + trans
        assert np.linalg.norm(np.asarray(got.bottleneck_centroid_lps) - expected_c) < 1e-9


# ===========================================================================
# 9. AUDIT-V291R R3 Regression Suite (P1-1, P1-2, P2-1, P3-1)
# ===========================================================================


def _carved_crown_with_asc_mesh(
    r_out: float,
    r_in: float,
    r_ch: float,
    z_bot: float,
    z_cav_top: float,
    z_knee: float,
    z_top: float,
    x_exit: float,
    *,
    sides: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward manifold carved Ti-base crown pierced by a straight or counterbored ASC."""
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    rings: List[np.ndarray] = [
        np.column_stack((r_out * ca, r_out * sa, np.full(sides, z_bot))),       # 0: outer_bot
        np.column_stack((r_out * ca, r_out * sa, np.full(sides, z_top))),       # 1: outer_top
        np.column_stack((r_in * ca, r_in * sa, np.full(sides, z_bot))),         # 2: sock_bot
        np.column_stack((r_in * ca, r_in * sa, np.full(sides, z_cav_top))),     # 3: sock_top
        np.column_stack((r_ch * ca, r_ch * sa, np.full(sides, z_cav_top))),     # 4: asc_base
    ]
    has_knee = z_knee > z_cav_top + 1e-9
    if has_knee:
        rings.append(np.column_stack((r_ch * ca, r_ch * sa, np.full(sides, z_knee))))  # 5: asc_knee
    idx_exit = len(rings)
    rings.append(np.column_stack((x_exit + r_ch * ca, r_ch * sa, np.full(sides, z_top))))
    verts = np.vstack(rings)

    faces: List[List[int]] = []
    for k in range(sides):
        kn = (k + 1) % sides
        # Outer wall (+r)
        faces.append([k, kn, sides + kn])
        faces.append([k, sides + kn, sides + k])
        # Bottom cervical annulus (-z)
        faces.append([k, 2 * sides + k, 2 * sides + kn])
        faces.append([k, 2 * sides + kn, kn])
        # Inner socket wall (-r)
        faces.append([2 * sides + k, 3 * sides + kn, 2 * sides + kn])
        faces.append([2 * sides + k, 3 * sides + k, 3 * sides + kn])
        # Socket roof annulus (-z)
        faces.append([3 * sides + k, 4 * sides + k, 4 * sides + kn])
        faces.append([3 * sides + k, 4 * sides + kn, 3 * sides + kn])
        # ASC bore wall(s) (inward into bore)
        if has_knee:
            faces.append([4 * sides + k, 5 * sides + kn, 4 * sides + kn])
            faces.append([4 * sides + k, 5 * sides + k, 5 * sides + kn])
            r_prev = 5
        else:
            r_prev = 4
        faces.append([r_prev * sides + k, idx_exit * sides + kn, r_prev * sides + kn])
        faces.append([r_prev * sides + k, idx_exit * sides + k, idx_exit * sides + kn])
        # Top occlusal annulus (+z)
        faces.append([sides + k, sides + kn, idx_exit * sides + kn])
        faces.append([sides + k, idx_exit * sides + kn, idx_exit * sides + k])
    return verts, np.asarray(faces, dtype=np.int64)


def _carved_crown_with_open_side_cap_slot(
    r_out: float,
    r_in: float,
    z_bot: float,
    z_cav_top: float,
    z_top: float,
    slot_r_inner: float,
    slot_half_w: float,
    *,
    sides: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight outward manifold carved crown with an open-side vertical cap slot
    cutting from outer wall straight into the chimney socket on r in [slot_r_inner, r_out],
    |y| <= slot_half_w, z in [z_cav_top, z_top]."""
    th_out = math.asin(slot_half_w / r_out)
    th_in = math.asin(slot_half_w / r_in)
    ang_out = np.linspace(th_out, 2.0 * math.pi - th_out, sides)
    ang_in = np.linspace(th_in, 2.0 * math.pi - th_in, sides)
    out_xy = [(r_out * math.cos(a), r_out * math.sin(a)) for a in ang_out]
    in_xy = [(r_in * math.cos(a), r_in * math.sin(a)) for a in ang_in]
    # Exact endpoints on y = +-slot_half_w
    x_out = math.sqrt(r_out * r_out - slot_half_w * slot_half_w)
    x_in = math.sqrt(r_in * r_in - slot_half_w * slot_half_w)
    out_xy[0] = (x_out, slot_half_w)
    out_xy[-1] = (x_out, -slot_half_w)
    in_xy[0] = (x_in, slot_half_w)
    in_xy[-1] = (x_in, -slot_half_w)

    s_neg = (slot_r_inner, -slot_half_w)
    s_pos = (slot_r_inner, slot_half_w)

    verts_list: List[List[float]] = []

    def _add_v(x: float, y: float, z: float) -> int:
        idx = len(verts_list)
        verts_list.append([x, y, z])
        return idx

    # Lower band vertices (z_bot and z_cav_top)
    ob = [_add_v(x, y, z_bot) for x, y in out_xy]
    om = [_add_v(x, y, z_cav_top) for x, y in out_xy]
    ib = [_add_v(x, y, z_bot) for x, y in in_xy]
    im = [_add_v(x, y, z_cav_top) for x, y in in_xy]
    # Slot inner back-wall vertices at z_cav_top
    sm_neg = _add_v(s_neg[0], s_neg[1], z_cav_top)
    sm_pos = _add_v(s_pos[0], s_pos[1], z_cav_top)

    # Upper polygon (CCW): out_xy[0..sides-1], in_xy[-1], s_neg, s_pos, in_xy[0]
    up_xy = list(out_xy) + [in_xy[-1], s_neg, s_pos, in_xy[0]]
    up_m_ids = list(om) + [im[-1], sm_neg, sm_pos, im[0]]
    up_t_ids = [_add_v(x, y, z_top) for x, y in up_xy]

    faces: List[List[int]] = []
    # Lower outer wall (+r) & inner socket wall (-r) & bottom annulus (-z)
    for k in range(sides):
        kn = (k + 1) % sides
        faces.append([ob[k], ob[kn], om[kn]])
        faces.append([ob[k], om[kn], om[k]])
        faces.append([ib[k], im[kn], ib[kn]])
        faces.append([ib[k], im[k], im[kn]])
        faces.append([ob[k], ib[k], ib[kn]])
        faces.append([ob[k], ib[kn], ob[kn]])

    # Upward step ledge at z_cav_top spanning the mouth of the slot (+z)
    faces.append([im[-1], om[-1], om[0]])
    faces.append([im[-1], om[0], im[0]])

    # Downward cavity roof at z_cav_top (-z): CCW loop in_xy[0..sides-1] -> s_neg -> s_pos
    cav_xy = list(in_xy) + [s_neg, s_pos]
    cav_ids = list(im) + [sm_neg, sm_pos]
    for a, b, c in _ear_clip_2d(cav_xy):
        faces.append([cav_ids[a], cav_ids[c], cav_ids[b]])

    # Upper vertical exterior + slot wall (z_cav_top -> z_top)
    n_up = len(up_xy)
    for k in range(n_up):
        kn = (k + 1) % n_up
        faces.append([up_m_ids[k], up_m_ids[kn], up_t_ids[kn]])
        faces.append([up_m_ids[k], up_t_ids[kn], up_t_ids[k]])

    # Top occlusal cap at z_top (+z)
    for a, b, c in _ear_clip_2d(up_xy):
        faces.append([up_t_ids[a], up_t_ids[b], up_t_ids[c]])

    return np.asarray(verts_list, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _domed_crown_mesh(
    r_out: float,
    z_bot: float,
    z_shoulder: float,
    z_top: float,
    *,
    r_in: Optional[float] = None,
    z_cav_top: Optional[float] = None,
    sides: int = 48,
    dome_rings: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward manifold smooth domed crown (solid or carved hollow Ti-base socket)."""
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    rings: List[np.ndarray] = [
        np.column_stack((r_out * ca, r_out * sa, np.full(sides, z_bot))),
        np.column_stack((r_out * ca, r_out * sa, np.full(sides, z_shoulder))),
    ]
    h_dome = z_top - z_shoulder
    for j in range(1, dome_rings):
        phi = (0.5 * math.pi) * (float(j) / float(dome_rings))
        rj = r_out * math.cos(phi)
        zj = z_shoulder + h_dome * math.sin(phi)
        rings.append(np.column_stack((rj * ca, rj * sa, np.full(sides, zj))))
    n_outer_rings = len(rings)
    verts_list = list(rings)
    apex_idx = n_outer_rings * sides
    verts_list.append(np.array([[0.0, 0.0, z_top]], dtype=np.float64))

    faces: List[List[int]] = []
    # Outer vertical + dome strips
    for r_idx in range(n_outer_rings - 1):
        b0 = r_idx * sides
        b1 = (r_idx + 1) * sides
        for k in range(sides):
            kn = (k + 1) % sides
            faces.append([b0 + k, b0 + kn, b1 + kn])
            faces.append([b0 + k, b1 + kn, b1 + k])
    # Apex cap
    top_ring_base = (n_outer_rings - 1) * sides
    for k in range(sides):
        kn = (k + 1) % sides
        faces.append([top_ring_base + k, top_ring_base + kn, apex_idx])

    if r_in is None:
        bot_c_idx = apex_idx + 1
        verts_list.append(np.array([[0.0, 0.0, z_bot]], dtype=np.float64))
        for k in range(sides):
            kn = (k + 1) % sides
            faces.append([bot_c_idx, kn, k])
    else:
        assert z_cav_top is not None
        sock_bot_base = apex_idx + 1
        sock_top_base = sock_bot_base + sides
        cav_c_idx = sock_top_base + sides
        verts_list.append(np.column_stack((r_in * ca, r_in * sa, np.full(sides, z_bot))))
        verts_list.append(np.column_stack((r_in * ca, r_in * sa, np.full(sides, z_cav_top))))
        verts_list.append(np.array([[0.0, 0.0, z_cav_top]], dtype=np.float64))
        for k in range(sides):
            kn = (k + 1) % sides
            # Bottom annulus (-z)
            faces.append([k, sock_bot_base + k, sock_bot_base + kn])
            faces.append([k, sock_bot_base + kn, kn])
            # Inner socket wall (-r)
            faces.append([sock_bot_base + k, sock_top_base + kn, sock_bot_base + kn])
            faces.append([sock_bot_base + k, sock_top_base + k, sock_top_base + kn])
            # Cavity ceiling (-z)
            faces.append([cav_c_idx, sock_top_base + kn, sock_top_base + k])

    return np.vstack(verts_list), np.asarray(faces, dtype=np.int64)


def test_45_r3_p1_1_carved_crown_counterbored_and_straight_asc_fail() -> None:
    # Repro (a): 0.6 mm (r=0.3) counterbored ASC on carved crown (z_knee=6.60, z_top=8.8, x_exit=1.6)
    cv_06, cf_06 = _carved_crown_with_asc_mesh(
        r_out=4.0, r_in=2.05, r_ch=0.3, z_bot=0.0, z_cav_top=5.05, z_knee=6.60, z_top=8.8, x_exit=1.6, sides=64,
    )
    r_06 = verify_tibase_axial_seating_and_chimney_clearance(
        cv_06, cf_06,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_06.occlusal_disk_covered is False
    assert r_06.chimney_perforated is True
    assert r_06.min_occlusal_cap_mm_measured <= 0.0
    assert r_06.overall_status == "FAIL"
    assert "chimney_occlusal_perforation" in r_06.violations

    # Repro (b): 1.4 mm (r=0.7) counterbored ASC on carved crown (z_knee=6.65, z_top=11.2, x_exit=1.8)
    cv_14, cf_14 = _carved_crown_with_asc_mesh(
        r_out=4.0, r_in=2.05, r_ch=0.7, z_bot=0.0, z_cav_top=5.05, z_knee=6.65, z_top=11.2, x_exit=1.8, sides=64,
    )
    r_14 = verify_tibase_axial_seating_and_chimney_clearance(
        cv_14, cf_14,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_14.occlusal_disk_covered is False
    assert r_14.chimney_perforated is True
    assert r_14.min_occlusal_cap_mm_measured <= 0.0
    assert r_14.overall_status == "FAIL"

    # Repro (c): Straight carved ASC ((0,0,5.05)->(1.6,0,8.0)) MUST still FAIL even with min_occlusal_cap_mm=0.0!
    cv_st, cf_st = _carved_crown_with_asc_mesh(
        r_out=4.0, r_in=2.05, r_ch=0.7, z_bot=0.0, z_cav_top=5.05, z_knee=5.05, z_top=8.0, x_exit=1.6, sides=64,
    )
    r_st = verify_tibase_axial_seating_and_chimney_clearance(
        cv_st, cf_st,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=0.0,
    )
    assert r_st.occlusal_disk_covered is False
    assert r_st.chimney_perforated is True
    assert r_st.overall_status == "FAIL"

    # SE(3) 1000 mm invariance on counterbored carved ASC -> always FAIL
    for seed in (101, 202, 303):
        rot, trans = _se3_transform(seed, translation_mm=1000.0)
        r_se3 = verify_tibase_axial_seating_and_chimney_clearance(
            _apply_rt(cv_06, rot, trans), cf_06,
            tibase_platform_lps=trans,
            tibase_axis_lps=rot @ np.array([0.0, 0.0, 1.0]),
            chimney_radius_mm=2.0,
            chimney_height_mm=5.0,
            min_radial_wall_mm=1.0,
            min_occlusal_cap_mm=1.5,
        )
        assert r_se3.occlusal_disk_covered is False
        assert r_se3.chimney_perforated is True
        assert r_se3.overall_status == "FAIL"

    # Negative control 1: Sealed carved crown with a deep BLIND occlusal fossa (z_top=8.0, fossa floor=6.8 -> cap=1.75 >= 1.5) -> PASS!
    cv_fossa, cf_fossa = _hollow_tibase_crown_z(4.0, 2.05, 0.0, 5.05, 8.0, sides=64, through_hole=False)
    cv_fossa = cv_fossa.copy()
    # Top center vertex is at index 4*sides (from _hollow_tibase_crown_z) -> indent to z=6.8
    top_center_mask = (np.abs(cv_fossa[:, 0]) < 1e-9) & (np.abs(cv_fossa[:, 1]) < 1e-9) & (np.abs(cv_fossa[:, 2] - 8.0) < 1e-9)
    assert int(np.sum(top_center_mask)) == 1
    cv_fossa[top_center_mask, 2] = 6.8
    r_fossa = verify_tibase_axial_seating_and_chimney_clearance(
        cv_fossa, cf_fossa,
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_fossa.occlusal_disk_covered is True
    assert r_fossa.chimney_perforated is False
    assert r_fossa.min_occlusal_cap_mm_measured == pytest.approx(6.8 - 5.05, abs=1e-6)
    assert r_fossa.overall_status == "PASS"

    # Negative control 2: Sealed solid crown with an exterior emergence-profile flare (r=2.15 on z=0..5 -> r=4.5 at z=5.2..8) -> PASS!
    sides_f = 48
    ang_f = np.linspace(0.0, 2.0 * math.pi, sides_f, endpoint=False)
    cf_c, sf_c = np.cos(ang_f), np.sin(ang_f)
    rf0 = np.column_stack((3.1 * cf_c, 3.1 * sf_c, np.full(sides_f, 0.0)))
    rf1 = np.column_stack((3.1 * cf_c, 3.1 * sf_c, np.full(sides_f, 5.0)))
    rf2 = np.column_stack((4.5 * cf_c, 4.5 * sf_c, np.full(sides_f, 5.2)))
    rf3 = np.column_stack((4.5 * cf_c, 4.5 * sf_c, np.full(sides_f, 8.0)))
    cv_fl = np.vstack((rf0, rf1, rf2, rf3, [[0.0, 0.0, 0.0]], [[0.0, 0.0, 8.0]]))
    i_bc, i_tc = 4 * sides_f, 4 * sides_f + 1
    ff_list: List[List[int]] = []
    for r_i in range(3):
        b0, b1 = r_i * sides_f, (r_i + 1) * sides_f
        for k in range(sides_f):
            kn = (k + 1) % sides_f
            ff_list.append([b0 + k, b0 + kn, b1 + kn])
            ff_list.append([b0 + k, b1 + kn, b1 + k])
    for k in range(sides_f):
        kn = (k + 1) % sides_f
        ff_list.append([i_bc, kn, k])
        ff_list.append([i_tc, 3 * sides_f + k, 3 * sides_f + kn])
    r_fl = verify_tibase_axial_seating_and_chimney_clearance(
        cv_fl, np.asarray(ff_list, dtype=np.int64),
        tibase_platform_lps=(0.0, 0.0, 0.0),
        tibase_axis_lps=(0.0, 0.0, 1.0),
        chimney_radius_mm=2.0,
        chimney_height_mm=5.0,
        min_radial_wall_mm=1.0,
        min_occlusal_cap_mm=1.5,
    )
    assert r_fl.occlusal_disk_covered is True
    assert r_fl.chimney_perforated is False
    assert r_fl.overall_status == "PASS"


def test_46_r3_p1_2_open_side_vertical_cap_notch_se3_invariant_and_domed_crown_pass() -> None:
    # Exact AUDIT-V291R P1-2 repro: 0.30 mm-wide open-side vertical cap slot cutting 0.35 mm into r<=2.0
    # (r in [1.65, 2.00], z in [5.05, 8.0]) opening into carved chimney socket.
    cv_slot, cf_slot = _carved_crown_with_open_side_cap_slot(
        r_out=4.0, r_in=2.05, z_bot=0.0, z_cav_top=5.05, z_top=8.0,
        slot_r_inner=1.65, slot_half_w=0.15, sides=64,
    )
    # Must FAIL identically across ALL azimuth rotations including 0, 7.5, 15, 22.5 deg (zero 15-deg grid flip!)
    for deg in (0.0, 3.7, 7.5, 11.25, 15.0, 22.5, 37.3, 90.0):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        res = verify_tibase_axial_seating_and_chimney_clearance(
            cv_slot @ rot_z.T, cf_slot,
            tibase_platform_lps=(0.0, 0.0, 0.0),
            tibase_axis_lps=(0.0, 0.0, 1.0),
            chimney_radius_mm=2.0,
            chimney_height_mm=5.0,
            min_radial_wall_mm=1.0,
            min_occlusal_cap_mm=1.5,
        )
        assert res.occlusal_disk_covered is False, f"Bypass at azimuth {deg} deg"
        assert res.chimney_perforated is True, f"Missed perforation at azimuth {deg} deg"
        assert res.overall_status == "FAIL", f"False PASS at azimuth {deg} deg"

    # Also test 8 random full SE(3) 1000 mm poses -> 100% FAIL
    for seed in range(501, 509):
        rot, trans = _se3_transform(seed, translation_mm=1000.0)
        res_se3 = verify_tibase_axial_seating_and_chimney_clearance(
            _apply_rt(cv_slot, rot, trans), cf_slot,
            tibase_platform_lps=trans,
            tibase_axis_lps=rot @ np.array([0.0, 0.0, 1.0]),
            chimney_radius_mm=2.0,
            chimney_height_mm=5.0,
            min_radial_wall_mm=1.0,
            min_occlusal_cap_mm=1.5,
        )
        assert res_se3.occlusal_disk_covered is False
        assert res_se3.chimney_perforated is True
        assert res_se3.overall_status == "FAIL"

    # Also verify a non-socket-piercing 0.30 mm open-side vertical cap notch on a SOLID crown
    # (z_notch_floor=5.2 -> 0.20 mm cap under the slot; BFS inactive -> exercises up_outer exterior probe directly!)
    # Must report exact cap=0.20 mm & FAIL identically at 0, 7.5, 15, 22.5 deg!
    th_s = math.asin(0.15 / 4.0)
    ang_s = np.linspace(th_s, 2.0 * math.pi - th_s, 64)
    out_s = [(4.0 * math.cos(a), 4.0 * math.sin(a)) for a in ang_s]
    x_s_out = math.sqrt(16.0 - 0.15 * 0.15)
    out_s[0] = (x_s_out, 0.15)
    out_s[-1] = (x_s_out, -0.15)
    slot_poly = list(out_s) + [(1.65, -0.15), (1.65, 0.15)]
    sv_l: List[List[float]] = []
    # Lower full disk [0.0, 5.2] + upper notched disk [5.2, 8.0] sharing outer arc and ledge
    s_ob = [len(sv_l) + i for i in range(len(out_s))]
    sv_l.extend([[x, y, 0.0] for x, y in out_s])
    s_om = [len(sv_l) + i for i in range(len(out_s))]
    sv_l.extend([[x, y, 5.2] for x, y in out_s])
    s_sm_neg = len(sv_l)
    sv_l.append([1.65, -0.15, 5.2])
    s_sm_pos = len(sv_l)
    sv_l.append([1.65, 0.15, 5.2])
    s_up_m = list(s_om) + [s_sm_neg, s_sm_pos]
    s_up_t = [len(sv_l) + i for i in range(len(slot_poly))]
    sv_l.extend([[x, y, 8.0] for x, y in slot_poly])
    sf_l: List[List[int]] = []
    for k in range(len(out_s)):
        kn = (k + 1) % len(out_s)
        sf_l.append([s_ob[k], s_ob[kn], s_om[kn]])
        sf_l.append([s_ob[k], s_om[kn], s_om[k]])
    for a, b, c in _ear_clip_2d(out_s):
        sf_l.append([s_ob[a], s_ob[c], s_ob[b]])
    # Upward notch floor ledge at z=5.2 (+z): [s_sm_neg, s_om[-1], s_om[0], s_sm_pos]
    sf_l.append([s_sm_neg, s_om[-1], s_om[0]])
    sf_l.append([s_sm_neg, s_om[0], s_sm_pos])
    for k in range(len(slot_poly)):
        kn = (k + 1) % len(slot_poly)
        sf_l.append([s_up_m[k], s_up_m[kn], s_up_t[kn]])
        sf_l.append([s_up_m[k], s_up_t[kn], s_up_t[k]])
    for a, b, c in _ear_clip_2d(slot_poly):
        sf_l.append([s_up_t[a], s_up_t[b], s_up_t[c]])
    cv_sol_slot = np.asarray(sv_l, dtype=np.float64)
    cf_sol_slot = np.asarray(sf_l, dtype=np.int64)
    for deg in (0.0, 7.5, 15.0, 22.5):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        r_ss = verify_tibase_axial_seating_and_chimney_clearance(
            cv_sol_slot @ rot_z.T, cf_sol_slot,
            tibase_platform_lps=(0.0, 0.0, 0.0),
            tibase_axis_lps=(0.0, 0.0, 1.0),
            chimney_radius_mm=2.0,
            chimney_height_mm=5.0,
            min_radial_wall_mm=1.0,
            min_occlusal_cap_mm=1.5,
        )
        assert r_ss.min_occlusal_cap_mm_measured == pytest.approx(0.20, abs=1e-6), f"Missed solid slot at {deg} deg"
        assert r_ss.occlusal_cap_ok is False
        assert r_ss.overall_status == "FAIL"

    # Healthy smooth domed crowns (both solid and carved, where upper slices shrink inside r < 2.0 near apex)
    # MUST still PASS and remain SE(3)-1000mm invariant!
    for r_in_val, z_cav_val in ((None, None), (2.05, 5.05)):
        cv_dom, cf_dom = _domed_crown_mesh(
            r_out=4.0, z_bot=0.0, z_shoulder=6.5, z_top=8.5,
            r_in=r_in_val, z_cav_top=z_cav_val, sides=48, dome_rings=8,
        )
        r_dom = verify_tibase_axial_seating_and_chimney_clearance(
            cv_dom, cf_dom,
            tibase_platform_lps=(0.0, 0.0, 0.0),
            tibase_axis_lps=(0.0, 0.0, 1.0),
            chimney_radius_mm=2.0,
            chimney_height_mm=5.0,
            min_radial_wall_mm=1.0,
            min_occlusal_cap_mm=1.5,
        )
        assert r_dom.occlusal_disk_covered is True
        assert r_dom.chimney_perforated is False
        assert r_dom.min_occlusal_cap_mm_measured > 2.5
        assert r_dom.overall_status == "PASS"

        rot, trans = _se3_transform(777, translation_mm=1000.0)
        r_dom_se3 = verify_tibase_axial_seating_and_chimney_clearance(
            _apply_rt(cv_dom, rot, trans), cf_dom,
            tibase_platform_lps=trans,
            tibase_axis_lps=rot @ np.array([0.0, 0.0, 1.0]),
            chimney_radius_mm=2.0,
            chimney_height_mm=5.0,
            min_radial_wall_mm=1.0,
            min_occlusal_cap_mm=1.5,
        )
        assert r_dom_se3.overall_status == "PASS"
        assert r_dom_se3.min_occlusal_cap_mm_measured == pytest.approx(r_dom.min_occlusal_cap_mm_measured, abs=1e-6)


def test_47_r3_p2_1_pure_fraction_no_overflow_error_at_1e308() -> None:
    _, t_pass = _valid_bridge_and_tibase_pair()

    # Direct TiBaseSeatingQC construction with min_r=-1e308, ch_rad=1e308 must raise CrownTiBaseError (NEVER OverflowError!)
    with pytest.raises(CrownTiBaseError):
        replace(
            t_pass,
            min_radial_distance_mm=-1e308,
            chimney_radius_mm=1e308,
            min_radial_wall_mm_measured=-1e308,
            chimney_perforated=True,
            radial_wall_ok=False,
            overall_status="FAIL",
            violations=("chimney_radial_perforation",),
        )

    # Mutated object bypassing __post_init__ reaching summary must raise ValueError/CrownTiBaseError (NEVER OverflowError!)
    t_mut = replace(t_pass)
    object.__setattr__(t_mut, "min_radial_distance_mm", -1e308)
    object.__setattr__(t_mut, "chimney_radius_mm", 1e308)
    object.__setattr__(t_mut, "min_radial_wall_mm_measured", -1e308)
    with pytest.raises((ValueError, CrownTiBaseError)):
        bridge_and_tibase_biomechanics_summary(tibase_qc=t_mut)


def test_48_r3_p3_1_bridge_grid_clip_before_int64_cast_extreme_coords() -> None:
    import warnings
    from ivn.bridge import _v291_vertical_ray_mesh_y

    # Create >64 triangles and >16 queries so spatial grid acceleration triggers,
    # with tiny query span_z ~ 1e-9 and huge overlapping triangles spanning z in [-1e9, +1e9]
    # (pre-fix .astype(np.int64) before np.clip risked INT64_MIN wrap on x86_64 Windows,
    # dropping hits for cz > 0!).
    n_q = 20
    q_x = np.linspace(0.1, 0.9, n_q, dtype=np.float64)
    q_z = np.linspace(0.0, 1e-9, n_q, dtype=np.float64)
    query_xz = np.column_stack((q_x, q_z))

    verts_list: List[List[float]] = []
    faces_list: List[List[int]] = []
    # 70 local horizontal triangles at y = -1.0 covering q_x in [0, 1], q_z in [-1, 1]
    for i in range(35):
        x0 = float(i) / 35.0
        x1 = float(i + 1) / 35.0
        b = len(verts_list)
        verts_list.extend([
            [x0, -1.0, -1.0],
            [x1, -1.0, -1.0],
            [x1, -1.0, 1.0],
            [x0, -1.0, 1.0],
        ])
        faces_list.append([b, b + 1, b + 2])
        faces_list.append([b, b + 2, b + 3])
    # Giant overlapping triangle at y = +2.5 spanning z in [-1e9, +1e9] ->
    # (tri_z_max - q_min[1]) * inv_dz = 1e9 * 3.2e10 = 3.2e19 >> INT64_MAX!
    b_big = len(verts_list)
    verts_list.extend([
        [-1.0, 2.5, -1e9],
        [3.0, 2.5, -1e9],
        [1.0, 2.5, 1e9],
        [-1.0, 2.5, 1e9],
    ])
    faces_list.append([b_big, b_big + 1, b_big + 2])
    faces_list.append([b_big, b_big + 2, b_big + 3])

    mesh_v = np.asarray(verts_list, dtype=np.float64)
    mesh_f = np.asarray(faces_list, dtype=np.int64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        y_hits, hit_mask = _v291_vertical_ray_mesh_y(query_xz, mesh_v, mesh_f, mode="max")

    assert y_hits.shape == (n_q,)
    assert np.all(hit_mask)
    assert np.all(np.isfinite(y_hits))
    assert np.allclose(y_hits, 2.5, atol=1e-9)



