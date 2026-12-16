"""V2-99 (BSP-M6/M8) — SLA Surgical-Guide Printability, STL Mesh Integrity & Decimation Fidelity QC.

Covers:
1. Analytic closed/open/non-manifold/pinch/inconsistent/inverted/self-intersecting/nested/disjoint/torus/sliver meshes.
2. Exact bidirectional surface-to-surface decimation fidelity (vertices + centroids + edge midpoints -> triangles),
   volume drift %, and topology preservation checks.
3. SE(3) 1000 mm invariance (< 1e-11) for both printability QC and decimation fidelity QC.
4. Adversarial numeric/type/container hardening (UserList/deque bools, NaN/Inf, 10**400, 1e200, uint64 overflow,
   0-d object arrays, custom EvilFloat/EvilInt/EvilStr subclasses, standard Python+NumPy scalars).
5. Self-verifying validate() + tamper-proof ios_close_step.print_and_decimation_qc_summary (forged PASS/FAIL,
   isoperimetric violation, rms > hausdorff, validate-shadowing, extra __dict__ keys, subclasses).
6. Zero-echo strict ASCII PHI/F06/PII guard on 30+ CamelCase/prefixed/quoted/13-digit/F06/Unicode payloads.
7. ReviewGraph immutability & real anonymized BlueSky demo bundles (real_lower & real_upper).
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import UserList, deque
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_LIB_PARENT) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB_PARENT))

from ImplantVNLib.logic.ios_close_step import (
    MeshPrintQCError,
    print_and_decimation_qc_summary,
)
from ImplantVNLib.logic.real_sample import load_real_bundle
from ivn.mesh_decimate import (
    DECIMATION_QC_FAILURE_REASONS,
    DecimationDeviationQC,
    MeshDecimateError,
    decimate_quadric,
    evaluate_decimation_geometric_fidelity,
)
from ivn.mesh_qc import (
    PRINTABILITY_FAILURE_REASONS,
    GuidePrintabilityMeshQC,
    MeshError,
    evaluate_guide_printability_mesh_qc,
)
from ivn.review import Artifact, ReviewError, ReviewGraph
from tests.margin_line_meshes import icosphere


# =============================================================================
# Analytic Mesh Builders & SE(3) Helpers
# =============================================================================


class EvilFloat(float):
    pass


class EvilInt(int):
    pass


class EvilStr(str):
    pass


def _box_mesh(
    dx: float = 20.0,
    dy: float = 10.0,
    dz: float = 5.0,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented box (8 verts, 12 tris, Euler=2)."""
    ox, oy, oz = origin
    v = np.array(
        [
            [ox, oy, oz],
            [ox + dx, oy, oz],
            [ox + dx, oy + dy, oz],
            [ox, oy + dy, oz],
            [ox, oy, oz + dz],
            [ox + dx, oy, oz + dz],
            [ox + dx, oy + dy, oz + dz],
            [ox, oy + dy, oz + dz],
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
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def _regular_tetrahedron(edge: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward regular tetrahedron with all 4 equilateral faces of side `edge`."""
    s = edge / math.sqrt(2.0)
    v = np.array(
        [
            [s, s, s],
            [s, -s, -s],
            [-s, s, -s],
            [-s, -s, s],
        ],
        dtype=np.float64,
    ) * 0.5
    f = np.array(
        [
            [0, 1, 2],
            [0, 3, 1],
            [0, 2, 3],
            [1, 3, 2],
        ],
        dtype=np.int64,
    )
    # Ensure outward orientation (positive signed volume)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()) < 0.0:
        f = f[:, [0, 2, 1]]
    return v, f


def _torus_mesh(
    major_r: float = 12.0,
    minor_r: float = 3.0,
    nu: int = 24,
    nv: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward genus-1 torus (Euler = 0)."""
    verts = []
    for i in range(nu):
        u = 2.0 * math.pi * i / nu
        cu, su = math.cos(u), math.sin(u)
        for j in range(nv):
            w = 2.0 * math.pi * j / nv
            cw, sw = math.cos(w), math.sin(w)
            r = major_r + minor_r * cw
            verts.append([r * cu, r * su, minor_r * sw])
    faces = []
    for i in range(nu):
        inext = (i + 1) % nu
        for j in range(nv):
            jnext = (j + 1) % nv
            a = i * nv + j
            b = inext * nv + j
            c = inext * nv + jnext
            d = i * nv + jnext
            faces.append([a, b, c])
            faces.append([a, c, d])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()) < 0.0:
        f = f[:, [0, 2, 1]]
    return v, f


def _merge_meshes(
    v1: np.ndarray,
    f1: np.ndarray,
    v2: np.ndarray,
    f2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    v = np.vstack((v1, v2))
    f = np.vstack((f1, f2 + len(v1)))
    return v, f


def _se3_transform(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    rot = q * d
    if np.linalg.det(rot) < 0:
        rot[:, 0] *= -1.0
    t_dir = rng.standard_normal(3)
    t = t_dir / np.linalg.norm(t_dir) * t_norm
    return rot, t


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


def _subdivide_box_opposite_diagonals(
    dx: float = 10.0, dy: float = 10.0, dz: float = 10.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Same exact box surface as _box_mesh(dx, dy, dz) but with 6 face-center vertices & 24 tris."""
    v, _ = _box_mesh(dx, dy, dz)
    quads = [
        (0, 3, 2, 1),  # z=0 outward -z
        (4, 5, 6, 7),  # z=dz outward +z
        (0, 1, 5, 4),  # y=0 outward -y
        (2, 3, 7, 6),  # y=dy outward +y
        (0, 4, 7, 3),  # x=0 outward -x
        (1, 2, 6, 5),  # x=dx outward +x
    ]
    verts = v.tolist()
    faces = []
    for a, b, c, d in quads:
        cid = len(verts)
        center = 0.25 * (v[a] + v[b] + v[c] + v[d])
        verts.append(center.tolist())
        faces.extend([[a, b, cid], [b, c, cid], [c, d, cid], [d, a, cid]])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


# =============================================================================
# 1. Analytic Printability QC Tests (GuidePrintabilityMeshQC)
# =============================================================================


def test_01_analytic_closed_box_passes_with_exact_metrics() -> None:
    v, f = _box_mesh(20.0, 10.0, 5.0)
    qc = evaluate_guide_printability_mesh_qc(
        v,
        f,
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=500.0,
        part_id="SLA_Guide_Box_01",
    )
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.part_id == "SLA_Guide_Box_01"
    assert qc.n_vertices == 8 and qc.n_referenced_vertices == 8
    assert qc.n_faces == 12 and qc.n_edges == 18
    assert qc.n_boundary_edges == 0 and qc.n_non_manifold_edges == 0
    assert qc.n_non_manifold_vertices == 0 and qc.n_inconsistent_edges == 0
    assert qc.n_components == 1 and qc.euler_characteristic == 2
    assert qc.is_watertight is True and qc.is_closed_manifold is True
    assert qc.n_self_intersections == 0
    assert qc.n_inverted_components == 0 and qc.n_nested_shell_pairs == 0
    assert qc.min_edge_length_mm_measured == pytest.approx(5.0, abs=1e-12)
    assert qc.surface_area_mm2 == pytest.approx(700.0, abs=1e-12)
    assert qc.volume_mm3 == pytest.approx(1000.0, abs=1e-12)
    assert qc.component_signed_volumes_mm3 == pytest.approx((1000.0,), abs=1e-12)
    # Worst right triangle on box is (20, 5, sqrt(425)): R/(2r) = abc(a+b+c)/(4*(2A)^2)
    a, b, c = 20.0, 5.0, math.hypot(20.0, 5.0)
    expected_ar = (a * b * c * (a + b + c)) / (4.0 * (a * b) ** 2)
    assert qc.max_aspect_ratio_measured == pytest.approx(expected_ar, rel=1e-12)


def test_02_analytic_regular_tetrahedron_aspect_ratio_unity() -> None:
    edge = 10.0
    v, f = _regular_tetrahedron(edge)
    qc = evaluate_guide_printability_mesh_qc(
        v,
        f,
        min_edge_length_mm=5.0,
        max_aspect_ratio=1.0001,
        min_wall_volume_mm3=100.0,
    )
    assert qc.status == "PASS"
    assert qc.euler_characteristic == 2
    assert qc.min_edge_length_mm_measured == pytest.approx(edge, abs=1e-12)
    assert qc.max_aspect_ratio_measured == pytest.approx(1.0, abs=1e-12)
    assert qc.surface_area_mm2 == pytest.approx(math.sqrt(3.0) * edge * edge, rel=1e-12)
    assert qc.volume_mm3 == pytest.approx((edge ** 3) / (6.0 * math.sqrt(2.0)), rel=1e-12)


def test_03_analytic_torus_genus_one_passes() -> None:
    v, f = _torus_mesh(major_r=12.0, minor_r=3.0, nu=24, nv=12)
    qc = evaluate_guide_printability_mesh_qc(
        v,
        f,
        min_edge_length_mm=0.5,
        max_aspect_ratio=10.0,
        min_wall_volume_mm3=500.0,
    )
    assert qc.status == "PASS"
    assert qc.euler_characteristic == 0
    assert qc.is_closed_manifold is True
    assert qc.volume_mm3 is not None and qc.volume_mm3 > 1500.0


def test_04_open_mesh_fails_boundary_and_unverifiable_volume() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    f_open = f[2:]  # remove bottom square face -> 4 boundary edges
    qc = evaluate_guide_printability_mesh_qc(
        v,
        f_open,
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=100.0,
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.n_boundary_edges == 4
    assert qc.euler_characteristic == 1
    assert qc.is_watertight is False and qc.is_closed_manifold is False
    assert qc.volume_mm3 is None
    assert "BOUNDARY_EDGES_EXCEEDED" in qc.failure_reasons
    assert "VOLUME_UNVERIFIABLE_OPEN_OR_NONMANIFOLD" in qc.failure_reasons


def test_05_open_mesh_with_relaxed_boundary_cap_still_fails_closed_on_volume() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    qc = evaluate_guide_printability_mesh_qc(
        v,
        f[2:],
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=100.0,
        max_boundary_edges=10,
    )
    assert qc.status == "FAIL"
    assert qc.volume_mm3 is None
    assert "BOUNDARY_EDGES_EXCEEDED" not in qc.failure_reasons
    assert qc.failure_reasons == ("VOLUME_UNVERIFIABLE_OPEN_OR_NONMANIFOLD",)


def test_06_non_manifold_t_junction_edge_detected() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    # Add an external fin sharing edge (0, 1) -> 3 triangles on edge (0, 1)
    v_nm = np.vstack((v, [[5.0, -5.0, 0.0]]))
    f_nm = np.vstack((f, [[0, 1, 8]]))
    qc = evaluate_guide_printability_mesh_qc(
        v_nm,
        f_nm,
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=100.0,
    )
    assert qc.status == "FAIL"
    assert qc.n_non_manifold_edges == 1
    assert qc.n_non_manifold_vertices >= 2
    assert "NON_MANIFOLD_EDGES_EXCEEDED" in qc.failure_reasons
    assert "NON_MANIFOLD_VERTICES_DETECTED" in qc.failure_reasons


def test_07_pinch_vertex_two_boxes_sharing_corner_fails() -> None:
    v1, f1 = _box_mesh(10.0, 10.0, 10.0, origin=(0.0, 0.0, 0.0))
    v2, f2 = _box_mesh(10.0, 10.0, 10.0, origin=(10.0, 10.0, 10.0))
    # Merge corner (10,10,10) = v1[6] with v2[0]
    v_comb = np.vstack((v1, v2[1:]))
    remap2 = np.array([6, 8, 9, 10, 11, 12, 13, 14], dtype=np.int64)
    f_comb = np.vstack((f1, remap2[f2]))
    qc = evaluate_guide_printability_mesh_qc(
        v_comb,
        f_comb,
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=100.0,
    )
    assert qc.status == "FAIL"
    assert qc.n_non_manifold_edges == 0 and qc.n_boundary_edges == 0
    assert qc.n_non_manifold_vertices == 1
    assert qc.is_closed_manifold is False
    assert "NON_MANIFOLD_VERTICES_DETECTED" in qc.failure_reasons


def test_08_inconsistent_winding_single_flipped_triangle_fails() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    f_bad = f.copy()
    f_bad[0] = f_bad[0, [0, 2, 1]]
    qc = evaluate_guide_printability_mesh_qc(
        v,
        f_bad,
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=100.0,
    )
    assert qc.status == "FAIL"
    assert qc.n_inconsistent_edges == 3
    assert qc.is_closed_manifold is False
    assert "INCONSISTENT_WINDING" in qc.failure_reasons


def test_09_inverted_closed_shell_rejected() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    f_inv = f[:, [0, 2, 1]]
    qc = evaluate_guide_printability_mesh_qc(
        v,
        f_inv,
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=100.0,
    )
    assert qc.status == "FAIL"
    assert qc.volume_mm3 == pytest.approx(-1000.0, abs=1e-12)
    assert qc.n_inverted_components == 1
    assert "INVERTED_COMPONENT_VOLUME" in qc.failure_reasons
    assert "MIN_WALL_VOLUME_BELOW_THRESHOLD" in qc.failure_reasons


def test_10_self_intersecting_shells_detected_and_opt_out_returns_none() -> None:
    v1, f1 = _box_mesh(10.0, 10.0, 10.0, origin=(0.0, 0.0, 0.0))
    v2, f2 = _box_mesh(10.0, 10.0, 10.0, origin=(5.0, 5.0, 5.0))
    v, f = _merge_meshes(v1, f1, v2, f2)
    qc = evaluate_guide_printability_mesh_qc(
        v,
        f,
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=100.0,
        check_self_intersections=True,
    )
    assert qc.status == "FAIL"
    assert qc.n_self_intersections is not None and qc.n_self_intersections > 0
    assert "SELF_INTERSECTIONS_EXCEEDED" in qc.failure_reasons

    qc_skip = evaluate_guide_printability_mesh_qc(
        v,
        f,
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=100.0,
        check_self_intersections=False,
    )
    assert qc_skip.n_self_intersections is None
    assert qc_skip.check_self_intersections is False


def test_11_nested_outward_and_inward_shells_rejected() -> None:
    v_out, f_out = _box_mesh(10.0, 10.0, 10.0, origin=(0.0, 0.0, 0.0))
    v_in, f_in = _box_mesh(4.0, 4.0, 4.0, origin=(3.0, 3.0, 3.0))
    # Nested outward (+1000 and +64): BOTH have positive volume, still FAIL!
    v_nest_pos, f_nest_pos = _merge_meshes(v_out, f_out, v_in, f_in)
    qc_pos = evaluate_guide_printability_mesh_qc(
        v_nest_pos,
        f_nest_pos,
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=100.0,
    )
    assert qc_pos.status == "FAIL"
    assert qc_pos.n_components == 2
    assert qc_pos.n_inverted_components == 0
    assert qc_pos.n_nested_shell_pairs == 1
    assert qc_pos.failure_reasons == ("NESTED_CLOSED_SHELLS",)

    # Nested cavity (+1000 and -64): fails BOTH inverted AND nested!
    v_nest_neg, f_nest_neg = _merge_meshes(v_out, f_out, v_in, f_in[:, [0, 2, 1]])
    qc_neg = evaluate_guide_printability_mesh_qc(
        v_nest_neg,
        f_nest_neg,
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=100.0,
    )
    assert qc_neg.status == "FAIL"
    assert qc_neg.n_inverted_components == 1
    assert qc_neg.n_nested_shell_pairs == 1
    assert "INVERTED_COMPONENT_VOLUME" in qc_neg.failure_reasons
    assert "NESTED_CLOSED_SHELLS" in qc_neg.failure_reasons


def test_12_disjoint_outward_boxes_and_box_in_torus_hole_not_false_nested() -> None:
    v1, f1 = _box_mesh(10.0, 10.0, 10.0, origin=(0.0, 0.0, 0.0))
    v2, f2 = _box_mesh(10.0, 10.0, 10.0, origin=(15.0, 0.0, 0.0))
    v_disj, f_disj = _merge_meshes(v1, f1, v2, f2)
    qc_disj = evaluate_guide_printability_mesh_qc(
        v_disj,
        f_disj,
        min_edge_length_mm=1.0,
        max_aspect_ratio=5.0,
        min_wall_volume_mm3=500.0,
    )
    assert qc_disj.status == "PASS"
    assert qc_disj.n_components == 2 and qc_disj.n_nested_shell_pairs == 0
    assert qc_disj.volume_mm3 == pytest.approx(2000.0, abs=1e-12)

    # Box inside the donut HOLE of a torus (strictly inside torus AABB, NOT inside solid!)
    vt, ft = _torus_mesh(major_r=12.0, minor_r=3.0, nu=24, nv=12)
    vb, fb = _box_mesh(4.0, 4.0, 4.0, origin=(-2.0, -2.0, -2.0))
    v_th, f_th = _merge_meshes(vt, ft, vb, fb)
    qc_th = evaluate_guide_printability_mesh_qc(
        v_th,
        f_th,
        min_edge_length_mm=0.5,
        max_aspect_ratio=10.0,
        min_wall_volume_mm3=500.0,
    )
    assert qc_th.status == "PASS"
    assert qc_th.n_components == 2 and qc_th.n_nested_shell_pairs == 0


def test_13_sliver_short_edge_and_low_volume_fail_independently() -> None:
    # Sliver box: 20 x 20 x 0.05 mm -> aspect ratio >> 50, short edge 0.05, volume 20
    v_sliv, f_sliv = _box_mesh(20.0, 20.0, 0.05)
    qc = evaluate_guide_printability_mesh_qc(
        v_sliv,
        f_sliv,
        min_edge_length_mm=0.1,
        max_aspect_ratio=20.0,
        min_wall_volume_mm3=50.0,
    )
    assert qc.status == "FAIL"
    assert math.isfinite(qc.max_aspect_ratio_measured) and qc.max_aspect_ratio_measured > 100.0
    assert "MIN_EDGE_LENGTH_BELOW_THRESHOLD" in qc.failure_reasons
    assert "MAX_ASPECT_RATIO_EXCEEDED" in qc.failure_reasons
    assert "MIN_WALL_VOLUME_BELOW_THRESHOLD" in qc.failure_reasons


def test_14_degenerate_faces_raise_and_orphan_vertices_ignored() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    # Repeated vertex index
    f_dup = np.vstack((f, [[0, 0, 1]]))
    with pytest.raises(MeshError):
        evaluate_guide_printability_mesh_qc(
            v, f_dup, min_edge_length_mm=0.1, max_aspect_ratio=10.0, min_wall_volume_mm3=10.0
        )
    # Collinear zero-area face
    v_col = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    f_col = np.array([[0, 1, 2]])
    with pytest.raises(MeshError):
        evaluate_guide_printability_mesh_qc(
            v_col, f_col, min_edge_length_mm=0.1, max_aspect_ratio=10.0, min_wall_volume_mm3=10.0
        )
    # Orphan vertices far away do not corrupt volume, area, or centroid
    v_orph = np.vstack((v, [[1e5, -1e5, 1e5], [-1e5, 1e5, -1e5]]))
    qc = evaluate_guide_printability_mesh_qc(
        v_orph, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0
    )
    assert qc.status == "PASS"
    assert qc.n_vertices == 10 and qc.n_referenced_vertices == 8
    assert qc.volume_mm3 == pytest.approx(1000.0, abs=1e-12)
    assert qc.surface_area_mm2 == pytest.approx(600.0, abs=1e-12)


def test_15_printability_zero_hardcoded_thresholds_and_invalid_bounds() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    with pytest.raises(TypeError):
        evaluate_guide_printability_mesh_qc(v, f)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        evaluate_guide_printability_mesh_qc(v, f, min_edge_length_mm=0.1, max_aspect_ratio=5.0)  # type: ignore[call-arg]
    for kwargs in (
        {"min_edge_length_mm": 0.0, "max_aspect_ratio": 5.0, "min_wall_volume_mm3": 1.0},
        {"min_edge_length_mm": -1.0, "max_aspect_ratio": 5.0, "min_wall_volume_mm3": 1.0},
        {"min_edge_length_mm": 0.5, "max_aspect_ratio": 0.99, "min_wall_volume_mm3": 1.0},
        {"min_edge_length_mm": 0.5, "max_aspect_ratio": 5.0, "min_wall_volume_mm3": 0.0},
        {"min_edge_length_mm": 0.5, "max_aspect_ratio": 5.0, "min_wall_volume_mm3": 1.0, "max_self_intersections": -1},
        {"min_edge_length_mm": 0.5, "max_aspect_ratio": 5.0, "min_wall_volume_mm3": 1.0, "check_self_intersections": 1},
    ):
        with pytest.raises(MeshError):
            evaluate_guide_printability_mesh_qc(v, f, **kwargs)


# =============================================================================
# 2. Analytic Decimation Fidelity QC Tests (DecimationDeviationQC)
# =============================================================================


def test_16_retriangulated_same_box_has_exact_zero_surface_deviation() -> None:
    """Proves exact point-to-triangle distance (NOT vertex-to-vertex NN, which would see > 5 mm!)."""
    v1, f1 = _box_mesh(10.0, 10.0, 10.0)
    v2, f2 = _subdivide_box_opposite_diagonals(10.0, 10.0, 10.0)
    qc = evaluate_decimation_geometric_fidelity(
        v1,
        f1,
        v2,
        f2,
        max_hausdorff_mm=0.01,
        max_rms_mm=0.005,
        max_volume_drift_pct=0.01,
    )
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.hausdorff_mm < 1e-13
    assert qc.rms_mm < 1e-13
    assert qc.volume_drift_pct == pytest.approx(0.0, abs=1e-12)
    assert qc.topology_preserved is True
    assert qc.orig_euler == 2 and qc.dec_euler == 2


def test_17_tent_peak_on_flat_top_caught_by_bidirectional_sampling() -> None:
    """All 8 corner vertices stay identical, but top face center lifts +1.0 mm (pyramid height 1.0 mm)."""
    v1, f1 = _box_mesh(10.0, 10.0, 10.0)
    v2, f2 = _subdivide_box_opposite_diagonals(10.0, 10.0, 10.0)
    # Vertex index 9 is top-face center (5, 5, 10) -> pull to (5, 5, 11)
    v2[9, 2] += 1.0
    qc = evaluate_decimation_geometric_fidelity(
        v1,
        f1,
        v2,
        f2,
        max_hausdorff_mm=0.5,
        max_rms_mm=0.2,
        max_volume_drift_pct=1.0,
    )
    assert qc.status == "FAIL"
    assert qc.backward_hausdorff_mm == pytest.approx(1.0, abs=1e-12)
    assert qc.hausdorff_mm == pytest.approx(1.0, abs=1e-12)
    # Volume increase of pyramid: (1/3)*10*10*1 = 100/3 mm^3 -> drift = (100/3)/1000 * 100 = 10/3 %
    assert qc.volume_drift_pct == pytest.approx(10.0 / 3.0, rel=1e-11)
    assert qc.rms_mm <= qc.hausdorff_mm + 1e-9
    assert "HAUSDORFF_EXCEEDED" in qc.failure_reasons
    assert "VOLUME_DRIFT_EXCEEDED" in qc.failure_reasons


def test_18_analytic_uniform_scale_drift_and_hausdorff_exact() -> None:
    v1, f1 = _box_mesh(10.0, 10.0, 10.0, origin=(-5.0, -5.0, -5.0))
    scale = 1.02  # half-width grows from 5.0 to 5.1 -> corner moves sqrt(3)*0.1, face center 0.1
    v2 = v1 * scale
    qc = evaluate_decimation_geometric_fidelity(
        v1,
        f1,
        v2,
        f1,
        max_hausdorff_mm=0.25,
        max_rms_mm=0.2,
        max_volume_drift_pct=10.0,
    )
    assert qc.status == "PASS"
    # Corner (5.1, 5.1, 5.1) -> nearest point on original cube is (5, 5, 5), dist = sqrt(3) * 0.1
    assert qc.backward_hausdorff_mm == pytest.approx(math.sqrt(3.0) * 0.1, rel=1e-12)
    # Original surface point -> nearest point on scaled cube is 0.1 mm on every face
    assert qc.forward_hausdorff_mm == pytest.approx(0.1, rel=1e-12)
    assert qc.hausdorff_mm == pytest.approx(math.sqrt(3.0) * 0.1, rel=1e-12)
    expected_drift = (scale ** 3 - 1.0) * 100.0
    assert qc.volume_drift_pct == pytest.approx(expected_drift, rel=1e-11)


def test_19_real_decimate_quadric_on_icosphere_pass_and_tight_fail() -> None:
    v, f = icosphere(radius=10.0, sub=3)
    res = decimate_quadric(v, f, keep_fraction=0.5, max_error_mm=0.5)
    qc_pass = evaluate_decimation_geometric_fidelity(
        v,
        f,
        res.vertices,
        res.faces,
        max_hausdorff_mm=0.5,
        max_rms_mm=0.2,
        max_volume_drift_pct=5.0,
    )
    assert qc_pass.status == "PASS"
    assert qc_pass.topology_preserved is True
    assert qc_pass.face_reduction_ratio > 0.4
    assert 0.0 < qc_pass.rms_mm <= qc_pass.hausdorff_mm < 0.5

    qc_fail = evaluate_decimation_geometric_fidelity(
        v,
        f,
        res.vertices,
        res.faces,
        max_hausdorff_mm=1e-4,
        max_rms_mm=1e-4,
        max_volume_drift_pct=1e-4,
    )
    assert qc_fail.status == "FAIL"
    assert "HAUSDORFF_EXCEEDED" in qc_fail.failure_reasons
    assert "RMS_EXCEEDED" in qc_fail.failure_reasons
    assert "VOLUME_DRIFT_EXCEEDED" in qc_fail.failure_reasons


def test_20_topology_break_and_orientation_flip_detected() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    # (a) Hole introduced (missing 1 face -> 3 boundary edges)
    qc_hole = evaluate_decimation_geometric_fidelity(
        v, f, v, f[1:], max_hausdorff_mm=10.0, max_rms_mm=10.0, max_volume_drift_pct=100.0
    )
    assert qc_hole.status == "FAIL"
    assert qc_hole.topology_preserved is False
    assert "TOPOLOGY_NOT_PRESERVED" in qc_hole.failure_reasons
    assert "VOLUME_DRIFT_UNVERIFIABLE" in qc_hole.failure_reasons

    # (b) Entire decimated mesh inverted -> ORIENTATION_OR_VOLUME_SIGN_INVALID
    qc_inv = evaluate_decimation_geometric_fidelity(
        v, f, v, f[:, [0, 2, 1]], max_hausdorff_mm=10.0, max_rms_mm=10.0, max_volume_drift_pct=500.0
    )
    assert qc_inv.status == "FAIL"
    assert "ORIENTATION_OR_VOLUME_SIGN_INVALID" in qc_inv.failure_reasons

    # (c) Genus change (box vs torus) with require_topology_preservation=True vs False
    vt, ft = _torus_mesh(major_r=8.0, minor_r=2.0, nu=16, nv=8)
    qc_topo_req = evaluate_decimation_geometric_fidelity(
        v, f, vt, ft, max_hausdorff_mm=50.0, max_rms_mm=50.0, max_volume_drift_pct=500.0, require_topology_preservation=True
    )
    assert qc_topo_req.topology_preserved is False
    assert qc_topo_req.failure_reasons == ("TOPOLOGY_NOT_PRESERVED",)
    qc_topo_opt = evaluate_decimation_geometric_fidelity(
        v, f, vt, ft, max_hausdorff_mm=50.0, max_rms_mm=50.0, max_volume_drift_pct=500.0, require_topology_preservation=False
    )
    assert qc_topo_opt.topology_preserved is False
    assert "TOPOLOGY_NOT_PRESERVED" not in qc_topo_opt.failure_reasons
    assert qc_topo_opt.status == "PASS"


def test_21_open_mesh_pair_in_decimation_qc_fails_closed_on_volume() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    f_open = f[2:]
    qc = evaluate_decimation_geometric_fidelity(
        v, f_open, v, f_open, max_hausdorff_mm=0.1, max_rms_mm=0.1, max_volume_drift_pct=1.0
    )
    assert qc.status == "FAIL"
    assert qc.hausdorff_mm < 1e-13 and qc.rms_mm < 1e-13
    assert qc.topology_preserved is True
    assert qc.volume_drift_pct is None
    assert qc.failure_reasons == ("VOLUME_DRIFT_UNVERIFIABLE",)


def test_22_decimation_zero_hardcoded_defaults_and_invalid_bounds() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    with pytest.raises(TypeError):
        evaluate_decimation_geometric_fidelity(v, f, v, f)  # type: ignore[call-arg]
    for kwargs in (
        {"max_hausdorff_mm": 0.0, "max_rms_mm": 0.1, "max_volume_drift_pct": 1.0},
        {"max_hausdorff_mm": 0.1, "max_rms_mm": -0.1, "max_volume_drift_pct": 1.0},
        {"max_hausdorff_mm": 0.1, "max_rms_mm": 0.1, "max_volume_drift_pct": 0.0},
        {"max_hausdorff_mm": 0.1, "max_rms_mm": 0.1, "max_volume_drift_pct": 1.0, "require_topology_preservation": 1},
    ):
        with pytest.raises(MeshDecimateError):
            evaluate_decimation_geometric_fidelity(v, f, v, f, **kwargs)


# =============================================================================
# 3. SE(3) 1000 mm Invariance (< 1e-11)
# =============================================================================


@pytest.mark.parametrize("seed", [11, 22, 33, 44, 55, 66])
def test_23_se3_1000mm_invariance_printability_qc(seed: int) -> None:
    v, f = icosphere(radius=8.0, sub=2)
    ref = evaluate_guide_printability_mesh_qc(
        v, f, min_edge_length_mm=0.5, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0, part_id="ico_se3"
    )
    rot, t = _se3_transform(seed, t_norm=1000.0)
    v_se3 = v @ rot.T + t
    got = evaluate_guide_printability_mesh_qc(
        v_se3, f, min_edge_length_mm=0.5, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0, part_id="ico_se3"
    )
    assert got.status == ref.status == "PASS"
    assert got.euler_characteristic == ref.euler_characteristic
    assert got.n_self_intersections == ref.n_self_intersections == 0
    assert abs(got.min_edge_length_mm_measured - ref.min_edge_length_mm_measured) < 1e-11
    assert abs(got.max_aspect_ratio_measured - ref.max_aspect_ratio_measured) < 1e-11
    assert abs(got.surface_area_mm2 - ref.surface_area_mm2) / ref.surface_area_mm2 < 1e-11
    assert got.volume_mm3 is not None and ref.volume_mm3 is not None
    assert abs(got.volume_mm3 - ref.volume_mm3) / ref.volume_mm3 < 1e-11


@pytest.mark.parametrize("seed", [101, 202, 303, 404, 505, 606])
def test_24_se3_1000mm_invariance_decimation_fidelity_qc(seed: int) -> None:
    v, f = icosphere(radius=10.0, sub=2)
    dec = decimate_quadric(v, f, keep_fraction=0.6, max_error_mm=0.5)
    ref = evaluate_decimation_geometric_fidelity(
        v, f, dec.vertices, dec.faces, max_hausdorff_mm=0.5, max_rms_mm=0.2, max_volume_drift_pct=5.0
    )
    rot, t = _se3_transform(seed, t_norm=1000.0)
    v_se3 = v @ rot.T + t
    dv_se3 = dec.vertices @ rot.T + t
    got = evaluate_decimation_geometric_fidelity(
        v_se3, f, dv_se3, dec.faces, max_hausdorff_mm=0.5, max_rms_mm=0.2, max_volume_drift_pct=5.0
    )
    assert got.status == ref.status == "PASS"
    assert abs(got.forward_hausdorff_mm - ref.forward_hausdorff_mm) < 1e-11
    assert abs(got.backward_hausdorff_mm - ref.backward_hausdorff_mm) < 1e-11
    assert abs(got.hausdorff_mm - ref.hausdorff_mm) < 1e-11
    assert abs(got.forward_rms_mm - ref.forward_rms_mm) < 1e-11
    assert abs(got.backward_rms_mm - ref.backward_rms_mm) < 1e-11
    assert abs(got.rms_mm - ref.rms_mm) < 1e-11
    assert got.volume_drift_pct is not None and ref.volume_drift_pct is not None
    assert abs(got.volume_drift_pct - ref.volume_drift_pct) < 1e-11


# =============================================================================
# 4. Adversarial Numeric, Container & Subclass Hardening
# =============================================================================


def test_25_nested_userlist_deque_bools_rejected_and_std_numpy_scalars_accepted() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    # Standard Python & NumPy numeric scalars MUST work!
    qc_np = evaluate_guide_printability_mesh_qc(
        v.astype(np.float32),
        f.astype(np.uint64),
        min_edge_length_mm=np.float32(1.0),
        max_aspect_ratio=np.float64(5.0),
        min_wall_volume_mm3=np.int32(500),
        max_self_intersections=np.uint16(0),
        max_non_manifold_edges=np.int64(0),
        max_boundary_edges=np.int16(0),
        check_self_intersections=np.bool_(True),
    )
    assert qc_np.status == "PASS"

    # Nested UserList / deque bools in vertices
    v_ul = UserList([UserList([True, 0.0, 0.0])] + [UserList(row.tolist()) for row in v[1:]])
    v_dq = deque([deque([np.bool_(False), 0.0, 0.0])] + [deque(row.tolist()) for row in v[1:]])
    v_obj = np.array([[True, 0.0, 0.0]] + v[1:].tolist(), dtype=object)
    for bad_v in (v_ul, v_dq, v_obj):
        with pytest.raises(MeshError):
            evaluate_guide_printability_mesh_qc(
                bad_v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0
            )
        with pytest.raises(MeshDecimateError):
            evaluate_decimation_geometric_fidelity(
                bad_v, f, v, f, max_hausdorff_mm=1.0, max_rms_mm=1.0, max_volume_drift_pct=10.0
            )

    # Nested UserList / deque bools in faces
    f_ul = UserList([UserList([0, True, 2])] + [UserList(row.tolist()) for row in f[1:]])
    f_dq = deque([deque([0, np.bool_(True), 2])] + [deque(row.tolist()) for row in f[1:]])
    for bad_f in (f_ul, f_dq):
        with pytest.raises(MeshError):
            evaluate_guide_printability_mesh_qc(
                v, bad_f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0
            )
        with pytest.raises(MeshDecimateError):
            evaluate_decimation_geometric_fidelity(
                v, f, v, bad_f, max_hausdorff_mm=1.0, max_rms_mm=1.0, max_volume_drift_pct=10.0
            )

    # Bool threshold scalars rejected
    with pytest.raises(MeshError):
        evaluate_guide_printability_mesh_qc(
            v, f, min_edge_length_mm=True, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0  # type: ignore[arg-type]
        )
    with pytest.raises(MeshDecimateError):
        evaluate_decimation_geometric_fidelity(
            v, f, v, f, max_hausdorff_mm=np.bool_(True), max_rms_mm=1.0, max_volume_drift_pct=10.0  # type: ignore[arg-type]
        )


def test_26_nan_inf_10pow400_1e200_uint64_overflow_and_0d_object_rejected() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    for bad_num in (float("nan"), float("inf"), float("-inf"), 10**400, 1e200):
        with pytest.raises(MeshError):
            evaluate_guide_printability_mesh_qc(
                v, f, min_edge_length_mm=bad_num, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0
            )
        with pytest.raises(MeshDecimateError):
            evaluate_decimation_geometric_fidelity(
                v, f, v, f, max_hausdorff_mm=bad_num, max_rms_mm=1.0, max_volume_drift_pct=10.0
            )
        v_bad = v.tolist()
        v_bad[0][0] = bad_num
        with pytest.raises(MeshError):
            evaluate_guide_printability_mesh_qc(
                v_bad, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0
            )
        with pytest.raises(MeshDecimateError):
            evaluate_decimation_geometric_fidelity(
                v_bad, f, v, f, max_hausdorff_mm=1.0, max_rms_mm=1.0, max_volume_drift_pct=10.0
            )

    # uint64 face index overflow (2**63 and 2**64 - 1 must NOT wrap around to negative int64!)
    for bad_idx in (1 << 63, (1 << 64) - 1):
        f_u64 = f.astype(np.uint64)
        f_u64[0, 2] = np.uint64(bad_idx)
        with pytest.raises(MeshError):
            evaluate_guide_printability_mesh_qc(
                v, f_u64, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0
            )
        with pytest.raises(MeshDecimateError):
            evaluate_decimation_geometric_fidelity(
                v, f, v, f_u64, max_hausdorff_mm=1.0, max_rms_mm=1.0, max_volume_drift_pct=10.0
            )

    # 0-d object ndarray fails closed with domain error (never raw TypeError)
    z0 = np.array(1.0, dtype=object)
    with pytest.raises(MeshError):
        evaluate_guide_printability_mesh_qc(
            z0, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0
        )


def test_27_evil_subclasses_rejected_everywhere() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    with pytest.raises(MeshError):
        evaluate_guide_printability_mesh_qc(
            v, f, min_edge_length_mm=EvilFloat(1.0), max_aspect_ratio=5.0, min_wall_volume_mm3=10.0
        )
    with pytest.raises(MeshError):
        evaluate_guide_printability_mesh_qc(
            v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0, max_boundary_edges=EvilInt(0)
        )
    with pytest.raises(MeshError):
        evaluate_guide_printability_mesh_qc(
            v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0, part_id=EvilStr("guide_01")
        )
    v_evil = v.tolist()
    v_evil[0][0] = EvilFloat(0.0)
    with pytest.raises(MeshError):
        evaluate_guide_printability_mesh_qc(
            v_evil, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0
        )
    f_evil = f.tolist()
    f_evil[0][0] = EvilInt(0)
    with pytest.raises(MeshError):
        evaluate_guide_printability_mesh_qc(
            v, f_evil, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0
        )
    with pytest.raises(MeshDecimateError):
        evaluate_decimation_geometric_fidelity(
            v, f, v, f, max_hausdorff_mm=EvilFloat(1.0), max_rms_mm=1.0, max_volume_drift_pct=10.0
        )
    with pytest.raises(MeshPrintQCError):
        print_and_decimation_qc_summary(part_id=EvilStr("guide_01"))


# =============================================================================
# 5. Tamper-Proof Dataclass Validation & Summary Layer (ios_close_step.py)
# =============================================================================


def test_28_forged_printability_qc_and_validate_shadowing_rejected() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    good = evaluate_guide_printability_mesh_qc(
        v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0, part_id="guide_ok"
    )
    # (a) Forged isoperimetric violation: V=1e6, A=1.0 -> 36*pi*V^2 >> A^3
    bad_iso = dict(good.__dict__)
    bad_iso["volume_mm3"] = 1e6
    bad_iso["component_signed_volumes_mm3"] = (1e6,)
    bad_iso["surface_area_mm2"] = 1.0
    with pytest.raises(MeshError):
        GuidePrintabilityMeshQC(**bad_iso)

    # (b) Forged PASS when min_edge < threshold
    bad_pass = dict(good.__dict__)
    bad_pass["min_edge_length_mm_measured"] = 0.1
    with pytest.raises(MeshError):
        GuidePrintabilityMeshQC(**bad_pass)

    # (c) Forged FAIL with non-allowlisted reason
    bad_reason = dict(good.__dict__)
    bad_reason["min_edge_length_mm_measured"] = 0.1
    bad_reason["status"] = "FAIL"
    bad_reason["passed"] = False
    bad_reason["failure_reasons"] = ("ARBITRARY_REASON",)
    with pytest.raises(MeshError):
        GuidePrintabilityMeshQC(**bad_reason)

    # (d) Post-hoc mutation + validate-shadowing rejected by summary!
    tampered = evaluate_guide_printability_mesh_qc(
        v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0, part_id="guide_ok"
    )
    object.__setattr__(tampered, "validate", lambda: None)
    with pytest.raises(MeshPrintQCError):
        print_and_decimation_qc_summary(printability_qc=tampered)

    # (e) Extra __dict__ attribute rejected
    extra = evaluate_guide_printability_mesh_qc(
        v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0, part_id="guide_ok"
    )
    object.__setattr__(extra, "sneaky", 123)
    with pytest.raises(MeshPrintQCError):
        print_and_decimation_qc_summary(printability_qc=extra)

    # (f) Subclass rejected
    class EvilPrintQC(GuidePrintabilityMeshQC):
        def validate(self) -> None:
            return None

    sub = object.__new__(EvilPrintQC)
    for k, val in good.__dict__.items():
        object.__setattr__(sub, k, val)
    with pytest.raises(MeshPrintQCError):
        print_and_decimation_qc_summary(printability_qc=sub)


def test_29_forged_decimation_qc_and_validate_shadowing_rejected() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    good = evaluate_decimation_geometric_fidelity(
        v, f, v, f, max_hausdorff_mm=0.5, max_rms_mm=0.2, max_volume_drift_pct=1.0
    )
    # (a) rms > hausdorff + 1e-9 rejected
    bad_rms = dict(good.__dict__)
    bad_rms["forward_hausdorff_mm"] = 0.05
    bad_rms["backward_hausdorff_mm"] = 0.05
    bad_rms["hausdorff_mm"] = 0.05
    bad_rms["forward_rms_mm"] = 0.10
    bad_rms["backward_rms_mm"] = 0.10
    bad_rms["rms_mm"] = 0.10
    with pytest.raises(MeshDecimateError):
        DecimationDeviationQC(**bad_rms)

    # (b) Negative hausdorff rejected
    bad_neg = dict(good.__dict__)
    bad_neg["hausdorff_mm"] = -0.01
    with pytest.raises(MeshDecimateError):
        DecimationDeviationQC(**bad_neg)

    # (c) Forged PASS when hausdorff > max_hausdorff
    bad_pass = dict(good.__dict__)
    bad_pass["forward_hausdorff_mm"] = 1.0
    bad_pass["backward_hausdorff_mm"] = 1.0
    bad_pass["hausdorff_mm"] = 1.0
    with pytest.raises(MeshDecimateError):
        DecimationDeviationQC(**bad_pass)

    # (d) Post-hoc validate shadowing rejected by summary
    tampered = evaluate_decimation_geometric_fidelity(
        v, f, v, f, max_hausdorff_mm=0.5, max_rms_mm=0.2, max_volume_drift_pct=1.0
    )
    object.__setattr__(tampered, "validate", lambda: None)
    with pytest.raises(MeshPrintQCError):
        print_and_decimation_qc_summary(decimation_qc=tampered)

    # (e) Post-hoc numeric corruption (without shadowing) rejected by summary
    corrupted = evaluate_decimation_geometric_fidelity(
        v, f, v, f, max_hausdorff_mm=0.5, max_rms_mm=0.2, max_volume_drift_pct=1.0
    )
    object.__setattr__(corrupted, "rms_mm", 99.0)
    with pytest.raises(MeshPrintQCError):
        print_and_decimation_qc_summary(decimation_qc=corrupted)


def test_30_summary_pass_fail_unknown_json_allow_nan_false_and_part_id_mismatch() -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    p_ok = evaluate_guide_printability_mesh_qc(
        v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0, part_id="guide_36"
    )
    d_ok = evaluate_decimation_geometric_fidelity(
        v, f, v, f, max_hausdorff_mm=0.2, max_rms_mm=0.1, max_volume_drift_pct=1.0
    )
    s_ok = print_and_decimation_qc_summary(p_ok, d_ok)
    assert s_ok["overall_status"] == "PASS" and s_ok["passed"] is True
    assert s_ok["label"] == "ESTIMATED" and s_ok["review_status"] == "draft_ai"
    assert s_ok["requires_doctor_confirmation"] is True and s_ok["phi_free"] is True
    assert s_ok["part_id"] == "guide_36"
    assert s_ok["blocking_reasons"] == []
    raw_json = json.dumps(s_ok, allow_nan=False)
    assert '"PASS"' in raw_json

    # Mismatched part_id raises
    with pytest.raises(MeshPrintQCError):
        print_and_decimation_qc_summary(p_ok, d_ok, part_id="other_guide")

    # Both None -> UNKNOWN (fail-closed)
    s_unk = print_and_decimation_qc_summary()
    assert s_unk["overall_status"] == "UNKNOWN" and s_unk["passed"] is False
    assert s_unk["blocking_reasons"] == ["NO_QC_INPUTS_PROVIDED"]

    # Printability FAIL dominates overall_status
    p_fail = evaluate_guide_printability_mesh_qc(
        v, f[2:], min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0
    )
    s_fail = print_and_decimation_qc_summary(p_fail, d_ok, part_id="guide_open")
    assert s_fail["overall_status"] == "FAIL" and s_fail["passed"] is False
    assert "BOUNDARY_EDGES_EXCEEDED" in s_fail["blocking_reasons"]


# =============================================================================
# 6. Zero-Echo Strict ASCII PHI / F06 / PII Guard (30 Hostile Payloads)
# =============================================================================

_HOSTILE_PHI_F06_PAYLOADS = [
    ("PatientName:NguyenVanA", "NguyenVanA"),
    ("GuidePatientNameAlice", "Alice"),
    ("STLPatientBirthDate19850412", "19850412"),
    ('{"PatientName":"TranVanB"}', "TranVanB"),
    ("'PatientBirthDate':'1980-01-02'", "1980-01-02"),
    ("SLV-MRN:88991", "88991"),
    ("GuideMRN44556", "44556"),
    ('{"MRN":"77123"}', "77123"),
    ("DOB:1985-04-12", "1985-04-12"),
    ("GuideDOB1990", "1990"),
    ("SLV#DOB:1978", "1978"),
    ("CCCD_012345678901", "012345678901"),
    ("GuideCCCD9988", "9988"),
    ("BN:LeThiC", "LeThiC"),
    ("GuideBN007", "007"),
    ("bone_850HU", "850HU"),
    ("GuideHU700", "700"),
    ("part_H.U._600", "600"),
    ("part_H_U_650", "650"),
    ("GuideD2Bone", "D2Bone"),
    ("part_D2", "D2"),
    ("GuideMischD3", "MischD3"),
    ("GuideLekholmZarb", "LekholmZarb"),
    ("part_Zarb_type2", "Zarb"),
    ("GuideGV500", "GV500"),
    ("part_gray_value_400", "400"),
    ("id_0123456789012", "0123456789012"),
    ("ref_123_456-789.0", "123_456"),
    ("doc.secret@clinic.vn", "secret@clinic"),
    ("/Users/alice/secret_scan.stl", "secret_scan"),
    ("Bệnh nhân: Phạm Văn D", "Phạm"),
    ("P\u200batientName:HiddenZ", "HiddenZ"),
]


@pytest.mark.parametrize(("payload", "secret"), _HOSTILE_PHI_F06_PAYLOADS)
def test_31_zero_echo_phi_f06_pii_guard_blocks_all_payloads(payload: str, secret: str) -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    with pytest.raises(MeshError) as exc1:
        evaluate_guide_printability_mesh_qc(
            v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, part_id=payload
        )
    assert payload not in str(exc1.value)
    assert secret not in str(exc1.value)

    with pytest.raises(MeshPrintQCError) as exc2:
        print_and_decimation_qc_summary(part_id=payload)
    assert payload not in str(exc2.value)
    assert secret not in str(exc2.value)


@pytest.mark.parametrize(
    "clean_id",
    [None, "guide_lower_36", "SLA_Guide_Arch_01", "MandibleHull_v2", "real_lower", "real_upper", "implant-site-14"],
)
def test_32_clean_ascii_part_ids_accepted(clean_id: Optional[str]) -> None:
    v, f = _box_mesh(10.0, 10.0, 10.0)
    qc = evaluate_guide_printability_mesh_qc(
        v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0, part_id=clean_id
    )
    assert qc.status == "PASS" and qc.part_id == clean_id
    s = print_and_decimation_qc_summary(qc)
    assert s["overall_status"] == "PASS" and s["part_id"] == clean_id


# =============================================================================
# 7. ReviewGraph Immutability
# =============================================================================


def test_33_review_graph_100_percent_immutable() -> None:
    rg = ReviewGraph()
    rg.add(Artifact(id="guide_mesh_stl", kind="surgical_guide", state="draft_ai"))
    snap_before = deepcopy((rg.a, rg.log))

    v, f = _box_mesh(10.0, 10.0, 10.0)
    p_qc = evaluate_guide_printability_mesh_qc(
        v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0, part_id="guide_rg"
    )
    d_qc = evaluate_decimation_geometric_fidelity(
        v, f, v, f, max_hausdorff_mm=0.2, max_rms_mm=0.1, max_volume_drift_pct=1.0
    )
    summary = print_and_decimation_qc_summary(p_qc, d_qc)
    assert summary["review_status"] == "draft_ai"
    assert summary["requires_doctor_confirmation"] is True
    assert (rg.a, rg.log) == snap_before
    assert rg.can_render("guide_mesh_stl") is False
    with pytest.raises(ReviewError):
        rg.transition("guide_mesh_stl", "under_review", by="ai_agent")


# =============================================================================
# 8. Real Anonymized BlueSky Demo Bundles (real_lower & real_upper)
# =============================================================================


@pytest.mark.parametrize(
    ("case_key", "up_lps", "expect_raw_degenerate"),
    [
        ("real_lower", (0.0, 0.0, 1.0), True),
        ("real_upper", (0.0, 0.0, 1.0), False),
    ],
)
def test_34_real_lower_and_real_upper_printability_decimation_and_se3(
    case_key: str,
    up_lps: Tuple[float, float, float],
    expect_raw_degenerate: bool,
) -> None:
    import dataclasses

    from ivn import ios_close as ic

    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in environment")

    bundle = load_real_bundle(bundle_root / case_key)
    ios_mesh = bundle.meshes[0] if case_key == "real_lower" else max(bundle.meshes, key=lambda m: len(m.faces))
    v_raw = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    f_raw = np.asarray(ios_mesh.faces, dtype=np.int64)
    assert len(v_raw) >= 1000 and len(f_raw) >= 1000

    # 1. Raw real IOS scan: degenerate faces fail closed (MeshError); non-degenerate open scan fails closed on boundary + volume!
    if expect_raw_degenerate:
        with pytest.raises(MeshError):
            evaluate_guide_printability_mesh_qc(
                v_raw,
                f_raw,
                min_edge_length_mm=1e-4,
                max_aspect_ratio=1e6,
                min_wall_volume_mm3=10.0,
                check_self_intersections=False,
                part_id=f"{case_key}_raw_ios",
            )
        # Filter degenerate triangles to verify open-surface detection on all remaining real faces
        p0, p1, p2 = v_raw[f_raw[:, 0]], v_raw[f_raw[:, 1]], v_raw[f_raw[:, 2]]
        area2 = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        f_clean = f_raw[area2 > 1e-12]
    else:
        f_clean = f_raw

    qc_open = evaluate_guide_printability_mesh_qc(
        v_raw,
        f_clean,
        min_edge_length_mm=1e-4,
        max_aspect_ratio=1e6,
        min_wall_volume_mm3=10.0,
        check_self_intersections=False,
        part_id=f"{case_key}_open_ios",
    )
    assert qc_open.n_boundary_edges > 0
    assert qc_open.volume_mm3 is None
    assert qc_open.status == "FAIL"
    assert "BOUNDARY_EDGES_EXCEEDED" in qc_open.failure_reasons
    assert "VOLUME_UNVERIFIABLE_OPEN_OR_NONMANIFOLD" in qc_open.failure_reasons

    # 2. Close a genuine tooth-cusp ROI from the real IOS scan via ivn.ios_close.CropROI, decimate & QC!
    up_v = np.asarray(up_lps, dtype=np.float64)
    cusp_ctr = v_raw[int(np.argmax(v_raw @ up_v))]
    base_preset = ic.load_preset(ic.default_preset_path())
    p_close = dataclasses.replace(base_preset, check_self_intersections=False)
    roi = ic.CropROI(up_lps=up_lps, depth_mm=5.0, points_lps=cusp_ctr[None, :], buffer_mm=8.0, lateral_buffer_mm=6.0)
    v_closed, f_closed, rep_close = ic.close_open_scan(v_raw, f_raw, params=p_close, crop_roi=roi)
    assert rep_close.euler_characteristic == 2 and rep_close.signed_volume_mm3 > 1.0

    # Decimate the real closed IOS ROI mesh
    dec = decimate_quadric(v_closed, f_closed, keep_fraction=0.75, max_error_mm=0.25)
    assert dec.faces_after < dec.faces_before

    p_qc = evaluate_guide_printability_mesh_qc(
        dec.vertices,
        dec.faces,
        min_edge_length_mm=1e-4,
        max_aspect_ratio=1e6,
        min_wall_volume_mm3=1.0,
        check_self_intersections=True,
        part_id=f"{case_key}_roi_closed_dec",
    )
    assert p_qc.is_closed_manifold is True
    assert p_qc.euler_characteristic == 2
    assert p_qc.volume_mm3 is not None and p_qc.volume_mm3 > 1.0
    assert p_qc.n_inverted_components == 0 and p_qc.n_nested_shell_pairs == 0

    d_qc = evaluate_decimation_geometric_fidelity(
        v_closed,
        f_closed,
        dec.vertices,
        dec.faces,
        max_hausdorff_mm=0.5,
        max_rms_mm=0.25,
        max_volume_drift_pct=5.0,
    )
    assert d_qc.status == "PASS"
    assert d_qc.topology_preserved is True
    assert d_qc.hausdorff_mm <= 0.5
    assert d_qc.rms_mm <= d_qc.hausdorff_mm + 1e-9

    # SE(3) 1000 mm invariance on the REAL closed + decimated mesh!
    rot, t = _se3_transform(701 if case_key == "real_lower" else 702, t_norm=1000.0)
    d_se3 = evaluate_decimation_geometric_fidelity(
        v_closed @ rot.T + t,
        f_closed,
        dec.vertices @ rot.T + t,
        dec.faces,
        max_hausdorff_mm=0.5,
        max_rms_mm=0.25,
        max_volume_drift_pct=5.0,
    )
    assert abs(d_se3.hausdorff_mm - d_qc.hausdorff_mm) < 1e-11
    assert abs(d_se3.rms_mm - d_qc.rms_mm) < 1e-11
    assert d_se3.volume_drift_pct is not None and d_qc.volume_drift_pct is not None
    assert abs(d_se3.volume_drift_pct - d_qc.volume_drift_pct) < 1e-11

    summary = print_and_decimation_qc_summary(p_qc, d_qc)
    assert summary["label"] == "ESTIMATED" and summary["review_status"] == "draft_ai"
    assert summary["requires_doctor_confirmation"] is True and summary["phi_free"] is True
    json.dumps(summary, allow_nan=False)


def test_35_mixed_open_inverted_concentric_large_coords_and_independent_reverify() -> None:
    """Adversarial edge cases: open+inverted mixed, 3 concentric shells, 1e50/1e80 coords, monkeypatched validate."""
    # (a) Open shell + inverted closed shell mixed -> inverted shell MUST NOT hide behind open mesh!
    v1, f1 = _box_mesh(10.0, 10.0, 10.0, origin=(0.0, 0.0, 0.0))
    v2, f2 = _box_mesh(5.0, 5.0, 5.0, origin=(20.0, 0.0, 0.0))
    vm, fm = _merge_meshes(v1, f1[2:], v2, f2[:, [0, 2, 1]])
    qc_mix = evaluate_guide_printability_mesh_qc(
        vm, fm, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0
    )
    assert qc_mix.status == "FAIL"
    assert qc_mix.n_inverted_components == 1
    assert "INVERTED_COMPONENT_VOLUME" in qc_mix.failure_reasons

    # (b) Three concentric outward shells -> 3 nested pairs
    va, fa = _box_mesh(10.0, 10.0, 10.0, origin=(-5.0, -5.0, -5.0))
    vb, fb = _box_mesh(6.0, 6.0, 6.0, origin=(-3.0, -3.0, -3.0))
    vc, fc = _box_mesh(2.0, 2.0, 2.0, origin=(-1.0, -1.0, -1.0))
    vr = np.vstack((va, vb, vc))
    fr = np.vstack((fa, fb + 8, fc + 16))
    qc_nest3 = evaluate_guide_printability_mesh_qc(
        vr, fr, min_edge_length_mm=0.5, max_aspect_ratio=5.0, min_wall_volume_mm3=10.0
    )
    assert qc_nest3.n_nested_shell_pairs == 3
    assert qc_nest3.failure_reasons == ("NESTED_CLOSED_SHELLS",)

    # (c) Large finite coordinates (1e50, 1e80) fail cleanly with domain errors (never raw OverflowError/ValueError)
    for scale in (1e50, 1e80):
        vs, fs = _box_mesh(scale, scale, scale)
        with pytest.raises(MeshError):
            evaluate_guide_printability_mesh_qc(
                vs, fs, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=1.0
            )
        with pytest.raises(MeshDecimateError):
            evaluate_decimation_geometric_fidelity(
                vs, fs, vs, fs, max_hausdorff_mm=1.0, max_rms_mm=1.0, max_volume_drift_pct=1.0
            )

    # (d) Independent algebraic re-verification catches tampered structs even if class validate is bypassed
    orig_pv = GuidePrintabilityMeshQC.validate
    orig_dv = DecimationDeviationQC.validate
    try:
        good_p = evaluate_guide_printability_mesh_qc(
            v1, f1, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0
        )
        good_d = evaluate_decimation_geometric_fidelity(
            v1, f1, v1, f1, max_hausdorff_mm=0.5, max_rms_mm=0.2, max_volume_drift_pct=1.0
        )
        GuidePrintabilityMeshQC.validate = lambda self: None  # type: ignore[assignment]
        DecimationDeviationQC.validate = lambda self: None  # type: ignore[assignment]
        object.__setattr__(good_p, "volume_mm3", 1e9)
        object.__setattr__(good_p, "component_signed_volumes_mm3", (1e9,))
        with pytest.raises(MeshPrintQCError):
            print_and_decimation_qc_summary(printability_qc=good_p)
        object.__setattr__(good_d, "rms_mm", 10.0)
        with pytest.raises(MeshPrintQCError):
            print_and_decimation_qc_summary(decimation_qc=good_d)
    finally:
        GuidePrintabilityMeshQC.validate = orig_pv  # type: ignore[assignment]
        DecimationDeviationQC.validate = orig_dv  # type: ignore[assignment]


# =============================================================================
# 9. R2 Audit-Closure Regressions (AUDIT-V299: P1-1, P1-2, P2-1, P2-2, P3-1, P3-2)
# =============================================================================


def _extrude_2d_polygon_prism(
    poly_xy: list[Tuple[float, float]],
    z0: float = 0.0,
    z1: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward watertight prism extruded from a simple CCW 2D polygon in [z0, z1]."""
    from ivn.ios_close import triangulate_polygon

    xy = np.asarray(poly_xy, dtype=np.float64)
    n = len(xy)
    tris_2d = triangulate_polygon(xy)
    v_bot = np.column_stack([xy, np.full(n, z0, dtype=np.float64)])
    v_top = np.column_stack([xy, np.full(n, z1, dtype=np.float64)])
    v = np.vstack((v_bot, v_top))
    faces = []
    # Top cap (+z outward: CCW)
    for a, b, c in tris_2d:
        faces.append([int(a) + n, int(b) + n, int(c) + n])
    # Bottom cap (-z outward: CW)
    for a, b, c in tris_2d:
        faces.append([int(a), int(c), int(b)])
    # Side quads (outward normal to right of CCW edge a->b)
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, j + n])
        faces.append([i, j + n, i + n])
    f = np.asarray(faces, dtype=np.int64)
    return v, f


def test_36_r2_p1_1_overlapping_and_nested_shells_se3_invariant_20_seeds() -> None:
    """AUDIT-V299 P1-1: overlapping cubes, poking cube, nested cubes & U-pocket stay 100% SE(3) invariant."""
    # (a) Overlapping cubes [0,10]^3 & [7,17]x[0,10]^2 across 20 random SE(3) 1000 mm seeds
    v1, f1 = _box_mesh(10.0, 10.0, 10.0, origin=(0.0, 0.0, 0.0))
    v2, f2 = _box_mesh(10.0, 10.0, 10.0, origin=(7.0, 0.0, 0.0))
    v_ov, f_ov = _merge_meshes(v1, f1, v2, f2)
    for seed in range(1, 21):
        rot, t = _se3_transform(seed, t_norm=1000.0)
        vt = v_ov @ rot.T + t
        qc_no_si = evaluate_guide_printability_mesh_qc(
            vt, f_ov, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, check_self_intersections=False
        )
        assert qc_no_si.n_nested_shell_pairs == 0 and qc_no_si.status == "PASS"
        qc_si = evaluate_guide_printability_mesh_qc(
            vt, f_ov, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, check_self_intersections=True
        )
        assert qc_si.n_nested_shell_pairs == 0
        assert qc_si.failure_reasons == ("SELF_INTERSECTIONS_EXCEEDED",)

    # (b) Small cube inside outer circumsphere yet poking out x=10 face -> 0 nested across 10 seeds
    vp, fp = _box_mesh(4.0, 2.0, 2.0, origin=(8.0, 4.0, 4.0))
    v_pk, f_pk = _merge_meshes(v1, f1, vp, fp)
    for seed in range(21, 31):
        rot, t = _se3_transform(seed, t_norm=1000.0)
        qc_pk = evaluate_guide_printability_mesh_qc(
            v_pk @ rot.T + t, f_pk, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, check_self_intersections=False
        )
        assert qc_pk.n_nested_shell_pairs == 0

    # (c) Strictly nested cube [3,7]^3 inside [0,10]^3 -> 1 nested across 20 seeds
    vin, fin = _box_mesh(4.0, 4.0, 4.0, origin=(3.0, 3.0, 3.0))
    v_ns, f_ns = _merge_meshes(v1, f1, vin, fin)
    for seed in range(31, 51):
        rot, t = _se3_transform(seed, t_norm=1000.0)
        qc_ns = evaluate_guide_printability_mesh_qc(
            v_ns @ rot.T + t, f_ns, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0
        )
        assert qc_ns.n_nested_shell_pairs == 1
        assert qc_ns.failure_reasons == ("NESTED_CLOSED_SHELLS",)

    # (d) Concave U-shell + pocket box placed inside U cavity (NOT inside solid) -> 0 nested, PASS!
    u_poly = [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (9.0, 10.0), (9.0, 3.0), (3.0, 3.0), (3.0, 10.0), (0.0, 10.0)]
    vu, fu = _extrude_2d_polygon_prism(u_poly, z0=0.0, z1=6.0)
    vbox, fbox = _box_mesh(4.0, 4.0, 4.0, origin=(4.0, 4.0, 1.0))
    v_up, f_up = _merge_meshes(vu, fu, vbox, fbox)
    qc_up = evaluate_guide_printability_mesh_qc(
        v_up, f_up, min_edge_length_mm=0.5, max_aspect_ratio=20.0, min_wall_volume_mm3=100.0
    )
    assert qc_up.n_nested_shell_pairs == 0 and qc_up.status == "PASS"


_R2_P1_2_AUDIT_PAYLOADS = [
    ("Birth_Date=20000101", "20000101"),
    ("Benh_Nhan_NguyenVanA", "NguyenVanA"),
    ("Ho_Va_Ten_TranVanB", "TranVanB"),
    ("Ngay_Sinh:1985-04-12", "1985-04-12"),
    ("SITEDOB=20000101", "20000101"),
    ("SITEMRN88991", "88991"),
    ("SITECCCD079090", "079090"),
    ("D__2", "D__2"),
    ("D - 2", "D - 2"),
    ("D. 2", "D. 2"),
    ("SITEH.U.", "SITEH.U."),
    ("Other_Patient_ID", "Other_Patient"),
    ("Ho_Ten_LeVanC", "LeVanC"),
    ("SITEHU850", "850"),
    ("SITEGV500", "500"),
    ("SITEG.V.", "SITEG.V."),
]


@pytest.mark.parametrize(("payload", "secret"), _R2_P1_2_AUDIT_PAYLOADS)
def test_37_r2_p1_2_all_11_audit_phi_f06_bypasses_blocked_zero_echo(payload: str, secret: str) -> None:
    """AUDIT-V299 P1-2: all 11 audit bypasses + sibling variants rejected with 0 echo in both layers."""
    v, f = _box_mesh(10.0, 10.0, 10.0)
    with pytest.raises(MeshError) as exc1:
        evaluate_guide_printability_mesh_qc(
            v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, part_id=payload
        )
    assert payload not in str(exc1.value) and secret not in str(exc1.value)
    with pytest.raises(MeshPrintQCError) as exc2:
        print_and_decimation_qc_summary(part_id=payload)
    assert payload not in str(exc2.value) and secret not in str(exc2.value)

    # Confirm clean IDs stay accepted
    for ok_id in ("guide_lower_36", "IMP-46", "tooth_16", "SITE_LOWER_36"):
        qc_ok = evaluate_guide_printability_mesh_qc(
            v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, part_id=ok_id
        )
        assert qc_ok.status == "PASS" and qc_ok.part_id == ok_id


def test_38_r2_p2_1_unconditional_isoperimetric_and_closed_triangulated_incidence() -> None:
    """AUDIT-V299 P2-1: unconditional isoperimetric (even with n_si>0 & sum(|v_c|)) + 2*E==3*F & F>=4."""
    v, f = _box_mesh(10.0, 10.0, 10.0)
    good = evaluate_guide_printability_mesh_qc(
        v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0
    )
    # (a) V=1e50, A=1.0 with n_self_intersections=1, max_self_intersections=1 MUST fail validate()!
    bad_si_iso = dict(good.__dict__)
    bad_si_iso["n_self_intersections"] = 1
    bad_si_iso["max_self_intersections"] = 1
    bad_si_iso["volume_mm3"] = 1e50
    bad_si_iso["component_signed_volumes_mm3"] = (1e50,)
    bad_si_iso["surface_area_mm2"] = 1.0
    with pytest.raises(MeshError):
        GuidePrintabilityMeshQC(**bad_si_iso)

    # (b) Forged canceling components (+1e6, -1e6), vol=0, A=1.0 -> sum(|v_c|) violates isoperimetric!
    bad_cancel = dict(good.__dict__)
    bad_cancel["n_components"] = 2
    bad_cancel["component_signed_volumes_mm3"] = (1e6, -1e6)
    bad_cancel["n_inverted_components"] = 1
    bad_cancel["volume_mm3"] = 0.0
    bad_cancel["surface_area_mm2"] = 1.0
    bad_cancel["status"] = "FAIL"
    bad_cancel["passed"] = False
    bad_cancel["failure_reasons"] = ("INVERTED_COMPONENT_VOLUME", "MIN_WALL_VOLUME_BELOW_THRESHOLD")
    with pytest.raises(MeshError):
        GuidePrintabilityMeshQC(**bad_cancel)

    # (c) Forged 1-face watertight (F=1, E=3, V=3, euler=1) -> REJECTED!
    bad_1f = dict(good.__dict__)
    bad_1f["n_vertices"] = 3
    bad_1f["n_referenced_vertices"] = 3
    bad_1f["n_faces"] = 1
    bad_1f["n_edges"] = 3
    bad_1f["euler_characteristic"] = 1
    with pytest.raises(MeshError):
        GuidePrintabilityMeshQC(**bad_1f)

    # (d) Forged F=12, E=100, V=90, euler=2 -> REJECTED!
    bad_inc = dict(good.__dict__)
    bad_inc["n_vertices"] = 90
    bad_inc["n_referenced_vertices"] = 90
    bad_inc["n_faces"] = 12
    bad_inc["n_edges"] = 100
    bad_inc["euler_characteristic"] = 2
    with pytest.raises(MeshError):
        GuidePrintabilityMeshQC(**bad_inc)

    # (e) Independent check in ios_close_step even with monkeypatched validate
    orig_v = GuidePrintabilityMeshQC.validate
    try:
        GuidePrintabilityMeshQC.validate = lambda self: None  # type: ignore[assignment]
        tampered = GuidePrintabilityMeshQC(**bad_si_iso)
        with pytest.raises(MeshPrintQCError):
            print_and_decimation_qc_summary(printability_qc=tampered)
        tampered2 = GuidePrintabilityMeshQC(**bad_inc)
        with pytest.raises(MeshPrintQCError):
            print_and_decimation_qc_summary(printability_qc=tampered2)
    finally:
        GuidePrintabilityMeshQC.validate = orig_v  # type: ignore[assignment]


def test_39_r2_p2_2_evilstr_dict_keys_rejected() -> None:
    """AUDIT-V299 P2-2: EvilStr keys in __dict__ rejected by validate() and summary."""
    v, f = _box_mesh(10.0, 10.0, 10.0)
    p_qc = evaluate_guide_printability_mesh_qc(
        v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=500.0
    )
    d_qc = evaluate_decimation_geometric_fidelity(
        v, f, v, f, max_hausdorff_mm=0.5, max_rms_mm=0.2, max_volume_drift_pct=1.0
    )
    # Replace plain "status" key with EvilStr("status") inside __dict__
    p_dict = object.__getattribute__(p_qc, "__dict__")
    p_status = p_dict.pop("status")
    p_dict[EvilStr("status")] = p_status
    with pytest.raises(MeshError):
        GuidePrintabilityMeshQC.validate(p_qc)
    with pytest.raises(MeshPrintQCError):
        print_and_decimation_qc_summary(printability_qc=p_qc)

    d_dict = object.__getattribute__(d_qc, "__dict__")
    d_status = d_dict.pop("status")
    d_dict[EvilStr("status")] = d_status
    with pytest.raises(MeshDecimateError):
        DecimationDeviationQC.validate(d_qc)
    with pytest.raises(MeshPrintQCError):
        print_and_decimation_qc_summary(decimation_qc=d_qc)


def test_40_r2_p3_1_coarse_thin_slab_6x4_side_notch_caught() -> None:
    """AUDIT-V299 P3-1: 6x4 mm side notch carved into coarse 100x100x0.2 mm slab caught (haus >= 1.5 mm -> FAIL)."""
    v_slab, f_slab = _box_mesh(100.0, 100.0, 0.2, origin=(0.0, 0.0, 0.0))
    # Carve a 6x4 mm through-notch along y=0 edge: x in [47, 53], y in [0, 4]
    notched_poly = [
        (0.0, 0.0),
        (47.0, 0.0),
        (47.0, 4.0),
        (53.0, 4.0),
        (53.0, 0.0),
        (100.0, 0.0),
        (100.0, 100.0),
        (0.0, 100.0),
    ]
    v_notch, f_notch = _extrude_2d_polygon_prism(notched_poly, z0=0.0, z1=0.2)

    qc = evaluate_decimation_geometric_fidelity(
        v_slab,
        f_slab,
        v_notch,
        f_notch,
        max_hausdorff_mm=0.5,
        max_rms_mm=0.5,
        max_volume_drift_pct=1.0,
    )
    assert qc.status == "FAIL"
    assert 2.0 <= qc.hausdorff_mm <= 3.0001
    assert "HAUSDORFF_EXCEEDED" in qc.failure_reasons
    assert qc.rms_mm <= qc.hausdorff_mm + 1e-9

    # SE(3) 1000 mm invariance on the notched coarse slab
    rot, t = _se3_transform(4040, t_norm=1000.0)
    qc_se3 = evaluate_decimation_geometric_fidelity(
        v_slab @ rot.T + t,
        f_slab,
        v_notch @ rot.T + t,
        f_notch,
        max_hausdorff_mm=0.5,
        max_rms_mm=0.5,
        max_volume_drift_pct=1.0,
    )
    assert abs(qc_se3.hausdorff_mm - qc.hausdorff_mm) < 1e-11
    assert abs(qc_se3.rms_mm - qc.rms_mm) < 1e-11


def test_41_r2_p3_2_decimation_impossible_inv_vol_cancelling_zero_vol_and_bounds() -> None:
    """AUDIT-V299 P3-2: reject o_comp==o_inv==1 with o_vol>0, bound samples/edges, flag (+V,-V) zero-vol."""
    v, f = _box_mesh(10.0, 10.0, 10.0)
    good = evaluate_decimation_geometric_fidelity(
        v, f, v, f, max_hausdorff_mm=0.5, max_rms_mm=0.2, max_volume_drift_pct=1.0
    )

    # (a) Impossible o_comp==o_inv==1 with positive o_vol=+1000
    bad_o_inv = dict(good.__dict__)
    bad_o_inv["orig_n_inverted_components"] = 1
    bad_o_inv["status"] = "FAIL"
    bad_o_inv["passed"] = False
    bad_o_inv["failure_reasons"] = ("ORIENTATION_OR_VOLUME_SIGN_INVALID",)
    with pytest.raises(MeshDecimateError):
        DecimationDeviationQC(**bad_o_inv)

    # (b) Impossible d_comp==d_inv==1 with positive d_vol=+1000
    bad_d_inv = dict(good.__dict__)
    bad_d_inv["dec_n_inverted_components"] = 1
    bad_d_inv["status"] = "FAIL"
    bad_d_inv["passed"] = False
    bad_d_inv["failure_reasons"] = ("ORIENTATION_OR_VOLUME_SIGN_INVALID",)
    with pytest.raises(MeshDecimateError):
        DecimationDeviationQC(**bad_d_inv)

    # (c) Unbounded forged sample count & boundary edge count rejected
    bad_samp = dict(good.__dict__)
    bad_samp["n_orig_samples"] = 10**9
    with pytest.raises(MeshDecimateError):
        DecimationDeviationQC(**bad_samp)

    # (d) Real cancelling (+1000, -1000) zero-net-volume closed pair emits BOTH sign & unverifiable reasons
    v2, f2 = _box_mesh(10.0, 10.0, 10.0, origin=(20.0, 0.0, 0.0))
    vc, fc = _merge_meshes(v, f, v2, f2[:, [0, 2, 1]])
    qc_zero = evaluate_decimation_geometric_fidelity(
        vc, fc, vc, fc, max_hausdorff_mm=0.5, max_rms_mm=0.2, max_volume_drift_pct=1.0
    )
    assert qc_zero.status == "FAIL"
    assert qc_zero.orig_volume_mm3 == pytest.approx(0.0, abs=1e-12)
    assert qc_zero.volume_drift_pct is None
    assert "ORIENTATION_OR_VOLUME_SIGN_INVALID" in qc_zero.failure_reasons
    assert "VOLUME_DRIFT_UNVERIFIABLE" in qc_zero.failure_reasons
    s_zero = print_and_decimation_qc_summary(decimation_qc=qc_zero)
    assert s_zero["overall_status"] == "FAIL"
    assert "ORIENTATION_OR_VOLUME_SIGN_INVALID" in s_zero["blocking_reasons"]


# ---------------------------------------------------------------------------
# AUDIT-V299R R3 Regression Tests (P1-1R, P1-2R, P2-1R, P3-1R)
# ---------------------------------------------------------------------------


def test_42_r3_p1_1r_threshold_independent_strict_qc_monotonicity() -> None:
    """AUDIT-V299R P1-1R: measured hausdorff/rms & sample counts are 100% invariant to max_hausdorff_mm."""
    v1, f1 = _box_mesh(20.0, 20.0, 10.0)
    v2, f2 = _subdivide_box_opposite_diagonals(20.0, 20.0, 10.0)
    v2[9, 2] += 0.5  # +0.5 mm top tent peak

    qc_loose = evaluate_decimation_geometric_fidelity(
        v1, f1, v2, f2, max_hausdorff_mm=50.0, max_rms_mm=0.10, max_volume_drift_pct=50.0
    )
    qc_tight = evaluate_decimation_geometric_fidelity(
        v1, f1, v2, f2, max_hausdorff_mm=1.0, max_rms_mm=0.10, max_volume_drift_pct=50.0
    )
    qc_ultra = evaluate_decimation_geometric_fidelity(
        v1, f1, v2, f2, max_hausdorff_mm=0.1, max_rms_mm=0.10, max_volume_drift_pct=50.0
    )

    assert qc_loose.n_orig_samples == qc_tight.n_orig_samples == qc_ultra.n_orig_samples
    assert qc_loose.n_dec_samples == qc_tight.n_dec_samples == qc_ultra.n_dec_samples
    assert qc_loose.hausdorff_mm == qc_tight.hausdorff_mm == qc_ultra.hausdorff_mm
    assert qc_loose.forward_hausdorff_mm == qc_tight.forward_hausdorff_mm == qc_ultra.forward_hausdorff_mm
    assert qc_loose.backward_hausdorff_mm == qc_tight.backward_hausdorff_mm == qc_ultra.backward_hausdorff_mm
    assert qc_loose.rms_mm == qc_tight.rms_mm == qc_ultra.rms_mm
    # Strict monotonicity: tightening threshold can NEVER flip FAIL -> PASS
    assert qc_loose.passed or (not qc_tight.passed)
    assert qc_tight.passed or (not qc_ultra.passed)
    assert qc_ultra.status == "FAIL" and "HAUSDORFF_EXCEEDED" in qc_ultra.failure_reasons


def test_43_r3_p1_2r_sibling_dicom_obfuscated_and_prefixed_f06_zero_echo() -> None:
    """AUDIT-V299R P1-2R: all 10 sibling DICOM/obfuscated/F06 bypasses blocked with 0 echo; clean IDs pass."""
    v, f = _box_mesh(10.0, 10.0, 10.0)
    bypasses = (
        ("AccessionNumber-TEST", "Accession"),
        ("StudyID-SYN", "StudyID"),
        ("SITE-Pa.tientName-SYN", "Pa.tientName"),
        ("SITEHU_850", "SITEHU"),
        ("SITEhu_850", "SITEhu"),
        ("SITEhu850", "SITEhu850"),
        ("SITEGV_850", "SITEGV"),
        ("SITEgv_850", "SITEgv"),
        ("SITEd2", "SITEd2"),
        ("SITED2", "SITED2"),
    )
    for payload, secret in bypasses:
        with pytest.raises(MeshError) as mq_exc:
            evaluate_guide_printability_mesh_qc(
                v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, part_id=payload
            )
        assert payload not in str(mq_exc.value) and secret not in str(mq_exc.value)
        with pytest.raises(MeshPrintQCError) as ui_exc:
            print_and_decimation_qc_summary(part_id=payload)
        assert payload not in str(ui_exc.value) and secret not in str(ui_exc.value)

    for clean_id in (
        "guide_lower_36",
        "IMP-46",
        "tooth_16",
        "SITE_LOWER_36",
        "huan_luyen_mo_hinh",
        "MandibleHull_v2",
        "GUIDED2",
    ):
        qc = evaluate_guide_printability_mesh_qc(
            v, f, min_edge_length_mm=1.0, max_aspect_ratio=5.0, min_wall_volume_mm3=100.0, part_id=clean_id
        )
        assert qc.part_id == clean_id
        summary = print_and_decimation_qc_summary(qc, part_id=clean_id)
        assert summary["part_id"] == clean_id and summary["phi_free"] is True


def test_44_r3_p2_1r_float64_clip_before_int64_cast_no_warning_no_wrap() -> None:
    """AUDIT-V299R P2-1R: extreme scales (1e25 box, 1e-18 step) emit 0 RuntimeWarnings and never wrap int64."""
    import warnings

    from ivn.mesh_decimate import _dqc_prepare_mesh, _dqc_surface_samples

    v_slab, f_slab = _box_mesh(100.0, 100.0, 0.2, origin=(0.0, 0.0, 0.0))
    prep = _dqc_prepare_mesh(v_slab, f_slab, "slab")
    v_rel = prep["v_used"] - prep["v_used"].mean(axis=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        s_tiny = _dqc_surface_samples(v_rel, prep["f_used"], prep["ue"], target_step_mm=1e-18)
    assert len(caught) == 0, [str(w.message) for w in caught]
    # Must saturate cleanly to max budget (~10k+ samples), NEVER wrap to INT64_MIN -> k=3 (~122 samples)
    assert len(s_tiny) > 5_000

    # Also test extreme 1e25 box scale end-to-end with 0 RuntimeWarnings
    v_big = v_slab * 1e23  # span 1e25
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always", RuntimeWarning)
        qc_big = evaluate_decimation_geometric_fidelity(
            v_big, f_slab, v_big, f_slab, max_hausdorff_mm=1e20, max_rms_mm=1e20, max_volume_drift_pct=1.0
        )
    assert len(caught2) == 0, [str(w.message) for w in caught2]
    assert qc_big.status == "PASS"
    assert qc_big.hausdorff_mm <= 1e-14 * 1e25


def test_45_r3_p3_1r_poking_tetrahedron_not_misclassified_as_nested() -> None:
    """AUDIT-V299R P3-1R: tetrahedron with all 4 centroids inside [-5,5]^3 but apex at z=8 has n_nested=0."""
    v_cube, f_cube = _box_mesh(10.0, 10.0, 10.0, origin=(-5.0, -5.0, -5.0))
    # Base triangle at z=-3 inside cube, apex poking out at z=+8:
    # Centroids of the 3 side faces have z = (-3 - 3 + 8)/3 = +0.667 (all strictly inside [-5,5]^3!)
    v_tet = np.array(
        [
            [-2.0, -2.0, -3.0],
            [2.0, -2.0, -3.0],
            [0.0, 2.0, -3.0],
            [0.0, 0.0, 8.0],
        ],
        dtype=np.float64,
    )
    f_tet = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    vm, fm = _merge_meshes(v_cube, f_cube, v_tet, f_tet)

    for seed in (101, 202, 303):
        rot, t = _se3_transform(seed, t_norm=1000.0)
        qc = evaluate_guide_printability_mesh_qc(
            vm @ rot.T + t,
            fm,
            min_edge_length_mm=0.5,
            max_aspect_ratio=10.0,
            min_wall_volume_mm3=10.0,
            check_self_intersections=True,
        )
        assert qc.n_nested_shell_pairs == 0
        assert qc.n_self_intersections is not None and qc.n_self_intersections > 0
        assert qc.status == "FAIL"
        assert "SELF_INTERSECTIONS_EXCEEDED" in qc.failure_reasons
        assert "NESTED_SHELL_DETECTED" not in qc.failure_reasons
